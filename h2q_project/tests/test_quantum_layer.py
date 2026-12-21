"""
stdlib unittest 兼容的量子层单元测试。

运行:
    python -B -m unittest h2q_project/tests/test_quantum_layer.py -v
"""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from h2q_project.quantum.hilbert_space import (
    DensityMatrix,
    QuantumState,
    ghz_state,
    tensor_product_states,
)
from h2q_project.quantum.gate_algebra import (
    QuantumGateAlgebra,
    chsh_operator,
    tsirelson_violation,
)
from h2q_project.quantum.noise_model import (
    AmplitudeDampingChannel,
    BitFlipChannel,
    DepolarizingChannel,
    HardwareNoiseProfile,
    PhaseDampingChannel,
    RealisticNoiseModel,
)
from h2q_project.quantum.qec_codes import (
    BitFlipRepetitionCode,
    PerfectFiveQubitCode,
    run_qec_benchmark,
)
from h2q_project.quantum.circuit_simulator import QuantumCircuit
from h2q_project.quantum.vqe_engine import HamiltonianBuilder, VQEEngine
from h2q_project.quantum.xeb_benchmark import compute_xeb, porter_thomas_test
from h2q_project.quantum.quantum_agi import AGIEvolutionReport, EvolutionBranch, QuantumParallelAGI
from h2q_project.quantum.hybrid_agi import (
    ClassicalMemoryBank,
    HybridQuantumClassicalAGI,
    MemoryEntry,
)

ga = QuantumGateAlgebra()


class TestHilbertSpace(unittest.TestCase):
    def test_zero_state_normalized(self):
        state = QuantumState.zero_state(2)
        self.assertAlmostEqual(float(np.linalg.norm(state.amplitudes)), 1.0, places=12)

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            QuantumState(np.zeros(2, dtype=complex), n_qubits=1)

    def test_bloch_vector_y_sign(self):
        plus_i = QuantumState(np.array([1.0, 1j], dtype=complex) / math.sqrt(2), n_qubits=1)
        np.testing.assert_allclose(plus_i.bloch_vector(), [0.0, 1.0, 0.0], atol=1e-12)
        minus_i = QuantumState(np.array([1.0, -1j], dtype=complex) / math.sqrt(2), n_qubits=1)
        np.testing.assert_allclose(minus_i.bloch_vector(), [0.0, -1.0, 0.0], atol=1e-12)

    def test_bell_state_purity_is_one(self):
        bell = QuantumState.bell_state("phi_plus")
        rho = bell.density_matrix()
        self.assertAlmostEqual(rho.purity(), 1.0, places=9)

    def test_bell_state_entropy_zero(self):
        bell = QuantumState.bell_state("phi_plus")
        S = bell.density_matrix().von_neumann_entropy()
        self.assertLess(S, 1e-9)

    def test_bell_entanglement_entropy(self):
        bell = QuantumState.bell_state("phi_plus")
        rho = bell.density_matrix()
        E = rho.entanglement_entropy([0])
        self.assertAlmostEqual(E, math.log(2), places=9)

    def test_maximally_mixed_purity(self):
        n = 2
        rho = DensityMatrix.maximally_mixed(n)
        self.assertAlmostEqual(rho.purity(), 1.0 / (2 ** n), places=9)

    def test_von_neumann_matches_mea_approach(self):
        d = 4
        rng = np.random.default_rng(0)
        V = rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d))
        _, sigma_V, _ = np.linalg.svd(V)
        s2 = sigma_V ** 2
        p = s2 / s2.sum()
        S_MEA = float(-np.sum(p * np.log(p + 1e-14)))

        gram = V @ V.conj().T
        rho = DensityMatrix(gram / np.trace(gram), n_qubits=2)
        S_VN = rho.von_neumann_entropy()
        self.assertAlmostEqual(S_VN, S_MEA, places=9)

    def test_density_matrix_validation_rejects_invalid(self):
        # Wrong dimension for n_qubits
        with self.assertRaises(ValueError):
            DensityMatrix(np.eye(2, dtype=complex) / 2, n_qubits=2)
        # Non-square
        with self.assertRaises(ValueError):
            DensityMatrix(np.zeros((2, 3), dtype=complex))
        # Non-power-of-two dimension
        with self.assertRaises(ValueError):
            DensityMatrix(np.eye(3, dtype=complex) / 3)
        # Non-Hermitian
        non_herm = np.array([[0.5, 0.2], [0.0, 0.5]], dtype=complex)
        with self.assertRaises(ValueError):
            DensityMatrix(non_herm, n_qubits=1)
        # Bad trace
        with self.assertRaises(ValueError):
            DensityMatrix(np.eye(2, dtype=complex), n_qubits=1)
        # Non-PSD (Hermitian, trace 1, eigenvalues +1.2 and -0.2)
        non_psd = np.diag([1.2, -0.2]).astype(complex)
        with self.assertRaises(ValueError):
            DensityMatrix(non_psd, n_qubits=1)

    def test_partial_trace_respects_order_and_validates(self):
        # |01> = |q0=0> ⊗ |q1=1> (index 1)
        ket_01 = QuantumState(np.array([0, 1, 0, 0], dtype=complex), n_qubits=2)
        rho_01 = ket_01.density_matrix()
        # keep [0, 1] -> |01> (index 1)
        np.testing.assert_allclose(rho_01.partial_trace([0, 1]).matrix, rho_01.matrix, atol=1e-12)
        # keep [1, 0] -> |10> (index 2)
        ket_10 = QuantumState(np.array([0, 0, 1, 0], dtype=complex), n_qubits=2)
        np.testing.assert_allclose(
            rho_01.partial_trace([1, 0]).matrix,
            ket_10.density_matrix().matrix,
            atol=1e-12,
        )
        # 3-qubit order check: |010> keep [2, 0] -> |00>, keep [1, 0] -> |10>
        amps_010 = np.zeros(8, dtype=complex)
        amps_010[0b010] = 1.0
        rho_010 = QuantumState(amps_010, n_qubits=3).density_matrix()
        np.testing.assert_allclose(
            rho_010.partial_trace([1, 0]).matrix,
            ket_10.density_matrix().matrix,
            atol=1e-12,
        )
        # Invalid keep_qubits
        with self.assertRaises(ValueError):
            rho_01.partial_trace([])
        with self.assertRaises(ValueError):
            rho_01.partial_trace([0, 0])
        with self.assertRaises(ValueError):
            rho_01.partial_trace([0, 2])
        with self.assertRaises(ValueError):
            rho_01.partial_trace([-1])


class TestGateAlgebra(unittest.TestCase):
    def test_pauli_unitarity(self):
        for gate in [ga.pauli_x(), ga.pauli_y(), ga.pauli_z(), ga.hadamard()]:
            np.testing.assert_allclose(gate @ gate.conj().T, np.eye(2), atol=1e-12)

    def test_hadamard_su2_quaternion_correspondence(self):
        H = ga.hadamard()
        np.testing.assert_allclose(H @ H, np.eye(2), atol=1e-12)
        det_H = np.linalg.det(H)
        det_Rx = np.linalg.det(ga.rx(math.pi / 2))
        self.assertAlmostEqual(det_H.real, -1.0, places=12)
        self.assertAlmostEqual(det_H.imag, 0.0, places=12)
        self.assertAlmostEqual(det_Rx.real, 1.0, places=12)
        self.assertAlmostEqual(det_Rx.imag, 0.0, places=12)

        inv_s2 = 1.0 / math.sqrt(2.0)
        M_q = ga.from_quaternion((0.0, inv_s2, 0.0, inv_s2))
        frob_err = float(np.linalg.norm((-1j * H) - M_q, ord="fro"))
        self.assertLess(frob_err, 1e-12)

    def test_u3_quaternion_norm_and_matrix_match(self):
        rng = np.random.default_rng(123)
        for _ in range(50):
            theta = float(rng.uniform(0.0, math.pi))
            phi = float(rng.uniform(0.0, 2.0 * math.pi))
            lam = float(rng.uniform(0.0, 2.0 * math.pi))
            q = ga.su2_quaternion(theta, phi, lam)
            norm_sq = sum(c * c for c in q)
            self.assertAlmostEqual(norm_sq, 1.0, places=12)

            U3 = ga.su2_rotation(theta, phi, lam)
            U_su2_fac = ga.rz(phi) @ ga.ry(theta) @ ga.rz(lam)
            phase = np.exp(-1j * (phi + lam) / 2.0)
            M_q = ga.from_quaternion(q)

            np.testing.assert_allclose(phase * U3, U_su2_fac, atol=1e-12)
            np.testing.assert_allclose(phase * U3, M_q, atol=1e-12)
            self.assertAlmostEqual(complex(np.linalg.det(M_q)).real, 1.0, places=12)

    def test_zero_quaternion_raises(self):
        with self.assertRaises(ValueError):
            ga.from_quaternion((0.0, 0.0, 0.0, 0.0))

    def test_hadamard_creates_superposition(self):
        zero = QuantumState.zero_state(1)
        h_state = ga.apply(ga.hadamard(), zero)
        probs = np.abs(h_state.amplitudes) ** 2
        self.assertAlmostEqual(float(probs[0]), 0.5, places=12)
        self.assertAlmostEqual(float(probs[1]), 0.5, places=12)

    def test_cnot_entangles(self):
        zero = QuantumState.zero_state(2)
        H2 = ga.single_qubit_on_n(ga.hadamard(), 2, 0)
        bell_approx = ga.apply(ga.cnot(2, 0, 1), ga.apply(H2, zero))
        expected = QuantumState.bell_state("phi_plus")
        self.assertGreater(bell_approx.fidelity(expected), 1.0 - 1e-12)

    def test_chsh_signs_and_tsirelson_bound(self):
        C_op = chsh_operator(0.0, math.pi / 2, math.pi / 4, 3 * math.pi / 4)
        phi_plus = QuantumState.bell_state("phi_plus")
        psi_minus = QuantumState.bell_state("psi_minus")
        self.assertAlmostEqual(
            phi_plus.density_matrix().expectation_value(C_op),
            +2.0 * math.sqrt(2.0),
            places=10,
        )
        self.assertAlmostEqual(
            psi_minus.density_matrix().expectation_value(C_op),
            -2.0 * math.sqrt(2.0),
            places=10,
        )
        res = tsirelson_violation(phi_plus)
        self.assertTrue(res["violates_bell"])
        self.assertAlmostEqual(res["S"], 2.0 * math.sqrt(2.0), places=10)

    def test_parameter_shift_matches_finite_difference(self):
        H = HamiltonianBuilder.transverse_field_ising(2, J=1.0, h=0.5)
        init = QuantumState.zero_state(2)
        ansatz = VQEEngine(2, H, n_layers=2).ansatz
        params = np.array([0.3, 1.1, 0.7, 2.2])
        eps = 1e-6
        for j in range(len(params)):
            g_ps = ga.parameter_shift_gradient(ansatz.circuit, params, j, H, init)
            p_plus = params.copy(); p_plus[j] += eps
            p_minus = params.copy(); p_minus[j] -= eps
            e_plus = init.density_matrix().evolve(ansatz.circuit(p_plus)).expectation_value(H)
            e_minus = init.density_matrix().evolve(ansatz.circuit(p_minus)).expectation_value(H)
            g_fd = (e_plus - e_minus) / (2 * eps)
            self.assertAlmostEqual(g_ps, g_fd, places=6)


class TestNoiseModel(unittest.TestCase):
    def test_channels_are_cptp(self):
        for p in [0.0, 0.05, 0.25, 0.75, 1.0]:
            depol = DepolarizingChannel(p)
            self.assertTrue(depol.is_trace_preserving(atol=1e-12))
            bf = BitFlipChannel(p)
            self.assertTrue(bf.is_trace_preserving(atol=1e-12))
            ad = AmplitudeDampingChannel(p)
            self.assertTrue(ad.is_trace_preserving(atol=1e-12))
            pd = PhaseDampingChannel(p)
            self.assertTrue(pd.is_trace_preserving(atol=1e-12))

    def test_depolarizing_formula_consistency(self):
        p = 0.12
        ch = DepolarizingChannel(p)
        rho = QuantumState.bell_state("phi_plus").density_matrix()
        rho_out = ch.apply_single_qubit(rho, 0)
        # Verify exact Nielsen & Chuang formula: (1-p)ρ + (p/3)(X₀ρX₀ + Y₀ρY₀ + Z₀ρZ₀)
        X0 = ga.single_qubit_on_n(ga.pauli_x(), 2, 0)
        Y0 = ga.single_qubit_on_n(ga.pauli_y(), 2, 0)
        Z0 = ga.single_qubit_on_n(ga.pauli_z(), 2, 0)
        expected = (1 - p) * rho.matrix + (p / 3.0) * (
            X0 @ rho.matrix @ X0 + Y0 @ rho.matrix @ Y0 + Z0 @ rho.matrix @ Z0
        )
        np.testing.assert_allclose(rho_out.matrix, expected, atol=1e-12)
        self.assertAlmostEqual(
            ch.effective_fidelity(),
            QuantumState.zero_state(1).density_matrix().fidelity_with(
                ch.apply_single_qubit(QuantumState.zero_state(1).density_matrix(), 0)
            ),
            places=12,
        )

    def test_depolarizing_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            DepolarizingChannel(-0.01)
        with self.assertRaises(ValueError):
            DepolarizingChannel(1.01)

    def test_realistic_purity_formula_matches_depol_only(self):
        p = 0.05
        profile = HardwareNoiseProfile(
            single_qubit_error=p, two_qubit_error=0.0, t1_us=1e12, t2_us=1e12, gate_time_ns=0.0
        )
        nm = RealisticNoiseModel(profile)
        rho = QuantumState.zero_state(2).density_matrix()
        for _ in range(4):
            for q in range(2):
                rho = nm.apply_single_qubit_gate_noise(rho, q)
        self.assertAlmostEqual(rho.purity(), nm.purity_after_n_gates(2, 4), places=9)


class TestQECCodes(unittest.TestCase):
    def test_bitflip_code_preserves_minus_state_phase(self):
        code = BitFlipRepetitionCode()
        minus = QuantumState(np.array([1.0, -1.0], dtype=complex) / math.sqrt(2.0), n_qubits=1)
        rho_rec, metrics = code.encode_correct_decode(minus, noise_channel=None)
        self.assertIsInstance(rho_rec, DensityMatrix)
        self.assertAlmostEqual(metrics["logical_fidelity"], 1.0, places=12)
        self.assertAlmostEqual(minus.density_matrix().fidelity_with(rho_rec), 1.0, places=12)

        # Single X error on qubit 1 of |−⟩_L must still recover |−⟩ with fidelity 1.0
        encoded = code.encode(minus)
        X1 = ga.single_qubit_on_n(ga.pauli_x(), 3, 1)
        corrupted = ga.apply(X1, encoded)
        decoded = code.decode(corrupted, seed=0)
        self.assertAlmostEqual(minus.fidelity(decoded), 1.0, places=12)

    def test_bitflip_benchmark_improves_under_bitflip_channel(self):
        p = 0.05
        results = run_qec_benchmark(
            noise_levels=[p],
            logical_state=QuantumState.zero_state(1),
            channel_type="bit_flip",
        )
        r = results[0]
        expected_no_qec = 1.0 - p
        expected_qec = 1.0 - 3.0 * p**2 + 2.0 * p**3
        self.assertAlmostEqual(r.fidelity_no_qec, expected_no_qec, places=10)
        self.assertAlmostEqual(r.fidelity_with_qec, expected_qec, places=10)
        self.assertGreater(r.qec_improvement, 0.04)

    def test_bitflip_qec_degrades_plus_under_depolarizing_negative_control(self):
        plus = QuantumState(np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0), n_qubits=1)
        results = run_qec_benchmark(
            noise_levels=[0.05],
            logical_state=plus,
            channel_type="depolarizing",
        )
        r = results[0]
        self.assertAlmostEqual(r.fidelity_no_qec, 0.9666666667, places=4)
        self.assertAlmostEqual(r.fidelity_with_qec, 0.9065185185, places=4)
        self.assertAlmostEqual(r.qec_improvement, -0.0601481481, places=4)
        self.assertLess(r.fidelity_with_qec, r.fidelity_no_qec)

    def test_perfect_five_qubit_code_stabilizer_group(self):
        code = PerfectFiveQubitCode()
        checks = code.verify_stabilizers()
        self.assertTrue(all(checks.values()), f"Failed checks: {checks}")
        self.assertEqual(code.code_distance(), 3)

        basis = code.compute_code_space()
        self.assertEqual(basis.shape, (32, 2))
        np.testing.assert_allclose(basis.conj().T @ basis, np.eye(2), atol=1e-12)
        logical_0 = basis[:, 0]
        logical_1 = basis[:, 1]
        for g in code.stabilizers:
            np.testing.assert_allclose(g @ logical_0, logical_0, atol=1e-12)
            np.testing.assert_allclose(g @ logical_1, logical_1, atol=1e-12)
        np.testing.assert_allclose(code.logical_z @ logical_0, logical_0, atol=1e-12)
        np.testing.assert_allclose(code.logical_z @ logical_1, -logical_1, atol=1e-12)
        np.testing.assert_allclose(code.logical_x @ logical_0, logical_1, atol=1e-12)


class TestCircuitXEBVQEAndAGI(unittest.TestCase):
    def test_circuit_simulator_and_unknown_gate_error(self):
        qc = QuantumCircuit.bell_pair()
        rho = qc.run()
        sv = qc.statevector_run()
        self.assertAlmostEqual(
            rho.fidelity_with(QuantumState.bell_state("phi_plus").density_matrix()),
            1.0,
            places=10,
        )
        self.assertAlmostEqual(sv.fidelity(QuantumState.bell_state("phi_plus")), 1.0, places=10)
        qc_bad = QuantumCircuit(1)
        from h2q_project.quantum.circuit_simulator import GateInstruction
        qc_bad._instructions.append(GateInstruction("BAD_GATE", [0]))
        with self.assertRaises(ValueError):
            qc_bad.run()

    def test_xeb_and_porter_thomas_moments(self):
        xeb_res = compute_xeb(n_qubits=2, depth=4, n_shots=500, seed=42)
        self.assertIsInstance(xeb_res.xeb_fidelity, float)
        pt = porter_thomas_test(n_qubits=3, depth=4, n_circuits=10, seed=0)
        d = 8
        self.assertAlmostEqual(pt["theoretical_std"] ** 2, (d - 1) / (d * d * (d + 1)), places=12)
        expected_skew = 2.0 * (d - 2) * math.sqrt(d + 1) / ((d + 2) * math.sqrt(d - 1))
        self.assertAlmostEqual(pt["theoretical_skewness"], expected_skew, places=12)

    def test_vqe_ising_converges(self):
        H = HamiltonianBuilder.transverse_field_ising(2, J=1.0, h=0.5)
        vqe = VQEEngine(n_qubits=2, hamiltonian=H, n_layers=3, lr=0.1, max_iter=100)
        result = vqe.run(verbose=False)
        gap_ratio = result.energy_gap / abs(result.ground_state_energy)
        self.assertLess(gap_ratio, 0.15, f"VQE gap ratio {gap_ratio:.3f} exceeds 15%")

    def test_vqe_energy_monotone(self):
        H = HamiltonianBuilder.transverse_field_ising(2, J=1.0, h=0.5)
        vqe = VQEEngine(n_qubits=2, hamiltonian=H, n_layers=2, lr=0.1, max_iter=60)
        result = vqe.run(verbose=False)
        first_avg = float(np.mean(result.history_energy[:5]))
        last_avg = float(np.mean(result.history_energy[-5:]))
        self.assertLessEqual(last_avg, first_avg + 0.5)

    def test_quantum_agi_pure_entropy_not_max(self):
        agi = QuantumParallelAGI(n_qubits=2, n_branches=2, n_generations=1, n_layers=1, verbose=False)
        report = agi.evolve()
        self.assertLess(report.final_entropy, 1e-6)

    def test_hybrid_agi_smoke(self):
        agi = HybridQuantumClassicalAGI(
            n_qubits=2, n_generations=2, n_grover_cands=4, n_vqe_layers=2, verbose=False, seed=7
        )
        report = agi.evolve()
        self.assertEqual(len(report.fitness_history), 3)

    def test_red_team_regressions(self):
        # 1. cnot(n, c, c) raises ValueError
        with self.assertRaises(ValueError):
            ga.cnot(2, 0, 0)

        # 2. Circuit DAG depth and readout_error in sample()
        qc = QuantumCircuit(3)
        qc.h(0).h(1).h(2)
        self.assertEqual(qc.depth, 1)
        qc.cnot(0, 1).h(2)
        self.assertEqual(qc.depth, 2)
        qc.h(0)
        self.assertEqual(qc.depth, 3)

        ro_profile = HardwareNoiseProfile(
            single_qubit_error=0.0, two_qubit_error=0.0,
            t1_us=1e12, t2_us=1e12, gate_time_ns=0.0, readout_error=1.0,
        )
        qc_ro = QuantumCircuit(2, noise=RealisticNoiseModel(ro_profile))
        self.assertEqual(qc_ro.sample(n_shots=50, seed=0), {"11": 50})

        # 3. T1/T2 damping applies even when single_qubit_error == 0.0
        t1_profile = HardwareNoiseProfile(
            single_qubit_error=0.0, two_qubit_error=0.0,
            t1_us=1.0, t2_us=1.0, gate_time_ns=500.0,
        )
        nm_t1 = RealisticNoiseModel(t1_profile)
        ket_1 = QuantumState(np.array([0.0, 1.0], dtype=complex), n_qubits=1).density_matrix()
        rho_damped = nm_t1.apply_single_qubit_gate_noise(ket_1, 0)
        self.assertGreater(rho_damped.matrix[0, 0].real, 0.3)

        # 4. two_qubit_error > 1.0 rejected (no silent clamp)
        with self.assertRaises(ValueError):
            RealisticNoiseModel(HardwareNoiseProfile(two_qubit_error=1.2))

        # 5. ClassicalMemoryBank(1) and ClassicalMemoryBank(10) retention
        mb1 = ClassicalMemoryBank(capacity=1)
        mb1.store(MemoryEntry(0, np.zeros(2), 1.0, 1.0, 0.0))
        mb1.store(MemoryEntry(1, np.ones(2), 2.0, 1.0, 0.0))
        self.assertEqual(len(mb1), 1)
        self.assertEqual(mb1.best_fitness, 2.0)

        mb10 = ClassicalMemoryBank(capacity=10)
        for g in range(15):
            mb10.store(MemoryEntry(g, np.zeros(2), float(g), 1.0, 0.0))
        self.assertEqual(len(mb10), 10)

        # 6. VQE max_iter=0 and integer init_params
        H = HamiltonianBuilder.transverse_field_ising(2, J=1.0, h=0.5)
        vqe0 = VQEEngine(n_qubits=2, hamiltonian=H, n_layers=1, max_iter=0)
        res0 = vqe0.run(init_params=np.array([0, 1], dtype=int), verbose=False)
        self.assertEqual(res0.n_iterations, 0)

        # 7. XEB determinism with seed
        r1 = compute_xeb(n_qubits=2, depth=3, n_shots=200, seed=99)
        r2 = compute_xeb(n_qubits=2, depth=3, n_shots=200, seed=99)
        self.assertEqual(r1.xeb_fidelity, r2.xeb_fidelity)

        # 8. heat_death_index consistency (0 for pure state in both conventions)
        pure = QuantumState.zero_state(2).density_matrix()
        self.assertAlmostEqual(pure.summary()["heat_death_index"], 0.0, places=12)

        # 9. AGIEvolutionReport exact_ground_energy=0 & growth rate denominator
        dummy = EvolutionBranch(0, 1, np.zeros(1))
        rep = AGIEvolutionReport(
            n_qubits=1, n_branches=1, n_generations=2, best_branch=dummy,
            best_energy=0.05, exact_ground_energy=0.0, energy_gap=0.05,
            final_consciousness=1.0, final_entropy=0.0,
            consciousness_history=[0.5, 0.75, 1.0], entropy_history=[0.0, 0.0, 0.0],
            best_fitness_history=[0.0, 0.0], entanglement_events=0,
            elapsed_seconds=0.0, history=[],
        )
        self.assertTrue(rep.is_converged())
        self.assertAlmostEqual(rep.consciousness_growth_rate(), 0.25, places=12)


if __name__ == "__main__":
    unittest.main()
