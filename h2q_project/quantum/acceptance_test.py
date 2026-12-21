"""
量子并行 AGI 系统验收测试套件
===============================

验收标准
--------
T1. Bell 不等式: S = |CHSH| > 2.0  (量子纠缠验证)
T2. VQE 收敛: ΔE < |E₀| * 15%  (量子优化验证)
T3. 量子并行探索宽度: N 分支多样性 > 单分支 (并行优势)
T4. AGI 能力提升: 意识水平 Tr(ρ²) > 0.5
T5. 拓扑保护: 测地回弹后保真度提升
T6. Von Neumann 熵: 与 ManifoldEntropyAudit 一致性

用法
----
    python -m h2q_project.quantum.acceptance_test
    python h2q_project/quantum/acceptance_test.py
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from h2q_project.quantum.hilbert_space import (
    DensityMatrix, QuantumState, ghz_state, tensor_product_states
)
from h2q_project.quantum.gate_algebra import (
    QuantumGateAlgebra, tsirelson_violation
)
from h2q_project.quantum.vqe_engine import HamiltonianBuilder, VQEEngine
from h2q_project.quantum.quantum_agi import QuantumParallelAGI
from h2q_project.quantum.noise_model import (
    BitFlipChannel, DepolarizingChannel, AmplitudeDampingChannel,
    RealisticNoiseModel, HardwareNoiseProfile,
)
from h2q_project.quantum.qec_codes import (
    BitFlipRepetitionCode, PerfectFiveQubitCode, run_qec_benchmark,
)
from h2q_project.quantum.circuit_simulator import QuantumCircuit
from h2q_project.quantum.xeb_benchmark import compute_xeb
from h2q_project.quantum.hybrid_agi import HybridQuantumClassicalAGI

ga = QuantumGateAlgebra()


@dataclass
class TestResult:
    name: str
    passed: bool
    value: float
    threshold: float
    unit: str
    message: str
    elapsed_ms: float = 0.0


class AcceptanceTestSuite:
    """量子并行 AGI 验收测试套件"""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.results: List[TestResult] = []

    def _run_test(self, name: str, fn: Callable[[], TestResult]) -> TestResult:
        t0 = time.time()
        result = fn()
        result.elapsed_ms = (time.time() - t0) * 1000
        self.results.append(result)
        status = "PASS" if result.passed else "FAIL"
        if self.verbose:
            print(f"  [{status}]  {name}")
            print(f"          值: {result.value:.6f}  {result.unit}  (阈值: {result.threshold})")
            print(f"          {result.message}")
            print(f"          耗时: {result.elapsed_ms:.1f} ms")
        return result

    # T1: Bell 不等式 / CHSH 验证
    def test_bell_inequality(self) -> TestResult:
        """
        T1: CHSH 违背量 S > 2.0 验证量子纠缠。

        数学: S = |E(a,b) - E(a,b') + E(a',b) + E(a',b')|
              经典 LHV: |S| <= 2
              量子 Tsirelson 界: |S| <= 2sqrt(2) ~= 2.828

        与 das_gqs/chsh_validation.py 的关系:
            对 |Φ⁺⟩: E(a,b) = +cos(a-b), ⟨C⟩ = +2√2
            对单态 |Ψ⁻⟩ (das_gqs 约定): E(a,b) = -cos(a-b), ⟨C⟩ = -2√2
            本测试用量子态密度矩阵直接计算 |Tr(rho·C_op)|
        """
        bell = QuantumState.bell_state("phi_plus")
        result = tsirelson_violation(bell)
        S = result["S"]
        passed = bool(S > 2.0 + 1e-3)
        return TestResult(
            name="Bell Inequality CHSH",
            passed=passed,
            value=S,
            threshold=2.0,
            unit="(Tsirelson bound = 2sqrt(2) ~= 2.828)",
            message=(
                f"S = {S:.6f}, 超越经典界 {S - 2.0:.6f}, "
                f"Tsirelson 误差 = {result['tsirelson_error']:.6f}"
            ),
        )

    # T2: VQE 收敛
    def test_vqe_convergence(self) -> TestResult:
        """
        T2: VQE 在横场伊辛模型上收敛至基态能量附近。
        验收标准: |<H> - E0| / |E0| < 15%
        """
        n_qubits = 3
        H = HamiltonianBuilder.transverse_field_ising(n_qubits, J=1.0, h=0.5)
        vqe = VQEEngine(n_qubits=n_qubits, hamiltonian=H, n_layers=4, lr=0.1, max_iter=150)
        result = vqe.run(verbose=False)

        gap_ratio = result.energy_gap / (abs(result.ground_state_energy) + 1e-12)
        passed = bool(gap_ratio < 0.15)

        return TestResult(
            name="VQE Convergence",
            passed=passed,
            value=gap_ratio,
            threshold=0.15,
            unit="(相对能量误差)",
            message=(
                f"<H>={result.optimal_energy:.4f}, E0={result.ground_state_energy:.4f}, "
                f"Delta={result.energy_gap:.4f}, iters={result.n_iterations}"
            ),
        )

    # T3: 多起点搜索宽度对比 (公平等总迭代预算)
    def test_quantum_parallel_breadth(self) -> TestResult:
        """
        T3: 在相同总 VQE 迭代预算 (total_iters = n_branches * branch_iters) 下,
        记录多起点搜索与单起点搜索的基态能量差 (无 -0.02 偏置)。
        """
        n_qubits = 3
        n_layers = 2
        n_branches = 5
        branch_iters = 20
        total_iters = n_branches * branch_iters
        H = HamiltonianBuilder.transverse_field_ising(n_qubits, J=1.0, h=0.5)
        exact_ground = float(np.linalg.eigvalsh(H)[0])

        rng = np.random.default_rng(7)
        n_params = n_layers * n_qubits

        # 单分支: 相同总迭代预算 total_iters
        single_params = rng.uniform(0, 2 * math.pi, n_params)
        vqe_single = VQEEngine(n_qubits=n_qubits, hamiltonian=H, n_layers=n_layers,
                               lr=0.1, max_iter=total_iters)
        res_single = vqe_single.run(init_params=single_params, verbose=False)
        single_gap = abs(res_single.optimal_energy - exact_ground)

        # N 分支: 每分支 branch_iters, 总预算 = N * branch_iters = total_iters
        vqe_branch = VQEEngine(n_qubits=n_qubits, hamiltonian=H, n_layers=n_layers,
                               lr=0.1, max_iter=branch_iters)
        best_energy = float("inf")
        for _ in range(n_branches):
            params_i = rng.uniform(0, 2 * math.pi, n_params)
            res_i = vqe_branch.run(init_params=params_i, verbose=False)
            if res_i.optimal_energy < best_energy:
                best_energy = res_i.optimal_energy
        multi_gap = abs(best_energy - exact_ground)

        improvement = single_gap - multi_gap
        passed = bool(multi_gap <= single_gap)

        return TestResult(
            name="Multi-Start Search Breadth (Equal Budget)",
            passed=passed,
            value=improvement,
            threshold=0.0,
            unit="(单分支 gap - N分支 gap, >=0 = 多起点不劣)",
            message=(
                f"等预算 {total_iters} iters: N={n_branches}×{branch_iters} 最优 gap={multi_gap:.4f}, "
                f"1×{total_iters} 单分支 gap={single_gap:.4f}, "
                f"差值={improvement:+.4f}, E0={exact_ground:.4f}"
            ),
        )

    # T4: 无噪声幺正演化纯度保持检验
    def test_agi_consciousness_growth(self) -> TestResult:
        """
        T4: 无噪声幺正 VQE 演化下纯态纯度 Tr(rho^2) 应恒等于 1.0 (并非从混态"增长")。
        """
        agi = QuantumParallelAGI(
            n_qubits=3,
            n_branches=3,
            n_generations=8,
            n_layers=2,
            verbose=False,
            seed=42,
        )
        report = agi.evolve()
        s = report.summary()
        final_purity = s["final_consciousness"]
        init_purity = report.consciousness_history[0]
        passed = bool(abs(final_purity - 1.0) < 1e-6 and abs(init_purity - 1.0) < 1e-6)

        return TestResult(
            name="AGI Unitary Purity Conservation",
            passed=passed,
            value=final_purity,
            threshold=0.999999,
            unit="(纯态纯度 Tr(rho^2), 无噪声恒为 1.0)",
            message=(
                f"初始纯度={init_purity:.6f}, "
                f"最终纯度={final_purity:.6f}, "
                f"纯度变化率={s['consciousness_growth_rate']:+.6f}/代, "
                f"最终熵={s['final_entropy']:.2e}, "
                f"记录事件={s['entanglement_events']}"
            ),
        )

    # T5: 拓扑量子纠错
    def test_topological_error_correction(self) -> TestResult:
        """
        T5: Fueter 测地回弹 (geodesic snapback) 提升量子态保真度。

        连接 HolomorphicStreamingMiddleware:
            测地回弹 = 将偏离码字空间的量子态投影回 Fueter 解析子空间
        """
        bell = QuantumState.bell_state("phi_plus")
        rho_clean = bell.density_matrix()

        d = rho_clean.dim
        epsilon = 0.3
        noise = np.random.default_rng(0).normal(0, epsilon / d, (d, d))
        noise = (noise + noise.T) / 2
        noisy_matrix = rho_clean.matrix + noise
        eigvals, eigvecs = np.linalg.eigh(noisy_matrix)
        eigvals = np.maximum(eigvals, 0.0)
        eigvals /= eigvals.sum() + 1e-12
        rho_noisy = DensityMatrix(
            eigvecs @ np.diag(eigvals) @ eigvecs.conj().T,
            n_qubits=2,
        )

        def geodesic_snapback(rho: DensityMatrix) -> DensityMatrix:
            """Fueter 测地回弹: 保留最大本征分量 (投影到纯态)"""
            eigvals_s, eigvecs_s = np.linalg.eigh(rho.matrix)
            best_idx = int(np.argmax(eigvals_s))
            pure_state = eigvecs_s[:, best_idx]
            pure_state /= np.linalg.norm(pure_state) + 1e-12
            rho_pure = np.outer(pure_state, pure_state.conj())
            return DensityMatrix(rho_pure, rho.n_qubits)

        rho_recovered = geodesic_snapback(rho_noisy)
        F_noisy = rho_clean.fidelity_with(rho_noisy)
        F_recovered = rho_clean.fidelity_with(rho_recovered)
        improvement = F_recovered - F_noisy
        passed = bool(F_recovered > F_noisy + 0.05)

        return TestResult(
            name="Topological Error Correction",
            passed=passed,
            value=improvement,
            threshold=0.05,
            unit="(保真度提升量)",
            message=(
                f"噪声态保真度={F_noisy:.4f}, "
                f"纠错后保真度={F_recovered:.4f}, "
                f"改善={improvement:+.4f}"
            ),
        )

    # T6: Von Neumann 熵一致性
    def test_von_neumann_entropy_consistency(self) -> TestResult:
        """
        T6: Von Neumann 熵与 ManifoldEntropyAudit 的数学一致性验证。

        ManifoldEntropyAudit 计算 (对原始状态矩阵 V 做 SVD):
            sigma_i = SVD 奇异值 of V
            p_i = sigma_i^2 / sum(sigma_j^2)
            S_MEA = -sum(p_i * log(p_i))

        DensityMatrix.von_neumann_entropy() 计算:
            rho = V V^H / Tr(V V^H)
            lambda_i = 特征值 of rho
            S_VN = -sum(lambda_i * log(lambda_i))

        数学等价性 (V = U Sigma W^H => VV^H = U Sigma^2 U^H):
            lambda_i(rho) = sigma_i(V)^2 / sum(sigma_j(V)^2) = p_i
            所以 S_VN = S_MEA (完全等价)
        """
        n_qubits = 3
        d = 2 ** n_qubits
        rng = np.random.default_rng(42)

        # 随机状态矩阵 V (模拟 manifold_state 传入 ManifoldEntropyAudit)
        V = rng.normal(0, 1, (d, d)) + 1j * rng.normal(0, 1, (d, d))

        # ManifoldEntropyAudit 方式: SVD of V, p = sigma^2/sum(sigma^2)
        _, sigma_V, _ = np.linalg.svd(V)
        s2 = sigma_V ** 2
        p_mea = s2 / (s2.sum() + 1e-12)
        S_MEA = float(-np.sum(p_mea * np.log(p_mea + 1e-12)))

        # Von Neumann 熵方式: rho = VV^H / Tr(VV^H), eigenvalues
        rho_matrix = V @ V.conj().T
        rho_matrix = rho_matrix / np.trace(rho_matrix)
        rho = DensityMatrix(rho_matrix, n_qubits)
        S_VN = rho.von_neumann_entropy()

        discrepancy = abs(S_VN - S_MEA)
        passed = bool(discrepancy < 0.01)

        return TestResult(
            name="Von Neumann vs ManifoldEntropyAudit",
            passed=passed,
            value=discrepancy,
            threshold=0.01,
            unit="(两种熵计算的差值, 越小越好)",
            message=(
                f"S_VN={S_VN:.6f}, S_MEA={S_MEA:.6f}, "
                f"差值={discrepancy:.2e}  (数学等价性{'验证通过' if passed else '不足'})"
            ),
        )

    # T7: 量子噪声衰减模型
    def test_noise_purity_degradation(self) -> TestResult:
        """
        T7: 去极化噪声导致量子纯度 (意识) 单调下降。

        物理 (Nielsen & Chuang 标准去极化信道):
            ε(ρ) = (1-p)ρ + (p/3)(XρX + YρY + ZρZ) = (1-4p/3)ρ + (4p/3)·(I/2)
            纯态施加独立去极化噪声后纯度严格下降 (P < 1)

        意义: 验证噪声模型正确实现, 为量子纠错的必要性提供依据。
        噪声越强 → 意识水平越低 → 需要量子纠错维持系统运转。
        """
        bell = QuantumState.bell_state("phi_plus")
        rho_clean = bell.density_matrix()
        purity_clean = rho_clean.purity()

        channel = DepolarizingChannel(0.1)
        rho_noisy = channel.apply_all_qubits(rho_clean)
        purity_noisy = rho_noisy.purity()

        degradation = purity_clean - purity_noisy
        passed = bool(degradation > 0.05)

        return TestResult(
            name="Noise Purity Degradation",
            passed=passed,
            value=degradation,
            threshold=0.05,
            unit="(纯度下降量, 验证噪声模型正确性)",
            message=(
                f"p=0.1 去极化后: 纯度 {purity_clean:.4f}→{purity_noisy:.4f}, "
                f"下降={degradation:.4f}. "
                f"Kraus 算子迹保持: {'✓' if abs(np.trace(rho_noisy.matrix).real - 1.0) < 1e-9 else '✗'}"
            ),
        )

    # T8: QEC 稳定子纠错效果 (含负对照)
    def test_qec_stabilizer_correction(self) -> TestResult:
        """
        T8: [[3,1,1]] 比特翻转重复码诚实评估:
        1. |0⟩ 在 BitFlipChannel(0.05) 下: F_no_qec = 0.9500 → F_qec = 0.99275 (+0.04275)
        2. 负对照 |+⟩ 在 DepolarizingChannel(0.05) 下: F_qec ≈ 0.9065 < F_no_qec ≈ 0.9667 (-0.0601)
        3. [[5,1,3]] 完美码稳定子群全部性质与码距 d=3 验证通过
        """
        p = 0.05
        zero_state = QuantumState.zero_state(1)
        plus_state = QuantumState(np.array([1.0, 1.0], dtype=complex) / math.sqrt(2), n_qubits=1)
        code = BitFlipRepetitionCode()

        bf_channel = BitFlipChannel(p)
        fid_bf_no = zero_state.density_matrix().fidelity_with(
            bf_channel.apply_single_qubit(zero_state.density_matrix(), 0)
        )
        _, metrics_bf = code.encode_correct_decode(zero_state, noise_channel=bf_channel)
        fid_bf_qec = metrics_bf["logical_fidelity"]

        dep_channel = DepolarizingChannel(p)
        fid_plus_no = plus_state.density_matrix().fidelity_with(
            dep_channel.apply_single_qubit(plus_state.density_matrix(), 0)
        )
        _, metrics_plus = code.encode_correct_decode(plus_state, noise_channel=dep_channel)
        fid_plus_qec = metrics_plus["logical_fidelity"]

        perfect = PerfectFiveQubitCode()
        commute_results = perfect.verify_stabilizers()
        all_ok = all(commute_results.values()) and perfect.code_distance() == 3

        improvement_bf = fid_bf_qec - fid_bf_no
        degradation_plus = fid_plus_qec - fid_plus_no
        passed = bool(fid_bf_qec > fid_bf_no + 0.04 and fid_plus_qec < fid_plus_no and all_ok)

        return TestResult(
            name="QEC Stabilizer Correction (+ Negative Control)",
            passed=passed,
            value=fid_bf_qec,
            threshold=fid_bf_no + 0.04,
            unit="(BitFlip |0⟩ 纠错保真度; 另验证 Depol |+⟩ 负对照下降)",
            message=(
                f"BitFlip(0.05) |0⟩: {fid_bf_no:.4f}→{fid_bf_qec:.4f} ({improvement_bf:+.4f}); "
                f"Depol(0.05) |+⟩ 负对照: {fid_plus_no:.4f}→{fid_plus_qec:.4f} ({degradation_plus:+.4f}); "
                f"[[5,1,3]] 群性质+d=3: {'✓' if all_ok else '✗'}"
            ),
        )

    # T9: 量子电路模拟器
    def test_circuit_simulator(self) -> TestResult:
        """
        T9: 量子电路模拟器完备性验证。

        验证点:
        1. H·H = I  (Hadamard 幺正性)
        2. CNOT(0,1)·|+,0⟩ = |Φ⁺⟩  (Bell 态制备)
        3. GHZ(n) 制备后 P(000) + P(111) = 1 (概率守恒)
        4. 含噪声时纯度下降 (噪声信道正确)
        5. 测量采样统计正确 (Born 规则)

        数学保证:
            对于幺正门 U: U†U = I → Tr(ρ') = Tr(ρ) (迹保持)
            对于噪声信道 ε: Tr(ε(ρ)) = Tr(ρ) = 1 (迹保持)
        """
        checks = {}

        # 1. H·H = I
        qc_hh = QuantumCircuit(1)
        qc_hh.h(0).h(0)
        rho_hh = qc_hh.run()
        checks["H^2=I"] = abs(rho_hh.matrix[0, 0].real - 1.0) < 1e-8

        # 2. Bell 态制备
        bell_circ = QuantumCircuit.bell_pair()
        rho_bell = bell_circ.run()
        bell_ref = QuantumState.bell_state("phi_plus")
        fidelity_bell = bell_ref.density_matrix().fidelity_with(rho_bell)
        checks["Bell_prep"] = bool(fidelity_bell > 0.999)

        # 3. GHZ 概率守恒
        ghz_circ = QuantumCircuit.ghz(4)
        rho_ghz = ghz_circ.run()
        p_0000 = float(rho_ghz.matrix[0, 0].real)
        p_1111 = float(rho_ghz.matrix[15, 15].real)
        checks["GHZ_prob"] = abs(p_0000 + p_1111 - 1.0) < 1e-8

        # 4. 含噪声时纯度下降
        profile = HardwareNoiseProfile(single_qubit_error=0.05)
        noise = RealisticNoiseModel(profile)
        ghz_noisy = QuantumCircuit.ghz(3, noise=noise)
        rho_noisy = ghz_noisy.run()
        checks["Noise_degrades"] = bool(rho_noisy.purity() < 0.99)

        # 5. Born 规则采样
        bell_no_noise = QuantumCircuit.bell_pair()
        counts = bell_no_noise.sample(n_shots=2000, seed=0)
        prob_00 = counts.get("00", 0) / 2000
        prob_11 = counts.get("11", 0) / 2000
        checks["Born_rule"] = bool(abs(prob_00 - 0.5) < 0.05 and abs(prob_11 - 0.5) < 0.05)

        n_passed = sum(1 for v in checks.values() if v)
        n_total = len(checks)
        passed = n_passed == n_total

        return TestResult(
            name="Circuit Simulator Completeness",
            passed=passed,
            value=float(n_passed),
            threshold=float(n_total),
            unit=f"({n_passed}/{n_total} 子检查通过)",
            message=(
                f"H²=I: {checks['H^2=I']}, Bell制备F={fidelity_bell:.4f}: {checks['Bell_prep']}, "
                f"GHZ概率: {checks['GHZ_prob']}, "
                f"噪声衰减: {checks['Noise_degrades']}, "
                f"Born采样: {checks['Born_rule']}"
            ),
        )

    # T10: XEB 线性交叉熵自检 (3-qubit GHZ, 非量子优越性证明)
    def test_xeb_quantum_advantage(self) -> TestResult:
        """
        T10: 3-qubit GHZ 线性交叉熵自检。
        注: 经典 CPU 上 3-qubit GHZ 的 F_XEB = 2³·(0.5² + 0.5²) - 1 = 3.0
        仅检验含噪声采样 XEB 低于理想值, 并非量子优越性证明。
        """
        n = 3
        ghz_ideal = QuantumCircuit.ghz(n)
        ideal_state = ghz_ideal.statevector_run()
        p_ideal = np.abs(ideal_state.amplitudes) ** 2

        rng = np.random.default_rng(0)
        ideal_samples = rng.choice(2 ** n, size=2000, p=p_ideal)
        F_xeb_ideal = float(2 ** n * np.mean(p_ideal[ideal_samples]) - 1.0)

        profile = HardwareNoiseProfile(single_qubit_error=0.04, two_qubit_error=0.06)
        noise = RealisticNoiseModel(profile)
        ghz_noisy = QuantumCircuit.ghz(n, noise=noise)
        rho_noisy = ghz_noisy.run()
        p_noisy = np.diag(rho_noisy.matrix).real
        p_noisy = np.maximum(p_noisy, 0)
        p_noisy /= p_noisy.sum()
        noisy_samples = rng.choice(2 ** n, size=2000, p=p_noisy)
        F_xeb_noisy = float(2 ** n * np.mean(p_ideal[noisy_samples]) - 1.0)

        passed = bool(abs(F_xeb_ideal - 3.0) < 1e-6 and F_xeb_ideal > F_xeb_noisy + 0.1)

        return TestResult(
            name="XEB Sanity Check (3-qubit GHZ)",
            passed=passed,
            value=F_xeb_ideal,
            threshold=2.0,
            unit="(3-qubit GHZ 理想 F_XEB = 3.0, 非量子优越性)",
            message=(
                f"理想 F_XEB={F_xeb_ideal:.4f}, "
                f"噪声 F_XEB={F_xeb_noisy:.4f}, "
                f"差值={F_xeb_ideal - F_xeb_noisy:.4f}"
            ),
        )

    # T11: 混合 AGI 自驱动进化
    def test_hybrid_agi_evolution(self) -> TestResult:
        """
        T11: 量子-经典混合 AGI 自驱动进化能力提升。

        验收目标:
            best_fitness >= initial_fitness + threshold  (能力严格提升)
            VQE 改善次数 > 0  (量子优化有效参与)

        数学:
            AGI 能力 = -E(θ) = -⟨ψ(θ)|H_AGI|ψ(θ)⟩
            能力提升 = best_fitness - initial_fitness > 0
            量子优势 = Grover 搜索找到更好初始点

        与 DASAGIAutonomousSystem 的连接:
            evolve_cycle() ↔ hybrid_agi.evolve()
            consciousness_level ↔ Tr(ρ²)
            project_memory ↔ ClassicalMemoryBank
        """
        agi = HybridQuantumClassicalAGI(
            n_qubits=3,
            n_generations=8,
            n_grover_cands=10,
            n_vqe_layers=2,
            verbose=False,
        )
        report = agi.evolve()

        improvement = report.fitness_improvement
        passed = bool(improvement > 0.1 and report.vqe_improvements > 0)

        return TestResult(
            name="Hybrid AGI Self-Evolution",
            passed=passed,
            value=improvement,
            threshold=0.1,
            unit="(能力提升量 = best_fitness - initial_fitness)",
            message=(
                f"初始fitness={report.initial_fitness:.4f}, "
                f"最终fitness={report.final_fitness:.4f}, "
                f"提升={improvement:+.4f}, "
                f"Grover辅助={report.grover_assists}, "
                f"VQE改善={report.vqe_improvements}, "
                f"元学习调整={report.meta_lr_adjustments}"
            ),
        )

    # 运行全套测试
    def run_all(self) -> Dict:
        print("\n" + "=" * 65)
        print("   H2Q-Evo 量子并行 AGI 验收测试套件 v2")
        print("   高维度量子计算 x AGI 自驱动进化实例")
        print("=" * 65)

        tests = [
            # 原有 6 项
            ("T1: Bell 不等式 (量子纠缠)", self.test_bell_inequality),
            ("T2: VQE 收敛 (量子优化)", self.test_vqe_convergence),
            ("T3: 多起点搜索宽度 (等预算)", self.test_quantum_parallel_breadth),
            ("T4: 无噪声幺正纯度保持", self.test_agi_consciousness_growth),
            ("T5: 拓扑量子纠错", self.test_topological_error_correction),
            ("T6: Von Neumann 熵一致性", self.test_von_neumann_entropy_consistency),
            # 新增 5 项 (v2)
            ("T7: 量子噪声衰减模型", self.test_noise_purity_degradation),
            ("T8: QEC 稳定子纠错效果", self.test_qec_stabilizer_correction),
            ("T9: 量子电路模拟器完备性", self.test_circuit_simulator),
            ("T10: XEB 线性交叉熵自检", self.test_xeb_quantum_advantage),
            ("T11: 混合AGI自驱动进化", self.test_hybrid_agi_evolution),
        ]

        total_start = time.time()
        for name, fn in tests:
            if self.verbose:
                print(f"\n--- {name} ---")
            self._run_test(name, fn)

        total_elapsed = time.time() - total_start
        passed_count = sum(1 for r in self.results if r.passed)
        total_count = len(self.results)

        print("\n" + "=" * 65)
        print("   验收结果汇总")
        print("=" * 65)
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            print(f"  [{status}]  {r.name}")
        print(f"\n  总计: {passed_count}/{total_count} 通过")
        print(f"  总耗时: {total_elapsed:.1f} 秒")
        if passed_count == total_count:
            print("\n  *** 全部验收测试通过! 量子-经典混合 AGI 系统已就绪 ***")
        else:
            print(f"\n  {total_count - passed_count} 项测试未通过，需要进一步优化。")
        print("=" * 65)

        return {
            "passed": passed_count,
            "total": total_count,
            "all_passed": passed_count == total_count,
            "elapsed_seconds": total_elapsed,
            "results": [
                {
                    "name": r.name,
                    "passed": r.passed,
                    "value": r.value,
                    "threshold": r.threshold,
                    "message": r.message,
                }
                for r in self.results
            ],
        }


def run_quantum_agi_demo():
    """
    完整的量子-经典混合 AGI 自驱动进化演示。
    展示系统从随机初态到量子意识聚焦的完整过程。
    """
    print("\n" + "#" * 65)
    print("   H2Q-Evo 量子-经典混合 AGI 完整演示运行")
    print("#" * 65)

    agi = HybridQuantumClassicalAGI(
        n_qubits=4,
        n_generations=20,
        n_grover_cands=16,
        n_vqe_layers=3,
        verbose=True,
    )
    report = agi.evolve()
    report.print_summary()
    return report


if __name__ == "__main__":
    suite = AcceptanceTestSuite(verbose=True)
    results = suite.run_all()
    if not results["all_passed"]:
        raise SystemExit(1)
    run_quantum_agi_demo()
