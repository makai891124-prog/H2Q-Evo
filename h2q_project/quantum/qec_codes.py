"""
量子纠错码 (QEC) — 稳定子形式
=================================

数学基础
--------
量子纠错的核心是将 k 个逻辑量子比特编码到 n 个物理量子比特中:

    [[n, k, d]] 码: n 物理比特, k 逻辑比特, 距离 d

稳定子群 S:
    S = ⟨g₁, g₂, …, g_{n-k}⟩ ⊂ Pauli^n
    码空间: C = {|ψ⟩: g|ψ⟩ = |ψ⟩ for all g ∈ S}

错误综合征:
    测量稳定子 gᵢ → 结果 ±1
    +1: 码字空间  -1: 错误发生

纠错条件 (Knill-Laflamme):
    ⟨ψᵢ|E†ₐEᵦ|ψⱼ⟩ = Cₐᵦ δᵢⱼ

与 H2Q 的连接
-------------
- BiharmonicLogicStabilizer 的 Fueter 条件 ↔ 量子稳定子约束 g|ψ⟩ = +|ψ⟩
- HolomorphicStreamingMiddleware 测地回弹 ↔ 稳定子解码 + 逻辑运算
- DAS Z₂ 层级 ↔ 量子稳定子群 (Pauli 群的 Z₂ 子群)

实现的码
--------
1. [[3,1,1]] 比特翻转重复码 (Bit-Flip Repetition Code)
   逻辑 |0⟩_L = |000⟩,  逻辑 |1⟩_L = |111⟩
   稳定子: Z₁Z₂, Z₂Z₃
   可纠正: 单比特 X 错误 (对 Z 错误无保护, 量子码距 d=1)

2. [[5,1,3]] 完美码 (Perfect Code) — 稳定子群与码空间验证
   可纠正任意单比特 Pauli 错误 (量子码距 d=3)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from h2q_project.quantum.hilbert_space import DensityMatrix, QuantumState
from h2q_project.quantum.gate_algebra import QuantumGateAlgebra, I2, X, Y, Z
from h2q_project.quantum.noise_model import (
    BitFlipChannel,
    DepolarizingChannel,
    QuantumChannel,
    RealisticNoiseModel,
)

ga = QuantumGateAlgebra()
EPS = 1e-12

# ---------------------------------------------------------------------------
# Pauli 群工具
# ---------------------------------------------------------------------------

PAULI_I = np.eye(2, dtype=complex)
PAULI_X = X.copy()
PAULI_Y = Y.copy()
PAULI_Z = Z.copy()

PAULI_MAP = {"I": PAULI_I, "X": PAULI_X, "Y": PAULI_Y, "Z": PAULI_Z}


def pauli_string(ops: str, n_qubits: int) -> np.ndarray:
    """
    从字符串构造多比特 Pauli 算子。

    例: pauli_string("ZZI", 3) = Z ⊗ Z ⊗ I

    用于构造稳定子生成元。
    """
    assert len(ops) == n_qubits
    mats = [PAULI_MAP[c] for c in ops.upper()]
    result = mats[0]
    for m in mats[1:]:
        result = np.kron(result, m)
    return result


def measure_stabilizer(
    rho: DensityMatrix,
    stabilizer: np.ndarray,
    seed: Optional[int] = None,
) -> Tuple[int, DensityMatrix]:
    """
    测量稳定子算子 g (本征值 ±1)。

    结果:
        +1: 态在码字空间中 (无错误)
        -1: 错误综合征 (需要纠错)
    投影后密度矩阵相应塌缩。
    """
    d = rho.dim
    # 投影算子: P± = (I ± g) / 2
    proj_plus  = (np.eye(d, dtype=complex) + stabilizer) / 2
    proj_minus = (np.eye(d, dtype=complex) - stabilizer) / 2

    prob_plus = float(np.trace(proj_plus @ rho.matrix).real)
    prob_plus = float(np.clip(prob_plus, 0.0, 1.0))
    prob_minus = 1.0 - prob_plus

    rng = np.random.default_rng(seed)
    if prob_minus <= EPS or (prob_plus > EPS and rng.random() < prob_plus):
        outcome = +1
        new_rho_mat = proj_plus @ rho.matrix @ proj_plus / prob_plus
    else:
        outcome = -1
        new_rho_mat = proj_minus @ rho.matrix @ proj_minus / prob_minus

    return outcome, DensityMatrix(new_rho_mat, rho.n_qubits)


# ---------------------------------------------------------------------------
# [[3,1,1]] 比特翻转重复码
# ---------------------------------------------------------------------------

class BitFlipRepetitionCode:
    """
    [[3,1,1]] 比特翻转重复码。

    编码:
        |0⟩_L = |000⟩
        |1⟩_L = |111⟩
        |+⟩_L = (|000⟩ + |111⟩) / √2

    稳定子生成元:
        g₁ = Z₁Z₂I₃  (检查比特0和1是否相同)
        g₂ = I₁Z₂Z₃  (检查比特1和2是否相同)

    逻辑算子:
        X̄ = X₁X₂X₃  (逻辑翻转)
        Z̄ = Z₁      (逻辑相位)

    纠错能力:
        可纠正 1 个 X 错误 (3 个物理比特中的任意一个)
        对 Z 错误无保护 (需要相位翻转重复码 [[3,1,1]] 配合)

    与 H2Q DAS Z₂ 的连接:
        Z₂ 对称性 (所有比特翻转) = 逻辑 X̄
        DAS Z₂Group.apply(σ) ↔ X̄ 逻辑门
    """

    def __init__(self):
        self.n_physical = 3
        self.n_logical = 1

        # 稳定子生成元
        self.stabilizers = [
            pauli_string("ZZI", 3),  # g₁ = Z₁Z₂
            pauli_string("IZZ", 3),  # g₂ = Z₂Z₃
        ]

        # 逻辑算子
        self.logical_x = pauli_string("XXX", 3)
        self.logical_z = pauli_string("ZII", 3)

        # 错误综合征解码表
        # (g₁ 结果, g₂ 结果) → 错误位置 (0=无错误, 1/2/3=翻转物理比特 0/1/2)
        self._syndrome_table: Dict[Tuple[int,int], Optional[np.ndarray]] = {
            (+1, +1): None,                          # 无错误
            (-1, +1): pauli_string("XII", 3),        # 比特 0 翻转
            (-1, -1): pauli_string("IXI", 3),        # 比特 1 翻转
            (+1, -1): pauli_string("IIX", 3),        # 比特 2 翻转
        }

    def encode(self, logical_state: QuantumState) -> QuantumState:
        """
        将单比特逻辑态编码为 3 比特物理态。

        |0⟩ → |000⟩,  |1⟩ → |111⟩
        α|0⟩ + β|1⟩ → α|000⟩ + β|111⟩

        数学:
            CNOT(0→1) · CNOT(0→2) · |ψ⟩ ⊗ |00⟩

        与 H2Q_Knot_Kernel 连接:
            分形展开 [q+δ, q-δ] 产生纠错冗余
            类似于在重复码中将单比特信息分散到多个比特
        """
        assert logical_state.n_qubits == 1
        d3 = 8  # 2^3

        alpha, beta = logical_state.amplitudes
        encoded_amps = np.zeros(d3, dtype=complex)
        encoded_amps[0b000] = alpha  # |000⟩
        encoded_amps[0b111] = beta   # |111⟩
        return QuantumState(encoded_amps, n_qubits=3)

    def decode(
        self,
        physical_state: QuantumState,
        seed: Optional[int] = None,
    ) -> QuantumState:
        """
        从 3 比特物理态通过多数投票综合征测量与比特翻转纠正恢复逻辑纯态。

        按 Born 规则采样联合稳定子综合征 (Z₁Z₂, Z₂Z₃) ∈ {±1}²:
            (+1, +1) → 投影 {|000⟩, |111⟩}, 无需纠正
            (-1, +1) → 投影 {|100⟩, |011⟩}, 施加 X₀
            (-1, -1) → 投影 {|010⟩, |101⟩}, 施加 X₁
            (+1, -1) → 投影 {|001⟩, |110⟩}, 施加 X₂
        恢复后保留完整相对相位 (例如 |−⟩_L → |−⟩)。
        对于确定性混态恢复 (不采样), 请使用 encode_correct_decode()。
        """
        if physical_state.n_qubits != 3:
            raise ValueError(f"需要 3 比特物理态，得到 {physical_state.n_qubits}")
        amps = physical_state.amplitudes
        # 每个综合征分支的 (|0_L⟩ 索引, |1_L⟩ 索引)
        branches = [
            (0b000, 0b111),  # (+1, +1)
            (0b100, 0b011),  # (-1, +1) -> flip qubit 0
            (0b010, 0b101),  # (-1, -1) -> flip qubit 1
            (0b001, 0b110),  # (+1, -1) -> flip qubit 2
        ]
        probs = np.array([abs(amps[i0]) ** 2 + abs(amps[i1]) ** 2 for i0, i1 in branches])
        probs /= probs.sum()
        rng = np.random.default_rng(seed)
        chosen = int(rng.choice(len(branches), p=probs))
        i0, i1 = branches[chosen]
        return QuantumState(np.array([amps[i0], amps[i1]], dtype=complex), n_qubits=1)

    def measure_syndrome(
        self,
        rho: DensityMatrix,
        seed: Optional[int] = None,
    ) -> Tuple[Tuple[int, int], DensityMatrix]:
        """
        测量错误综合征 (g₁, g₂)。

        返回: ((s₁, s₂), 测量后密度矩阵)
        """
        rng = np.random.default_rng(seed)
        s1_seed = int(rng.integers(2**32)) if seed is not None else None
        s2_seed = int(rng.integers(2**32)) if seed is not None else None
        s1, rho = measure_stabilizer(rho, self.stabilizers[0], seed=s1_seed)
        s2, rho = measure_stabilizer(rho, self.stabilizers[1], seed=s2_seed)
        return (s1, s2), rho

    def correct(self, rho: DensityMatrix, syndrome: Tuple[int,int]) -> DensityMatrix:
        """
        根据综合征施加纠错操作。
        """
        correction = self._syndrome_table.get(syndrome)
        if correction is None:
            return rho
        return rho.evolve(correction)

    def encode_correct_decode(
        self,
        logical_state: QuantumState,
        noise_model: Optional[RealisticNoiseModel] = None,
        noise_channel: Optional[QuantumChannel] = None,
    ) -> Tuple[DensityMatrix, Dict]:
        """
        完整的编码 → 噪声 → 纠错 → 解码流程。

        使用平均恢复映射 (Averaged Recovery Map):
            R(ρ) = Σ_s  C_s · P_s · ρ_noisy · P_s · C_s†

        其中:
            P_s  = 综合征 s 对应的投影算子
            C_s  = 对应的纠错幺正算子

        这是正确的量子纠错密度矩阵操作方式,
        不依赖随机采样, 直接返回恢复后的逻辑 DensityMatrix,
        完整保留非对角相干项和相位 (如 |−⟩ 保持为 |−⟩, 保真度 ≈ 1.0)。

        返回: (恢复的逻辑密度矩阵 DensityMatrix, 指标字典)
        """
        d = 8  # 2^3

        # 1. 编码
        physical = self.encode(logical_state)
        rho = physical.density_matrix()

        # 2. 施加噪声
        if noise_model is not None:
            for q in range(3):
                rho = noise_model.apply_single_qubit_gate_noise(rho, q)
        elif noise_channel is not None:
            rho = noise_channel.apply_all_qubits(rho)

        purity_before = rho.purity()

        # 3. 平均恢复映射: R(ρ) = Σ_s C_s P_s ρ P_s C_s†
        rho_recovered = np.zeros((d, d), dtype=complex)
        detected_count = 0
        syndrome_prob = 0.0

        for s1 in [+1, -1]:
            for s2 in [+1, -1]:
                # 联合综合征投影算子
                P1 = (np.eye(d, dtype=complex) + s1 * self.stabilizers[0]) / 2
                P2 = (np.eye(d, dtype=complex) + s2 * self.stabilizers[1]) / 2
                P_s = P1 @ P2

                # 对应纠错算子
                syndrome = (s1, s2)
                C = self._syndrome_table.get(syndrome)
                C_mat = C if C is not None else np.eye(d, dtype=complex)

                # R_s(ρ) = C_s P_s ρ P_s C_s†
                projected = P_s @ rho.matrix @ P_s
                corrected = C_mat @ projected @ C_mat.conj().T
                rho_recovered += corrected

                if syndrome != (+1, +1):
                    prob_s = float(np.trace(projected).real)
                    syndrome_prob += prob_s
                    if prob_s > 1e-6:
                        detected_count += 1

        rho_corr = DensityMatrix(rho_recovered, n_qubits=3)
        purity_after = rho_corr.purity()

        # 4. 从物理码空间直接提取逻辑密度矩阵 (完整保留非对角相位信息!)
        #    |0_L⟩ = |000⟩ (index 0),  |1_L⟩ = |111⟩ (index 7)
        #    ρ_L[i,j] = ⟨i_L|ρ_phys|j_L⟩
        R = rho_corr.matrix
        rho_logical_mat = np.array([
            [R[0, 0], R[0, 7]],
            [R[7, 0], R[7, 7]],
        ], dtype=complex)
        rho_logical = DensityMatrix(rho_logical_mat, n_qubits=1)

        # 5. 保真度计算
        ideal_rho = logical_state.density_matrix()
        fidelity = ideal_rho.fidelity_with(rho_logical)

        return rho_logical, {
            "syndrome": (detected_count > 0),
            "syndrome_probability": float(np.clip(syndrome_prob, 0.0, 1.0)),
            "purity_before_correction": purity_before,
            "purity_after_correction": purity_after,
            "logical_fidelity": fidelity,
            "error_detected": detected_count > 0,
        }


# ---------------------------------------------------------------------------
# [[5,1,3]] 完美量子纠错码 (稳定子验证)
# ---------------------------------------------------------------------------

class PerfectFiveQubitCode:
    """
    [[5,1,3]] 完美码 — 最小可纠正任意单比特 Pauli 错误的量子码。

    稳定子生成元 (4 个独立生成元):
        g₁ = XZZXI
        g₂ = IXZZX
        g₃ = XIXZZ
        g₄ = ZXIXZ

    逻辑算子:
        X̄ = XXXXX
        Z̄ = ZZZZZ

    参数: [[5, 1, 3]]
        5 物理比特, 1 逻辑比特, 距离 3 (可纠正 1 个任意 Pauli 错误)
    """

    def __init__(self):
        self.n_physical = 5
        self.n_logical = 1

        # 稳定子生成元 (4 个)
        self.stabilizers = [
            pauli_string("XZZXI", 5),
            pauli_string("IXZZX", 5),
            pauli_string("XIXZZ", 5),
            pauli_string("ZXIXZ", 5),
        ]
        self._stabilizer_strings = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]

        # 逻辑 X̄, Z̄
        self.logical_x = pauli_string("XXXXX", 5)
        self.logical_z = pauli_string("ZZZZZ", 5)

    def compute_code_space(self) -> np.ndarray:
        """
        计算码字空间 (所有稳定子 +1 本征空间的交), 并按 Z̄ 本征态排序。

        返回: 码字空间的标准正交基, shape (32, 2)
              第 0 列为 |0̄⟩ (Z̄ 本征值 +1), 第 1 列为 |1̄⟩ = X̄|0̄⟩ (Z̄ 本征值 -1)。
        """
        d = 2 ** 5
        P = np.eye(d, dtype=complex)

        for g in self.stabilizers:
            P = P @ (np.eye(d, dtype=complex) + g) / 2  # +1 本征空间投影

        eigvals, eigvecs = np.linalg.eigh(P)
        basis = eigvecs[:, eigvals > 0.5]
        if basis.shape != (d, 2):
            raise RuntimeError(f"期望 2 维码空间，得到 shape={basis.shape}")

        # 在码空间内对角化 Z̄, 得到真正的 |0̄⟩ (+1) 与 |1̄⟩ (-1)
        z_sub = basis.conj().T @ self.logical_z @ basis
        z_vals, z_vecs = np.linalg.eigh(z_sub)
        logical_1 = basis @ z_vecs[:, 0]  # Z̄ = -1
        logical_0 = basis @ z_vecs[:, 1]  # Z̄ = +1
        logical_0 /= np.linalg.norm(logical_0)
        # 固定 |1̄⟩ 相位使 X̄|0̄⟩ = |1̄⟩
        logical_1_aligned = self.logical_x @ logical_0
        logical_1_aligned /= np.linalg.norm(logical_1_aligned)
        return np.column_stack([logical_0, logical_1_aligned])

    def _pauli_symplectic(self, pauli_str: str) -> np.ndarray:
        """将 n 比特 Pauli 字符串编码为 GF(2)^{2n} 辛向量 (x | z)"""
        x = [1 if c in ("X", "Y") else 0 for c in pauli_str]
        z = [1 if c in ("Z", "Y") else 0 for c in pauli_str]
        return np.array(x + z, dtype=int)

    def _gf2_rank(self, rows: np.ndarray) -> int:
        """计算二进制矩阵在 GF(2) 上的秩"""
        mat = rows.copy() % 2
        n_rows, n_cols = mat.shape
        rank = 0
        for col in range(n_cols):
            pivot = None
            for r in range(rank, n_rows):
                if mat[r, col] == 1:
                    pivot = r
                    break
            if pivot is None:
                continue
            mat[[rank, pivot]] = mat[[pivot, rank]]
            for r in range(n_rows):
                if r != rank and mat[r, col] == 1:
                    mat[r] ^= mat[rank]
            rank += 1
        return rank

    def verify_stabilizers(self) -> Dict[str, bool]:
        """
        验证 [[5,1,3]] 稳定子群的完整性质:
        1. 两两对易 [gᵢ, gⱼ] = 0
        2. 厄米性与对合性 gᵢ = gᵢ†, gᵢ² = I
        3. 生成元在 GF(2) 上线性无关 (rank == 4)
        4. 码空间维数 dim(C) == 2
        5. 逻辑算子 X̄, Z̄ 与所有稳定子对易且彼此反对易
        """
        n = len(self.stabilizers)
        d = 2 ** self.n_physical
        eye = np.eye(d, dtype=complex)
        results: Dict[str, bool] = {}

        for i in range(n):
            gi = self.stabilizers[i]
            results[f"g{i+1}_hermitian"] = bool(np.allclose(gi, gi.conj().T, atol=1e-10))
            results[f"g{i+1}_squared_is_I"] = bool(np.allclose(gi @ gi, eye, atol=1e-10))
            for j in range(i + 1, n):
                gj = self.stabilizers[j]
                commutator = gi @ gj - gj @ gi
                results[f"g{i+1}_g{j+1}_commute"] = bool(np.allclose(commutator, 0, atol=1e-10))

        symp = np.vstack([self._pauli_symplectic(s) for s in self._stabilizer_strings])
        results["generators_independent"] = bool(self._gf2_rank(symp) == n)

        code_basis = self.compute_code_space()
        results["code_space_dim_2"] = bool(code_basis.shape == (d, 2))

        for i, gi in enumerate(self.stabilizers):
            results[f"logical_x_commutes_g{i+1}"] = bool(
                np.allclose(self.logical_x @ gi - gi @ self.logical_x, 0, atol=1e-10)
            )
            results[f"logical_z_commutes_g{i+1}"] = bool(
                np.allclose(self.logical_z @ gi - gi @ self.logical_z, 0, atol=1e-10)
            )
        results["logical_xz_anticommute"] = bool(
            np.allclose(
                self.logical_x @ self.logical_z + self.logical_z @ self.logical_x,
                0,
                atol=1e-10,
            )
        )
        return results

    def code_distance(self) -> int:
        """
        从定义直接计算稳定子码距离:
            d = min { wt(E) : E ∈ N(S) \\ ⟨iI, S⟩ }
        即枚举非平凡 Pauli 算子, 找到与所有稳定子对易且不属于稳定子群的最小权重。
        """
        from itertools import combinations, product

        n = self.n_physical
        gen_symp = np.vstack([self._pauli_symplectic(s) for s in self._stabilizer_strings])
        base_rank = self._gf2_rank(gen_symp)

        # 辛内积矩阵 Omega = [[0, I], [I, 0]]
        for wt in range(1, n + 1):
            for positions in combinations(range(n), wt):
                for paulis in product("XYZ", repeat=wt):
                    chars = ["I"] * n
                    for pos, p in zip(positions, paulis):
                        chars[pos] = p
                    e_symp = self._pauli_symplectic("".join(chars))
                    # 检查是否与所有稳定子生成元对易: (x_g·z_e + z_g·x_e) mod 2 == 0
                    commutes_all = True
                    for g in gen_symp:
                        symp_inner = (int(np.dot(g[:n], e_symp[n:])) + int(np.dot(g[n:], e_symp[:n]))) % 2
                        if symp_inner != 0:
                            commutes_all = False
                            break
                    if not commutes_all:
                        continue
                    # 检查是否不属于稳定子群 ⟨iI, S⟩ (GF(2) 秩是否增加)
                    aug_rank = self._gf2_rank(np.vstack([gen_symp, e_symp]))
                    if aug_rank > base_rank:
                        return wt
        return n


# ---------------------------------------------------------------------------
# QEC 基准 — 有/无纠错的保真度对比
# ---------------------------------------------------------------------------

@dataclass
class QECBenchmarkResult:
    """量子纠错基准测试结果"""
    noise_level: float
    fidelity_no_qec: float    # 无纠错时的逻辑保真度
    fidelity_with_qec: float  # 有纠错时的逻辑保真度
    qec_improvement: float    # fidelity_with_qec - fidelity_no_qec
    syndrome_detection_rate: float  # 非平凡错误综合征总概率


def run_qec_benchmark(
    noise_levels: Optional[List[float]] = None,
    n_shots: int = 1,
    logical_state: Optional[QuantumState] = None,
    channel_type: str = "bit_flip",
) -> List[QECBenchmarkResult]:
    """
    在不同噪声级别下评估 [[3,1,1]] 比特翻转重复码的确定性平均恢复映射性能。

    默认 (channel_type="bit_flip", logical_state=|0⟩):
        无纠错保真度: F_no_qec = 1 - p
        有纠错保真度: F_qec    = 1 - 3p² + 2p³
        对所有 0 < p < 0.5 严格满足 F_qec > F_no_qec (例如 p=0.05 时 0.99275 vs 0.95000, +0.04275)。

    重要限制 (负对照):
        [[3,1,1]] 重复码无法纠正 Z/相位错误!
        若在 |+⟩ 态上施加 DepolarizingChannel(0.05), 比特翻转纠错反而使保真度下降:
            F_qec ≈ 0.9065 < F_no_qec ≈ 0.9667  (改善 ≈ -0.0601)。
    """
    if noise_levels is None:
        noise_levels = [0.01, 0.03, 0.05, 0.08, 0.10]
    if logical_state is None:
        logical_state = QuantumState.zero_state(1)
    if channel_type not in ("bit_flip", "depolarizing"):
        raise ValueError(f"未知 channel_type: {channel_type!r}，可选 'bit_flip' 或 'depolarizing'")
    if n_shots < 1:
        raise ValueError(f"n_shots 必须 ≥ 1，得到 {n_shots}")

    code = BitFlipRepetitionCode()
    ideal_rho = logical_state.density_matrix()
    results = []

    for p in noise_levels:
        channel: QuantumChannel = (
            BitFlipChannel(p) if channel_type == "bit_flip" else DepolarizingChannel(p)
        )
        # 无纠错: 直接对逻辑态施加噪声
        rho_noisy = channel.apply_single_qubit(ideal_rho, 0)
        fid_no_qec = ideal_rho.fidelity_with(rho_noisy)

        # 有纠错: 确定性平均恢复映射 (编码 → 噪声 → 纠错 → 解码)
        _, metrics = code.encode_correct_decode(logical_state, noise_channel=channel)
        fid_qec = metrics["logical_fidelity"]

        results.append(QECBenchmarkResult(
            noise_level=float(p),
            fidelity_no_qec=float(fid_no_qec),
            fidelity_with_qec=float(fid_qec),
            qec_improvement=float(fid_qec - fid_no_qec),
            syndrome_detection_rate=float(metrics["syndrome_probability"]),
        ))

    return results
