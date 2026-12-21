"""
量子门代数 — 从四元数/G3 几何代数派生
========================================

数学基础
--------
G3 几何代数的 Pauli 矩阵生成关系:

    e₂₃ = iX,  e₃₁ = iY,  e₁₂ = iZ
    X = σ_x = [[0,1],[1,0]]
    Y = σ_y = [[0,-i],[i,0]]
    Z = σ_z = [[1,0],[0,-1]]

SU(2) 旋转 ↔ 四元数旋子:

    U(n̂, θ) = exp(-iθ n̂·σ/2)
             = cos(θ/2) I - i sin(θ/2)(n_x X + n_y Y + n_z Z)
    ↔ q = cos(θ/2) + sin(θ/2)(n_x i + n_y j + n_z k)

Hadamard 的 SU(2) / 四元数表示 (注意相位!):

    H = (X + Z)/√2 = [[1,1],[1,-1]]/√2
    det(H) = -1, 因此 H ∉ SU(2), 不能直接表示为单位四元数 M(q) ∈ SU(2)!
    唯有去掉全局相位因子 i 后:
        -iH = -i(X + Z)/√2 ∈ SU(2)   (det(-iH) = +1)
    在同构 M(w,x,y,z) = wI - i(xX + yY + zZ) 下,
    -iH 对应单位四元数 q_{-iH} = (0, 1/√2, 0, 1/√2) = (i + k)/√2,
    即绕轴 n̂ = (1, 0, 1)/√2 旋转 θ = π (验证: ‖(-iH) - M(q_{-iH})‖_F < 1e-12)。

CNOT 的 DAS Z₂⊗Z₂ 推导:

    CNOT |c,t⟩ = |c, c⊕t⟩  (XOR = Z₂ 加法)
    Z₂ 作用: σ·|t⟩ = |t⊕1⟩ (bit flip)
    DAS OrthogonalExtension: 控制比特条件作用 ↔ Z₂⊗Z₂ 群作用

与 automorphic_dde.py 的连接
-----------------------------
apply_lie_group_action(q) = g·q·ḡ  (Lie 群自同构)
等价于量子门共轭: U ρ U†
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from h2q_project.quantum.hilbert_space import DensityMatrix, QuantumState

EPS = 1e-12


# ---------------------------------------------------------------------------
# Pauli 矩阵 (从 G3 bivectors 派生)
# ---------------------------------------------------------------------------

# G3 中: e₂₃ = iX, e₃₁ = iY, e₁₂ = iZ
# 因此 X = -i·e₂₃, Y = -i·e₃₁, Z = -i·e₁₂
I2 = np.eye(2, dtype=complex)
X  = np.array([[0, 1], [1, 0]], dtype=complex)    # -i·e₂₃ bivector (π 旋转 up to phase)
Y  = np.array([[0, -1j], [1j, 0]], dtype=complex) # -i·e₃₁ bivector (π 旋转 up to phase)
Z  = np.array([[1, 0], [0, -1]], dtype=complex)   # -i·e₁₂ bivector (π 旋转 up to phase)
H_GATE = (X + Z) / math.sqrt(2)                  # Hadamard: (X+Z)/√2

# Phase 门 S = √Z
S_GATE = np.array([[1, 0], [0, 1j]], dtype=complex)
# T 门 T = Z^(1/4)
T_GATE = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=complex)


def _kron(*mats: np.ndarray) -> np.ndarray:
    """多矩阵 Kronecker 积"""
    result = mats[0]
    for m in mats[1:]:
        result = np.kron(result, m)
    return result


class QuantumGateAlgebra:
    """
    量子门代数，提供单/多比特量子门。

    所有门均从四元数/G3 几何代数推导，与 H2Q 项目数学基础完全一致。
    """

    # ------------------------------------------------------------------
    # 单比特门 — 从 SU(2) 四元数参数化
    # ------------------------------------------------------------------

    @staticmethod
    def pauli_x() -> np.ndarray:
        """X 门 (NOT 门) — 对应 G3 e₂₃ bivector π 旋转"""
        return X.copy()

    @staticmethod
    def pauli_y() -> np.ndarray:
        """Y 门 — 对应 G3 e₃₁ bivector π 旋转"""
        return Y.copy()

    @staticmethod
    def pauli_z() -> np.ndarray:
        """Z 门 — 对应 G3 e₁₂ bivector π 旋转"""
        return Z.copy()

    @staticmethod
    def hadamard() -> np.ndarray:
        """
        Hadamard 门 H = (X+Z)/√2 (H² = I, det(H) = -1, 故 H ∉ SU(2)).

        SU(2) / 四元数表示 (相差全局相位 -i):
            -iH ∈ SU(2) ↔ q = (0, 1/√2, 0, 1/√2)  (M(q) = wI - i(xX + yY + zZ))
        作用: |0⟩ → (|0⟩+|1⟩)/√2,  |1⟩ → (|0⟩-|1⟩)/√2

        连接到 H2Q_Knot_Kernel 分形展开:
        torch.cat([q+δ, q-δ]) = √2 (H ⊗ I) [q, δ]ᵀ (带 √2 缩放的 Hadamard 块混合,
        而非单纯归一化张量积)。
        """
        return H_GATE.copy()

    @staticmethod
    def phase() -> np.ndarray:
        """S 门 (π/2 相位门)"""
        return S_GATE.copy()

    @staticmethod
    def t_gate() -> np.ndarray:
        """T 门 (π/4 相位门) — 通用量子计算所需"""
        return T_GATE.copy()

    @staticmethod
    def su2_rotation(theta: float, phi: float, lam: float) -> np.ndarray:
        """
        任意单比特 U(2) 旋转门 U₃(θ, φ, λ):

            U₃ = [[cos(θ/2),        -e^{iλ} sin(θ/2)],
                  [e^{iφ} sin(θ/2),  e^{i(φ+λ)} cos(θ/2)]]

        det(U₃) = e^{i(φ+λ)}, 故一般 U₃ ∈ U(2)。其 SU(2) 分解为:
            e^{-i(φ+λ)/2} U₃(θ, φ, λ) = R_z(φ) R_y(θ) R_z(λ) = M(q) ∈ SU(2)

        其中 M(w,x,y,z) = wI - i(xX + yY + zZ), 对应单位四元数 (‖q‖² = 1):
            w =  cos(θ/2) cos((φ+λ)/2)
            x = -sin(θ/2) sin((φ-λ)/2)
            y =  sin(θ/2) cos((φ-λ)/2)
            z =  cos(θ/2) sin((φ+λ)/2)

        与四元数作用的关系:
            左乘 q ↦ g·q 对应态矢量演化 |ψ⟩ ↦ U|ψ⟩ (相差全局相位);
            共轭 q ↦ g·q·ḡ 对应 Bloch 向量 SO(3) 旋转 / 密度矩阵演化 ρ ↦ UρU†。

        参数
        ----
        theta : 极角 (Bloch 球 θ) ∈ [0, π]
        phi   : 方位角 φ ∈ [0, 2π)
        lam   : 辅助相位 λ ∈ [0, 2π)
        """
        cos_h = math.cos(theta / 2)
        sin_h = math.sin(theta / 2)
        return np.array([
            [cos_h,                          -np.exp(1j * lam) * sin_h],
            [np.exp(1j * phi) * sin_h,        np.exp(1j * (phi + lam)) * cos_h],
        ], dtype=complex)

    @staticmethod
    def su2_quaternion(theta: float, phi: float, lam: float) -> Tuple[float, float, float, float]:
        """
        返回与 e^{-i(φ+λ)/2} U₃(θ, φ, λ) = R_z(φ) R_y(θ) R_z(λ) ∈ SU(2)
        精确对应的单位四元数 (w, x, y, z)。
        """
        c = math.cos(theta / 2)
        s = math.sin(theta / 2)
        w = c * math.cos((phi + lam) / 2)
        x = -s * math.sin((phi - lam) / 2)
        y = s * math.cos((phi - lam) / 2)
        z = c * math.sin((phi + lam) / 2)
        return (w, x, y, z)

    @staticmethod
    def rx(theta: float) -> np.ndarray:
        """Rₓ(θ) = exp(-iθX/2) — 绕 Bloch 球 x 轴旋转"""
        c = math.cos(theta / 2)
        s = math.sin(theta / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

    @staticmethod
    def ry(theta: float) -> np.ndarray:
        """R_y(θ) = exp(-iθY/2) — 绕 Bloch 球 y 轴旋转"""
        c = math.cos(theta / 2)
        s = math.sin(theta / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    @staticmethod
    def rz(theta: float) -> np.ndarray:
        """R_z(θ) = exp(-iθZ/2) — 绕 Bloch 球 z 轴旋转"""
        return np.array([
            [np.exp(-1j * theta / 2), 0],
            [0,                       np.exp(1j * theta / 2)],
        ], dtype=complex)

    @staticmethod
    def from_quaternion(q: Sequence[float]) -> np.ndarray:
        """
        从非零四元数 (w, x, y, z) 归一化后构造 SU(2) 矩阵。

        精确同构: q̂ → M(q̂) = wI - i(xX + yY + zZ)

        这与 H2Q QuaternionLinear 的前向传播相同，
        只是在矩阵表示下显式写出。零四元数将抛出 ValueError。
        """
        if len(q) != 4:
            raise ValueError(f"四元数长度必须为 4，得到 {len(q)}")
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        if not all(math.isfinite(c) for c in (w, x, y, z)):
            raise ValueError(f"四元数分量必须为有限实数，得到 {q}")
        norm = math.sqrt(w**2 + x**2 + y**2 + z**2)
        if norm <= EPS:
            raise ValueError("不能将零四元数转换为 SU(2) 矩阵")
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array([
            [complex(w, -z),  complex(-y, -x)],
            [complex(y, -x),  complex(w, z)],
        ], dtype=complex)

    # ------------------------------------------------------------------
    # 多比特门 — 从 DAS Z₂ 层级构造
    # ------------------------------------------------------------------

    @staticmethod
    def cnot(n_qubits: int, control: int, target: int) -> np.ndarray:
        """
        n 比特系统中的 CNOT 门。

        DAS 推导:
            Z₂ 作用 σ: |t⟩ → |t⊕1⟩ (bit flip)
            DAS OrthogonalExtension Z₂⊗Z₂:
                当控制比特 = 1 时, 对目标应用 Z₂ flip
            CNOT_{c,t} = (I + Z_c)/2 ⊗ I_t + (I - Z_c)/2 ⊗ X_t
        """
        if n_qubits < 2:
            raise ValueError(f"CNOT 至少需要 2 个量子比特，得到 {n_qubits}")
        if not (0 <= control < n_qubits and 0 <= target < n_qubits):
            raise ValueError(f"control={control}, target={target} 超出范围 [0, {n_qubits - 1}]")
        if control == target:
            raise ValueError(f"control 和 target 不能相同 ({control})")
        d = 2 ** n_qubits
        U = np.zeros((d, d), dtype=complex)
        for state in range(d):
            bit_c = (state >> (n_qubits - 1 - control)) & 1
            if bit_c == 1:
                flipped = state ^ (1 << (n_qubits - 1 - target))
                U[flipped, state] = 1.0
            else:
                U[state, state] = 1.0
        return U

    @staticmethod
    def cz(n_qubits: int, control: int, target: int) -> np.ndarray:
        """受控 Z 门 (CZ)"""
        if n_qubits < 2:
            raise ValueError(f"CZ 至少需要 2 个量子比特，得到 {n_qubits}")
        if not (0 <= control < n_qubits and 0 <= target < n_qubits):
            raise ValueError(f"control={control}, target={target} 超出范围 [0, {n_qubits - 1}]")
        if control == target:
            raise ValueError(f"control 和 target 不能相同 ({control})")
        d = 2 ** n_qubits
        U = np.eye(d, dtype=complex)
        for state in range(d):
            bit_c = (state >> (n_qubits - 1 - control)) & 1
            bit_t = (state >> (n_qubits - 1 - target)) & 1
            if bit_c == 1 and bit_t == 1:
                U[state, state] = -1.0
        return U

    @staticmethod
    def single_qubit_on_n(gate: np.ndarray, n_qubits: int, qubit: int) -> np.ndarray:
        """
        将单比特门作用于 n 比特系统的第 qubit 位。

        构造: I ⊗ … ⊗ gate ⊗ … ⊗ I
        """
        if not (0 <= qubit < n_qubits):
            raise ValueError(f"qubit={qubit} 超出范围 [0, {n_qubits - 1}]")
        mats = [gate if i == qubit else I2 for i in range(n_qubits)]
        return _kron(*mats)

    @staticmethod
    def entangling_layer(n_qubits: int, even: bool = True) -> np.ndarray:
        """
        纠缠层: 对相邻比特对作用 CNOT，构建多体纠缠。

        用于 VQE Ansatz 和量子并行 AGI 初始化。
        """
        ga = QuantumGateAlgebra
        d = 2 ** n_qubits
        U = np.eye(d, dtype=complex)
        start = 0 if even else 1
        for i in range(start, n_qubits - 1, 2):
            U = ga.cnot(n_qubits, i, i + 1) @ U
        return U

    # ------------------------------------------------------------------
    # 量子电路执行
    # ------------------------------------------------------------------

    @staticmethod
    def apply(gate: np.ndarray, state: QuantumState) -> QuantumState:
        """|ψ'⟩ = U|ψ⟩"""
        new_amps = gate @ state.amplitudes
        return QuantumState(new_amps, state.n_qubits)

    @staticmethod
    def apply_density(gate: np.ndarray, rho: DensityMatrix) -> DensityMatrix:
        """ρ' = U ρ U†"""
        return rho.evolve(gate)

    @staticmethod
    def measure_z(
        state: QuantumState,
        qubit: int,
        seed: Optional[int] = None,
    ) -> Tuple[int, QuantumState, float]:
        """
        在 Z 基测量第 qubit 位。

        返回: (结果 0/1, 塌缩后态, 概率)

        数学:
            P(0) = Σ_{k: bit_qubit(k)=0} |αₖ|²
            P(1) = 1 - P(0)
            |ψ'⟩ = P_outcome |ψ⟩ / √P(outcome)
        """
        n = state.n_qubits
        if not (0 <= qubit < n):
            raise ValueError(f"qubit={qubit} 超出范围 [0, {n - 1}]")
        amps = state.amplitudes
        probs = np.zeros(2)
        indices = [[], []]
        for k in range(2 ** n):
            bit = (k >> (n - 1 - qubit)) & 1
            probs[bit] += abs(amps[k]) ** 2
            indices[bit].append(k)

        probs = probs / probs.sum()
        rng = np.random.default_rng(seed)
        outcome = int(rng.choice(2, p=probs))
        new_amps = np.zeros_like(amps)
        for k in indices[outcome]:
            new_amps[k] = amps[k]
        collapsed = QuantumState(new_amps / math.sqrt(probs[outcome]), n)
        return outcome, collapsed, float(probs[outcome])

    # ------------------------------------------------------------------
    # 参数移位规则 (用于 VQE 梯度计算)
    # ------------------------------------------------------------------

    @staticmethod
    def parameter_shift_gradient(
        circuit_fn,
        params: np.ndarray,
        param_idx: int,
        observable: np.ndarray,
        init_state: QuantumState,
    ) -> float:
        """
        参数移位规则: ∂E/∂θⱼ = [E(θ + π/2·eⱼ) - E(θ - π/2·eⱼ)] / 2

        数学适用条件:
            当参数化门形如 G(θ) = exp(-i θ P / 2) 且生成元满足 P² = I (本征值 ±1) 时,
            上式给出期望值 E(θ) = ⟨ψ(θ)|O|ψ(θ)⟩ 的精确解析偏导数。

        说明 (与 Fueter 约束梯度的区别):
            参数移位规则计算的是实参数 θⱼ 上的期望值偏导数, 并非四元数
            Cauchy-Riemann-Fueter 解析约束 (∂_w + i∂_x + j∂_y + k∂_z)q = 0 的惩罚梯度。
        """
        shift = math.pi / 2
        base = np.asarray(params, dtype=float)
        params_plus = base.copy(); params_plus[param_idx] += shift
        params_minus = base.copy(); params_minus[param_idx] -= shift

        U_plus  = circuit_fn(params_plus)
        U_minus = circuit_fn(params_minus)

        rho_init = init_state.density_matrix()
        E_plus  = rho_init.evolve(U_plus).expectation_value(observable)
        E_minus = rho_init.evolve(U_minus).expectation_value(observable)
        return (E_plus - E_minus) / 2.0


# ---------------------------------------------------------------------------
# CHSH 算子 (对接 das_gqs/chsh_validation.py)
# ---------------------------------------------------------------------------

def chsh_operator(a: float, a_prime: float, b: float, b_prime: float) -> np.ndarray:
    """
    CHSH 算子 C = A⊗B - A⊗B' + A'⊗B + A'⊗B'

    其中 A = cos(a)Z + sin(a)X (Bloch 球 XZ 平面方向测量)

    经典界: |⟨C⟩| ≤ 2
    量子 Tsirelson 界: |⟨C⟩| ≤ 2√2 ≈ 2.828

    符号说明 (区分不同 Bell 态):
        - 对 |Φ⁺⟩ = (|00⟩+|11⟩)/√2: E(a,b) = +cos(a-b),
          在 (a, a', b, b') = (0, π/2, π/4, 3π/4) 处 ⟨C⟩ = +2√2。
        - 对单态 |Ψ⁻⟩ = (|01⟩-|10⟩)/√2 (das_gqs/chsh_validation.py 约定):
          E(a,b) = -cos(a-b), 同一角度下 ⟨C⟩ = -2√2, |⟨C⟩| = 2√2。
    """
    def meas_op(angle: float) -> np.ndarray:
        return math.cos(angle) * Z + math.sin(angle) * X

    A  = meas_op(a)
    Ap = meas_op(a_prime)
    B  = meas_op(b)
    Bp = meas_op(b_prime)

    return np.kron(A, B) - np.kron(A, Bp) + np.kron(Ap, B) + np.kron(Ap, Bp)


def tsirelson_violation(state: QuantumState) -> dict:
    """
    计算给定两比特态的 CHSH 违背值 S = |⟨C⟩|，验证量子纠缠。

    使用角度 a=0, a'=π/2, b=π/4, b'=3π/4:
        对 |Φ⁺⟩: E(a,b) = +cos(a-b), ⟨C⟩ = +2√2, S = 2√2 ≈ 2.828
        对 |Ψ⁻⟩: E(a,b) = -cos(a-b), ⟨C⟩ = -2√2, S = 2√2 ≈ 2.828
    """
    if state.n_qubits != 2:
        raise ValueError(f"CHSH 测试需要 2 比特态，得到 {state.n_qubits}")
    C_op = chsh_operator(0, math.pi / 2, math.pi / 4, 3 * math.pi / 4)
    rho = state.density_matrix()
    S = abs(rho.expectation_value(C_op))
    return {
        "S": S,
        "classical_bound": 2.0,
        "tsirelson_bound": 2.0 * math.sqrt(2),
        "violates_bell": bool(S > 2.0 + 1e-6),
        "tsirelson_error": abs(S - 2.0 * math.sqrt(2)),
    }
