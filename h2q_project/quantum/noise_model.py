"""
量子噪声模型 — Kraus 算子形式
================================

物理基础
--------
真实量子计算机中的噪声通过量子信道 (Quantum Channel) 描述:

    ε(ρ) = Σₖ Kₖ ρ Kₖ†     (Kraus 表示)
    Σₖ Kₖ† Kₖ = I           (迹保持条件)

三种主要噪声来源:
1. 去极化噪声 (Depolarizing):   随机施加 X/Y/Z 错误
   ε(ρ) = (1-p)ρ + p(XρX + YρY + ZρZ)/3

2. 振幅阻尼 (Amplitude Damping): T₁ 弛豫，|1⟩ → |0⟩ 自发衰减
   K₀ = [[1,0],[0,√(1-γ)]],  K₁ = [[0,√γ],[0,0]]

3. 相位阻尼 (Dephasing/T₂):    相位相干性随机丢失
   K₀ = [[1,0],[0,√(1-λ)]],  K₁ = [[0,0],[0,√λ]]

与 H2Q 项目的连接
-----------------
- HolomorphicStreamingMiddleware 的测地回弹 ↔ 振幅阻尼后的量子纠错
- BiharmonicLogicStabilizer 的 4th-order Fueter 修正 ↔ 去极化后的稳定子解码
- ManifoldEntropyAudit 的热死亡检测 ↔ 噪声积累导致的混态 (purity 下降)

物理直觉
--------
噪声将纯态 |ψ⟩⟨ψ| (purity=1) 转变为混态 ρ (purity < 1):
    没有纠错: purity → 1/d  (热死亡, consciousness_level → 0)
    有纠错:   purity 维持在 ≥ 阈值  (consciousness_level 稳定)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from h2q_project.quantum.hilbert_space import DensityMatrix, QuantumState

EPS = 1e-12

# ---------------------------------------------------------------------------
# 噪声信道基类
# ---------------------------------------------------------------------------

class QuantumChannel(ABC):
    """
    量子噪声信道基类。

    子类实现 apply_single_qubit 对单个量子比特施加噪声。
    """

    @abstractmethod
    def kraus_operators(self) -> List[np.ndarray]:
        """返回 Kraus 算子列表 {Kₖ}, Σ Kₖ†Kₖ = I"""
        ...

    def apply_single_qubit(self, rho: DensityMatrix, qubit: int) -> DensityMatrix:
        """
        对 n 比特密度矩阵的第 qubit 位施加噪声。

        数学: ε_q(ρ) = Σₖ (I⊗…⊗Kₖ⊗…⊗I) ρ (I⊗…⊗Kₖ†⊗…⊗I)
        """
        n = rho.n_qubits
        if not (0 <= qubit < n):
            raise ValueError(f"qubit={qubit} 超出范围 [0, {n - 1}]")
        d = rho.dim
        new_rho = np.zeros((d, d), dtype=complex)

        for K in self.kraus_operators():
            K_full = _embed_single_qubit_operator(K, n, qubit)
            new_rho += K_full @ rho.matrix @ K_full.conj().T

        return DensityMatrix(new_rho, n)

    def is_trace_preserving(self, atol: float = 1e-10) -> bool:
        """验证 CPTP 迹保持条件: Σₖ Kₖ† Kₖ = I"""
        kraus = self.kraus_operators()
        total = sum(K.conj().T @ K for K in kraus)
        return bool(np.allclose(total, np.eye(total.shape[0], dtype=complex), atol=atol))

    def apply_all_qubits(self, rho: DensityMatrix) -> DensityMatrix:
        """对所有量子比特施加噪声 (独立噪声模型)"""
        for q in range(rho.n_qubits):
            rho = self.apply_single_qubit(rho, q)
        return rho

    def fidelity_loss(self, rho_ideal: DensityMatrix, rho_noisy: DensityMatrix) -> float:
        """F_loss = 1 - F(ρ_ideal, ρ_noisy)"""
        return 1.0 - rho_ideal.fidelity_with(rho_noisy)


# ---------------------------------------------------------------------------
# 去极化噪声
# ---------------------------------------------------------------------------

class DepolarizingChannel(QuantumChannel):
    """
    去极化信道 (Nielsen & Chuang 标准约定):
        ε(ρ) = (1 - p)ρ + (p / 3)(XρX + YρY + ZρZ)
             = (1 - 4p/3)ρ + (4p/3)·(I/2)

    Kraus 算子 (0 ≤ p ≤ 1):
        K₀ = √(1 - p) I,  K₁ = √(p/3) X,  K₂ = √(p/3) Y,  K₃ = √(p/3) Z
        满足 Σₖ Kₖ†Kₖ = (1 - p + p/3 + p/3 + p/3) I = I

    物理意义:
        以概率 1 - p 保持不变, 以概率 p 随机施加 Pauli 错误 (X/Y/Z 各占 p/3)。
        - 纠缠保真度 (无错误概率): F_e = 1 - p
        - 单比特纯态保真度 ⟨ψ|ε(|ψ⟩⟨ψ|)|ψ⟩: F = 1 - 2p/3
        (p = 3/4 时为完全去极化信道 ε(ρ) = I/2; 3/4 < p ≤ 1 仍为合法 CPTP 信道。)
    """

    def __init__(self, p: float):
        p = float(p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"去极化参数 p 必须在 [0, 1]，得到 {p}")
        self.p = p

    def kraus_operators(self) -> List[np.ndarray]:
        I = np.eye(2, dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        return [
            math.sqrt(1.0 - self.p) * I,
            math.sqrt(self.p / 3.0) * X,
            math.sqrt(self.p / 3.0) * Y,
            math.sqrt(self.p / 3.0) * Z,
        ]

    def effective_fidelity(self) -> float:
        """单比特纯态保真度 F = ⟨ψ|ε(|ψ⟩⟨ψ|)|ψ⟩ = 1 - 2p/3"""
        return 1.0 - 2.0 * self.p / 3.0


class BitFlipChannel(QuantumChannel):
    """
    比特翻转信道 (Bit-Flip Channel):
        ε(ρ) = (1 - p)ρ + p XρX

    Kraus 算子 (0 ≤ p ≤ 1):
        K₀ = √(1 - p) I,  K₁ = √p X
    """

    def __init__(self, p: float):
        p = float(p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"比特翻转参数 p 必须在 [0, 1]，得到 {p}")
        self.p = p

    def kraus_operators(self) -> List[np.ndarray]:
        I = np.eye(2, dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        return [
            math.sqrt(1.0 - self.p) * I,
            math.sqrt(self.p) * X,
        ]


# ---------------------------------------------------------------------------
# 振幅阻尼 (T₁ 弛豫)
# ---------------------------------------------------------------------------

class AmplitudeDampingChannel(QuantumChannel):
    """
    振幅阻尼: |1⟩ → |0⟩ 自发辐射 (T₁ 过程)

    Kraus 算子:
        K₀ = [[1, 0], [0, √(1-γ)]]   (无跃迁, 振幅衰减)
        K₁ = [[0, √γ], [0, 0]]        (激发态弛豫到基态)

    物理参数:
        γ = 1 - exp(-t/T₁)   (弛豫率, t=门时间, T₁=纵向弛豫时间)

    在 IBM Quantum 上: T₁ ≈ 50-200 μs, 门时间 ≈ 100 ns → γ ≈ 0.001
    """

    def __init__(self, gamma: float):
        gamma = float(gamma)
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"振幅阻尼参数 γ 必须在 [0, 1]，得到 {gamma}")
        self.gamma = gamma

    def kraus_operators(self) -> List[np.ndarray]:
        g = self.gamma
        K0 = np.array([[1, 0], [0, math.sqrt(1 - g)]], dtype=complex)
        K1 = np.array([[0, math.sqrt(g)], [0, 0]], dtype=complex)
        return [K0, K1]

    @classmethod
    def from_t1(cls, t1_us: float, gate_time_ns: float) -> "AmplitudeDampingChannel":
        """从 T₁ 弛豫时间和门时间计算 γ"""
        if t1_us <= 0.0 or gate_time_ns < 0.0:
            raise ValueError(f"要求 t1_us > 0 且 gate_time_ns >= 0，得到 ({t1_us}, {gate_time_ns})")
        t = gate_time_ns * 1e-3  # 转换为 μs
        gamma = 1.0 - math.exp(-t / t1_us)
        return cls(gamma)


# ---------------------------------------------------------------------------
# 相位阻尼 (T₂ 退相干)
# ---------------------------------------------------------------------------

class PhaseDampingChannel(QuantumChannel):
    """
    相位阻尼: 量子相干性 (off-diagonal elements) 随机衰减

    Kraus 算子:
        K₀ = [[1, 0], [0, √(1-λ)]]   (无退相干)
        K₁ = [[0, 0], [0, √λ]]        (相位随机翻转)

    物理参数:
        λ = 1 - exp(-2t/T₂)   (使得非对角元按 √(1-λ) = exp(-t/T₂) 衰减)

    与去极化的关系: 相位阻尼与纯退相位 (Z 噪声) 等价 (p_Z = (1 - √(1-λ))/2)
    λ 控制 Bloch 球赤道方向的收缩
    """

    def __init__(self, lam: float):
        lam = float(lam)
        if not (0.0 <= lam <= 1.0):
            raise ValueError(f"相位阻尼参数 λ 必须在 [0, 1]，得到 {lam}")
        self.lam = lam

    def kraus_operators(self) -> List[np.ndarray]:
        l = self.lam
        K0 = np.array([[1, 0], [0, math.sqrt(1 - l)]], dtype=complex)
        K1 = np.array([[0, 0], [0, math.sqrt(l)]], dtype=complex)
        return [K0, K1]

    @classmethod
    def from_t2(cls, t2_us: float, gate_time_ns: float) -> "PhaseDampingChannel":
        if t2_us <= 0.0 or gate_time_ns < 0.0:
            raise ValueError(f"要求 t2_us > 0 且 gate_time_ns >= 0，得到 ({t2_us}, {gate_time_ns})")
        t = gate_time_ns * 1e-3
        lam = 1.0 - math.exp(-2.0 * t / t2_us)
        return cls(lam)


# ---------------------------------------------------------------------------
# 复合噪声模型 (真实量子计算机)
# ---------------------------------------------------------------------------

@dataclass
class HardwareNoiseProfile:
    """
    量子硬件噪声参数 (模仿 IBM Quantum / Google Sycamore)。

    参数
    ----
    single_qubit_error : 单比特门错误率 (典型 ~0.001)
    two_qubit_error    : 双比特门错误率 (典型 ~0.01)
    t1_us              : T₁ 弛豫时间 (微秒)
    t2_us              : T₂ 退相干时间 (微秒)
    gate_time_ns       : 门时间 (纳秒)
    readout_error      : 测量错误率 (典型 ~0.01)
    """
    single_qubit_error: float = 0.001
    two_qubit_error: float = 0.01
    t1_us: float = 100.0
    t2_us: float = 80.0
    gate_time_ns: float = 50.0
    readout_error: float = 0.01

    @classmethod
    def ideal(cls) -> "HardwareNoiseProfile":
        """无噪声理想量子计算机"""
        return cls(0.0, 0.0, 1e9, 1e9, 0.0, 0.0)

    @classmethod
    def ibm_like(cls) -> "HardwareNoiseProfile":
        """模仿 IBM Quantum 典型噪声参数"""
        return cls(
            single_qubit_error=0.001,
            two_qubit_error=0.01,
            t1_us=100.0,
            t2_us=80.0,
            gate_time_ns=50.0,
            readout_error=0.01,
        )

    @classmethod
    def google_like(cls) -> "HardwareNoiseProfile":
        """模仿 Google Sycamore 噪声参数 (2019 量子优越性实验)"""
        return cls(
            single_qubit_error=0.0015,
            two_qubit_error=0.006,
            t1_us=15.0,
            t2_us=20.0,
            gate_time_ns=25.0,
            readout_error=0.009,
        )


class RealisticNoiseModel:
    """
    真实量子硬件噪声复合模型。

    每次量子门施加:
    1. 去极化噪声 (参数: 门错误率 p)
    2. 振幅阻尼 (参数: γ = 1 - exp(-t/T₁))
    3. 相位阻尼 (参数: λ = 1 - exp(-t/T₂))

    这对应 Lindblad 主方程的 Euler 步:
        dρ/dt = -i[H,ρ] + Σₖ (LₖρLₖ† - {Lₖ†Lₖ,ρ}/2)
    其中 Lₖ 是 Lindblad 算子 (对应物理衰减过程)
    """

    def __init__(self, profile: HardwareNoiseProfile):
        self.profile = profile
        if not (0.0 <= profile.two_qubit_error <= 1.0):
            raise ValueError(f"two_qubit_error 必须在 [0, 1]，得到 {profile.two_qubit_error}")
        self._depol_1q = DepolarizingChannel(profile.single_qubit_error)
        self._depol_2q = DepolarizingChannel(profile.two_qubit_error)
        self._amp_damp = AmplitudeDampingChannel.from_t1(profile.t1_us, profile.gate_time_ns)
        self._phase_damp = PhaseDampingChannel.from_t2(profile.t2_us, profile.gate_time_ns)

    def apply_single_qubit_gate_noise(self, rho: DensityMatrix, qubit: int) -> DensityMatrix:
        """单比特门后施加噪声"""
        if (
            self.profile.single_qubit_error == 0.0
            and self._amp_damp.gamma == 0.0
            and self._phase_damp.lam == 0.0
        ):
            return rho
        rho = self._depol_1q.apply_single_qubit(rho, qubit)
        rho = self._amp_damp.apply_single_qubit(rho, qubit)
        rho = self._phase_damp.apply_single_qubit(rho, qubit)
        return rho

    def apply_two_qubit_gate_noise(
        self, rho: DensityMatrix, control: int, target: int
    ) -> DensityMatrix:
        """双比特门后施加噪声"""
        if self.profile.two_qubit_error == 0.0:
            return rho
        if control == target:
            raise ValueError(f"control 和 target 不能相同 ({control})")
        rho = self._depol_2q.apply_single_qubit(rho, control)
        rho = self._depol_2q.apply_single_qubit(rho, target)
        return rho

    def apply_measurement_noise(
        self,
        outcome: int,
        prob_error: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> int:
        """测量错误: 以 readout_error 概率翻转测量结果"""
        p_err = prob_error if prob_error is not None else self.profile.readout_error
        rng = np.random.default_rng(seed)
        if p_err > 0.0 and rng.random() < p_err:
            return 1 - outcome
        return outcome

    def purity_after_n_gates(self, n_qubits: int, n_gates: int) -> float:
        """
        估算每比特经过 n_gates 次独立去极化噪声后的系统纯度 (解析式, 忽略 T₁/T₂)。

        在 Nielsen & Chuang 约定 ε(ρ) = (1-p)ρ + (p/3)(XρX + YρY + ZρZ) 下,
        Bloch 向量每步收缩 η = 1 - 4p/3, 从 |0…0⟩ 出发的纯度为:
            P(ρ_n) = ((1 + η^{2·n_gates}) / 2)^{n_qubits}
        """
        eta = 1.0 - 4.0 * self.profile.single_qubit_error / 3.0
        single_purity = 0.5 * (1.0 + eta ** (2 * n_gates))
        return float(single_purity ** n_qubits)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _embed_single_qubit_operator(
    op: np.ndarray, n_qubits: int, qubit: int
) -> np.ndarray:
    """
    将单比特算子嵌入 n 比特空间:
        O_full = I ⊗ … ⊗ op ⊗ … ⊗ I
    """
    eye = np.eye(2, dtype=complex)
    matrices = [op if i == qubit else eye for i in range(n_qubits)]
    result = matrices[0]
    for m in matrices[1:]:
        result = np.kron(result, m)
    return result


def purity_vs_noise_curve(
    n_qubits: int = 2,
    noise_levels: Optional[Sequence[float]] = None,
    n_gates: int = 10,
) -> List[Tuple[float, float]]:
    """
    绘制噪声强度 p 与系统纯度 P(ρ) 的关系曲线。

    这对应纯度口径的热死亡指标 heat_death_index = 1 - P(ρ) (纯态=0, 混态→1-1/d):
    噪声越强 → 纯度越低 → 越接近最大混合态 → 需要量子纠错。

    返回: [(p, purity), ...]
    """
    if noise_levels is None:
        noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]

    zero = QuantumState.zero_state(n_qubits)
    results = []

    for p in noise_levels:
        rho = zero.density_matrix()
        channel = DepolarizingChannel(p)
        for _ in range(n_gates):
            for q in range(n_qubits):
                rho = channel.apply_single_qubit(rho, q)
        purity = rho.purity()
        results.append((float(p), purity))

    return results
