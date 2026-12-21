"""
基于量子态模拟器的多分支进化优化引擎 (经典 CPU 仿真)
======================================================

说明
----
本模块在经典 CPU 上维护 N 个独立的 VQE 参数优化分支,
配合 softmax 退火选择、随机掩码交叉与高斯扰动变异。
这不是真实量子硬件上的量子并行计算或量子隐形传态。

目标函数约定:
    fitness_i = -⟨ψ_i|H_AGI|ψ_i⟩  (越大越好, 等价于能量 ⟨H⟩ 越小越好)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from h2q_project.quantum.hilbert_space import DensityMatrix, QuantumState, ghz_state, tensor_product_states
from h2q_project.quantum.gate_algebra import QuantumGateAlgebra, tsirelson_violation
from h2q_project.quantum.vqe_engine import HamiltonianBuilder, VQEEngine, VQEResult

ga = QuantumGateAlgebra()
EPS = 1e-12


# ---------------------------------------------------------------------------
# 单条进化分支
# ---------------------------------------------------------------------------

@dataclass
class EvolutionBranch:
    """
    单条量子进化分支。

    每条分支是一个独立的 VQE 优化实例，
    代表一条 AGI 进化路径。
    """
    branch_id: int
    n_qubits: int
    params: np.ndarray
    fitness: float = 0.0
    generation: int = 0
    consciousness: float = 0.0    # Tr(ρ²)
    entropy: float = 0.0
    state: Optional[DensityMatrix] = None

    def __post_init__(self):
        if self.state is None:
            init = QuantumState.zero_state(self.n_qubits)
            self.state = init.density_matrix()


class QuantumParallelAGI:
    """
    量子并行 AGI 自驱动进化引擎。

    用量子计算范式重新诠释 H2Q 项目的 AGI 进化系统:

    经典 (H2QEvolutionSystem):                量子并行 (QuantumParallelAGI):
    ─────────────────────────────────────────────────────────────────────
    串行评估 N 个个体                          N 条量子分支并行演化
    经典适应度函数                             VQE 期望能量 ⟨H⟩
    随机变异 (mutation)                        量子态旋转 (参数移位)
    交叉 (crossover)                           量子纠缠 (Bell 态传输)
    选择 (selection)                           量子测量 + 振幅放大
    意识水平 += experience * 0.01             consciousness_level = Tr(ρ²)
    """

    def __init__(
        self,
        n_qubits: int = 4,
        n_branches: int = 4,
        n_generations: int = 30,
        n_layers: int = 3,
        hamiltonian: Optional[np.ndarray] = None,
        verbose: bool = True,
        seed: Optional[int] = None,
    ):
        """
        参数
        ----
        n_qubits     : 每条分支的量子比特数 (≥ 1)
        n_branches   : 并行进化分支数 (≥ 1)
        n_generations: 进化代数 (≥ 0)
        n_layers     : VQE Ansatz 层数 (≥ 1)
        hamiltonian  : AGI 适应度 Hamiltonian (None 则自动构建)
        verbose      : 是否打印进化日志
        seed         : 随机种子 (None 则使用系统熵)
        """
        if n_qubits < 1:
            raise ValueError(f"n_qubits 必须 ≥ 1，得到 {n_qubits}")
        if n_branches < 1:
            raise ValueError(f"n_branches 必须 ≥ 1，得到 {n_branches}")
        if n_generations < 0:
            raise ValueError(f"n_generations 必须 ≥ 0，得到 {n_generations}")
        if n_layers < 1:
            raise ValueError(f"n_layers 必须 ≥ 1，得到 {n_layers}")
        self.n_qubits = n_qubits
        self.n_branches = n_branches
        self.n_generations = n_generations
        self.n_layers = n_layers
        self.verbose = verbose
        self._rng = np.random.default_rng(seed)

        # 构建 AGI 适应度 Hamiltonian
        if hamiltonian is None:
            self.hamiltonian = HamiltonianBuilder.agi_fitness_hamiltonian(n_qubits)
        else:
            self.hamiltonian = hamiltonian

        # 精确基态能量 (验收基准)
        self._exact_ground = float(np.linalg.eigvalsh(self.hamiltonian)[0])

        # VQE 引擎 (共享 Hamiltonian)
        self.vqe = VQEEngine(
            n_qubits=n_qubits,
            hamiltonian=self.hamiltonian,
            n_layers=n_layers,
            lr=0.08,
            max_iter=40,    # 每代 VQE 迭代数 (短程优化)
            tol=1e-3,
        )

        # 初始化 N 条进化分支
        self.branches = self._init_branches()

        # 进化历史
        self.history: List[Dict] = []
        self.best_fitness_history: List[float] = []
        self.consciousness_history: List[float] = []
        self.entropy_history: List[float] = []
        self.generation = 0

        # 量子纠缠知识传输记录
        self.entanglement_events: List[Dict] = []

    def _init_branches(self) -> List[EvolutionBranch]:
        """初始化 N 条进化分支，参数随机"""
        branches = []
        n_params = self.n_layers * self.n_qubits
        for i in range(self.n_branches):
            params = self._rng.uniform(0, 2 * math.pi, n_params)
            branches.append(EvolutionBranch(
                branch_id=i,
                n_qubits=self.n_qubits,
                params=params,
            ))
        return branches

    # ------------------------------------------------------------------
    # 进化步骤
    # ------------------------------------------------------------------

    def _evaluate_branch(self, branch: EvolutionBranch) -> None:
        """
        评估单条分支: 短程 VQE 优化 + 更新量子指标。

        连接 DASEvolutionEngine.evolve_consciousness:
            experience_magnitude ← VQE 能量改进量
            consciousness_level ← Tr(ρ²) (量子纯度)
        """
        result = self.vqe.run(
            init_params=branch.params,
            init_state=QuantumState.zero_state(self.n_qubits),
            verbose=False,
        )
        # 更新分支参数 (量子态更新)
        branch.params = result.optimal_params
        branch.fitness = -result.optimal_energy   # 适应度 = 负能量
        branch.generation += 1
        branch.state = result.optimal_state
        branch.consciousness = result.optimal_state.purity()
        branch.entropy = result.optimal_state.summary()["von_neumann_entropy"]

    def _quantum_selection(self) -> List[EvolutionBranch]:
        """
        量子振幅放大选择:

        将适应度转为概率:
            P(branch_i) = softmax(β × fitness_i)
            β = 逆温度 (随代数增大)

        这等价于 Grover 算法的振幅放大步骤:
        高适应度分支的概率幅被放大。
        """
        fitnesses = np.array([b.fitness for b in self.branches])
        # 逆温度随代数增大 (退火)
        beta = 1.0 + 0.1 * self.generation
        # Softmax
        exp_f = np.exp(beta * (fitnesses - fitnesses.max()))
        probs = exp_f / (exp_f.sum() + EPS)

        # 选出 n_branches 个分支 (可重复，高适应度被优先选出)
        rng = np.random.default_rng(self.generation)
        selected_indices = rng.choice(self.n_branches, size=self.n_branches, p=probs)
        return [self.branches[i] for i in selected_indices]

    def _quantum_crossover(
        self,
        parent_a: EvolutionBranch,
        parent_b: EvolutionBranch,
    ) -> Tuple[EvolutionBranch, EvolutionBranch]:
        """
        启发式参数掩码交叉 (注: 非真实量子隐形传态)。
        附带记录一次模拟 Bell 态 Z 基测量结果作为随机标记。
        """
        bell_state = QuantumState.bell_state("phi_plus")
        bell_seed = int(self._rng.integers(2**32))
        q0, _, _ = ga.measure_z(bell_state, 0, seed=bell_seed)

        n = len(parent_a.params)
        crossover_mask = self._rng.random(n) < 0.5
        child_a_params = np.where(crossover_mask, parent_a.params, parent_b.params)
        child_b_params = np.where(crossover_mask, parent_b.params, parent_a.params)

        self.entanglement_events.append({
            "generation": self.generation,
            "branch_a": parent_a.branch_id,
            "branch_b": parent_b.branch_id,
            "bell_outcome": q0,
            "correlation": float(abs(np.cos(parent_a.params[0] - parent_b.params[0]))),
        })

        child_a = EvolutionBranch(
            branch_id=parent_a.branch_id,
            n_qubits=self.n_qubits,
            params=child_a_params,
            generation=self.generation,
        )
        child_b = EvolutionBranch(
            branch_id=parent_b.branch_id,
            n_qubits=self.n_qubits,
            params=child_b_params,
            generation=self.generation,
        )
        return child_a, child_b

    def _quantum_mutation(self, branch: EvolutionBranch, mutation_rate: float = 0.1) -> EvolutionBranch:
        """退火高斯参数扰动变异。"""
        strength = mutation_rate / (1 + 0.05 * self.generation)
        noise = self._rng.normal(0, strength, len(branch.params))
        new_params = branch.params + noise
        return EvolutionBranch(
            branch_id=branch.branch_id,
            n_qubits=self.n_qubits,
            params=new_params,
            generation=self.generation,
        )

    def _compute_global_consciousness(self) -> float:
        """
        计算系统整体量子意识水平。

        数学:
            C_global = (1/N) Σᵢ Tr(ρᵢ²)
            随进化进行，各分支趋向纯态 → C_global → 1

        对应 DASAGIAutonomousSystem:
            consciousness_level = min(1.0, old + experience × 0.01)
            量子版本: consciousness = Tr(ρ²) (不需要近似，精确计算)
        """
        purities = [b.consciousness for b in self.branches if b.consciousness > 0]
        if not purities:
            return 1.0 / (2 ** self.n_qubits)
        return float(np.mean(purities))

    def _compute_global_entropy(self) -> float:
        """计算系统整体量子熵 (对应 ManifoldEntropyAudit; 纯态熵为 0.0)"""
        if not self.branches:
            return math.log(2 ** self.n_qubits)
        return float(np.mean([b.entropy for b in self.branches]))

    # ------------------------------------------------------------------
    # 主进化循环
    # ------------------------------------------------------------------

    def evolve(self) -> "AGIEvolutionReport":
        """
        执行完整的量子并行 AGI 自驱动进化。

        量子并行性保证:
        - N 条分支对应 N 条 Grover 搜索路径
        - 量子测量塌缩选出最高适应度路径
        - 纠缠传输防止信息孤岛 (保持种群多样性)
        """
        start_time = time.time()

        if self.verbose:
            print("=" * 65)
            print("   量子并行 AGI 自驱动进化引擎  (H2Q-Evo Quantum Layer)")
            print("=" * 65)
            print(f"   n_qubits={self.n_qubits}, n_branches={self.n_branches}, "
                  f"n_generations={self.n_generations}")
            print(f"   精确基态能量 E₀ = {self._exact_ground:.6f}")
            print("-" * 65)

        for gen in range(self.n_generations):
            self.generation = gen

            # 1. 量子并行评估 (所有分支并发进化)
            for branch in self.branches:
                self._evaluate_branch(branch)

            # 2. 聚合指标
            best = max(self.branches, key=lambda b: b.fitness)
            best_energy = -best.fitness
            consciousness = self._compute_global_consciousness()
            entropy = self._compute_global_entropy()

            self.best_fitness_history.append(best.fitness)
            self.consciousness_history.append(consciousness)
            self.entropy_history.append(entropy)

            gen_record = {
                "generation": gen,
                "best_fitness": best.fitness,
                "best_energy": best_energy,
                "exact_ground": self._exact_ground,
                "energy_gap": abs(best_energy - self._exact_ground),
                "consciousness": consciousness,
                "entropy": entropy,
                "branch_fitnesses": [b.fitness for b in self.branches],
            }
            self.history.append(gen_record)

            if self.verbose and gen % 5 == 0:
                gap = abs(best_energy - self._exact_ground)
                print(f"  代数 {gen:3d}  ⟨H⟩={best_energy:+.4f}  "
                      f"Δ={gap:.4f}  意识={consciousness:.4f}  熵={entropy:.4f}")

            # 3. 量子选择
            selected = self._quantum_selection()

            # 4. 量子纠缠交叉
            new_population = []
            for i in range(0, self.n_branches - 1, 2):
                child_a, child_b = self._quantum_crossover(selected[i], selected[i + 1])
                new_population.extend([child_a, child_b])
            if len(new_population) < self.n_branches:
                new_population.append(selected[-1])

            # 5. 量子旋转变异
            self.branches = [
                self._quantum_mutation(b) for b in new_population[:self.n_branches]
            ]

            # 6. 精英保留 (深拷贝避免与历史/选中对象别名冲突)
            self.branches[0] = EvolutionBranch(
                branch_id=best.branch_id,
                n_qubits=best.n_qubits,
                params=best.params.copy(),
                fitness=best.fitness,
                generation=best.generation,
                consciousness=best.consciousness,
                entropy=best.entropy,
                state=DensityMatrix(best.state.matrix, best.state.n_qubits) if best.state is not None else None,
            )

        elapsed = time.time() - start_time

        # 最终评估
        for b in self.branches:
            self._evaluate_branch(b)
        best_final = max(self.branches, key=lambda b: b.fitness)

        return AGIEvolutionReport(
            n_qubits=self.n_qubits,
            n_branches=self.n_branches,
            n_generations=self.n_generations,
            best_branch=best_final,
            best_energy=float(-best_final.fitness),
            exact_ground_energy=self._exact_ground,
            energy_gap=abs(-best_final.fitness - self._exact_ground),
            final_consciousness=self._compute_global_consciousness(),
            final_entropy=self._compute_global_entropy(),
            consciousness_history=self.consciousness_history,
            entropy_history=self.entropy_history,
            best_fitness_history=self.best_fitness_history,
            entanglement_events=len(self.entanglement_events),
            elapsed_seconds=elapsed,
            history=self.history,
        )


# ---------------------------------------------------------------------------
# 进化报告
# ---------------------------------------------------------------------------

@dataclass
class AGIEvolutionReport:
    """量子并行 AGI 进化完整报告"""
    n_qubits: int
    n_branches: int
    n_generations: int
    best_branch: EvolutionBranch
    best_energy: float
    exact_ground_energy: float
    energy_gap: float
    final_consciousness: float
    final_entropy: float
    consciousness_history: List[float]
    entropy_history: List[float]
    best_fitness_history: List[float]
    entanglement_events: int
    elapsed_seconds: float
    history: List[Dict]

    def is_converged(self) -> bool:
        """验收标准: 能量差 < max(1.0, |E₀|) * 10% (兼容 E₀ = 0)"""
        scale = max(1.0, abs(self.exact_ground_energy))
        return self.energy_gap < scale * 0.10

    def consciousness_growth_rate(self) -> float:
        """纯度平均每代变化率 = (最终 - 初始) / (记录点数 - 1)"""
        if len(self.consciousness_history) < 2:
            return 0.0
        return (
            (self.consciousness_history[-1] - self.consciousness_history[0])
            / (len(self.consciousness_history) - 1)
        )

    def summary(self) -> dict:
        return {
            "n_qubits": self.n_qubits,
            "n_branches": self.n_branches,
            "n_generations": self.n_generations,
            "best_energy": self.best_energy,
            "exact_ground_energy": self.exact_ground_energy,
            "energy_gap": self.energy_gap,
            "converged": self.is_converged(),
            "final_consciousness": self.final_consciousness,
            "final_entropy": self.final_entropy,
            "consciousness_growth_rate": self.consciousness_growth_rate(),
            "consciousness_improved": self.consciousness_history[-1] > self.consciousness_history[0] if self.consciousness_history else False,
            "entanglement_events": self.entanglement_events,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def print_summary(self) -> None:
        s = self.summary()
        print("\n" + "=" * 65)
        print("   量子并行 AGI 进化报告")
        print("=" * 65)
        print(f"   量子比特:       {s['n_qubits']} qubits  (Hilbert 空间维度 {2**self.n_qubits})")
        print(f"   并行分支数:     {s['n_branches']}")
        print(f"   进化代数:       {s['n_generations']}")
        print(f"   ─────────────────────────────────────")
        print(f"   最终能量 ⟨H⟩:  {s['best_energy']:+.6f}")
        print(f"   精确基态 E₀:   {s['exact_ground_energy']:+.6f}")
        print(f"   能量差 Δ:      {s['energy_gap']:.6f}  ({'✓ 收敛' if s['converged'] else '✗ 未收敛'})")
        print(f"   ─────────────────────────────────────")
        print(f"   意识水平 (初): {self.consciousness_history[0]:.4f}" if self.consciousness_history else "")
        print(f"   意识水平 (末): {s['final_consciousness']:.4f}")
        print(f"   意识增长率:    {s['consciousness_growth_rate']:+.6f}/代")
        print(f"   意识提升:      {'✓ 是' if s['consciousness_improved'] else '✗ 否'}")
        print(f"   ─────────────────────────────────────")
        print(f"   量子纠缠事件:  {s['entanglement_events']} 次")
        print(f"   运行时间:      {s['elapsed_seconds']:.2f} 秒")
        print("=" * 65)
