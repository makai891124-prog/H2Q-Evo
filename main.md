# 主仓库说明（main）：拓扑指针引擎实测与边界披露

> 本文件为 H2Q-Evo 拓扑指针复用引擎验证结果的**唯一权威披露入口**。原 `SPARSIFICATION_CONVERGENCE_DISCLOSURE.md` 已精简为指向本文件的重定向页。

---

## 1. 结论（Reality-First 口径）

**`topo_verification.py` 仅验证一个纯 C 单源有界 BFS 指针图程序，不包含任何训练循环、梯度计算或模型收敛证据。**

已验证工程事实：
- 纯 C 拓扑指针引擎已通过 `gcc -Wall -Wextra -Werror`、AddressSanitizer、UndefinedBehaviorSanitizer 与 ThreadSanitizer 测试（零泄漏、零未定义行为、零数据竞争）；
- 所有验证函数均执行真实数值断言（不再存在无条件 `return True`）；
- 接受的 `morphism_count` 与剪枝的 `truncation_events` 互斥计数，无重复计数；`memory_bytes` 计入 `TopoNode` 结构体、已分配 `edge_capacity` 槽位及固定 65,536 槽 `BFSQueue` 缓冲区（约 512 KB）。

明确不存在 / 未证明的内容：
- **无训练与收敛**：`topo_verification.py` 中不存在模型训练、损失下降或梯度更新；
- **非全图注意力 / 非全图扩展**：`propagate_from_origin` 从节点 0 出发执行单源有界 BFS（随机图节点精度 `precision ∈ [2..8]`，`max_steps=10`），受泰勒衰减 `1/s! < 1/2^p` 限制通常在深度 3–6 即终止——例如 `N=50000` 仅访问 **103** 个节点，反而少于 `N=10000` 的 **704** 个节点；
- **无自动碰撞扩精度**：`propagate_from_origin` 仅统计 `collision_events`，不会自动调用 `expand_leftward_precision`（该函数已单独进行契约与边界测试）；
- **无小规模内存优势**：计入固定 65,536 槽 `BFSQueue` 后，`N=100` 总内存为 **521.4 KB**，远高于 `100×100` float32 稠密矩阵的 **39.1 KB**（**-1234.80%**）；
- **模型侧限制**：`h2q_project/train_constrained_knot_eval.py` 已修复为因果下一 token 移位目标（`inputs[:, :-1]` → `inputs[:, 1:]`），但 `H2Q_Knot_Kernel` 无跨时间步因果混合（修改位置 0 后位置 `>= 1` 输出最大差值为 `0.0`），目前仅作为逐位置字节级二元（bigram）基线；`max_dim` 需满足 `max_dim >= 4`、`max_dim % 4 == 0` 且 `max_dim // 4` 为 2 的幂。

---

## 2. 证据入口（仓库相对路径）

- `h2q_project/topo_engine/topo_node.h` / `h2q_project/topo_engine/topo_node.c`
- `h2q_project/topo_engine/topo_bridge.py`
- `h2q_project/topo_engine/topo_verification.py`
- `h2q_project/topo_engine/verification_report.json`
- `h2q_project/test_topo_engine.py`

---

## 3. 实测指标与修复前基线记录

### 3.1 修复后实测（WSL Ubuntu-22.04，无重复计数 + 含 `BFSQueue` 内存）

- **单源有界 BFS（`max_steps=10`, `avg_edges=4`, `seed=42`, `precision ∈ [2..8]`）**：
  - `N=100`：`morphisms=94`, `truncations=13`, `nodes_visited=95`, `queue_overflows=0`
  - `N=500`：`morphisms=368`, `truncations=350`, `nodes_visited=369`, `queue_overflows=0`
  - `N=1000`：`morphisms=289`, `truncations=790`, `nodes_visited=290`, `queue_overflows=0`
  - `N=5000`：`morphisms=258`, `truncations=792`, `nodes_visited=259`, `queue_overflows=0`
  - `N=10000`：`morphisms=703`, `truncations=2319`, `nodes_visited=704`, `queue_overflows=0`
  - `N=50000`：`morphisms=102`, `truncations=397`, `nodes_visited=103`, `queue_overflows=0`
- **总工作内存对比（含 `edge_capacity` 槽位与固定 ~512 KB `BFSQueue`）**：
  - `N=100`：521.4 KB vs 39.1 KB（ratio `13.3480`，`-1234.80%`）
  - `N=1000`：605.8 KB vs 3906.2 KB（ratio `0.1551`，节省 `84.49%`）
  - `N=10000`：1449.5 KB vs 390625.0 KB（ratio `0.0037`，节省 `99.63%`）
  - `N=50000`：5199.5 KB vs 9765625.0 KB（ratio `0.000532`，节省 `99.95%`）
- **固定图精度扫描（`N=256`，扫描 `p_adic_precision = 2, 4, 6, 8`）**：
  - 碰撞率（`collisions / morphisms`）严格递减：`0.8571 -> 0.7353 -> 0.5231 -> 0.0000`；同时因高精度放宽截断阈值，访问的 `morphisms` 从 `14` 升至 `105`。
- **重复性（`N=50000`, 10 次）**：`morphism_mean=102.00`, `morphism_cv=0.000000`, `ops_cv=0.218304`, `overflow_total=0`。
- **稠密对比状态**：当前 WSL Python 未安装 `numpy`，`verification_report.json` 如实标记 `comparison_status="skipped_numpy_unavailable"`。

### 3.2 修复前历史基线记录（仅供审计对照）

修复前报告存在 `truncation_events` 被计入 `morphism_count` 的重复计数缺陷（严格满足 `old_morphisms - truncations == new_morphisms`）：
- `N=500` 稠密对比 `speedup=0.9461`（慢于稠密基线，小规模无加速）；
- `N=50000`：`morphisms=499`（= `102` 接受 + `397` 截断），`ops_cv=0.2283`；
- 历史报告中稠密 `N×N` 矩阵向量乘法与单源有界 BFS 的计算语义不等价，因此历史耗时比不可解读为全图注意力加速。

---

## 4. 披露边界

### 可以声明
- 纯 C 拓扑指针引擎已完成边界、内存泄漏、UB 与线程安全加固，并可通过脚本复核各项计数与内存口径。

### 不应声明
- 存在训练收敛证明或通用能力提升证明；
- 在全图或全对注意力语义下具有可扩展加速；
- 在所有规模上优于稠密基线（历史基线 `N=500` 为 `0.9461`，当前计入 `BFSQueue` 后 `N=100` 内存为稠密矩阵的 `13.35x`）；
- 运行时存在自动碰撞驱动的精度增长。

---

## 5. 最小复核命令

```bash
# 在 Linux / WSL 中构建、验证并清理（不在仓库内遗留 .o / .so）
make -C h2q_project/topo_engine clean all
PYTHONPATH=. python3 h2q_project/topo_engine/topo_verification.py --lib h2q_project/topo_engine/libtopo_engine.so
make -C h2q_project/topo_engine clean
```
