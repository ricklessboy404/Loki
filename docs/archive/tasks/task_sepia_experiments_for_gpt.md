# 任务规范书：Sepia 动态逐算子自动并行重配置全链路优化与实证评估

> **使用说明**：本文档面向在训练服务器上直接操作代码与 GPU 集群的 AI 执行者。假设执行者仅可访问服务器本地仓库与硬件环境，无法读取此前外部对话上下文。本文档中的所有实验编号、变量定义、控制条件、测量口径、判定标准与产出物均采用形式化、低歧义、可量化描述。

---

## 0. 全局约束与科研诚信红线

1. **禁止先验假设仓库路径**：执行前须先在服务器工作区定位目标代码仓库、PyTorch / AutoParallel 核心模块（包含但不限于联合图构建 `build_model_graph`、优化器初始化 `ShardingOptimizer.__init__`、ILP 求解器、图改写 `_apply_placement_common` / `apply_sharding` / `cleanup`、编译 `aot_compile_joint` / `fwd_only_compile`）及现有测试脚本，并在环境清单中记录精确文件路径与 Git Commit Hash。
2. **严禁数据美化与口径偏置**：
   - 所有对比组必须运行于完全相同的硬件拓扑、软件栈版本、数值精度、随机种子、输入数据序列及训练步数之下。
   - 端到端耗时统计必须完整包含**触发重配置至新图第 1 个训练 step 开始执行前**的全部时间（含抓图、形状推导、策略初始化、求解、图改写、编译、多卡 barrier 同步及跨卡状态迁移开销），严禁隐藏或剥离任何阶段开销。
   - 若某项优化在特定负载（如设备数变化）下失效、回退或精度不达标，必须如实记录原始数据并标记 `FAIL` 或 `FALLBACK`，不得挑选有利样本。

---

## 1. 公共实验环境与控制变量（Control Variables）

除非某实验组显式将以下某项设为自变量，否则所有实验必须严格固定以下控制变量：

| 控制维度 | 固定配置与要求 |
| :--- | :--- |
| **硬件环境** | 单机 `4 × NVIDIA RTX 3090`（每卡 `24 GB` 显存），默认设备网格 `Mesh = (2, 2)`；弹性拓扑实验涉及 `2 × RTX 3090`，设备网格 `Mesh = (1, 2)`。记录 CUDA/NCCL 驱动版本与进程绑定方式。 |
| **软件基线** | 服务器当前 PyTorch + Meta AutoParallel（ATen 前反向联合图 + DTensor）；默认启用 `repeated_subgraphs=True`。 |
| **基准模型** | `Qwen3-0.6B`（`28` 个同构 Transformer 层，联合计算图约 `10,165` 个节点）。记录词表大小、隐藏维度及 `bfloat16`/`float32` 混合精度配置。 |
| **随机种子与数据** | 固定全局随机种子（如 `seed=42`）；同一对比组内使用完全相同的确定性输入张量序列（Token IDs 与 Attention Mask）。 |
| **稳态训练步数** | 稳态吞吐评测统一运行 $N_{\text{eval}} = 50$ 个训练 step（另设前 $N_{\text{warmup}} = 5$ 步预热不计入稳态吞吐）；数值一致性评测运行 $N_{\text{loss}} = 10$ 至 $50$ 步。 |
| **冗余编译控制** | 若已验证训练期跳过 `fwd_only_compile` 不影响数值，所有基线与实验组须**保持一致口径**（或在消融表中单独列明是否跳过 `fwd_only_compile`）。 |

---

## 2. 核心量化指标与计算口径定义

1. **分阶段耗时（单位：秒 `s`，精确到小数点后 3 位，取 4 卡 `max(rank_time)` 并记录 `min/max` 判定是否存在单卡拖尾）**：
   - $T_{\text{trace}} = T_{\text{graph}} + T_{\text{init}}$：联合图获取/形状更新耗时 $T_{\text{graph}}$ + `ShardingOptimizer.__init__` 耗时 $T_{\text{init}}$。
   - $T_{\text{plan}}$：策略求解器（ILP）求解耗时。
   - $T_{\text{apply}} = T_{\text{shard}} + T_{\text{cleanup}} + T_{\text{compile}}$：`apply_sharding` 耗时 $T_{\text{shard}}$ + `cleanup` 耗时 $T_{\text{cleanup}}$ + `aot_compile_joint` 耗时 $T_{\text{compile}}$。
   - $T_{\text{migrate}}$：跨卡持久状态（参数 + 优化器状态 + 缓冲区）实际重分布通信耗时（单位：`s`），同步记录跨卡迁移总字节数 $B_{\text{migrate}}$（单位：`MB` 或 `Bytes`）。
   - $T_{\text{reconfig}} = T_{\text{trace}} + T_{\text{plan}} + T_{\text{apply}} + T_{\text{migrate}}$：单次重配置端到端总停顿时间。
2. **稳态吞吐（单位：`tokens/s`）**：
   $$\text{Throughput} = \frac{N_{\text{eval}} \times B_{\text{global}} \times S}{\sum_{t=1}^{N_{\text{eval}}} \Delta t_{\text{step}}(t)}$$
   其中 $B_{\text{global}}$ 为全局 batch size，$S$ 为序列长度，$\Delta t_{\text{step}}(t)$ 为第 $t$ 步前向+反向+优化器更新的墙钟时间（含同步）。
3. **动态轨迹有效吞吐（单位：`tokens/s`）**：
   $$\text{Goodput} = \frac{\sum_{j} N_j \times B_{\text{global}, j} \times S_j}{\sum_{j} T_{\text{steady}, j} + \sum_{k} T_{\text{reconfig}, k}}$$
   其中分子为整条动态轨迹的有效训练总 token 数，分母为稳态训练总耗时与所有重配置停顿总耗时之和。
4. **峰值显存（单位：`GB`）**：各卡 `torch.cuda.max_memory_allocated()` 的最大值 $\max_{r} M_{\text{peak}}(r)$。

---

## 3. 分阶段实验规范

### 实验 E0：服务器基线标定（前置必跑）
- **目的**：在当前服务器代码版本上建立无偏置的基准对照数据，锁定精确耗时基线。
- **实验条件**：`Qwen3-0.6B`，`4 × RTX 3090 (2×2)`，负载切换 $S_{\text{old}} = 1024 \rightarrow S_{\text{new}} = 2048$。
- **对照组**：
  - `B0-Replay`：沿用 $S=1024$ 编译图直接执行 $S=2048$（或按当前 AutoParallel 静态策略回放）。
  - `B1-Full`：完整冷启重配置（不复用任何旧图/旧策略/模板）。
- **执行步骤**：运行 `B0-Replay` 与 `B1-Full` 各 1 次（如方差大则重复 3 次取均值与标准差），完整记录 $T_{\text{graph}}, T_{\text{init}}, T_{\text{plan}}, T_{\text{shard}}, T_{\text{cleanup}}, T_{\text{compile}}, T_{\text{reconfig}}, \text{Throughput}, M_{\text{peak}}$。
- **预期产出**：`results/e0_baseline.json` 与分阶段耗时拆解表。

---

### 实验 E1：`T_trace` 压缩 —— 拓扑复用与策略骨架/聚类缓存
- **实验对象**：`build_model_graph` 与 `ShardingOptimizer.__init__`。
- **自变量**：
  1. `T_trace` 实现模式：
     - `B1-Full`（冷启抓图 + 冷启 `__init__`）
     - `E1a-GraphReuse`（复用拓扑缓存图 + 字面量形状补丁 + 快速形状推导 `FastShapeProp`，搭配原生 `__init__`）
     - `E1b-SkeletonReuse`（在 `E1a` 基础上，缓存各算子合法 DTensor 切分选项列表、转换边类型及 `repeated_subgraphs` 聚类映射，仅基于 `FastShapeProp` 更新后的张量形状重算数值计算/通信代价）。
  2. 切换类型：
     - 场景 A（同构网格变长）：`Mesh=(2,2)`，$S: 1024 \rightarrow 2048$。
     - 场景 B（异构网格缩容）：`Mesh=(2,2) → Mesh=(1,2)`，$S=1024$（验证网格维数变化时拓扑图与策略骨架的失效边界：策略骨架因设备网格改变必须触发重枚举或回退，仅验证其能否正确检测 `mesh_signature` 变化并安全回退）。
- **因变量**：$T_{\text{graph}}, T_{\text{init}}, T_{\text{trace}}$；策略候选集等价率（逐节点比对 `E1b` 生成的合法切分选项数与切分规格列表是否与 `B1-Full` 100% 一致）。
- **判定标准**：
  - 场景 A 下，`E1b` 策略候选集与 `B1-Full` 一致率必须等于 `100.0%`；
  - 场景 B 下，必须正确检测到网格签名变化，不得错误复用 `(2,2)` 策略骨架，并记录安全回退后的真实耗时。
- **预期产出**：`results/e1_trace_ablation.json`、`results/e1_strategy_diff.log`。

---

### 实验 E2：`T_plan` 压缩与通用 $P_{\text{old}}$ 迁移感知/防 OOM 求解
- **实验对象**：ILP 策略求解器与决策组构建模块。
- **自变量**：
  1. 求解器构型：
     - `B1-Full`（全图未粗化决策组 + 无迁移代价）
     - `B2-ManualFreeze`（手工冻结首尾非层节点与参数分片，作为有偏置历史对照）
     - `E2a-Coarsen`（弱算子绑定图粗化：将逐元素算子及不破坏切分轴的安全 `view`/`reshape`/`unsqueeze`/`transpose` 自动绑定至邻近强算子决策组，消除独立 ILP 变量）
     - `E2b-GeneralPold`（在 `E2a` 基础上，取消任何模型名/首尾硬编码，增加三项通用机制：① 按新形状物理字节量占比 $\rho_g = \frac{\text{bytes}_g \times \text{repeat}_g}{\sum_k \text{bytes}_k \times \text{repeat}_k}$ 自动冻结 $\rho_g < \theta_{\text{byte}}$（默认 $\theta_{\text{byte}}=0.02$）且形状未超显存红线的子图组至 $P_{\text{old}}$；② 将跨卡状态迁移耗时 $T_{\text{mig}}(P, P_{\text{old}}) / K$ 计入目标函数，其中 $K \in \{20, 50\}$ 为预计稳态步数；③ 保留单卡峰值显存预算硬约束并将 $P_{\text{old}}$ 作为 MIP Warm-Start 初解）。
  2. 负载与显存压力条件：
     - 条件 1（常规显存）：`Mesh=(2,2)`，$S: 1024 \rightarrow 2048$。
     - 条件 2（OOM 边界压测）：`Mesh=(2,2)`，逐步拉长序列 $S: 1024 \rightarrow 4096 \rightarrow 8192$（直至 `B0-Replay` 或 `B2-ManualFreeze` 发生 OOM 或无可行解）。
     - 条件 3（缩容高压）：`Mesh=(2,2) \rightarrow (1,2)`，$S=2048$。
- **因变量**：活跃决策组数量 $G_{\text{active}}$、ILP 变量/约束数、$T_{\text{plan}}$、$B_{\text{migrate}}$（MB）、$T_{\text{migrate}}$（s）、50 步稳态吞吐 `Throughput`、峰值显存 $M_{\text{peak}}$、是否发生 OOM（布尔值）。
- **判定标准**：
  - 条件 1 下，`E2b` 在无硬编码前提下，须自动收敛至 $B_{\text{migrate}} = 0$（或近零迁移），且稳态吞吐相对 `B1-Full` 的损失不超过 `2.0%`；
  - 条件 2/3 下，当 `B0-Replay` 或 `B2-ManualFreeze` 触发 OOM / 无解时，`E2b` 须能自动放开高显存收益参数重切分，成功完成至少 10 步无 OOM 训练，并如实记录新增的 $B_{\text{migrate}}$ 与 $T_{\text{migrate}}$。
- **预期产出**：`results/e2_plan_and_oom.json`、`results/e2_coarsen_stats.csv`。

---

### 实验 E3：`T_apply` 模板化切分改写复用 + 四级强制一致性校验
- **实验对象**：`_apply_placement_common`（`apply_sharding` + `cleanup`）与 `aot_compile_joint`。
- **自变量**：
  - `B1-Full`：原生全图逐节点运行 `apply_sharding` + `cleanup` + `aot_compile_joint`。
  - `E3-Templated`：对 `repeated_subgraphs` 识别出的同构层集合，仅对第 1 个代表层执行 `apply_sharding` 与 `cleanup`，生成已插入集合通信的局部 FX 子图模板，克隆平铺至其余 $L-1$ 层并重绑定每层独立的权重参数、激活输入、缓冲区（如 RoPE 常量）及 RNG 状态；同时对与 $P_{\text{old}}$ 策略一致的子图尝试增量补丁，并对 `aot_compile_joint` 进行子阶段剖析与编译缓存复用测试。
- **四级强制一致性校验（`E3-Templated` vs. `B1-Full`）**：
  1. **L1（图结构与元信息校验）**：遍历全图所有计算节点与占位符节点，比对算子目标（`node.target`）、局部张量 `shape`/`dtype`、插入的集合通信原语种类与 `ProcessGroup` 映射。**判定标准**：非无害重命名差异为 `0`（`100%` 拓扑与集合通信等价），严禁出现跨层权重/缓冲区引用错位。
  2. **L2（单步前反向数值校验）**：在相同初始权重、确定性输入 batch 与相同随机种子下执行 1 步前向+反向，比对最终 `logits` 与全部参数梯度 `param.grad`。**判定标准**：`bfloat16` 下最大绝对误差与相对误差需与“两份独立运行的 `B1-Full` 之间基准误差”处于同一量级（或严格为 `0.0`）；`float32` 确定性模式下误差 $< 10^{-5}$。
  3. **L3（多步训练 Loss 轨迹校验）**：运行 $N_{\text{loss}} = 20$ 步完整优化器更新，逐 step 记录 `loss`。**判定标准**：每步 `|loss_E3 - loss_B1|` 满足浮点一致性（目标 `0.0` 或 $< 10^{-4}$ 无发散趋势）。
  4. **L4（弹性拓扑一致性校验）**：在 `Mesh=(1,2)`（2 卡）下重复 L1～L3 校验。**判定标准**：全部通过 L1～L3 阈值。
- **因变量**：$T_{\text{shard}}, T_{\text{cleanup}}, T_{\text{compile}}, T_{\text{apply}}$，以及 L1～L4 各项一致性统计量。
- **预期产出**：`results/e3_apply_breakdown.json`、`results/e3_consistency_report.json`（含逐节点 diff 摘要与 20 步 loss 对比表）。

---

### 实验 E4：全链路端到端联调与动态轨迹 Goodput 评估
- **实验对象**：串联 `E1b + E2b + E3` 构成完整 `Sepia` 重配置流水线。
- **测试轨迹**：
  1. **轨迹 T1（多阶段变长与热缓存回切）**：`S=1024 (30 steps) → S=2048 (30 steps) → S=1024 (30 steps) → S=4096 (30 steps)`。
  2. **轨迹 T2（弹性缩扩容切换）**：`4卡 (2×2), S=1024 (30 steps) → 模拟抢占缩容至 2卡 (1×2), S=1024 (30 steps) → 恢复扩容至 4卡 (2×2), S=1024 (30 steps)`。
- **对照组**：`B0-Replay`（T1 可跑部分，记录 OOM 失败点）、`B1-Full`（每次切换全量冷启重配）、`Sepia-Full`（全链路优化，含热缓存命中与冷切换两种统计）。
- **因变量**：每次切换的精确 $T_{\text{reconfig}}$ 拆解、各阶段稳态吞吐、全轨迹总墙钟时间、全轨迹 `Goodput`（tokens/s），以及 `T2` 缩容切换耗时是否满足 `< 30.0 s`（Azure/GCP 抢占宽限期）。
- **预期产出**：`results/e4_e2e_trajectory.json`、汇总对比表 `results/summary_table.csv`。

---

## 4. 执行顺序与交付汇总要求

请按 **`E0 → E3（优先扫除模板改写正确性风险）→ E1 → E2 → E4`** 的顺序逐步推进；每完成一个实验，立即输出对应 `results/*.json` 原始数据文件及一份简明事实汇总，内容须严格包含：
1. 实际执行的 Git Commit / 脚本命令与硬件状态；
2. 实测数值表（精确到 3 位小数，不得省略失败/回退项）；
3. 各判定标准的明确 `PASS` / `FAIL` 结论及异常根因定位。
