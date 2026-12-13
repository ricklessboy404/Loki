# 任务规范书：Loki 在线状态迁移（$W_A \to W_B$）与后台异步重叠（Async Overlap）实证评测

> **使用说明**：本文档面向在训练服务器上直接执行代码与 GPU 实验的 AI 执行者。所有实验边界、变量、测量口径、验收与停止条件均已锁定。**严禁擅自更改实验配置、严禁自由发挥追加未列出的探索性实验、严禁使用模糊免责措辞替代明确结论。**

---

## 0. 执行红线与边界锁定（必须严格遵守）

1. **禁止擅自加戏与偏离范围**：
   - 仅执行本文档规定的 **E5（在线状态迁移实测）** 与 **E6（后台异步重配置与训练重叠实测）** 两组实验。
   - **禁止**自行新增未列出的模型规模、未列出的序列长度（如强行加测肯定会 OOM 的 `S=4096/8192`）、或未列出的多机模拟实验。
2. **禁止无限重试与过度防御性纠缠**：
   - 每个实验组最多允许 1 次环境/代码 Bug 修复后的重跑；若在规定配置下发生 OOM、NCCL 死锁或精度不达标，直接记录原始报错、日志与状态标记（`FAIL` / `OOM`），**立即停止该用例并继续下一用例**。
   - 当本规范书第 4 节规定的所有产出文件全部生成且第 3 节的校验项均完成判定后，**任务立即结束并汇报结果**，不得以“需要更多样本证明”为由继续跑额外实验。
3. **口径一致与数据真实**：
   - 必须先定位服务器现有 Loki（原 Sepia）仓库路径、Git Commit Hash 及现有 `e0–e4` 实验脚本，沿用完全相同的硬件、模型与随机种子，不得另起炉灶修改基线口径。
   - 严禁隐藏任何后台竞争开销或状态迁移耗时。

---

## 1. 公共控制变量（Control Variables）

所有实验组必须严格固定以下配置，不得修改：

| 控制项 | 固定值 |
| :--- | :--- |
| **硬件环境** | 单机 `4 × NVIDIA RTX 3090 (24 GiB)`；不同卡数 $k \in \{1, 2, 3, 4\}$ 的设备网格固定为：$k=1$ 用 `Mesh=(1, 1)`、$k=2$ 用 `Mesh=(1, 2)`、$k=3$ 用 `Mesh=(1, 3)`、$k=4$ 用 `Mesh=(2, 2)` |
| **软件环境** | 服务器当前 PyTorch + Meta AutoParallel + Loki 现有主干代码（记录 Python / PyTorch / CUDA / NCCL 版本及 Commit Hash） |
| **模型与精度** | `Qwen3-0.6B`（28 层，`bfloat16` 参数 + `float32` 归约 + AdamW 优化器含 `exp_avg`、`exp_avg_sq` 状态） |
| **输入负载** | `Batch = 4`（全局批大小），固定随机种子 `seed = 42` 与确定性 Token 输入序列 |
| **基准长度与预热** | 稳态对比基准：先预热 `5` 步（不计入耗时），再连续同步计时 `20` 步（用于对比步均耗时与吞吐） |

---

## 2. 实验 E5：在线分布式状态迁移（$W_A \to W_B$）真实耗时评测

### 2.1 实验目的
补齐此前变长实验（迁移量为 `0 B`）和缩容实验（使用磁盘加载权重替代在线迁移）的空白，精确测量当模型参数与 AdamW 优化器状态必须在 GPU 间重新切分（$W_A \to W_B$）时，**纯在线卡间通信与重排**的真实耗时与字节数。

### 2.2 自变量与实验组设置（共 3 组，不得增减）

| 组别 ID | 拓扑与负载 | 分布变换 ($W_A \to W_B$) 说明 | 迁移对象范围 |
| :--- | :--- | :--- | :--- |
| **E5-1（同网格跨分片重排）** | 4 卡 `Mesh=(2, 2)`，`S=1024 → 2048` | 强制构造从 `Shard(0)` / `Replicate` 切换至最优目标策略的非零分片变化（覆盖全部 28 层或实际变化层） | **仅模型参数** vs **参数 + AdamW 完整状态（`exp_avg` + `exp_avg_sq` + `step`）**（分别记录） |
| **E5-2（增量比例敏感度与差集优化）** | 4 卡 `Mesh=(2, 2)`，`S=1024 → 2048` | 在 **局部重排（仅改动 `25%` Transformer 层）** 与 **全模型重排（改动 `100%` 层）** 两个变化比例下，分别对比“全量无差别重分布”与“仅重分布 Placement 发生实际变化的 Tensor（本地分片不变则跳过）” | 参数 + AdamW 完整状态 |
| **E5-3（全组合扩缩容在线迁移）** | $n \to m$ 全覆盖，其中 $n, m \in \{1, 2, 3, 4\}$ 且 $n \neq m$（共 `12` 组有向切换：含 `6` 组缩容与 `6` 组扩容），`S=1024` | 在 $n$ 卡上运行至少 5 步生成真实参数与优化器状态 $W_A$ 后，**不走磁盘写读**，直接通过内存/NCCL 通信重排为 $m$ 卡分布 $W_B$ | 参数 + AdamW 完整状态 |

> **实施约束**：E5-3 若因进程组销毁重建限制必须跨进程传递状态，允许保留最小通信通道（如预先保留超集通信组或通过 NCCL P2P / 共享内存传递），但**严禁写入磁盘 Checkpoint 再重新 `torch.load`**，且必须将通信建连时间单独拆分记录。若某 $n=1$ 或特定组合因单卡显存不足触发 OOM，如实记录 `OOM` 并继续其余组合，不得擅自修改全局 `Batch` 或模型配置。

### 2.3 因变量与量化指标
每组必须记录以下精确数值（耗时单位 `s`，精确到小数点后 3 位；取多卡 `max(rank_time)`）：
1. $B_{\text{param}}$（实际跨卡搬运的参数字节数，`MB`）与 $B_{\text{opt}}$（实际跨卡搬运的优化器状态字节数，`MB`）。
2. $T_{\text{migrate\_param}}$（参数迁移耗时）与 $T_{\text{migrate\_opt}}$（优化器状态迁移耗时），总迁移耗时 $T_{\text{migrate\_real}} = T_{\text{migrate\_param}} + T_{\text{migrate\_opt}}$。
3. $T_{\text{comm\_init}}$（若涉及新通信组建立，单独记录建连耗时，不混入 $T_{\text{migrate\_real}}$）。
4. **数值等价性校验**：迁移完成后在目标配置上连续跑 `10` 步，记录每步 Loss 与“不经过迁移直接用等价目标分布初始化/加载同一步状态”的对照组 Loss 差值（要求最大绝对误差 $\le 10^{-3}$）。

---

## 3. 实验 E6：后台异步重配置与前台训练重叠（Async Overlap）评测

### 3.1 实验目的
验证能否在旧策略正常训练期间，将耗时的编译规划阶段（`T_trace + T_plan + T_apply`）放至后台 CPU 执行，从而把**前台训练停顿（`T_commit_pause`）**从当前同步模式的 `34.00 s` 压缩至秒级，并量化后台编译对前台训练步速的 CPU 抢占拖慢。

### 3.2 对照组与实验组设置（共 5 组，不得增减）

单向切换测试场景统一固定为：**4 卡 `Mesh=(2, 2)`，前台以 `S=1024` 稳态训练，在第 `5` 步结束时触发切换至 `S=2048` 的异步重配置准备，在后台准备就绪后的下一个 step 边界执行前台切换，并继续在 `S=2048` 下跑完 `20` 步。**（`E6-Async-Sidecar-Dyn` 额外包含双向连续切换以验证反向与复用稳定性。）

| 组别 ID | 执行模式 | CPU 调度与规划方式 |
| :--- | :--- | :--- |
| **E6-Base（全同步基线）** | 沿用现有 Loki 同步停顿模式 | 停下训练，4 个训练进程各自执行 `T_trace + T_plan + T_apply`，完成后执行切换 |
| **E6-Async-Multi（多进程各自异步）** | 前台继续跑 `S=1024` 训练；后台线程/子进程跑 `trace+plan+apply` | 4 个训练进程各自在后台跑完整编译（不绑核、不广播） |
| **E6-Async-Rank0（训练内单卡兼职异步）** | 前台继续跑 `S=1024` 训练；仅 `Rank 0` 进程在后台兼职跑编译 | 仅由 4 个训练进程之一的 `Rank 0` 在后台线程/子进程执行 `trace+plan+apply`，完成后广播结果给 Rank 1–3 |
| **E6-Async-Sidecar（独立第 5 进程 + CPU 隔离）** | 前台 4 卡专心跑 `S=1024` 训练；**额外拉起第 5 个完全独立的后台规划进程** | 独立于 4 个训练进程之外的第 5 进程执行 `trace+plan+apply`，同时设置低优先级（`os.nice(10)`）与独立 CPU 亲和性掩码（`taskset`/绑核避开 4 个训练进程主核），完成后分发结果给 4 卡 |
| **E6-Async-Sidecar-Dyn（双向连续切换稳定性）** | 同 `E6-Async-Sidecar`，但跑双向连续轨迹：**`S=1024` (5 步) → `S=2048` (15 步) → `S=1024` (15 步)** | 复用同一个独立第 5 进程完成两次方向相反的异步重配置，分别记录两次切换的 `T_commit_pause`、`T_bg_total`、$\alpha_{\text{slowdown}}$ 与内存/显存驻留峰值（验证无泄漏与无后台积压） |

### 3.3 因变量与量化指标（严格口径）
1. **前台停顿时间 $T_{\text{commit\_pause}}$（`s`）**：
   - 定义：从前台训练因“执行切换”而暂停当前 step 提交开始，到完成状态切换（含 $T_{\text{migrate\_real}}$）、切换至新计算图并启动 `S=2048` 第 1 个 step 为止的墙钟时间（含 4 卡 `dist.barrier()`）。
2. **后台准备总耗时 $T_{\text{bg\_total}}$（`s`）**：
   - 定义：后台异步执行 `T_trace + T_plan + T_apply` 的总墙钟时间（以及若存在广播分发，单独记录 $T_{\text{bcast}}$）。
3. **前台训练拖慢比 $\alpha_{\text{slowdown}}$（`%`）**：
   - 定义：在后台编译运行期间，前台 `S=1024` 每个训练 step 的平均耗时 $t_{\text{step\_during\_bg}}$ 相对于无后台编译时纯净 `S=1024` 步均耗时 $t_{\text{step\_clean}}$ 的增幅：
     $$\alpha_{\text{slowdown}} = \frac{t_{\text{step\_during\_bg}} - t_{\text{step\_clean}}}{t_{\text{step\_clean}}} \times 100\%$$
4. **等效重叠率（Overlap Efficiency）**：
   - 对比 `E6-Async-*` 的 `T_commit_pause` 相对于 `E6-Base` 的 `T_reconfig` 的下降幅度，以及 `E6-Async-Sidecar` 相比 `E6-Async-Multi` 和 `E6-Async-Rank0` 对 $\alpha_{\text{slowdown}}$ 与 $T_{\text{bg\_total}}$ 的改善。
5. **数值与收敛一致性**：
   - 切换后在 `S=2048` 运行 `20` 步，对比 `E6-Async-*` 与 `E6-Base` 的第 1 步及第 20 步 Loss、20 步后参数相对 L2 误差（判定标准：与现有 `e3_nccl` 同等浮点底噪水平，相对 L2 误差 $\le 2 \times 10^{-3}$）。

### 3.4 明确达标与停止判定（Pass / Stop Criteria）
执行完 E5（含 `E5-2` 两档比例与 `E5-3` 全部 12 组 $n \to m$ 切换）与 E6 全部 5 组用例后，按以下客观标准直接给出 `PASS` / `PARTIAL` / `FAIL` 判定并停止任务：
- **E5 判定**：`E5-1`、`E5-2` 及 `E5-3`（12 组 $n \to m$ 中除如实标记 OOM 外的全部可行组合）均成功测出真实跨卡字节数与秒级耗时（非 `0 B` 假迁移、非磁盘读写），且切换后 `10` 步 Loss 误差 $\le 10^{-3}$，即判定 E5 完成。
- **E6 判定**：
  - 核心成功线：`E6-Async-Sidecar` 及 `E6-Async-Sidecar-Dyn` 两次切换的 $T_{\text{commit\_pause}} \le 5.0\text{ s}$（相较基线 `~34 s` 明显跨入秒级），且后台重叠期间前台拖慢 $\alpha_{\text{slowdown}} \le 15\%$，且切换后数值误差 $\le 2 \times 10^{-3}$。
  - 若 $T_{\text{commit\_pause}} > 5.0\text{ s}$ 或 $\alpha_{\text{slowdown}} > 15\%$，如实记录瓶颈阶段（例如 `apply` 中某步骤无法异步或 CPU 仍存在争抢），标记为 `PARTIAL` 并停止，**禁止自行发明未列出的实验去“凑达标”**。

---

## 4. 预期产出清单（全部产出必须可机器读取且路径明确）

实验结束后，必须在仓库 `experiment_results/` 目录下生成以下文件并汇总汇报：

1. **原始结构化数据（JSON）**：
   - `experiment_results/e5_online_migration.json`：包含 `E5-1`、`E5-2`（`25%` 与 `100%` 两档比例）、`E5-3`（全部 12 组 $n \to m$ 切换）的迁移字节数、参数/优化器分项迁移耗时、通信建连耗时、Loss 一致性误差。
   - `experiment_results/e6_async_overlap.json`：包含 `E6-Base`、`E6-Async-Multi`、`E6-Async-Rank0`、`E6-Async-Sidecar`、`E6-Async-Sidecar-Dyn` 的 `T_commit_pause`、`T_bg_total`、`T_bcast`、`t_step_clean`、`t_step_during_bg`、`alpha_slowdown`、逐步耗时序列（供画时间线轨迹图）、切换后稳态吞吐与数值一致性误差。
2. **执行日志**：
   - `experiment_results/e5_e6_run.log`：完整保留标准输出与报错（含精确时间戳与 Commit Hash）。
3. **可视化图表产出（保存至 `experiment_results/figures/`，严格遵循以下绘图规范）**：
   - **禁止使用内部代号**：图表的坐标轴标签、图例和标题中**严禁出现 `E5-1`、`E6-Async-Sidecar` 等内部实验编号或缩写黑话**，必须使用人类可直接读懂的语义化命名（例如 `"Sync Baseline (Stop-the-World)"`、`"Independent Sidecar (CPU-Isolated)"`、`"Weights Only"`、`"Weights + Optimizer States"`）。
   - **禁止把大量组合硬塞进单张柱状图横轴**：按下列指定的顶会标准图型绘制，每张图必须有清晰单位与图例：
     1. `fig5_migration_cost_breakdown.png`（**分组堆叠柱状图 + 比例趋势对比**）：展示 `25%` 局部重排 vs `100%` 全模型重排下，**全量重分布**与**增量差集优化**的迁移耗时对比，柱体按 `Model Weights` 与 `Optimizer States` 两段堆叠，柱顶标注实际迁移字节数（`MB/GB`）。
     2. `fig6_elastic_n_to_m_heatmap.png`（**`4×4` 二维矩阵热力图**，严禁画成 12 根柱子的柱状图）：纵轴为 `Source GPUs (n = 1..4)`，横轴为 `Target GPUs (m = 1..4)`，颜色深浅映射在线迁移总耗时（`s`），每个格子内直接标出耗时与迁移量（或 `OOM`），清晰区分左下角缩容区与右上角扩容区。
     3. `fig7_async_overlap_timeline.png`（**时间线步耗时轨迹图 + 双轨甘特图**）：横轴为 `Wall-Clock Time (s)`，主图折线对比 `Sync Baseline` 与 `Independent Sidecar` 在连续切换轨迹（`1024 → 2048 → 1024`）下的每步耗时（直观展现同步方案长达 34 秒的训练空白断崖 vs 异步方案的平滑衔接）；底部附两条水平甘特轨，分别标出 `Foreground GPU Training` 与 `Background Sidecar Compile` 的并行重叠区间。
     4. `fig8_async_pause_and_slowdown.png`（**堆叠柱状图 + 拖慢率折线/标注组合图**）：横轴仅放 4 个语义清晰的策略名（`Sync Baseline`、`Async (4-Proc)`、`Async (Rank-0)`、`Async (Sidecar + CPU Isolation)`），左轴堆叠柱拆解 `Foreground Pause (s)`（`Compile Residual` + `State Migration` + `Handoff/Barrier`），右轴或顶部标注对应方案的 `Foreground Step Slowdown (%)`（后台运行期间前台被拖慢的比例）。
4. **量化汇总报告**：
   - 在最终回复中输出两张 Markdown 对比表（分别对应 E5 和 E6 的全部量化指标），逐项给出明确的 `PASS / PARTIAL / FAIL` 判定及真实瓶颈拆解，不得使用“不代表”、“尚不能说明”等模棱两可的推诿性总结。
