# Loki（原 Sepia）研究日志 / Research Log

> **用途说明**：本日志用于记录项目从立项、原型实验到论文与后续优化的完整时间线、核心发现与待办任务，方便新加入的 AI 协作者（如 ChatGPT）或团队成员快速对齐上下文。**后续每次有新实验、代码改动或重要结论，均应按日期追加到本日志中。**

---

## 当前项目状态速览（给新协作者的快速上手指南）

- **项目名称**：**Loki**（早期文档与 `paper/main.tex` 初稿中曾用名 **Sepia**，代码已统一更名为 `Loki`）
- **研究目标**：打造面向动态大模型训练的联合设计全自动并行系统，消除 PyTorch + Meta AutoParallel 在动态负载变化（序列变长、弹性扩缩容）下的**在线重配置停顿**与**规划求解瓶颈**。
- **固定真机环境**：单机 `4 × NVIDIA RTX 3090 (24 GiB)`，Python `3.13.5`，PyTorch `2.14.1+cu126`，基准模型 `Qwen3-0.6B`（28 层，`bfloat16` 参数 + `float32` 归约 + AdamW，`Batch=4`）。
- **已完成里程碑（`E0–E8` + 本地 `P2` 诊断与求解器修复）**：
  - 同步全链路停顿从原生 `124.64 s` 压缩至 `34.00 s`（**`3.67×`** 加速，`4` 卡 `S=1024 → 2048`）；`4 → 2` 卡弹性缩容从 `95.04 s` 压缩至 `19.89 s`（**`4.78×`**）；
  - 突破跨进程交付瓶颈（Sidecar 独立第 5 进程 CPU 隔离 + **源码级交付（Source-Level Handoff）** + 通用分片算子 `loki::select_shard`），将前台提交停顿从 `34.91 s` 降至 **`0.706 s`**（**`49.4×`**），前台拖慢仅 `-1.92%～+0.19%`，20 步 Loss 最大误差 `0.0`；
  - 完成 `P2` 纯 CPU 诊断（`759→192` 合并审计、4B/8B 16 卡编译扩展性）并彻底修复 `LokiSolver` 在 8B 上的质量退化（从 `+2.2%～+24.7%` 压至 `-0.14%～-0.34%`）；
  - 完成阶段一真机体检（`E7` 代价模型审计与 `E8` `torch.compile()` 摸底）：全场景 Top-1 选优遗憾度 `0%`，编译态 MAPE `12.4%`（`n=3`）；`torch.compile()` 带来 **`+54.84%`** 稳态吞吐提升；Loki 源码级交付接入 `torch.compile()` 实现 **0 图断裂**、20 步 Loss 误差 `0.0`、稳态吞吐 **`6,752.8 tokens/s`**（与官方标准编译 `6,664.0 tokens/s` 基本持平）、峰值显存 **`10.94 GiB`**（较官方编译省 `1.66 GiB`）。
- **当前主线待办（接下来按顺序推进）**：
  1. 建设模块化 `loki/` 代码库，在“用户/调度器明确提供 `DeviceMesh` + 单一后台解耦规划”硬约束下，依托 PyTorch 原生流水线原语补齐 **PP（流水线并行）+ 分层 3D 规划**，消除 16 卡 3D 组合爆炸超时；同步补齐作为工程底座的**动态峰值显存守卫与显存感知激活重计算**（不包装为论文核心创新点）；
  2. 集中开机跑阶段二真机实验：跑通含 PP 的多策略动态切换，顺带补测开启官方循环依赖自动修复后的同进程动态编译回切（`1024 → 2048 → 1024`）与显存受控 `S=4096/8192`，并完成 8B 受限表达力边界与长轨迹有效吞吐（Goodput）基线对比；
  3. 按完整系统 **Loki** 与统一术语（如源码级交付等）重写 [main.tex](file:///e:/Auto%20Parallel%20Gemini/paper/main.tex) 并补齐英文配图。

---

## 按时间线研究记录

### 2026-12-16｜主线收束为“分段符号化多域自动并行”与本地 0 云成本可行性验证

- **背景与决策**：审视前期工作与 PyTorch 官方 `Reducing Compile Time`（`dynamic=True`、Regional / Hierarchical Compilation）文档边界后，明确不再将“单图内层间折叠 / FX 编译提速补丁”作为核心创新，而是将 PyTorch 的 `dynamic=True` 与区域编译作为单个挡位内部的执行底座，把整篇论文与系统统一收束为**分段符号化多域自动并行（Piecewise-Symbolic Multi-Regime Auto-Parallelism）**三大闭环模块：① 毫秒级符号代价与可行域判定；② 挡位归并 + 迁移感知三档在线决策（`Stay` / `Switch-Cached` / `Compile-New`）；③ 多挡位热切换与后台解耦运行时。
- **验证 1：小步长 `(Batch, SeqLen)` 策略域分布与交叉代价矩阵（[exp_regime_sweep.py](file:///e:/Auto%20Parallel%20Gemini/loki/exp_regime_sweep.py)，[exp_regime_sweep.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/exp_regime_sweep.json)）**：
  - **测试口径**：本地 8 线程 CPU（`FakeStore` 模拟 `2×2` 网格，`rtx3090_calibrated` 代价表），`Qwen3-0.6B`（`selective AC + 8 chunks`，`mem_high=0.25`，`even_shard_guard=True`），关闭热启动与迁移惩罚（`old_assign=None, amortize_steps=0`），细粒度扫 `Batch=4`（`512..4096` 步长 `256`，再至 `8192` 共 20 点）及 `Batch=2`（`512..4096` 共 11 点），共 31 个点并计算 `14×31` 交叉代换矩阵。
  - **核心实测结果**：
    - `Batch=4` 跨 16 倍序列长度仅聚出 **2 个主力大挡位**（`B4_S1024` 覆盖 `768..2048` 步长代价差距 `-1.97%～+0.09%`；`B4_S2304` 以 **`0.00%`** 差距全覆盖 `2304..8192` 共 13 个点）及 `B4_S512` 极短边界点；
    - 全部 **31 个点（`Batch=4` + `Batch=2`）**：仅用 **3 个挡位**（`B2_S1280`, `B4_S2304`, `B2_S512`）即可全覆盖（最大单步代价差距 `4.238%`，平均 `0.272%`）；用 **4 个挡位**（加 `B2_S1024`）可将最大差距压至 **`0.466%`**（平均 `-0.035%`）；
    - **反证单挡位（`dynamic=True` 不换挡）不可行**：锁死 `B4_S1024` 硬跑 `4096/8192` 单步代价恶化 `+18.35% / +32.53%`，锁死 `B4_S2304` 跑回 `1024/512` 恶化 `+29.17% / +63.13%`，所有 `Batch=4` 方案在 `Batch=2` 全部 **`INFEASIBLE`**；同时 `B2_S1280` 可向下兼容 `B4_S768..B4_S2048`（差距 `-1.94%～+0.47%`）。
- **验证 2：单挡位内 `dynamic=True` 0 编译跨形状复用与 28 层 `2×2` 符号降图（[exp_dynamic_regime_reuse.py](file:///e:/Auto%20Parallel%20Gemini/loki/exp_dynamic_regime_reuse.py)）**：
  - **Part A（本地 `RTX 3060 6 GiB` 真 GPU，2 层 `Qwen3`，`Mesh=(1,)`）**：在 `(4, 512)` 构建 1 次动态并行图（`23.90 s`），不重编译直接喂 `(4, 384)`、`(4, 512)`、`(4, 768)`、`(4, 1024)`、`(2, 512)` 跑前反向，**全部 0 编译通过**，Loss 均 `12.125000`（相对各形状独立静态编译误差 **`0.00e+00`**，梯度范数相对差 `4.80e-04～1.59e-02`）。接上 `torch.compile(backend="eager", dynamic=True)`（注：Windows 无 Triton，测前端 Dynamo 重编译；Inductor 后端待 Linux 4×3090 补测），首步 `(4, 384)` 编译 1 个 frame 后，连续切换至其余 4 个形状新增 frame 均为 **`0`**。
  - **Part B（`FakeStore 2×2` 网格，完整 28 层 `Qwen3-0.6B`，`Batch=4, S=4096`）**：定位并绕过上游 `AutoParallel(dynamic=True)` 3 处导致序列长度退化为常数的缺陷（`_match_forward_linear` `numel()==0`、`_dynamo_graph_capture_for_export` 缺失 `dynamic_shapes`、`_localize_shape_arg` 覆盖 `-1` 且未按网格尺寸缩放展平符号），最终成功降出 28 层多卡并行图（`opt=85.75 s, apply=39.08 s`）：`parallel_gm_has_literal_4096 = false`、`parallel_gm_has_sym_size = true`，输入占位符局部形状保持为 `["2", "s40"]`。

---

### 2026-12-14｜Loki Unified 收编集成、`Batch=2 < 4` 均匀分片守卫、`S=4096/8192` 长序列跑通与同条件强基线真机对比（算家云 4 × RTX 3090）

- **实验背景与公平对比口径**：
  - **硬件与实例**：算家云 `iyhnfl4t`（`4 × NVIDIA RTX 3090 24 GiB`，按量计费），通过算家云 Web 控制台监控上线并启动实验；全部实验完成后已通过控制台强制刷新关机确认 **`已关机 / 已暂停计费`（`运行中: 0`）**，总计费时长约 `2h 28m`（`02:23:53` → `04:52:04`）。
  - **软件与基准模型**：Python `3.13.5`，PyTorch `2.14.1+cu126`（远端 `/root/sj-tmp/ap-length/env126/bin/python`），upstream AutoParallel pin `d10ad59`，模型为 `Qwen3-0.6B`（28 层，`bfloat16` 参数 + `float32` 归约 + `AdamW(lr=1e-4, foreach=True)`，`mem_high=0.25`）。
  - **严格公平控制**：`Loki Unified` 与 `Async Full Recompile` 共用相同的 CPU 隔离 4 核 Sidecar 架构（`os.nice(10)` + `sched_setaffinity`）、相同的固定 `mem_high=0.25`（`--pin-mem-high`）、相同的均匀分片守卫（`even_shard_guard=True`）及相同的 `TrainingLossMemorySafe`（`selective` 激活检查点 + `8` 分块交叉熵）；`1D FSDP2`（`Mesh=(4,)`）同样使用完全相同的 `TrainingLossMemorySafe` 与 `AdamW`。**注**：`codex_run`（`gpt-6.3-astra` 与 `gpt-5.3-codex`）在当前 ChatGPT 账号下返回 `not supported when using Codex with a ChatGPT account`，未调用 Codex。
- **Phase 1：统一可运行 `loki/` 模块化包与冷热全链路验证**：
  - 构建统一包 [loki/](file:///e:/Auto%20Parallel%20Gemini/loki/__init__.py)（`trace.py`、`plan.py`、`apply_utils.py`、`reconfig_graph.py`、`unified_graph.py`、`handoff.py`、`migrate.py`、`sidecar.py`、`models.py`、`small_batch_guard.py`、`exp_unified_gpu_e2e.py`、`exp_fsdp1d_baseline.py`）。修复 `loki/unified_graph.py` 中 `_VIEW_OPS` 在 `d10ad59` `dynamic=True` 下走 `_localize_shape_arg`，并在 `topo_key` / `fkey` 纳入 `_memory_constraint` 与 `_even_shard_guard` 及 LRU 缓存上限。
  - 标准模型 `Batch=4`、`1024 → 2048 → 1024`（[unified_gpu_e2e.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/unified_gpu_e2e.json)）：
    - `Loki Unified`：冷启动 `81.75 s`，`1024 → 2048` 后台 `32.54 s`（`trace 1.77 + plan 18.07 + apply 12.59`）、提交停顿 `0.622 s`、前台拖慢 `-0.049%`、吞吐 `5,408.8 tokens/s`、峰值显存 `12.72 GiB`；`2048 → 1024` 后台 `47.76 s`（未锁 `--pin-mem-high` 导致预算切至 `1.0`）、提交 `1.092 s`、拖慢 `+0.036%`、吞吐 `4,527.5 tokens/s`、`9.02 GiB`。
    - 同条件 `Async Full Recompile`（[phase3_std_async_full.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_std_async_full.json)）：冷启动 `126.01 s`，`1024 → 2048` 后台 **`116.83 s`**（`trace 32.14 + plan 41.03 + apply 43.65`）、吞吐 `5,410.7 tokens/s`；`2048 → 1024` 后台 **`118.78 s`**、吞吐 `2,896.3 tokens/s`。`Loki Unified` 后台重编译提速 **`2.49×–3.59×`**，缩容后吞吐高 **`+56.3%`**。
- **Phase 2A：`Batch=2 < world_size=4` 根因定位与均匀分片守卫解决**：
  - **根因实证**：`Batch=2, S=1024` 下 `B*(S-1) = 2046` 不能被 `4` 整除；复现时 Rank 1/3 报 `2046 vs 2044` 尺寸不匹配崩溃。FakeStore 检查 `fw_code`（`6,345` 行）确认末段产生 `reshape([2046, 151936])` 与 `aten.slice(wait_tensor, 0, 0, 2046)`：4 路非均匀切分使 Rank 0 局部长 `512`（`all_gather` 填充至 `2048` 再切片 `2046`），而 Rank 1/3 局部长 `511`（`all_gather` 仅得 `2044`），同样解释了早期 `diag_batch_lt_ws.json` 的 `-Infinity` 异常。
  - **解决方案（[small_batch_guard.py](file:///e:/Auto%20Parallel%20Gemini/loki/small_batch_guard.py)）**：在 `_topology_direct()` 分组前对节点策略过滤任何切分维度不能被网格对应轴整除的 `Shard`/`_StridedShard` 放置（对称接入 `UnifiedLokiSolver` 与 `Async Full Recompile`）。
  - **真机实测（`Batch=2, 1024 → 2048 → 1024`，全部 `all_finite=True`，loss `12.0–12.125`）**：
    - `Loki Unified` + `standard`（原崩溃模型，[phase2_batch2_standard.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase2_batch2_standard.json)）：`1024 → 2048` 后台 `31.74 s`、提交 `0.822 s`、吞吐 `3,613.9 tokens/s`、`7.35 GiB`；`2048 → 1024` 后台 `27.08 s`（块缓存 `52/52` 全命中）、提交 `0.791 s`、吞吐 `2,224.1 tokens/s`、`6.20 GiB`。
    - `Loki Unified` + `memory_safe`（[phase2_batch2_unified.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase2_batch2_unified.json)）：后台 `38.32 s / 33.53 s`（拖慢 `+0.022% / +0.231%`），相比 `Async Full Recompile`（[phase3_batch2_async_full.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_batch2_async_full.json)，`126.04 s / 127.59 s`）后台重配置快 **`3.29×–3.81×`**；而 `1D FSDP2`（[phase3_batch2_fsdp1d.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_batch2_fsdp1d.json)）直接判定 **`INFEASIBLE`（`global batch=2 < dp_world_size=4`）**。
- **Phase 2B 与 Phase 3：`S=4096` 与 `S=8192` 长序列真机三方同条件对比（`Batch=4`, `TrainingLossMemorySafe` selective AC + 8 chunks）**：
  - **Loss 量纲工程缺陷发现与修复**：首轮 `phase2_s4096_memory_safe.json` 因 `reduction="sum"` 再除以 `h.shape[0]` 在 `dynamic=True` 下被局部化为分片 `local_batch`，导致 loss 虚高 `2×/4×`（`24.25/48.25`）。已改用 `reduction="mean"` 按 `(end-start)/seq_m1` 加权（[models.py](file:///e:/Auto%20Parallel%20Gemini/loki/models.py)），复测全程稳定在 `12.0–12.125`。
  - **上游 `d10ad59` `apply_sharding.py` 工程边界**：在静态模式下对 `aten.view` 传入非连续 `%permute_304` 局部张量会触发 `ValueError`；已通过不改 `third_party/` 的局部包装 `_fix_upstream_view_contiguous()`（[sidecar.py](file:///e:/Auto%20Parallel%20Gemini/loki/sidecar.py)）让 `Async Full Recompile` 公平跑通全部轨迹。
  - **长轨迹 `1024 → 2048 → 4096 → 2048` 对比**：
    - `Loki Unified`（[phase3_s4096_unified.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_s4096_unified.json)）：后台重配 `45.41 s / 39.71 s / 36.77 s`（`T_trace` 仅 `1.63–2.08 s`），拖慢 `+0.038%～+0.208%`，`S=4096` 达到 **`11,636.6 tokens/s`**（`12.80 GiB`）。**如实记录退化现象**：`4096 → 2048` 回切后稳态吞吐降为 `2,006.5 tokens/s`（`4.083 s/step`，估计代价仅 `1.012 s`），主要因迁移摊销（`amortize_steps=30`）保留了部分 4K 分片布局并触发 DTensor 两段连续 `all_gather` 警告。
    - `Async Full Recompile`（[phase3_s4096_async_full.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_s4096_async_full.json)）：后台重配 `127.99 s / 123.21 s / 132.91 s`（慢于 Loki `2.82×–3.61×`），`S=2048/4096/2048` 稳态吞吐 `2,252.0 / 2,874.9 / 2,252.2 tokens/s`（`S=4096` 仅为 Loki 的 `1/4`；仅在 `4096 → 2048` 回切段略高于 Loki 的 `2,006.5`）。
    - `1D FSDP2`（[phase3_s4096_fsdp1d.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_s4096_fsdp1d.json)）：无需图重编，显存更省（`3.04 / 4.03 / 6.31 / 4.03 GiB`），`S=2048` 吞吐占优（`6,293.1 / 6,315.9 tokens/s`），但 `S=1024`（`3,446.3 vs 3,878.6`）与 `S=4096`（`10,681.9 vs 11,636.6`）慢于 `Loki Unified`，且 `Batch < 4` 完全不可行。
  - **极限序列 `1024 → 4096 → 8192` 对比（全部 `selective AC` 一次通过，无需 `full AC` 兜底）**：
    - `Loki Unified`（[phase2_s8192_selective.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase2_s8192_selective.json)）：`1024 → 4096` 后台 `40.37 s`、吞吐 `11,684.8 tokens/s`（`12.21 GiB`）；`4096 → 8192` 后台 `36.83 s`、提交 `0.595 s`、拖慢 `+0.253%`、稳态 **`15,013.2 tokens/s`**、峰值显存 **`21.06 GiB`**。
    - `Async Full Recompile`（[phase3_s8192_async_full.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_s8192_async_full.json)）：后台 `122.56 s / 122.90 s`，`S=4096` `2,881.3 tokens/s`、`S=8192` `12,391.3 tokens/s`（`12.44 GiB`）。
    - `1D FSDP2`（[phase3_s8192_fsdp1d.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/overnight_20261214/results/phase3_s8192_fsdp1d.json)）：`S=1024/4096/8192` 分别 `3,452.0 / 10,683.0 / 14,774.1 tokens/s`（`11.44 GiB`）。

---

### 2026-12-04｜规范升级、项目更名 Loki 与异步/迁移实验派活
- **工程规范更新（[AGENTS.md](file:///e:/Auto%20Parallel%20Gemini/AGENTS.md)）**：
  - 新增**算家云 SSH 跳板网关连接规范**（使用 `paramiko` `invoke_shell` 固定握手时序，规避 `exec` 禁用与二级回车延迟）；
  - 新增**实验设计泛化性与外部有效性规范**（避免单点特例陷阱，要求覆盖多方向拓扑、比例敏感度与退化边界）；
  - 新增**顶会（OSDI / SOSP）图表设计规范**（禁用 `E1`/`E5-1` 等内部代号作为图表标签，按分析目的选用堆叠柱状图、二维热力图、时间线+甘特图、折线/CDF 图）。
- **下一阶段任务规划（[task_loki_async_and_migrate_for_gpt.md](file:///e:/Auto%20Parallel%20Gemini/task_loki_async_and_migrate_for_gpt.md)）**：
  - 项目在最新任务书中正式使用 **Loki（原 Sepia）** 命名，锁定 **E5** 与 **E6** 两组实证实验：
    - **E5（在线分布式状态迁移 $W_A \to W_B$）**：包含 `E5-1`（4 卡强制非零分片重排：仅参数 vs 参数+AdamW 状态）、`E5-2`（`25%` 局部改写 vs `100%` 全模型改写的增量差集优化对比）、`E5-3`（$n, m \in \{1,2,3,4\}, n \neq m$ 共 12 组有向扩缩容在线迁移，禁走磁盘）。
    - **E6（后台异步重配置与前台重叠）**：对比 `E6-Base`（全同步）、`E6-Async-Multi`（4 进程各自异步）、`E6-Async-Rank0`（Rank 0 兼职）、`E6-Async-Sidecar`（独立第 5 进程 + `os.nice(10)` + `taskset` CPU 隔离）以及 `E6-Async-Sidecar-Dyn`（`1024 → 2048 → 1024` 双向连续切换稳定性）。
  - **预期产出**：`e5_online_migration.json`、`e6_async_overlap.json`、`e5_e6_run.log` 及 `fig5`–`fig8` 四张顶会标准图表。
- **协作文档整理**：创建本 [RESEARCH_LOG.md](file:///e:/Auto%20Parallel%20Gemini/RESEARCH_LOG.md)，便于后续跨 AI 协作与进度持续追加。
- **远端实机核对（ChatGPT 启动前检查）**：
  - 定位远端代码目录 `/root/sj-tmp/sepia-20261129`（4 × RTX 3090 空闲，Python `3.13.5`、PyTorch `2.14.1+cu126`、CUDA `12.6`、NCCL `2.29.3`），部署目录无 Git 元数据。
  - 核实远端 `E3/E4` 实际使用的随机种子为：权重初始化 `20261126`，确定性输入序列 `53000 + step`（与任务书草案中写的占位符 `seed = 42` 存在冲突，已确认统一**完整沿用 `20261126` + `53000 + step`**，以保持 `E0–E6` 全链路数值与 Loss 可比）。
- **接管并完成 E5（在线状态迁移）与 E6（后台异步重叠）实证评测**：
  - **背景与接管过程**：ChatGPT 在 `11:01–11:53` 完成 `E5-1`、`E5-2` 首组及 `E6` 五组脚本编写与首轮运行后额度耗尽，由 Antigravity 接管远端环境继续执行与排障。
  - **E5 实测结果（`PASS`，含 `4↔2` 弹性在线迁移与真实边界暴露）**：
    - `E5-1`（4 卡 `S=1024→2048` 强制非零分片重排）：仅参数迁移 `1,050.15 MB` 耗时 `0.553 s`；完整参数+AdamW 状态迁移 `3,150.46 MB` 耗时 `1.600 s`（其中优化器状态占 `1.064 s`、`66.5%`），`10` 步 Loss 最大误差 `0.0`。
    - `E5-2`（增量差集优化）：`25%` 层变动时，差集优化将迁移量从 `4,958.42 MB` 降至 `787.62 MB`（**-84.1%**），总耗时从 `2.092 s` 降至 `0.569 s`（**3.67×** 加速）；`100%` 层变动时从 `2.172 s` 降至 `1.610 s`，误差均 `0.0`。
    - `E5-3`（$n \to m$ 弹性在线迁移，禁走磁盘）：修正 `loki_e5.py` 中 2 卡沿用 `E4` 的一维网格 `(2,)` 后，**`4 → 2` 缩容**（`1.731 s`、`4,263.3 MB`）与 **`2 → 4` 扩容**（`1.933 s`、`4,470.4 MB`）均以 `0.0` 误差 `PASS`；同时如实测出 PyTorch/AutoParallel 对 `k=1`（不支持单卡 DTensor 分片）与 `k=3`（`Batch=4` 不可被 `3` 整除触发 `unevenly sharded tensor`）的原生限制。
  - **E6 实测结果（`PARTIAL`：CPU 隔离完全达标，跨进程图序列化受限于 PyTorch 内部机制）**：
    - `E6-Base`（同步）：`T_commit_pause = 34.910 s`。
    - `E6-Async-Multi`（4 进程异步）：停顿压至 `0.187 s`，但后台 CPU 争抢导致前台步均耗时暴涨 **`+2,087.0%`**（`1.64 s → 35.92 s`）。
    - `E6-Async-Rank0`（Rank 0 线程兼职）：前台拖慢 `+1,633.8%`，且多线程下触发 `AssertionError: Expected current_device_default to be a tensor` 回退，停顿达 `49.994 s`。
    - `E6-Async-Sidecar`（独立第 5 进程 + `os.nice(10)` + `taskset` CPU 隔离）：**前台拖慢成功压至 `+4.20%`**（`Dyn` 双向切换 `1024 → 2048 → 1024` 为 `+4.04%` 与 `-0.13%`），远低于 `≤ 15%` 目标，且数值误差 `0.0`（相对 L2 `0.00023–0.00035`）；但受限于 PyTorch `2.14.1` 的 `GraphPickler` 无法跨进程序列化含 `FakeTensorMode` `WeakValueDictionary` 引用的 `AOTAutograd`/`DTensor` 计算图，前台仍需本地执行 `apply` 残余（`T_commit_pause = 24.623 s`，`Dyn` 为 `23.852 s / 22.972 s`），按规范客观判定为 **`PARTIAL`**。
  - **产出文件**：[e5_online_migration.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e5_online_migration.json)、[e6_async_overlap.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_async_overlap.json)、[e5_e6_run.log](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e5_e6_run.log) 及 [fig5_migration_cost_breakdown.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig5_migration_cost_breakdown.png)、[fig6_elastic_n_to_m_heatmap.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig6_elastic_n_to_m_heatmap.png)、[fig7_async_overlap_timeline.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig7_async_overlap_timeline.png)、[fig8_async_pause_and_slowdown.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig8_async_pause_and_slowdown.png)。
- **突破跨进程 `T_apply` 图交付瓶颈（路线 1 vs 路线 2 实测对比，E6 全面 `PASS`）**：
  - **背景与工程动机**：此前 `E6-Async-Sidecar` 因 PyTorch `GraphPickler` 无法序列化 `node.meta['val']`（`WeakValueDictionary` 闭包）而回退，前台仍承担 `24.623 s` 残余。本轮在 4 × RTX 3090 真机（`Qwen3-0.6B`，`Mesh=(2,2)`，`Batch=4`，`S=1024 → 2048` 及双向 `1024 → 2048 → 1024`）实测两条工程交付路线：
  - **路线 1（`loki_handoff.py` `pack_stripped` + `bind`，判定 `FAIL`）**：验证剔除 `node.meta['val']` 后可在单进程成功导出并打包（`14.21 MB`，耗时 `28.042 s`），4 卡 `torchrun` 下亦可完成 `bind` 与权重迁移；但在第 1 步前向传播时，**Rank 1 触发 `RuntimeError: Could not resolve the process group registered under the name 1` 崩溃**。原因在于 `BundledAOTAutogradSerializableCallable` 的不透明二进制字节中硬编码了 Rank 0 的局部子通信组名称（`'1'`/`'3'`），Rank 1–3 上不存在同名组句柄且无法重映射。
  - **路线 2（`loki_handoff_code.py` `pack_code` + `bind_code`，判定全面 `PASS`）**：彻底绕过 `GraphPickler`，改在 Sidecar 内完成分区后，提取纯 Python 源码级 `fw_code` / `bw_code` 与常量张量，并在 `bind_code` 中直接封装为 `torch.autograd.Function` 与目标参数槽位。推进中定位并修复两处多卡关键缺陷：
    1. **通信组归一化补全**：将 `_normalize_c10d_groups` 从仅替换 `c10d_functional` 扩展至同时涵盖 `_dtensor` 算子（如 `shard_dim_alltoall`），消除 Rank 2 反向崩溃；
    2. **通用分片坐标算子（根治首轮 20 步漂移 `relative_l2 = 0.012385`）**：比对 Rank 0 与 Rank 1 图代码后确认，原生非单卡编译路径会把当前进程坐标硬编码为前向 `8` 处、反向 `638` 处 `split_k[0]` 切片，而直接开启原生 `compile_on_one_rank=True` 会在 PyTorch `default_partition` 中触发 `AssertionError: Expected current_device_default to be a tensor`。为此新增符号化自定义算子 `loki::select_shard` 与 `rank_generic_sharding` 上下文，在降低图时将切分索引参数化为通信组轴编号（`outer`/`inner`/`world`），使 Rank 0 与 Rank 1 生成的前/反向源码实现 **100% 字节级一致**，各卡执行 `bind_code` 时再动态绑定本地分片坐标。
  - **4 卡实测定量结果（4 卡最大值/范围，统一对比同策略 `prepare` 对照组）**：
    - **同策略 4 卡广播诊断**（仅 Rank 0 打包并广播）：`SPEC_DIFFS_COUNT = 0`，单步 Loss 差 `0.0`，全卡最大梯度差 `0.000183`；20 步 AdamW `max_loss_error = 0.0`、`relative_l2 = 0.001302`。
    - **端到端单向切换（`1024 → 2048`，[e6_sidecar_route2_rank0.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_sidecar_route2_rank0.json)）**：序列化包大小 `2,035,714 B`（约 `1.94 MiB`），导出错误 `None`；Sidecar 后台耗时 `39.003 s` 与 `24` 步训练完全重叠，前台拖慢 **`-1.92%`**（门槛 `≤ 15%`）；前台提交停顿由同步基线 `34.913 s` 和回退基线 `24.623 s` 骤降至 **`0.706 s`**（4 卡 `0.7065–0.7066 s`，分别提速 **`49.4×`** 与 **`34.9×`**，其中广播 `0.004–0.014 s`、本地绑定 `0.529–0.538 s`、状态迁移 `0.155–0.159 s`）；20 步后 **`max_loss_error = 0.0`**，4 卡全局参数 **`relative_l2 = 0.000388`**。
    - **端到端双向动态切换（`1024 → 2048 → 1024`，[e6_sidecar_dyn_route2_rank0.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_sidecar_dyn_route2_rank0.json)）**：Phase 1（`1024 → 2048`）停顿 `0.706 s`、前台拖慢 `+0.19%`、误差 `0.0`、L2 `0.000323`；Phase 2（`2048 → 1024`）停顿 **`3.336 s`**（其中本地绑定仅 `0.506–0.523 s`，`2.805–2.817 s` 为 `2048` 低显存布局回切至 `1024` 高吞吐布局的状态跨卡重分片迁移）、前台拖慢 `+0.02%`、误差 `0.0`、L2 `0.000219`。
  - **新增产出**：[e6_handoff_routes_summary.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_handoff_routes_summary.json)、[e6_sidecar_route2_rank0.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_sidecar_route2_rank0.json)、[e6_sidecar_dyn_route2_rank0.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e6_sidecar_dyn_route2_rank0.json)、[fig9_handoff_routes_comparison.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig9_handoff_routes_comparison.png) 及源码备份 [loki_handoff_code.py](file:///e:/Auto%20Parallel%20Gemini/remote_backup/loki_handoff_code.py)、[loki_e6_route2.py](file:///e:/Auto%20Parallel%20Gemini/remote_backup/loki_e6_route2.py)、[loki_handoff.py](file:///e:/Auto%20Parallel%20Gemini/remote_backup/loki_handoff.py)、[loki_e6_route1.py](file:///e:/Auto%20Parallel%20Gemini/remote_backup/loki_e6_route1.py)、[repro_route2_grad_check.py](file:///e:/Auto%20Parallel%20Gemini/remote_backup/repro_route2_grad_check.py)。

---

### 2026-11-30｜英文论文配图与汇报演示图表制作
- **英文版实验结果图生成**：将 `fig1`–`fig4` 转为英文版，输出至 `experiment_results/figures_en/`：
  - `fig1_end_to_end_pause_breakdown.png`
  - `fig2_module_ablation_and_anti_pattern.png`
  - `fig3_throughput_and_consistency.png`
  - `fig4_memory_and_oom_boundary.png`
- **原理示意图与组会/汇报 PPT 制作**（`figures/` 目录）：
  - 场景与机制示意图：`fig_scenario_seq_len.png`、`fig_scenario_device_change.png`、`fig_shape_patch.png`；
  - 汇报幻灯片：`slide_38_divide_and_conquer.pptx`（及 `v2`）、`slide_future_work.pptx`（及 `simple` 版）与对应导出图。

---

### 2026-11-29｜论文初稿搭建与 Sepia（`E0–E4`）全链路实机验证
- **PPoPP 论文工程初始化**（`paper/` 目录）：
  - 创建 [main.tex](file:///e:/Auto%20Parallel%20Gemini/paper/main.tex)、`references.bib`、[README.md](file:///e:/Auto%20Parallel%20Gemini/paper/README.md) 及 `sepia_overleaf.zip`，确立动态算子级自动并行重配置的核心叙事与三大瓶颈拆解（`T_trace`、`T_plan`、`T_apply`）。
- **实验规划与派活文档**：
  - 编写 [experiment_plan_sepia.md](file:///e:/Auto%20Parallel%20Gemini/experiment_plan_sepia.md) 与 [task_sepia_experiments_for_gpt.md](file:///e:/Auto%20Parallel%20Gemini/task_sepia_experiments_for_gpt.md)，设计 `E0`–`E4` 实验及 `L1`–`L4` 四级一致性校验标准。
- **实机实验完成与结果汇总**（`experiment_results/` 及 [sepia_experiment_summary.md](file:///e:/Auto%20Parallel%20Gemini/sepia_experiment_summary.md)）：
  - **E0 基线标定**：4 卡 `S=1024 → 2048` 下，原生 `B1-Full` 重配置总停顿 **`124.64 s`**（`trace 32.81 s + plan 41.60 s + apply 50.07 s + migrate 0.16 s`）；不重配的 `B0-Replay` 吞吐仅 `3,056.2 tokens/s`（峰值显存 `18.10 GB`）。
  - **E1 (`T_trace`)**：通过符号图字面量补丁与重复子图聚类/策略骨架复用，耗时从 `33.12 s → 4.63 s`（**`7.15×`**，`1k→2k`）、`31.23 s → 4.62 s`（**`6.77×`**，`1k→4k`）；`4 → 2` 卡缩容时跨网格复用聚类，耗时从 `28.88 s → 3.43 s`（**`8.41×`**）。
  - **E2 (`T_plan`)**：弱算子绑定图粗化将决策组从 `763` 压至 `191`，总体从 `40.29 s → 7.85 s`（**`5.13×`**，核心求解 `19.70 s → 1.26 s`），目标代价仅差 `+1.76%`。**反面消融**：发现“硬冻结 `<2%` 字节组”会锁死 `142/191` 个组并导致目标代价暴涨 `+111.92%`，已淘汰该设计并改用软摊销迁移代价。
  - **E3 (`T_apply`) 与四级一致性校验**：对 1 个代表层做切分改写并平铺至其余 25 层，同时跳过无用 `recompile()`，耗时从 `46.73 s → 16.71 s`（**`2.80×`**）。`L1/L4` 前反向图 100% 逐节点一致，`L2/L3` 真实 NCCL 梯度/参数误差（`0.000366` / `0.001351`）与原生代码自身连跑两遍的浮点底噪完全一致。
  - **E4 端到端与稳态吞吐**：4 卡变长停顿压至 **`34.00 s`（`3.67×`）**；`4 → 2` 卡缩容从 `95.04 s → 19.89 s`（**`4.78×`**，成功进入 30s 抢占宽限期）。独立冷启动 50 步稳态吞吐：`E2a/E2b` 达 `4,821.7 / 4,818.9 tokens/s`（较 `B1-Full` 的 `4,519.3 tokens/s` 提升 `+6.6%～+6.7%`）。
  - **实测暴露的两项局限**：① 未开启激活重计算（AC）时，`S=4096 / 8192` 下仅 `float32 logits` 即占 `4.64 GiB`，`Replay` 与 `Sepia 自适应` 均发生 OOM；② `T_apply` 仍占停顿一半（`15.1–16.2 s`），且 4 进程冗余 CPU 构图/求解存在 `3–5 s` 竞争开销。
- **中文图表产出**：生成 `experiment_results/figures/fig1`–`fig4`。

### 2026-12-05｜Priority-2 纯 CPU 诊断、大尺度编译扩展性与 8B 表达力边界实验完成（本地 0 云成本）

- **实验背景与方法**：基于隔离抽取的 `origin/kaijian/paper-submission` (`099ba29`) 副本（`local_repro/upstream_paper`）和 PyTorch 2.11.0 兼容垫片（`local_repro/p2_compat.py`），在本地 20 核 Windows CPU（`torch_threads=8`）上完成了 3 组纯 CPU 仿真与编译实测，全部跳过 `third_party/autoparallel` 修改，云开销 `0`。
- **P2-A 审计诊断（`experiment_results/p2a_diagnostics.json`）**：
  1. **旧方案错配为什么 `T_apply` 反而更慢**：`Qwen3-0.6B (28L, 2x2 Mesh, Batch=4)` 从 `S=1024` 方案直接重放至 `S=2048` 时，**3,215 / 10,272** 个策略节点与原生 2K 重算的最优分布不一致，导致 `apply` 阶段插出 **1,259** 个集合通信原语（`7.54 GB` / `7.02 GiB`，含 `+349` 个 AllGather）和 **8,564** 个重排辅助算子，对比原生 2K 重算（`936` 原语、`4.38 GB`、`7,504` 辅助算子）多出 **`+323` 次集合通信（`+72.0%` 通信字节）** 和 **`+2,486` 个 FX 图节点**，直接造成 Native `T_apply` 增加 **`+6.97 s`**（`46.66 s` vs `39.68 s`），Loki `T_apply` 同样多出 `+2.78 s`（`23.06 s` vs `20.28 s`）。这直接印证了“Plan 并不是稳定程序，沿用旧分布反而制造额外重排工作量”。
  2. **`759 → 192` 算子合并审计**：合并掉了 `567` 个弱 Root 节点，保留 `192` 组（其中 `81` 个强计算锚点、`56` 个未收缩弱/边界节点、`39` 个耦合/Cast 节点、`16` 个参数与占位符）。**100%（567 / 567）被验证零通信开销**（`comm == 0.0 and trans == 0`），**95.6%（542 / 567）处于同层内部或主干局部**，主要成分为逐元素计算与类型转换（`301` 个，`53.1%`）和视图/形状/切片算子（`226` 个，`39.9%`）。
- **P2-B 纯 CPU 大尺度编译扩展性（`experiment_results/p2b_cpu_scaling.json`）**：
  - `Qwen3-0.6B (4 GPU 2x2, 1024→2048)`：Native `88.14 s` vs Loki `30.48 s`（**2.89×**），内存 `2.86 GiB` vs `3.07 GiB`，回本开关 **`0.88` 次**，代价差距 **`+5.71%`**。
  - `Qwen3-4B (8 GPU 4x2, 2048→4096)`：Native `387.27 s` vs Loki `61.08 s`（**6.34×**），内存 `4.39 GiB` vs `4.69 GiB`，回本 **`0.20` 次**，代价差距 **`+5.92%`**。
  - `LLaMA-3-8B + Selective AC (8 GPU 4x2, 2048→8192)`：Native `240.48 s` vs Loki `41.22 s`（**5.83×**），内存 `2.24 GiB` vs `2.55 GiB`，回本 **`0.24` 次**，代价差距 **`+9.42%`**。
  - `LLaMA-3-8B + Selective AC (16 GPU 8x2 双机 IB, 2048→8192)`：Native `240.90 s` vs Loki `43.34 s`（**5.56×**），内存 `2.22 GiB` vs `2.56 GiB`，回本 **`0.24` 次**，代价差距 **`+10.96%`**。
  - `LLaMA-3-8B + Selective AC (16 GPU 2x4x2 3D 无约束搜索)`：Native 与 Loki 均在 `480 s` 超时阈值触顶退出（诚实记录：`strategy_radius=None` 下 3D 网格候选空间爆炸）。
- **P2-C `LLaMA-3-8B` 表达力边界验证（`experiment_results/p2c_expressiveness_ceiling.json`，`8 × H100 NVSwitch`，`Batch=8`，Selective AC，`S ∈ {2K, 8K, 16K, 32K}`）**：
  - **正面发现**：逐算子自由规划（`Free Per-Op`）在 4 个序列长度上均稳定超越人工 2D 模板（`DP×TP+SP`）的最佳方案 **`+3.34% ~ +4.97%`**（相比单看特定网格如 `2x4`/`1x8` 可快达 `24.9%`）。
  - **重要反面/诚实边界 1（基线优势收窄条件）**：在 `Batch=8 + 8×H100 (80 GiB) + Selective AC` 条件下，显存与批量都足够宽松，使纯 `FSDP (DP=8, TP=1)` 全程未 OOM，结果 `Free Per-Op` 仅在 `2K (+2.17%)` 和 `8K (+0.53%)` 略赢纯 FSDP，在 `16K` 与 `32K` 与纯 FSDP 基本打平（`+0.0007%` / `+0.0003%`）。因此要支撑“大幅超越所有手工命名基线”，后续必须在 `Batch < world_size`、关闭或弱化重计算导致 OOM 逼迫使用 2D TP、或非对称集群等真实受限体制下测。
  - **重要反面/诚实边界 2（`SepiaSolver` 精度短板）**：在 `LLaMA-3-8B` 上，当前粗糙版 `Loki Coarsened (SepiaSolver)` 虽然求解只要 `7.7~29.8 s`（vs Native `196~304 s`），但端到端步时比 `Oracle Best Named` 反而慢 **`-2.17% ~ -12.74%`**（比 `Free Per-Op` 慢 `+2.21% ~ +17.08%`），说明粗粒度合图配对当前贪心选首策略及跳过局部精细修复造成了可观的计划质量退化，是下一步必须攻克的算法修复点。
- **关键图表与脚本**：
  - 诊断图：[`fig10_replay_and_coarsening_diagnostics.png`](experiment_results/figures/fig10_replay_and_coarsening_diagnostics.png)
  - 扩展性图：[`fig11_cpu_scaling_8b_16gpu.png`](experiment_results/figures/fig11_cpu_scaling_8b_16gpu.png)
  - 8B 表达力图：[`fig12_expressiveness_ceiling_8b.png`](experiment_results/figures/fig12_expressiveness_ceiling_8b.png)
  - 脚本目录：`local_repro/p2_compat.py`、`local_repro/exp_p2a_diagnostics.py`、`local_repro/exp_p2b_cpu_scaling.py`、`local_repro/exp_p2c_expressiveness_ceiling.py`、`local_repro/plot_p2_results.py`。

---

### 2026-12-06｜统一 `Loki` 命名清理与 `LokiSolver` 8B 求解质量退化根治（本地 0 云成本）

- **背景与目标**：清理 `local_repro/` 活跃脚本中残余的 `Sepia`/`sepia` 命名，并定位修复 `P2-C` 中 `LokiSolver` 在 `LLaMA-3-8B` 上相比 `Free Per-Op` 存在 `+2.21% ~ +24.65%` 步时代价退化的根本原因。
- **关键诊断与根因定位**：
  1. 隔离验证显示问题并非 `bp_patience=35` 早停所致（关闭早停使用原生 TRW-S 仍得相同 `461.42 ms`；关闭粗化仅保留 `enable_fast_cost=True` 即可在 `19.54 s` 内得出 `388.28 ms`）。
  2. 真正根因有三点：**(a)** `_build_groups` 合并双输入算子（如 `mul_226` 并入 `scatter`）时，用上游更窄的 `allowed_out` 覆盖裁剪了下游大张量的 `Shard(0)` 候选；**(b)** 将 `convert_element_type`/`slice`/`dtype_cast`/`permute` 等节点强行无通信绑死到上游，阻塞了求解器在张量尺寸或精度更小的一侧插入 `AllGather`/`ReduceScatter`；**(c)** `LokiSolver._belief_propagation` 跳过了 `domain <= 1` 的受约束节点，导致固定节点无法在消息传递阶段向邻居传播 `BIG` 约束惩罚（造成 `Qwen3-0.6B` 冷启动在平台期早停退化）。
- **关键改动（[loki_plan.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/loki_plan.py) 及 `local_repro/*.py`）**：
  - 完成 `local_repro/loki_common.py`、`loki_e6_base.py`、`exp_e1_trace.py`、`exp_e2_plan.py`、`exp_e2_gpu_verify.py`、`exp_e3_consistency_and_speed.py`、`exp_e4_e2e_and_elastic.py` 的 `Loki` 命名统一。
  - 在 `_build_groups` 中增加 `set(mapping.values()) == set(v_outs)` 守卫，禁止粗化裁剪任何有效输出策略；移除 `_belief_propagation` 对 `domain <= 1` 节点的消息发送跳过。
  - 在 `LokiSolver._solve()` 中实现**两阶段“粗化定界 → 展开精修”**：Stage 1 在粗化图上快速完成拉格朗日二分搜索（`max_iter=12, lam_tol=1e-3, bp_iters≤50, bp_patience≤12`）或单轮彻底搜索（紧约束路径）；Stage 2 复用 `_compute_cache`/`_edge_cache` 在原始未粗化图上以 Stage 1 的 $\lambda^*$ 执行单轮 TRW-S 精修与局部搜索（保留 `old_assign` 摊销迁移代价），并择优返回。
- **实测结果与结论（全部 `PASS`，基于本地 20 核 CPU 仿真代价模型）**：
  - **`LLaMA-3-8B`（`P2-C` 全部 16 组：`S ∈ {2K, 8K, 16K, 32K} × 4 网格`）**：求解时间由原生 `196.48 ~ 303.67 s` 降至 **`4.43 ~ 19.83 s`**（**`12.1× ~ 62.6×`** 加速）；步时目标代价相对 `Free Per-Op` 从原先 **`+2.21% ~ +24.65%`** 彻底扭转为 **`-0.14% ~ -0.34%`**（全部 16 组均略优于原生 `Free Per-Op` 基线）。
  - **`Qwen3-0.6B`（`2×2` 网格，`S=1024 → 2048` 回归校验）**：冷启动求解耗时 **`8.37 s`**（对比原生 `20.86 s`，提速 **`2.49×`**），代价差距从 `P2-B` 的 `+5.71%` 压至 **`+0.084%`**；带 `P_old` 热启动耗时 **`7.84 s`**（提速 **`2.66×`**，含迁移惩罚项下仅 `+2.996%`）。
- **产出文件**：更新 [loki_plan.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/loki_plan.py)、[p2c_expressiveness_ceiling.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/p2c_expressiveness_ceiling.json) 与图表 [fig12_expressiveness_ceiling_8b.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig12_expressiveness_ceiling_8b.png)。

---

### 2026-12-06｜阶段一真机体检完成（`E7` 代价模型排序审计与 `E8` `torch.compile()` 接入摸底）与架构共识对齐

- **背景与实验条件**：在 `4 × RTX 3090 (24 GiB)` 上完成 `Qwen3-0.6B`（28 层，PyTorch `2.14.1+cu126`，CUDA `12.6`，NCCL `2.29.3`，5 步预热 + 20 步稳态测量）两项真机体检。全项目与论文统一将此前“路线 2”正式定名为 **“源码级交付（Source-Level Handoff）”**。
- **`E7` 代价模型排序审计（判定 `BORDERLINE_REVIEW`）**：
  - **选优准确**：全部有效场景及两种后端下，解析模型选出的最优策略与真机实测最快策略完全一致（Top-1 遗憾度 **`0%`**）。
  - **即时执行 vs. 编译执行反差**：在主场景（`B=4, L=2048`）未编译即时执行模式下，去重 4 个独立策略的 Spearman ρ 为 **`0.400`**、MAPE 为 **`48.40%`**（上游代价模型将视图类算子计为零耗时且未计入 Python 逐节点调度开销，严重低估旧方案重放插入大量重排算子后的耗时：预测 `1,035.0 ms` vs. 实测 `2,609.7 ms`）。开启 `torch.compile()` 消除软件调度开销后，共同跑通的 3 个策略排序完全一致（ρ = **`1.000`**，MAPE 降至 **`12.39%`**）。**诚实边界**：编译态有效去重样本仅 `n = 3`，样本量偏小，仅作为现阶段“内部暂不推翻重写代价模型”的依据，不单独作为论文“排序 100% 准确”的统计学铁证。
  - **异常与系统缺陷记录**：小批量受限场景（`B=2, L=2048`）有 4 个自动生成的 2D 策略出现非有限 Loss（已标为失败并剔除计时）；主场景 `50%` 显存预算组暴露出原生 4 进程各自独立求解导致方案分裂（同一集合通信一侧提交 `1,048,576` 元素、另一侧提交 `512` 元素）并引发 NCCL 死锁崩溃，改为单卡广播统一方案后消除。
- **`E8` `torch.compile()` 接入与源码级交付摸底（按预设硬规则判定 `DEFER_COMPILE`）**：
  - **稳态收益与源码级交付兼容**：`L=2048` 下官方标准编译将稳态吞吐从 `4,303.75 tokens/s` 提升至 `6,664.02 tokens/s`（**`+54.84%`**，冷编译停顿 `203.83 s`）。Loki 源码级交付接入 `torch.compile()` 全程 **0 次图断裂**（`graph_break = false`），20 步 Loss 最大误差 **`0.0`**、最终参数相对 L2 为 **`0.000407`**；稳态吞吐 **`6,752.84 tokens/s`**（与官方标准编译基本持平，无性能回退），峰值显存 **`10.94 GiB`**（较官方标准编译 `12.60 GiB` 省 `1.66 GiB`，较自身未编译 `16.31 GiB` 省 `5.37 GiB`）；Sidecar 后台准备 `39.09 s` 对前台训练拖慢仅 **`+0.71%`**，前台提交停顿保持 **`0.742 s`**。
  - **触发 `DEFER_COMPILE` 的框架级失败**：`L=1024` 官方编译（AC 开/关）与动态切换阶段 1 均在 Inductor 实验性“通信重叠调度器”阶段检出 2～3 处循环依赖报错（PyTorch 异常提示已附带 `overlap_scheduling_autofix_cycles = True` 解锁开关，因严守任务书未擅自改参导致动态阶段 2/3 未执行，同进程回切缓存命中率留待下次集中开机补测）。
  - **跨进程缓存复用与长度 4096 边界**：新进程复用既有 `165 MB` 磁盘缓存实现 4/4 全命中，首步编译停顿由 `168.65 s` 降至 **`36.62 s`（-78.29%）**，但因设备号绑定缓存 Key 及新进程重新追踪与百余次底层内核未命中，仍远超 `5 s` 门槛（按每步省 `0.26 s` 算，冷编译需约 650 步回本、跨进程缓存需约 140 步回本）。`L=4096` 在 `2×2` 网格与官方默认自动重计算未实质降显存的叠加下，于输出词表 `4.64 GiB` 重分布双缓冲处 OOM（当时仅余 `2.53 GiB`），属上游缺乏动态峰值显存管理的假性溢出。
- **本轮敲定的架构共识与研究边界**：
  1. 统一命名 **“源码级交付（Source-Level Handoff）”**；
  2. 现阶段沿用校准后的解析代价模型，不推翻重写；
  3. 不做“自动搜 Mesh”接口，活跃 `DeviceMesh` 始终由用户或集群调度器明确给出；
  4. 强制单一后台解耦规划与广播交付作为 Loki 硬红线，根除多进程抢核与方案分裂；
  5. 补齐动态峰值显存守卫与显存感知激活重计算以防假性溢出，但**明确将显存感知重计算与显存内状态迁移定位为系统工程底座，不包装为论文核心创新点**；
  6. 不放弃 `torch.compile()`，先关闭 GPU 服务器省钱，转入本地建设模块化 `loki/` 代码库并推进 **PP + 分层 3D 规划**；同时将“先 `0.74 s` 源码级交付切入、稳跑后再渐进编译热替换”记为后续可选增强思路。
- **产出文件**：[e7_estimator_audit.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e7_estimator_audit.json)、[e8_compile_probe.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e8_compile_probe.json)、[stage1_report.md](file:///e:/Auto%20Parallel%20Gemini/experiment_results/stage1_report.md)、[e7_e8_run_summary.txt](file:///e:/Auto%20Parallel%20Gemini/experiment_results/e7_e8_run_summary.txt)（已核查并清理 `2.94 GiB` 冗余调度调试大日志）、重绘后的 [fig13_estimator_rank_audit.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig13_estimator_rank_audit.png)、[fig14_torch_compile_overhead_and_cache.png](file:///e:/Auto%20Parallel%20Gemini/experiment_results/figures/fig14_torch_compile_overhead_and_cache.png) 及绘图脚本 [plot_stage1_results.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/plot_stage1_results.py)。

---

### 2026-12-07｜上游 AutoParallel 重叠度核查、GitHub 仓库同步与统一底座锁定

- **背景与目标**：核查本项目现有代码/论文与上游 `meta-pytorch/autoparallel` 的版本差异与功能边界，整理积压的阶段一成果同步到 GitHub，并为即将建设的模块化 `loki/` 代码库锁定唯一上游基线。
- **关键改动与核查结论**：
  1. **三版本分裂核查**：确认远端 `E0–E8` 实际运行在 `origin/kaijian/final_optimize`（`b374f7f`，2026-07-26），本地 `P2` 复现在 `origin/kaijian/paper-submission`（`099ba29`，2026-10-12），本地 `third_party/autoparallel` 原停在 `origin/main`（`2bac0ef`，2026-11-20）。经拉取远端确认 `origin/main` 仍停在 `2bac0ef`，尚未合入 PR #521/#522（`fast_build` / LP relaxation / 懒构造 TRW-S）、PR #599（HiGHS）、`aa0fbcc`（`MeasuredCommTable`）及 PR #518/#525（`flex_local_map`）。
  2. **重叠度与边界锁定**：明确将单次图内 `repeated_subgraphs`/`skipped_clusters`、底层静态求解器（TRW-S/LP/HiGHS）、按字节显存约束、`apply_prefetch_discount`、实测通信表与 `flex_local_map` 划为**直接复用的 `autoparallel` 基线**（并标记早期 `controlled.py` 的 `export_template`/`expand_template` 仅作归档、不再进入 `loki/`）；将跨形状/跨网格 `T_trace` 缓存、降图期代表层模板化拼接 `T_apply`（`loki_apply.py`）、Sidecar + 源码级交付 + `loki::select_shard`、`P_old` 迁移代价软摊销与暖启动、以及 `torch.distributed.pipelining` PP + 分层 3D 规划锁定为 **Loki 核心差异化边界**。同步纠正论文草稿中将 `solver="approx"`（TRW-S）误标为 `"ILP"` 的口径偏差。
  3. **GitHub 仓库治理与阶段一同步**：对 [task_loki_stage1_audit_and_compile_for_gpt.md](file:///e:/Auto%20Parallel%20Gemini/task_loki_stage1_audit_and_compile_for_gpt.md) 中远端 SSH 账号密码完成脱敏（`CREDENTIAL_HITS = 0`），新建 [UPSTREAM_PINS.md](file:///e:/Auto%20Parallel%20Gemini/UPSTREAM_PINS.md)，并将积压的 27 个阶段一文件提交推送至 `origin/main`（`bb32a31`）。
  4. **统一底座锁定**：将 `third_party/autoparallel` 切换并锁定至分支 `loki-base` -> `origin/kaijian/final-opt-split`（`d10ad59b9bd47cff50a3b185f5bff0df241f649b`，2026-11-05），同时具备 `skipped_clusters`、按字节显存约束、`apply_prefetch_discount`、`fast_build`、LP relaxation 与懒构造 TRW-S；保留 `local_repro/upstream_paper/` 与 `remote_backup/` 不动以保证历史实验可复现。
- **产出文件**：[UPSTREAM_PINS.md](file:///e:/Auto%20Parallel%20Gemini/UPSTREAM_PINS.md)、[RESEARCH_LOG.md](file:///e:/Auto%20Parallel%20Gemini/RESEARCH_LOG.md)、脱敏后的 [task_loki_stage1_audit_and_compile_for_gpt.md](file:///e:/Auto%20Parallel%20Gemini/task_loki_stage1_audit_and_compile_for_gpt.md)。

---

### 2026-12-09｜投稿路线锁定、论文统一主线收拢与传输“部分隐藏”约束记录

- **背景与目标**：结合 2027 年 9 月下旬前拿到录用结果的硬死线与近期期末考试安排，敲定目标会议与倒排工期，解决原有方案“碎片化工程感”“AutoParallel 补丁质疑”“与 Alpa/Hetu v2 撞车”三大隐患，并沉淀阶段二规划搜索与数据面传输的升级设计。
- **关键决策与设计结论**：
  1. **投稿路线与检查点**：放弃 2027-01-19 的 ACM SIGOPS ATC 2027（避开期末周及半成品硬冲），考完试后（1 月中旬）集中 4 个月打磨独立 3D 系统，主攻 **EuroSys 2028 Spring（CCF-A，预计 2027-05-14 截稿、8 月下旬出结果）**；设定 **2027-04-20 Go/No-Go 检查点**，若届时数据/外部基线/8-16 卡扩展未达标，立即转投 4 月底 **PACT 2027 / ICPP 2027（CCF-B）** 守住 9 月下旬底线。
  2. **论文主线收拢（去碎片化 & 明确边界）**：将整篇工作统一收编在**“运行态算子级自动并行的参数化差分演化”**主线下，凝练两大核心抽象——① **延迟绑定参数化并行 IR**（统一收编形状补丁、模板降图、Sidecar 源码级交付与 `loki::select_shard`）；② **驻留状态与带宽预算协同的差分规划与切换**。明确将 PP + 两级分解（沿用 Alpa 思路）、激活重计算与聚合双缓冲划为完备性底座而非原创算法；Related Work 重点对标 HotSPa（离线多图预编译无法应对未知变长与弹性新拓扑）。
  3. **旧状态深度指导搜索（`loki_plan.py` 升级方向）**：规划在现有初始保底评分基础上，补充**对偶热启动**（$\lambda_{\text{old}}^*$ 与 TRW-S 边消息 `msg_old`）、**基于 $P_{\text{old}}$ 上界的安全候选域剪枝**（避免硬冻结劣化）与 **Stage 2 差分邻域精修**。
  4. **数据面优化与“部分隐藏”现实约束**：设计“张量聚合双缓冲打包（64–128 MB 桶）+ BF16 权重优先同步提交 + AdamW 优化器状态异步重叠”，但**明确记录用户指出的关键物理限制**——受限于单步计算时长与优化器字节量不匹配（优化器占总状态 66%–85%）、以及后台流与前台 FSDP/TP/PP 集合通信共享物理链路导致的 **NCCL 链路竞争（Contention）**，优化器迁移**无法做到 100% 免费隐藏，只能实现部分隐藏（Partial Hiding）**。后续规划器将用实测并发折扣带宽下的**真实部分隐藏预算**替代拍脑袋的 `amortize_steps=30`，且真机实验必须如实测量并汇报首步拖慢率与实际隐藏比例。
- **产出文件**：[LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md](file:///e:/Auto%20Parallel%20Gemini/docs/LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md)、[CHECKLIST.md](file:///e:/Auto%20Parallel%20Gemini/CHECKLIST.md)、[RESEARCH_LOG.md](file:///e:/Auto%20Parallel%20Gemini/RESEARCH_LOG.md)。

---

### 2026-12-09｜Unified 三阶段持久化重配置图（MVP）三方对照重跑与控制面封口决策

- **背景与实验条件**：
  - 关闭游戏后台 CPU 争抢干扰后，沿用 [exp_unified_3stage_mvp.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/exp_unified_3stage_mvp.py) 重跑 Native AutoParallel、当前版 Loki 与 Unified 三阶段持久化重配置图（[loki_unified_graph.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/loki_unified_graph.py)）三方端到端对照实验。
  - **硬件与模拟环境**：Windows 本地 `i7-12700H`，PyTorch `2.11.0+cu128` 分配 `8` 个 CPU 线程；使用 `FakeStore` 模拟 `2×2` 四卡网格，查表使用 `rtx3090_calibrated` 代价表；模型为 `Qwen3-0.6B`（`28` 层），`Batch=4`。
  - **测试口径**：同一次顺序运行，每组测 `1` 次；当前版 Loki 与 Unified 的首次冷启动另计，下表仅统计单次切换的三阶段耗时；开跑前 `5` 秒整机 CPU 利用率为 `21.9%`（后台其余进程占用未单独核实）。

- **实测结果对比表**：

| 方法与场景 | 构图 (s) | 求解 (s) | 降图与分区 (s) | 总耗时 (s) |
|---|---:|---:|---:|---:|
| Native `S=2048` | 27.19 | 22.60 | 41.21 | **91.00** |
| 当前版 Loki `1024→2048` | 4.01 | 11.37 | 17.64 | **33.01** |
| Unified `1024→2048` | 1.32 | 10.90 | 9.09 | **21.31** |
| Native `S=4096` | 24.86 | 21.48 | 36.84 | **83.18** |
| 当前版 Loki `2048→4096` | 4.07 | 11.79 | 16.36 | **32.22** |
| Unified `2048→4096` | 1.15 | 10.99 | 7.77 | **19.92** |
| Unified `4096→2048`（切回已见形状） | 1.06 | 2.51 | 6.53 | **10.11** |

- **核心发现、瓶颈拆解与如实局限**：
  1. **加速比与两轮稳定性**：两次首次切换（`1024→2048`、`2048→4096`）中，Unified 相对当前版 Loki 分别加速 **`1.55×`** 和 **`1.62×`**，相对对应长度 Native 分别加速 **`4.27×`** 和 **`4.18×`**；切回已见形状（`4096→2048`）总耗时 **`10.11 s`**（相对 Native `S=2048` 加速 **`9.00×`**）。对比上轮开游戏干扰记录（[unified_3stage_mvp.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/unified_3stage_mvp.json)：Native `S=2048` `175.71 s`、Loki `67.83 s`、Unified `43.33 s`），本轮三方耗时均等比例回落约 `48%–53%`，相对加速趋势稳定一致。
  2. **等价性校验全通过**：T1（`1024→2048`）和 T2（`2048→4096`）各 **`7/7`** 项等价性校验全部 `PASS`，逐节点形状差异均为 `0`；在相同分片方案下，Unified 与 Native 的集合通信计数、输出形状和数据类型完全一致。
  3. **瓶颈拆解**：
     - **构图（Stage 1）已接近见底**：压至 `1.06–1.32 s`（占总耗时约 `6%`），不再是主要矛盾。
     - **首次切换最大瓶颈为“重新建因子表”**：首次遇到新形状时，因子表建表仍需 **`8.86–9.11 s`**，导致首次求解耗时（`10.90–10.99 s`）占总耗时约一半且与当前版 Loki（`11.37–11.79 s`）接近；而切回已见形状（`4096→2048`）时因子表命中缓存仅耗时 **`0.046 s`**，求解总耗时随之骤降至 `2.51 s`。
     - **降图与分区（Stage 3）遇到 PyTorch AOT 硬底噪**：通过按块缓存降图微模板，Unified 首次切换降图从 Loki 的 `17.64 s / 16.36 s` 减半至 `9.09 s / 7.77 s`；但切回已见形状时块模板全命中仍需 **`6.53 s`**（占 `10.11 s` 的 `64.6%`），主要来自 PyTorch `aot_compile_joint_with_descriptors` 前反向联合图分区的固定开销。
  4. **实验局限（如实记录）**：
     - 每组仅测 `1` 次，且开跑前整机 CPU 仍有 `21.9%` 占用，尚未达到多次重复取均值/标准差的论文级测量严谨度；
     - 冷启动时间未摊入单次切换统计，收益依赖动态变长频繁切换及桶形状复用；
     - Unified 求解目标值与上轮当前版 Loki 一致，相对 Native 理论单步执行耗时仍高约 `3.1%–4.9%`（上轮记录：`S=2048` 为 `1,084,733 vs 1,051,811 us`，`S=4096` 为 `1,654,918 vs 1,577,576 us`），需在长跑 Goodput 账本中诚实计入；
     - 本轮仍为 `0.6B` 小模型 + `FakeStore` 模拟四卡单维序列长度变化，未涵盖真实 GPU 显存守卫与多卡数据迁移耗时。
  5. **控制面封口与后续重心决策**：避免继续抠编译细节导致“头疼医头脚疼医脚”与论文主线碎片化，决定**仅将首次因子表建表（`~9 s`）收编入“持久化图 + 按块复用”同一抽象中即可给控制面封口**；**不重写或魔改 PyTorch 内部 AOT 分区器**（留给后台 Sidecar 异步执行或已见形状结果缓存）；封口后重心立刻转回真机多卡的**显存守卫（防 OOM）**与**旧状态感知数据面迁移优化**。
  6. **控制面封口优化实测（[loki_unified_graph.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/loki_unified_graph.py) 参数化边模板 + 静态边缓存 + 算子自代价去重）**：
     - **实现要点**：在 `UnifiedLokiSolver` 中引入跨形状持久化 `edge_tmpl_cache`（按边预编译一次参数化拓扑模板，动态边只按去重后的通信桶向量化赋值 `R[rows, cols]`）、`edge_R_cache`（静态权重/常量边直接跳过循环）、Stage 1/Stage 2 共享边模板键 `ekey`（使 Stage 2 精修直接 O(1) 命中 Stage 1 矩阵），以及 `_self_cost_vec_lazy` 按唯一策略去重、非 FLOP 算子跳过 `tree_flatten` 的 `compute_dedup` 缓存。
     - **初版实测（干净负载下，`cold_build_s = 61.874 s`）**：`T1 (1024→2048)` 的 `T_plan_build_s` 从 `~9 s` 降至 **`4.879 s`**（`T_plan_s = 6.954 s`，`T_total_s = 17.026 s`）；`T2 (2048→4096)` 的 `T_plan_build_s` 降至 **`4.786 s`**（`T_plan_s = 6.752 s`，`T_total_s = 13.848 s`）；`T3 (4096→2048)` 为 `T_plan_build_s = 0.046 s`、`T_plan_s = 2.490 s`、`T_total_s = 10.617 s`。
     - **最终版验证（统一 Stage 1/2 共享 `ekey` + 跳过 0-FLOP `tree_flatten`）**：T1/T2 等价性校验均 **`7/7` 全通过**，`objective_us` 与原版完全一致（`1084733.284` / `1654917.869` / `1084733.284`）。单次剖分实测 Stage 2（`enable_coarsening=False`）`_build_factors` 边矩阵耗时已降至 **`0.015 s`**（`_build_factors` 总计 `0.146 s`）；在 Stage 1 与 Stage 2 对比中，`T_plan_build_s / T_plan_solve_s` 比值从优化前的 `4.28×`（`9.153 / 2.137 s`）降为 `1.82–1.97×`（`13.431 / 7.391 s`、`14.249 / 7.231 s`；注：最终版验证时主机处于约 `3×` 后台负载/降频状态下，`cold_build_s = 166.589–181.276 s`、`T_trace_s = 4.438–4.694 s`，绝对秒数待干净环境重跑确认）。至此控制面开发正式封口，后续重心全面转向真机 `4 × RTX 3090` 显存守卫与数据面迁移优化。

- **产出文件**：[unified_3stage_mvp_rerun_2026-12-09.json](file:///C:/Users/Administrator/Documents/Codex/2026-12-09/e-auto-parallel-gemini/outputs/unified_3stage_mvp_rerun_2026-12-09.json)、[unified_3stage_mvp.json](file:///e:/Auto%20Parallel%20Gemini/experiment_results/unified_3stage_mvp.json)（上轮对比基准已保留）、[exp_unified_3stage_mvp.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/exp_unified_3stage_mvp.py)、[loki_unified_graph.py](file:///e:/Auto%20Parallel%20Gemini/local_repro/loki_unified_graph.py)、[RESEARCH_LOG.md](file:///e:/Auto%20Parallel%20Gemini/RESEARCH_LOG.md)。

---

### 2026-12-10｜双审稿人（ChatGPT & DeepSeek）初审反馈沉淀与整改边界锁定

- **背景与目标**：将 [LOKI_REVIEW_PROPOSAL.md](file:///e:/Auto%20Parallel%20Gemini/docs/LOKI_REVIEW_PROPOSAL.md) 分别提交给 ChatGPT 与 DeepSeek（基于 143 篇本地文献全文与项目历史日志）两位审稿人按 EuroSys 标准进行初审；双方均给出 Weak Reject 边界评价，并明确指出了收紧系统定位与补齐核心实验的具体路径。另外，先补记本次未锁屏干净工况下重跑控制面最终版的实测验证（`cold_build_s = 65.71 s`、`init_solve_s = 16.40 s`；`T1` 耗时 `16.34 s` [建表 `3.96 s`]、`T2` 耗时 `14.40 s` [建表 `3.84 s`]、`T3` 耗时 `10.08 s` [建表 `0.048 s`]，7/7 校验全通过，确认此前 `166–181 s` 属于 `Win+L` 锁屏降频干扰）。
- **双方核心共识与全面认领的整改项**（已逐条写入 [CHECKLIST.md](file:///e:/Auto%20Parallel%20Gemini/CHECKLIST.md) 台阶 1.5）：
  1. **修复 4 处口径与统计硬伤**：撤回单独报 `0.706 s` / `49.4×`，统一改报 `T_event → T_commit → T_first_correct_step` 并按 Eager 与 Compiled 两条执行路径并列展示 `0.742 s` 提交停顿与 `168.648 s / 36.616 s` 首步编译/预热停顿；补全 `参数量 × dtype` 字节表并将 `1/6` 口径改为 E5 实测 `1/3`；重跑 3–5 次 Unified 计时并绑定唯一归档 JSON；分 Eager（`MAPE 44.41%`、`ρ=0.400`）与 Compiled（`MAPE 12.39%`、`ρ=1.000`）报告 E7，按同一纯稳态目标重算步时差，明确等价性分级（L0/L1/L2）与 8B 负号约定。
  2. **控制面定位升级与主图强对照**：收回 §1.2 对已有系统的绝对化表述，将控制面贡献提炼为**跨配置复用与失效契约（Reuse & Invalidation Contract）**；增设**同条件后台全量重编（Async Full Recompile）**强基线，固定同等通知时刻、CPU 预算、状态迁移实现与 GPU 预热资源，测 `lead_time = 0` 与短提前量场景下的上下双联主图（恢复时间线甘特图 + 累计有效训练曲线与 `Unreconfigured` `break-even` 交叉点）。
  3. **数据面定位升级**：将第二支柱重构为**“锁 vs 搬（Pin vs Migrate）+ 切或不切（Switch-or-Skip）”在线决策问题**，把状态首次使用期限（deadline）与链路竞争预算引入规划代价并验证其对目标选策的实际改变，同时修正安全剪枝为全局上下界判定。
  4. **补全设计缺口与文献谱系**：PP 接入后改为按 stage 生成逻辑代码模板（同 stage 内共享 `loki::select_shard`）并实测 `PP=1 ↔ PP=2`；明确多机全局唯一 Coordinator、迁移期分块释放显存上界、优化器未落位时的阻塞等待语义及包含可用显存/版本号的完整缓存键；补齐 2024–2026 热切换与状态迁移谱系对比。
- **明确反驳与澄清的 4 条边界立场**：
  1. **反驳将单点 `Pinned` 结果外推为“变长永远无需搬参数”**：`0.6B / 4×RTX 3090 / high=0.25` 在 `S=1024→2048` 显存充裕时参数已被强制全分片，故 `Pinned` 接近 `Full`；但 E6 实测回切 `2048→1024` 仍触发 `2.81 s` 跨卡重分片，长序列逼近显存上限、8B 模型与弹性缩扩容场景均需要搬运能力。接受升级为“锁 vs 搬”的交叉点判据，拒绝“永不搬运”的绝对化结论。
  2. **反驳跨后端不公平对比**：拒绝拿 Loki-Compiled（E8 开启 `torch.compile()`）的首步 `168.648 s` 对比 Baseline-Eager 的 `34.9 s`；正确对照必须按同后端比较（官方同步 Compiled 首步为 `205.062 s`；Eager 路径切换后无 `168 s` 编译停顿）。
  3. **坚持单节点独立 Sidecar 的物理隔离必要性**：`E6-Async-Rank0` 已实测 Rank 0 兼职做后台异步编译会导致 `+1,633.8%` 前台步时暴涨与线程冲突，故单节点仍保留独立 Sidecar 做 CPU 隔离与内存单飞；多机层面采纳审稿人建议，采用全局唯一 Coordinator + 哈希校验。
  4. **第三方闭源基线可行性边界**：对未开源的自研运行时系统（如 DynaTrain、LiveR 等）不做强行复现，在 PyTorch 生态内落地最硬同口径对照（后台全量重编、有预算 HotSPa 风格热缓存、`Pinned` 锁布局、静态最优 3D 与 Checkpoint-Restart），并以硬件理论带宽下界衡量迁移效率。
- **产出文件**：[LOKI_REVIEW_PROPOSAL.md](file:///e:/Auto%20Parallel%20Gemini/docs/LOKI_REVIEW_PROPOSAL.md)、[CHECKLIST.md](file:///e:/Auto%20Parallel%20Gemini/CHECKLIST.md)、[RESEARCH_LOG.md](file:///e:/Auto%20Parallel%20Gemini/RESEARCH_LOG.md)。

---

### 2026-12-13｜仓库文档整合、噪声与历史实验结果归档

- **背景与目标**：清理项目长期迭代累积的多份重叠文档、早期 `Sepia` 命名遗留、含游戏/锁屏 CPU 干扰的噪声跑分与散落日志，在不丢失任何正负面/OOM 实验证据的前提下，让仓库顶层一眼可检索最新进展。
- **关键改动与文件去向**：
  1. **合并主线设计文档**：将 2026-12-09 的 `LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md` 与 `LOKI_REVIEW_PROPOSAL.md` 合并、吸收 Stage 1.5 初审量化数据，新建唯一权威主文档 [LOKI_DESIGN_AND_ROADMAP.md](docs/LOKI_DESIGN_AND_ROADMAP.md)；原两份草稿移入 [docs/archive/proposals/](docs/archive/proposals/)。
  2. **归档早期/旁支文档与旧幻灯片**：将 [EURO_SYS_DIRECTION_REVIEW.md](docs/reviews/EURO_SYS_DIRECTION_REVIEW.md) 归位至 `docs/reviews/`；早期 Sepia、旧评审摘要、历史 GPT 任务书及课程作业文档移入 [docs/archive/](docs/archive/README.md)；`figures/` 下 2026-11-30 组会幻灯片移入 `figures/archive_20261130_slides/`（保留 `fig_async_sidecar_timeline.png` 原位）；根目录 `remote_backup_20261204.tar.gz` 与 `debug.log` 分别归位至 `remote_backup/` 与 `experiment_results/archive/raw_logs/`。
  3. **分级归档实验结果（零删档）**：`experiment_results/` 顶层仅保留最新权威结果（`unified_3stage_clean_stats.json`、`stage15_cpu_audits.json`、`phase1_quantitative_audits.json`、`e8_followup.json` 等）及绘图脚本直接读取的数据；将含游戏背景干扰的 `unified_3stage_mvp.json` 等移入 [experiment_results/archive/noisy_or_superseded/](experiment_results/archive/noisy_or_superseded/)，早期 `E0–E4` 结果（含 4K/8K OOM）移入 [experiment_results/archive/early_sepia_e0_e4/](experiment_results/archive/early_sepia_e0_e4/)，原始 `.log` 与 `e8_followup_raw/` 移入 [experiment_results/archive/raw_logs/](experiment_results/archive/raw_logs/)。
  4. **建立速查导航与补充待办**：新建根目录 [README.md](README.md)、[experiment_results/README.md](experiment_results/README.md) 与 [docs/archive/README.md](docs/archive/README.md)；并在 [CHECKLIST.md](CHECKLIST.md) 台阶 2 登记 `Unified` 二级缓存有界 LRU 淘汰与 `In-place Rebind` 兜底待办。
- **验证结果**：根目录文档收口为 5 份核心文档（`README.md`、`AGENTS.md`、`CHECKLIST.md`、`RESEARCH_LOG.md`、`UPSTREAM_PINS.md`），全部导航链接与绘图脚本依赖 JSON 均校验通过。
- **产出文件**：[README.md](README.md)、[docs/LOKI_DESIGN_AND_ROADMAP.md](docs/LOKI_DESIGN_AND_ROADMAP.md)、[experiment_results/README.md](experiment_results/README.md)、[docs/archive/README.md](docs/archive/README.md)、[CHECKLIST.md](CHECKLIST.md)、[RESEARCH_LOG.md](RESEARCH_LOG.md)。

---

## 后续追加模板（供每次进展更新使用）

```markdown
### YYYY-MM-DD｜简短标题（例如：E5/E6 实机实验完成）
- **背景与目标**：一句话说明本次做了什么。
- **关键改动 / 实验条件**：涉及的文件、代码改动或运行配置。
- **实测结果与结论**：如实记录量化指标、对比基线、PASS/FAIL 判定及新发现的问题。
- **产出文件**：列出新增或更新的 JSON / 日志 / 图表 / 论文路径。
```
