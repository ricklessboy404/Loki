# Loki：系统总体设计、最新实测与投稿路线图

> **文档定位**：合并归档原 `LOKI_REVIEW_PROPOSAL.md` 与 `LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md`（均已于 2026-12-09 封存至 [docs/archive/proposals/](archive/proposals/)），结合 2026-12-10 初审反馈（[EURO_SYS_DIRECTION_REVIEW.md](reviews/EURO_SYS_DIRECTION_REVIEW.md)）与干净复测数据，作为当前**唯一权威的 Loki 系统设计与路线图主文档**。  
> **最后更新**：2026-12-13  
> **任务进度清单**：[CHECKLIST.md](../CHECKLIST.md) ｜ **研发日志**：[RESEARCH_LOG.md](../RESEARCH_LOG.md) ｜ **实验数据索引**：[experiment_results/README.md](../experiment_results/README.md)

---

## 1. 目标会议与四阶段倒排工期

- **硬死线**：2027 年 9 月下旬前拿到录用结果。
- **主攻目标**：**EuroSys 2028 Spring（CCF-A）**（参考 EuroSys 2027 Spring 日程，预计 2027 年 5 月中旬截稿、8 月下旬出结果）。放弃 2027-01-19 的 ATC 2027，避免因期末考试和半成品强冲而暴露“AutoParallel 补丁感”或“规模过窄”。
- **保底安全阀（2027-04-20 Go / No-Go 检查点）**：
  - **达标（Go）**：全力写作与作图，5 月中旬冲 **EuroSys 2028 Spring**；
  - **未达标（No-Go）**：立刻转投 4 月下旬截稿的 **PACT 2027 / ICPP 2027（CCF-B）**，守住 9 月下旬出结果底线。

| 阶段 | 时间窗口 | 核心目标 |
| :--- | :--- | :--- |
| **休整期** | 2026-12-09 ～ 2027-01 中旬 | 优先完成期末考试与课程作业，暂停实验开发，仅完成文档与仓库收口。 |
| **阶段 1（工程合流与 3D 底座）** | 2027-01 中旬 ～ 02 月底（约 6 周） | 基于 [UPSTREAM_PINS.md](../UPSTREAM_PINS.md) 锁定的 `d10ad59` 构建独立模块化 `loki/` 代码库（统一 `UnifiedReconfigurableGraph` 与 `Sidecar`）；接入 `torch.distributed.pipelining` 实现 PP + 两级分层 3D 规划；补齐动态峰值显存守卫与显存感知激活重计算以攻克 `S=4096/8192` 真机防 OOM；为二级缓存增加有界 LRU 淘汰。 |
| **阶段 2（数据面与增量规划）** | 2027-03 全月（约 4 周） | 落地数据面张量聚合双缓冲（64–128 MB 桶）+ BF16 权重优先同步提交 + AdamW 优化器异步部分重叠；落地对偶热启动、全局上下界安全剪枝、Stage 2 差分邻域精修及并发折扣带宽预算模型（取代 `amortize_steps=30`）；闭环 `torch.compile()`。 |
| **阶段 3（强基线长跑与扩卡）** | 2027-04-01 ～ 04-20（约 3 周） | `4 × RTX 3090` 完成 `Async Full Recompile`、有预算 `HotSPa` 缓存、`Pinned`、`1D FSDP`、静态最优 3D 与 Checkpoint-Restart 动态轨迹 Goodput 对比；按小时租云端 **8 卡 / 双机 16 卡**补齐 8B 真机切换；CPU 补齐 32/64 卡扩展性；**04-20 执行 Go/No-Go 判定**。 |
| **阶段 4（写作与出图）** | 2027-04-20 ～ 05-14（约 3.5 周） | 按统一主线重构 [paper/main.tex](../paper/main.tex)（清理旧 `Sepia` 命名与 `[TODO]`），完成出版级英文图表。 |

---

## 2. 研究动机与统一论文主线

### 2.1 研究问题与真实适用边界
- **核心痛点**：算子级自动并行编译器（如 Alpa、PyTorch AutoParallel）默认“离线只编译一次”，一旦在 RLHF/GRPO 变长采样、长短序列课程切换或弹性缩扩容时遇到新 `(Batch, SeqLen, Mesh)`，全量重新构图 + 建表求解 + 降图分区同步停顿常达百秒以上。
- **对先验工作的客观定位（Stage 1.5 修正）**：
  - `HotSPa` 风格离线多图缓存可通过 padding/packing 覆盖常见 1D 序列桶（如 4–8 个桶），但在**多维未见形状组合**或**弹性网格变化**超出预编译时间/显存预算时覆盖失效；Loki 将在实测中正面对比有预算的 `HotSPa` 缓存与同条件 `Async Full Recompile`。
  - **正视 `1D FSDP` 的强基线地位**：`E7` 与 `P2-C` 已证明在 `Batch >= world_size` 且显存充裕的常规稠密场景下，`1D FSDP` 性能极强且无需跨形状重编。因此 Loki 的核心动机与评测必须锚定 **1D FSDP 明显劣势或 OOM 的受限场景**：① `Batch < world_size` 迫使启用层内 TP/SP；② 长序列/紧显存边界；③ 跨节点非对称带宽下的 2D/3D 并行。

### 2.2 唯一总主线：**运行态系统的参数化差分演化（Parameterized Delta Evolution）**

1. **支柱 1（控制面）：持久化参数化并行 IR 与复用/失效契约（Reuse & Invalidation Contract）**
   - **延迟绑定四个传统写死的编译期维度**：① 输入形状 `(S, B)`、② 重复层实例编号、③ 物理进程 `rank`（`loki::select_shard`）、④ 本地通信组句柄 `pg_name`。
   - **三阶段按块轻量实例化**（[loki_unified_graph.py](../local_repro/loki_unified_graph.py)）：
     - `T_trace`（构图）：冷启动构建唯一常驻 `persistent_gm` 与 `ShardingOptimizer` 骨架；切换时仅对 1 个代表层块 + 非重复段做 `FakeTensor` 形状推导，其余同构层直接抄元数据，并在代表节点上做**优化器元数据原地重绑定（In-place Rebind）**（静态权重跳过、同构层共享策略引用；后续补充合法性校验失败时的局部重枚举兜底）。
     - `T_plan`（建表）：预编译参数化边模板 `edge_tmpl_cache`，静态边直接复用矩阵 `edge_R_cache`，动态边按字节数批量向量化填表，单算子代价与通信代价去重，Stage 1/2 共享边矩阵键；历史形状整张因子表缓存与降图微模板缓存（`factor_cache`、`block_lower_cache`、`collective_cache` / `decomp_op_cache` / `view_op_cache`）**后续统一加有界 LRU 淘汰**，防止随形状数无限增长。
     - `T_apply`（降图）：以局部形状与策略为键拼接块级/算子级微模板，跳过重复 `make_fx`。
   - **单一 CPU 隔离后台进程（Sidecar）+ 跨进程逻辑交付**：每节点只起 1 个绑核隔离的 Sidecar 统一求解并生成与 `rank` 无关的通用逻辑代码广播交付（根除多进程抢核 `+2,087%` 与启发式分裂死锁）；多机由全局唯一 Coordinator 广播并做版本哈希校验；明确划清**复用与失效条件**（形状/策略/网格/显存预算/后端版本入缓存键）。
   - **框架边界**：不重写 PyTorch 内部 AOT 最小割分区器（交由后台异步隐藏）；`fast_fx_namespace`、`skip_redundant_gm_recompile`、0-FLOP 短路与 `GraphPickler` 绕行均诚实归入“实现注记与框架适配”，不包装为核心学术创新。

2. **支柱 2（数据面与规划协同）：`Pin-vs-Migrate` / `Switch-or-Skip` 在线决策与部分隐藏预算**
   - **旧状态深度指导搜索（规划器升级方向，待落地于 `loki/`）**：
     - 对偶热启动：复用上一轮收敛的 $\lambda_{\text{old}}^*$ 与 TRW-S 边消息 `msg_old`（当前代码中 `last_bp_msgs` 已实现，`last_lam` 仅占坑待实现）；
     - 全局上下界安全剪枝：以 $P_{\text{old}}$ 在新形状下的合法全局总代价为上界，仅当候选组合的全局代价下界超过该可行上界时剪枝（替代导致 `+111.92%` 劣化的硬冻结）；
     - Stage 2 差分邻域精修：仅聚焦相对 $P_{\text{old}}$ 改动的节点邻域、形状敏感算子及代表层。
   - **数据面聚合双缓冲与“部分隐藏”物理约束（严防过度宣称）**：
     - 字节构成实测修正：`E5` 在 `Qwen3-0.6B`（BF16 参数 + BF16 `exp_avg`/`exp_avg_sq` + FP32 `step`）下实测参数占 **`1/3`（`1,101.17 MB / 3,303.50 MB`）**，优化器状态占 **`2/3`（`2,202.34 MB`）**（注：此前提案写 `1/6` 是按 FP32 主权重推算的未实测口径，已更正）。
     - 切换机制（待落地）：固定 64–128 MB 双缓冲显存桶打包，边迁边释控制峰值显存；BF16 权重差集切换瞬间同步提交，AdamW 优化器状态放到独立异步流与首步前反向计算重叠。
     - **物理现实约束**：受限于单步计算窗口时长、优化器字节占比以及后台传输与前台 FSDP/TP/PP 集合通信共享物理链路引起的 **NCCL 链路竞争（Contention）**，优化器异步迁移在真实硬件上**只能实现部分隐藏（Partial Hiding）**，未赶上 `optimizer.step()` 时必须阻塞等待：
       $$T_{\text{residual\_mig}} = T_{\text{weight\_sync}} + \max\big(0,\ T_{\text{opt\_mig}}(\text{eff\_bw}) - T_{\text{compute\_slack}}\big) + \Delta T_{\text{contention}}$$
     - 用实测并发折扣带宽 `eff_bw` 与 `T_compute_slack` 取代当前硬编码的 `amortize_steps=30`，将系统升级为 **`Pin vs Migrate`（何时保持不动 vs 值得重切迁移）** 与 **`Switch vs Skip`（何时值得切换）** 的在线代价决策。

3. **明确划归完备性工程底座的模块（不包装为核心算法创新）**
   - 基于 `torch.distributed.pipelining` 的 PP 接入与 Alpa 级两级分层 3D 规划（假设由调度器提供活跃 `DeviceMesh`）；
   - 动态峰值显存守卫与显存感知激活重计算；
   - 聚合双缓冲工程实现、`torch.compile()` 闭环及各类 PyTorch 版本缺陷绕行。

---

## 3. 已核实最新实测进展（严格分口径，不混表）

> **关键现状提醒**：截至 2026-12-13，**控制面 Unified** 运行在本地 CPU `FakeStore`（基于 `099ba29`），**GPU Sidecar / 迁移 / 编译底座**运行在远端 `4 × RTX 3090`（基于 `b374f7f`），两者尚未合并到 `d10ad59` 的同一套 `loki/` 代码库中（见 [UPSTREAM_PINS.md](../UPSTREAM_PINS.md)）。

### 3.1 本地 CPU 控制面统一化（`099ba29` + `FakeStore`，3 次重复中位数）
- **配置**：Windows 本地 `i7-12700H`，PyTorch `2.11.0+cu128`，8 线程，`FakeStore` 模拟 `2×2` 网格，`rtx3090_calibrated` 代价表，`Qwen3-0.6B`（28 层），`Batch=4`，`high=0.25`，3 次重复中位数（数据源：[unified_3stage_clean_stats.json](../experiment_results/unified_3stage_clean_stats.json)）：

| 方案与阶段 | `T_trace` (s) | `T_plan` [建表+搜索] (s) | `T_apply` [通用+AOT] (s) | 单次切换总耗时 (s) | 相对原生加速 |
|---|---:|---:|---:|---:|---:|
| Native `S=2048` | 40.916 | 39.209 [22.872+16.696] | 61.058 [55.155+6.886] | **138.752** | 1.00× |
| 旧版 Loki `1024→2048` | 9.245 | 16.144 [13.340+3.405] | 29.698 [24.466+4.935] | **55.592** | 2.50× |
| **Unified `1024→2048`** | **2.477** | **11.186** [7.375+3.733] | **16.885** [10.531+6.355] | **30.548** | **4.54×** |
| Native `S=4096` | 33.253 | 33.072 [16.064+16.927] | 64.522 [56.584+7.931] | **130.846** | 1.00× |
| 旧版 Loki `2048→4096` | 10.198 | 21.289 [17.446+3.479] | 29.804 [23.451+6.340] | **61.836** | 2.12× |
| **Unified `2048→4096`** | **2.342** | **11.361** [7.800+3.472] | **14.319** [7.177+7.142] | **28.070** | **4.66×** |
| **Unified `4096→2048`（已见）** | **2.034** | **4.708** [0.096+4.525] | **12.345** [6.148+7.701] | **18.837** | **7.37×**（vs Native 2048） |

- **冷启动与归因**：Unified 冷建图 `106.935 s` + 初始求解 `24.766 s`（中位数）。CR-3 消融（[stage15_cpu_audits.json](../experiment_results/stage15_cpu_audits.json)）表明：关掉 3 个 PyTorch 补丁仅保留 IR 复用（`unified_ir_only`）时，单次运行 `T1 / T2 / T3` 为 `25.662 / 20.388 / 19.472 s`，打开全部补丁为 `17.961 / 16.159 / 11.315 s`，核心加速主因是持久化与按块复用。
- **代价与等价性**：`T1`/`T2` 7/7 项 L0 等价性校验全通过；计入图粗化与迁移惩罚后，`objective_us` 比原生高 `3.13%–4.90%`（`S=2048`: `1,084,733` vs `1,051,811 us`；`S=4096`: `1,654,918` vs `1,577,576 us`）。
- **大模型求解质量与 32 卡 CPU 扩展**：`P2-B` 在 8B 模型 16 组配置上将理论目标值差距压至 `-0.338%～-0.139%`（耗时 `4.4–19.8 s`）；`stage15_cpu_audits.json` 的 32 卡 LLaMA-3-8B（`2048→8192`）中，`16×2` 2D 提速 `2.42×`（峰值 RSS `2,613` vs `2,275 MiB`），`4×4×2` 3D 提速 `3.51×`（峰值 RSS `3,528` vs `2,774 MiB`）。

### 3.2 远端真机 GPU 底座（`4 × RTX 3090 24 GiB` PCIe，`b374f7f`，`Qwen3-0.6B`）
统一采用三段式口径 `T_event → T_commit → T_first_correct_step`（数据源：[phase1_quantitative_audits.json](../experiment_results/phase1_quantitative_audits.json)、[e8_followup.json](../experiment_results/e8_followup.json)）：

1. **Sidecar 异步切换（`E6`，Eager 路径）**：
   - `1024 → 2048`：后台编译 `38.74–39.00 s`（对前台步时拖慢仅 `-1.92%`～`+0.19%`），提交停顿 **`0.706 s`**（`T_commit_to_first_correct_step = 1.47 s`，20 步 L2 误差 `0.0`、`rel_L2 = 0.000388`）。相比同步基线 `34.913 s`（+ `step0` `2.030 s`），后台完全隐藏了重配置编译。
   - **诚实暴露的回切与迁移动因**：`2048 → 1024` 回切时因不再钳制 `high=0.25`，提交停顿升至 **`3.336 s`**（其中状态重分片迁移 **`2.805 s`**、本地绑定 `0.523 s`），且紧接着出现 **`4.329 s` 首步预热毛刺**（稳态 `0.870 s`），总计 `7.665 s`。
2. **`torch.compile()` 接入与真实边界（`E8` & `e8_followup`）**：
   - `L=2048` 下 Route 2 + Compile 实现 **0 图断裂**、20 步 Loss 误差 `0.0`、稳态吞吐 **`6,752.84 tokens/s`**（原生编译 `6,664.02 tokens/s`）、峰值显存 **`10.94 GiB`**（较原生省 `1.66 GiB`）。
   - **Compiled 路径真实停顿**：`T_commit_pause = 0.742 s` 之后，冷态 Inductor 编译停顿 **`168.648 s`**（首步总计 `169.861 s`，同后端原生同步冷编译首步为 `205.062 s`）；跨进程命中磁盘缓存 4/4 后首步仍需 **`37.822 s`**（stall `36.616 s`）。
   - **已暴露的框架限制（如实记录）**：`L=1024` 开启 `overlap_scheduling_autofix_cycles=True` 触发 NCCL 集合通信不匹配死锁（`SIGABRT`），关闭通信重叠调度后三阶段动态切换 `1024→2048→1024` 跑通且 Phase 3 命中编译缓存（stall 降 `61.5%`）；`S=4096` 因输出词表 `4.64 GiB` 重分布双缓冲处 OOM，所有 GPU `4K/8K` 运行目前均未通过，需阶段 2 的显存守卫/词表切分解决。
3. **增量状态迁移原型（`E5`）**：
   - 全量迁移 `3,303.50 MB`（参数 `1/3`、`0.536 s` + AdamW `2/3`、`1.064 s`）共 `1.600 s`；`25%` 层变动时迁移量降 `-84.1%`（`4,958.42 → 787.62 MB`）、耗时从 `2.092 → 0.569 s`（`3.67×`）；`4↔2` 卡纯显存内缩扩容（`1.731 s` / `1.933 s`）均以 `0.0` 误差通过。
4. **代价模型体检（`E7`）**：
   - 必须分后端汇报：`S2` 下 Compiled 相关性 $\rho = 1.000$、MAPE `12.39%`（仅 `n=3`）；实际 E0–E6 使用的 Eager 路径下，去重 `n=4` 相关性为 $\rho = 0.400$、MAPE `48.40%`（Top-1 遗憾度 `0%`）；`S3 (Batch=2 < 4)` 暴露 7/8 候选失败/非有限 Loss，是阶段 2 重点攻关目标。

---

## 4. 关键整改清单（Stage 1.5 与 Stage 2 必做）

全部待办项跟踪在 [CHECKLIST.md](../CHECKLIST.md)，核心优先级如下：
1. **统一单一代码库 `loki/`（`d10ad59`）**：消除 `099ba29`（Unified CPU）、`b374f7f`（GPU Sidecar）与 `d10ad59` 三分支分裂，补齐二级缓存有界 LRU 淘汰与 `In-place Rebind` 校验回退。
2. **锚定强动机场景 + 打通长序列防 OOM**：攻克 `S=4096/8192` 真机不 OOM 与 `Batch < world_size` 稳定性，证明在 1D FSDP 劣势/失效场景下的端到端优势。
3. **补齐同条件强基线长跑**：`Async Full Recompile`（同 Sidecar、同 CPU 预算）、有预算 `HotSPa` 缓存、`Pinned`、`1D FSDP`、静态最优 3D、Checkpoint-Restart。
4. **落地支柱 2 完整算法并实测链路竞争**：对偶热启动 $\lambda_{\text{old}}^*$、全局上下界剪枝、差分邻域精修、聚合双缓冲与部分隐藏预算，并在 `2×8` 卡（8B）+ `4×RTX 3090` 上做 3 次重复验证。
