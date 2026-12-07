# 任务规范书：Loki 阶段一真机体检——代价估计器排序审计（E7）与 `torch.compile` 接入摸底（E8）

> **使用说明**：本文档面向在训练服务器上直接执行代码与 GPU 实验的 AI 执行者。所有连接方式、实验边界、自变量、因变量、控制变量、测量口径、判定标准与停止条件均已锁定。**严禁擅自更改实验配置、严禁覆盖既有 `E0–E6` 基线脚本、严禁自由发挥追加未列出的探索性实验、严禁使用模糊免责措辞替代明确结论。**

---

## 0. 远端连接规范、执行红线与边界锁定

### 0.1 算家云 SSH 跳板网关连接规范（必须严格遵守）

- **目标网关与凭证**：
  - 主机：`sz-s.suanjiayun.com`
  - 端口：`2020`
  - 用户名：`<REDACTED_SSH_USER>`（真实凭证仅本地保存，不入库 Git）
  - 密码：`<REDACTED_SSH_PASSWORD>`
- **远端工作目录**：`/root/sj-tmp/sepia-20261129`
- **连接方式硬约束**：算家云跳板网关禁用 `exec` 通道，且存在二级交互提示与容器挂载延迟。**禁止**使用单条 `ssh host "cmd"` 或缺少二次回车的脚本；**必须**使用 Python `paramiko` 的 `invoke_shell` 按以下固定 6 步时序握手进入目标服务器 shell：

```python
ch = client.invoke_shell(width=160, height=48)
ch.settimeout(30)
ch.recv(8192)                 # 1. 读取网关首屏（“请选择操作服务器”）
ch.sendall(b"0\n")            # 2. 输入服务器序号 0 并回车
time.sleep(3)                 # 3. 等待 3 秒响应二级提示
ch.sendall(b"\n")             # 4. 单独再按一次回车确认
time.sleep(10)                # 5. 等待 10 秒完成容器 shell 挂载
ch.sendall(b"echo PROJECT_''SHELL_READY\n")  # 6. 利用单引号拆分区分网关回显与真实执行输出

buf = bytearray()
while b"PROJECT_SHELL_READY" not in buf:
    chunk = ch.recv(4096)
    if not chunk:
        raise EOFError("SSH 通道已关闭")
    buf.extend(chunk)
```

### 0.2 启动前环境核对与文件隔离红线

1. **启动前核对**：进入 `/root/sj-tmp/sepia-20261129` 后，执行前置检查并记录以下元数据：
   - `nvidia-smi` 输出，确认 `4 × RTX 3090` 均空闲且无残留 Python/NCCL 进程；
   - Python 版本、PyTorch 版本（`torch.__version__`）、CUDA 版本、NCCL 版本；
   - 确认目录内 `plan_3090.py`、`runtime_helpers.py`、`loki_handoff_code.py`、`profile-0.json`–`profile-3.json` 存在，记录其修改时间戳或 SHA-256 摘要。
2. **禁止覆盖基线文件**：
   - **严禁**修改或覆盖远端已有 `E0–E6` 脚本、`loki_handoff_code.py`、`plan_3090.py`、`runtime_helpers.py` 或 `third_party/autoparallel` 上游源码。
   - 本次新建两个完全独立的实验脚本（或配套独立辅助模块）：
     - `exp_e7_estimator_audit.py`
     - `exp_e8_compile_probe.py`
   - 所有原始结果 JSON、运行日志与绘图产出必须回传至本地工作区对应路径（见第 4 节）。

### 0.3 停止、止损与科研诚信红线

1. **禁止无限重试**：每个子实验最多允许 `1` 次因脚本自身语法或路径 Bug 导致的修复重跑；若在规定配置下触发 OOM、`AssertionError`、`RuntimeError` 或缓存未命中（Cache Miss），必须完整记录原始异常堆栈、触发配置与状态标记（`OOM` / `FAIL` / `CACHE_MISS` / `CACHE_PREWARM_BLOCKED`），**立即停止该用例并转入下一用例**。
2. **严禁数据美化与重复刷分**：严禁挑选有利样本、隐瞒负面结果或用重复策略刷高排序相关系数。若不同配置生成了完全相同的并行方案，必须按第 2.2 节的去重规则同时汇报全部样本与去重样本两套指标，并以去重后唯一策略集作为拍板依据。
3. **按时收口**：当第 4 节规定的全部产出文件均已生成且第 2.4、3.3 节的全部判定均完成输出后，**任务立即结束并汇报结果**，不得擅自加测其他模型（如 7B/8B）、其他硬件或未列出的长轨迹实验。

---

## 1. 公共控制变量（Control Variables）

所有实验组必须严格固定以下控制变量，不得擅自更改：

| 控制项 | 固定配置 |
| :--- | :--- |
| **硬件环境** | 单机 `4 × NVIDIA GeForce RTX 3090 (24 GiB)` |
| **软件环境** | 服务器现有环境（预期 Python `3.13.5`，PyTorch `2.14.1+cu126`，CUDA `12.6`，NCCL `2.29.3`，Meta `AutoParallel` + 远端 Loki 现有代码） |
| **模型与损失定义** | `Qwen3-0.6B`（28 层，本地目录 `qwen/`），直接使用 `plan_3090.py` 中的 `TrainingLoss(config)` |
| **混合精度与优化器** | `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)`；`torch.optim.AdamW(..., lr=1e-4, foreach=True)` |
| **3090 代价模型校准** | 严格复用 `plan_3090.py` 中的 `calibrated_model(4)`（读取 `profile-0.json`–`profile-3.json`）与 `cost_model="measured"` |
| **随机种子与确定性输入** | 权重初始化种子固定 `20261126`，输入 Token 序列种子固定 `53000 + step`（直接复用 `runtime_helpers.py` 的 `initialize` 与 `local_tokens`） |
| **稳态步时与显存测量口径** | 每次稳态测量固定先执行 `5` 步预热（不计入稳态），再连续执行 `20` 步完整训练（前向 + 反向 + `optimizer.step()` + `zero_grad()`）；每步前后均执行 `torch.cuda.synchronize()` 与 `dist.barrier()`。取 4 卡每步最大墙钟耗时 `max_rank_step_s` 组成 20 个样本，汇报中位数 `median_step_ms`、均值 `mean_step_ms`、4 卡最大峰值显存 `peak_mem_gib`（通过 `torch.cuda.max_memory_allocated()` 测量），以及吞吐 $\text{Throughput} = \frac{\text{Batch} \times S}{\text{median\_step\_ms} / 1000}\text{ tokens/s}$ |

---

## 2. 实验 E7：代价估计器（Estimator）真机排序体检

### 2.1 实验目的

检验 Meta `AutoParallel` 在经过 `calibrated_model(4)` 硬件校准后的算子级解析代价估计器，对不同并行切分方案所预测的**步时相对排序**是否与 `4 × RTX 3090` 真机实测步时一致，从而给出客观拍板：后续分层 3D/PP 规划应继续沿用该解析代价模型（`KEEP_ANALYTICAL`），还是切换为轻量 Profile-based 实测查表（`SWITCH_TO_PROFILE_LUT`）。

### 2.2 自变量与实验矩阵（3 个负载场景 × 8 个候选策略 = 24 个测量点）

#### （1）负载场景（覆盖短序列、长序列高压与小 Batch 受限体制）

| 场景 ID | 活跃 GPU 数 | 全局 `Batch` | 序列长度 $S$ | 场景角色 |
| :--- | :---: | :---: | :---: | :--- |
| **`S1`** | `4` | `4` | `1024` | 常规短序列训练负载 |
| **`S2`** | `4` | `4` | `2048` | 长序列显存/通信高压负载（**主评估场景**） |
| **`S3`** | `4` | `2` | `2048` | `Batch < world_size` 受限体制（迫使探索非纯 DP/FSDP 的 2D 张量切分） |

#### （2）候选策略集合（每个场景固定构造以下 8 类策略，拉出真实性能梯度）

| 候选 ID | 语义名称（用于图表与汇报） | 设备网格 `Mesh` | 约束配置与构造方法 |
| :--- | :--- | :---: | :--- |
| **`C1`** | `1D FSDP (Unconstrained)` | `(4,)` `("outer",)` | `add_parameter_memory_constraint(low=None, high=None)` |
| **`C2`** | `1D FSDP (Mem <= 25%)` | `(4,)` `("outer",)` | `add_parameter_memory_constraint(low=None, high=0.25)` |
| **`C3`** | `2D Auto (Unconstrained)` | `(2, 2)` `("outer", "inner")` | `add_parameter_memory_constraint(low=None, high=None)` |
| **`C4`** | `2D Auto (Mem <= 50%)` | `(2, 2)` `("outer", "inner")` | `add_parameter_memory_constraint(low=None, high=0.50)` |
| **`C5`** | `2D Auto (Mem <= 30%)` | `(2, 2)` `("outer", "inner")` | `add_parameter_memory_constraint(low=None, high=0.30)` |
| **`C6`** | `2D Auto (Mem <= 25%)` | `(2, 2)` `("outer", "inner")` | `add_parameter_memory_constraint(low=None, high=0.25)` |
| **`C7`** | `2D Tensor-Parallel Biased` | `(2, 2)` `("outer", "inner")` | 在 `(2, 2)` 网格下构造显式倾向 `inner` 轴张量切分的 2D 策略：优先通过 `AutoParallel` 的 `add_parameter_memory_constraint` 或参数/层节点策略过滤，强制所有 Transformer `Linear` 权重参数沿 `inner` 轴为 `Shard(...)`（若某层线性参数不支持或无解，记录具体原因并改用仅保留 `inner` 非 `Replicate` 策略的合法方案），模拟人工 `DP=2 × TP=2` 策略，并由同一 `ShardingOptimizer` 评估其解析代价 |
| **`C8`** | `Stale Plan Replay` | `(2, 2)` `("outer", "inner")` | 跨长度错配反面样本：在 `S2` 与 `S3` 中加载 `S1` 下 `C3` 求得的策略方案索引并在当前输入形状的 `ShardingOptimizer` 上重新评估预测总代价与真机步时；在 `S1` 中加载 `S2` 下 `C3` 求得的策略方案重放评估 |

#### （3）去重诚实性约束与双执行后端真机对照

1. **策略去重校验**：
   - 对每个场景内的 8 个候选策略，计算其全图策略决策向量（按节点拓扑顺序提取 `(node_name, chosen_strategy_index)` 并计算 SHA-256 签名 `plan_hash`）。
   - 若某候选 `Ci` 与先前的 `Cj` 具有完全相同的 `plan_hash`，必须在结果 JSON 中将 `Ci` 的 `duplicate_of` 字段设为 `"Cj"`；在统计排序相关性与 `Regret_top1` 时，**必须同时计算并汇报“全部可行样本（raw）”与“去重后唯一策略集（dedup）”两套口径，并以去重集合为准做最终判定**。
2. **双后端真机对照（Eager vs. `torch.compile`）**：
   - 全部场景（`S1`、`S2`、`S3`）的所有可行去重候选均在 **Eager 模式**（当前 `apply_placement` + `parallel_model_fn`）下完成 `5` 步预热 + `20` 步同步实测。
   - 对主场景 **`S2 (Batch=4, S=2048)`** 的去重可行候选（至少包含 `C1`、`C3`、`C6`、`C7`、`C8` 中不重复且未 OOM 的代表策略，目标覆盖 $\ge 5$ 个独立方案），额外使用 **`torch.compile(pm, backend=autoparallel_backend(enable_ac=False, overlap_scheduling=True))`** 测量编译后 `5` 步预热 + `20` 步同步稳态步时，以检验解析模型在 Eager 与 TorchInductor 融合执行两种真实后端下的排序准确性差异。

### 2.3 因变量与量化统计口径

1. **单位核查（必做前置校验）**：执行脚本前须查看远端 `autoparallel/cost_models/` 与 `optimize_sharding.py` 返回的 `cost` 单位（`us` 还是 `ms`），在 JSON `unit_verification` 字段记录源码依据，并将全部预测值统一换算为 **`ms`**：
   - `pred_total_ms`（解析模型预测单步总耗时）
   - `pred_compute_ms`（预测计算耗时分量，包含显存读写与 FLOP 耗时）
   - `pred_comm_ms`（预测通信耗时分量，包含集合通信与重分布迁移）
2. **每个 `(场景, 候选)` 必须记录的字段**：
   - `plan_hash`、`duplicate_of`、`status`（`PASS` / `OOM` / `FAIL`）、`error_message`（若有）
   - `pred_total_ms`、`pred_compute_ms`、`pred_comm_ms`
   - `real_eager_median_ms`、`real_eager_mean_ms`、`real_eager_p90_ms`、`real_eager_peak_mem_gib`、`real_eager_throughput_tps`
   - `real_compile_median_ms`、`real_compile_mean_ms`、`real_compile_peak_mem_gib`、`real_compile_throughput_tps`（`S2` 必测；其余可选填 `null`）
   - `start_loss`、`end_loss`（确保真实参与有效前反向迭代，非空跑）
3. **逐场景（按 `dedup` 与 `raw` 两套口径）计算以下 5 项审计指标**：
   - **Spearman 秩相关系数 $\rho$**：预测步时向量与真机步时向量之间的 Spearman 相关系数（范围 `[-1, +1]`）。
   - **Kendall 秩相关系数 $\tau$**：预测排序与真机排序之间的 Kendall's $\tau_b$（范围 `[-1, +1]`）。
   - **Top-1 选优遗憾度 $\text{Regret}_{\text{top1}}$（`%`）**：
     $$\text{Regret}_{\text{top1}} = \frac{T_{\text{real}}(c^*) - \min_{c \in \mathcal{C}} T_{\text{real}}(c)}{\min_{c \in \mathcal{C}} T_{\text{real}}(c)} \times 100\%, \quad c^* = \arg\min_{c \in \mathcal{C}} T_{\text{pred}}(c)$$
   - **成对倒挂率 $\text{PIR}_{\text{all}}$ 与显著差异成对倒挂率 $\text{PIR}_{>5\%}$（`%`）**：统计所有有序对 $(c_i, c_j)$ 中真机耗时更小但预测耗时更大的比例；$\text{PIR}_{>5\%}$ 仅在 $\frac{|T_{\text{real}}(c_i) - T_{\text{real}}(c_j)|}{\min(T_{\text{real}}(c_i), T_{\text{real}}(c_j))} > 5\%$ 的显著差距策略对上计算。
   - **绝对误差百分比 $\text{MAPE}$（`%`）与系统性比例偏置 $\text{BiasRatio}$**：
     $$\text{MAPE} = \frac{1}{N} \sum_{c \in \mathcal{C}} \frac{|T_{\text{pred}}(c) - T_{\text{real}}(c)|}{T_{\text{real}}(c)} \times 100\%, \quad \text{BiasRatio} = \text{median}\left(\frac{T_{\text{pred}}(c)}{T_{\text{real}}(c)}\right)$$

### 2.4 拍板判定标准（必须输出唯一代码）

按**去重有效集合（`dedup`）**对照下列客观阈值，在 JSON 与最终报告中给出唯一判定代码：
- **`KEEP_ANALYTICAL`**：主场景 `S2`（在 Eager 与 Compiled 两种后端之一的主评估口径中，优先看 `Compiled`，同时要求 `Eager` 不发生剧烈反转）及可用场景均值同时满足 $\rho \ge 0.80$ 且 $\text{Regret}_{\text{top1}} \le 5.0\%$。结论：解析模型排序可靠，直接沿用于后续分层 3D/PP 规划。
- **`SWITCH_TO_PROFILE_LUT`**：主场景 `S2` 满足 $\rho < 0.70$ 或 $\text{Regret}_{\text{top1}} > 10.0\%$（或各场景平均 $\rho < 0.70$）。结论：解析公式排序失真严重，后续转向轻量 Profile-based 实测查表替代解析步时模型。
- **`BORDERLINE_REVIEW`**：指标落在上述两档之间（例如 $0.70 \le \rho < 0.80$ 或 $5.0\% < \text{Regret}_{\text{top1}} \le 10.0\%$）。必须逐一列出偏差来源（计算偏差、通信偏差或未建模重叠/融合效应），供下一步人工决策。

---

## 3. 实验 E8：`torch.compile`（TorchInductor）接入、缓存命中与 Sidecar 衔接摸底

### 3.1 实验目的

1. 量化 Meta `AutoParallel` 官方推荐链路 `torch.compile(pm, backend=autoparallel_backend(...))` 在 `4 × RTX 3090` 上的冷编译耗时、稳态吞吐增益、以及打开原生 Selective AC 后能否在 `S=4096` 消除 OOM。
2. 测量动态序列长度切换（`1024 → 2048 → 1024`）时 Inductor 磁盘缓存的真实命中情况与重编译停顿。
3. 验证 Loki 路线 2（[loki_handoff_code.py](loki_handoff_code.py) 的 `pack_code` + `bind_code`）与 TorchInductor 分段编译的兼容性、吞吐表现与数值一致性，并单次探针验证 Sidecar 后台预热共享磁盘缓存是否可行。

### 3.2 实验组设置（共 4 组，不得增减）

#### E8-1：官方标准链路冷编译、稳态收益与 `S=4096` 原生 AC 探针
- **固定配置**：`4 × RTX 3090`，`Mesh=(2, 2)`，`Batch=4`，`param_budget_high=0.25`（沿用标准 2D 策略配置）。
- **对比矩阵（共 7 个独立冷启动测量点）**：
  - 在 `S ∈ {1024, 2048}` 下，分别冷启动测试以下 3 种执行模式：
    1. `Eager Baseline`（直接执行 `apply_placement` 生成的模块，不调用 `torch.compile`，无 AC）；
    2. `Standard Compiled (AC=Off)`：调用 `torch.compile(pm, backend=autoparallel_backend(enable_ac=False, overlap_scheduling=True))`；
    3. `Standard Compiled (AC=On)`：调用 `torch.compile(pm, backend=autoparallel_backend(enable_ac=True, ac_stage_size_in_GiB="auto", overlap_scheduling=True))`。
  - 在 `S = 4096` 下，仅冷启动探针测试上述第 3 种模式 `Standard Compiled (AC=On)`，检验打开原生激活重计算后是否仍 OOM，还是可以稳定跑通 `5` 步预热 + `20` 步稳态训练。
- **缓存隔离**：每次冷启动测试前**必须清空并重新指定全新的独立 `TORCHINDUCTOR_CACHE_DIR`**，确保测出真实无缓存的冷编译耗时。
- **观测指标**：`T_autoparallel_compile_s`（图构图+规划+降图耗时）、`T_step0_total_s`（含首次前向+首次反向 Inductor 编译）、`T_step0_fw_s`、`T_step0_bw_s`、`T_steady_median_ms`、`T_inductor_cold_s = T_step0_total_s - (T_steady_median_ms / 1000)`、`throughput_tps`、`peak_mem_gib`、`start_loss`、`end_loss`、`status`（`PASS` / `OOM` / `FAIL`）。

#### E8-2：双向动态切换与 Inductor 持久化缓存命中测试
- **执行轨迹**：在**同一个长跑 4 卡 `torchrun` 进程**中，显式启用环境变量：
  - `TORCHINDUCTOR_FX_GRAPH_CACHE=1`
  - `TORCHINDUCTOR_AUTOGRAD_CACHE=1`
  - `TORCHINDUCTOR_CACHE_DIR=/tmp/loki_e8_cache_<run_id>`（启动前清空）
  使用 `autoparallel_backend(enable_ac=False, overlap_scheduling=True)`，按顺序连续跑完以下 3 个阶段：
  1. `Phase 1 (Cold S=1024)`：构建 `S=1024` 并行模块并执行 `torch.compile`，训练 `5` 步；
  2. `Phase 2 (Switch to Unseen S=2048)`：重新配置 `S=2048` 并行模块（权重与优化器状态迁移后执行 `torch.compile`），训练 `10` 步；
  3. `Phase 3 (Return to Seen S=1024)`：重新切回 `S=1024` 并行模块（状态迁移后再次执行 `torch.compile`），训练 `10` 步。
- **观测指标**：每个阶段分别记录：
  - `T_graph_reconfig_s`（重配+迁移耗时，不含 `torch.compile` 首步懒编译）
  - 首步耗时 `T_step0_total_s`（拆分 `T_step0_fw_s` 与 `T_step0_bw_s`）
  - 后续稳态步（第 `1..N-1` 步）的中位数步时 `T_steady_median_ms` 与逐步耗时数组 `step_times_ms`
  - 后端编译停顿 $T_{\text{inductor\_stall}} = T_{\text{step0\_total\_s}} - T_{\text{steady\_median\_ms}} / 1000$
  - 缓存命中证明：开启 `TORCH_LOGS="cache"` 或解析缓存统计日志，明确输出 Phase 3 是否发生 `Cache Hit`（记录 `phase3_cache_hit: true/false`、磁盘缓存目录前后体积及相对 Phase 1 的编译停顿缩减比例）。

#### E8-3：Loki 路线 2（Sidecar 纯源码交图 `bind_code`）+ TorchInductor 分段编译衔接
- **测试机制**：基于远端已验证通过的路线 2（`loki_handoff_code.py`：`pack_code` + `bind_code` + `loki::select_shard`），在不破坏跨卡源码字节一致性的前提下，在 `bind_code` 内部对解包得到的纯函数 `fw_fn` 和 `bw_fn` 分别使用 `torch.compile(..., backend="inductor")` 封装（可额外记录开启与不开启 `autoparallel.compile._INDUCTOR_OVERLAP_PATCHES` 是否兼容及是否存在 graph break）。
- **执行场景**：沿用 `E6` 单向切换口径——`4 × RTX 3090`，`Mesh=(2, 2)`，`Batch=4`，`S=1024` 稳态运行后，在 Sidecar 准备完成 `S=2048` 代码包并下发至 4 卡执行 `bind_code` + `migrate` + `torch.compile` 分段封装，随后在 `S=2048` 连续训练 `20` 步。
- **对照组与观测指标**：
  - 同源状态分叉对比：以“路线 2 Eager 版本（无 `torch.compile`）”为精度对照基线；以 `E8-1 Standard Compiled (AC=Off)`（`S=2048`）为稳态吞吐参考。
  - 必须记录：`package_bytes`、`sidecar_bg_s`、`T_commit_pause_s`（`bcast + bind_code + migrate + barrier`）、首步编译停顿 `T_inductor_stall_s`（区分 `fw` 与 `bw`）、`T_steady_median_ms`、`throughput_tps`（及相对 E8-1 标准编译的吞吐差 `%`）、`peak_mem_gib`、20 步 `max_loss_error` 与全模型分片参数全局 `relative_l2` 误差、以及是否发生 `graph_break` 或与 `loki::select_shard` 算子不兼容报错。

#### E8-4：Sidecar 后台预热共享 Inductor 缓存单次探针
- **测试目的**：验证能否由独立后台进程（使用与前台相同的 `TORCHINDUCTOR_CACHE_DIR`、相同的 `fw_fn` / `bw_fn` 源码包，在单卡 CUDA 上下文中或独立预热进程中触发一次 Inductor 编译落盘）提前生成 `S=2048` 的内核磁盘缓存，从而使随后接管该代码包的前台 4 卡进程在首步直接命中缓存。
- **严格止损边界**：
  - 仅允许测试标准 `TORCHINDUCTOR_CACHE_DIR` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1` 机制；**严禁**修改 PyTorch Inductor 内部缓存 Key 生成逻辑源码。
  - 若在独立 CPU Sidecar（无真实 CUDA 设备，仅 `FakeStore`）中直接触发 Inductor 报错（如要求 CUDA 设备或真实 Triton 编译上下文），记录原始报错并降级验证“利用预热后生成的缓存目录是否可被 Rank 0–3 跨进程共享命中”（例如记录同一台机器上先落盘一次后的跨进程 Cache Hit 表现）。
  - 必须输出：`prewarm_mode`（`sidecar_cpu` / `gpu_prewarm_cross_rank`）、`prewarm_status`（`PASS` / `CACHE_MISS` / `CACHE_PREWARM_BLOCKED`）、命中前（来自 E8-3）vs 命中后的前台 `T_inductor_stall_s`、以及若未命中时的 Cache Key 差异日志摘要。

### 3.3 拍板判定标准（必须输出唯一代码）

按实测数据对照下列阈值，在 JSON 与最终报告中给出唯一判定代码：
- **`ADOPT_COMPILE_FULL`**：`E8-1` 中 `Standard Compiled (AC=Off)` 稳态吞吐较 `Eager Baseline` 提升 $\ge 15\%$；`E8-3` 路线 2 + Inductor 稳定跑通 20 步无崩溃且 `max_loss_error <= 1e-2`；且通过 `E8-4` 预热或 `E8-2` 缓存命中可将切图后 Inductor 首步停顿压至 $\le 5.0\text{ s}$。
- **`ADOPT_COMPILE_CACHED`**：`E8-1` 稳态吞吐提升 $\ge 15\%$ 且 `E8-2` 回切已见形状缓存命中有效（停顿大幅下降），但未见新形状的首次 Inductor 编译无法在无 GPU 干扰下从前台消除（`T_inductor_stall > 5.0 s`）。结论：将 `torch.compile` 纳入完整执行对比，并在论文中严格区分“图重配置停顿（Loki 压至 <1 s）”与“后端内核首次编译停顿（已见形状走磁盘缓存秒切）”。
- **`DEFER_COMPILE`**：发生无法绕过的框架级崩溃（如 `_ReplaySavesPartitioner` / `loki::select_shard` / NCCL 与 Inductor 冲突），或稳态吞吐提升 $< 10\%$ 却带来不可接受的切换编译停顿（$> 30\text{ s}$ 且回切亦无法命中缓存）。
- **`BORDERLINE_REVIEW`**：覆盖上述三档未完全命中的所有边界空档（例如：无框架崩溃但稳态吞吐提升落在 `10%–15%` 区间；稳态吞吐达标但 `E8-2` 回切缓存未命中或 `E8-3` 路线 2 出现局部精度/图断层；或提升 $< 10\%$ 但切换编译停顿 $\le 30\text{ s}$）。落入此档时，必须完整保留全部实测数值并逐项拆解原因（吞吐收益、缓存命中率、路线 2 兼容性与停顿拆解），供人工拍板。

---

## 4. 预期产出清单（全部产出必须可机器读取且路径明确）

实验结束后，必须在仓库 `experiment_results/` 目录下（远端执行后同步回本地同名目录）生成以下全部文件并汇报：

1. **原始结构化数据（JSON）**：
   - `experiment_results/e7_estimator_audit.json`：包含环境元数据、`unit_verification`、硬件校准参数、`S1`/`S2`/`S3` 全部 24 个测量点的完整预测拆解与实测结果（含 `plan_hash`、`duplicate_of`、Eager 与 Compiled 两组实测指标）、`dedup` 与 `raw` 两套口径下的 5 项统计指标，以及最终判定代码（`decision_code`）。
   - `experiment_results/e8_compile_probe.json`：包含 `E8-1`（含 `S=4096` AC 探针）、`E8-2`（3 阶段切换逐步耗时、编译拆分与缓存命中核查）、`E8-3`（路线 2 + Inductor 耗时、吞吐与 20 步精度）、`E8-4`（预热缓存探针结果与命中日志摘要），以及最终判定代码（`decision_code`）。
2. **执行日志**：
   - `experiment_results/e7_e8_run.log`：完整保留标准输出与标准错误（含精确时间戳、关键参数与原始异常栈）。
3. **可视化图表产出（保存至 `experiment_results/figures/`，严格遵循顶会绘图规范）**：
   - **严禁使用内部代号**：所有图表的坐标轴刻度、图例、柱顶标注和标题中，**严禁出现 `E7`、`E8`、`S1`、`S2`、`S3`、`C1`–`C8`、`E8-1`–`E8-4` 等内部编号**，必须使用人类可直接理解的语义化英文命名并标明物理单位。
   - **严禁把多维组合硬塞进单张普通柱状图横轴**，按以下指定图型绘制：
     1. `experiment_results/figures/fig13_estimator_rank_audit.png`（**双子图诊断图：散点相关性图 + 分组横向对照条形图**）：
        - 左子图（**Predicted vs. Measured Step Time**）：横轴为 `Analytical Predicted Step Time (ms)`，纵轴为 `Measured Step Time (ms)`，绘制 $y=x$ 理想参考虚线，按负载条件（`B=4, Seq=1024`、`B=4, Seq=2048 (Eager)`、`B=4, Seq=2048 (Compiled)`、`B=2, Seq=2048`）分颜色与形状标注，并在角落标出去重后关键统计值（`Spearman rho`、`Top-1 Regret`）。
        - 右子图（**Strategy Ranking under High Pressure (`B=4, Seq=2048`)**）：纵轴为去重后各策略的语义名称（例如 `"1D FSDP (Unconstrained)"`、`"2D Auto (Mem <= 25%)"`、`"2D Tensor-Parallel Biased"`、`"Stale Plan Replay"`），横轴为 `Step Time (ms)`，并排对比 `Analytical Prediction`、`Measured (Eager)` 与 `Measured (TorchInductor)`。
     2. `experiment_results/figures/fig14_torch_compile_overhead_and_cache.png`（**双子图对比图：阶段堆叠柱状图 + 吞吐显存双轴图**）：
        - 左子图（**Reconfiguration & Kernel Compile Stall Breakdown**）：横轴仅放 4 个语义清晰的切换场景（`Cold Start (Seq=1024)`、`Switch to Unseen (Seq=2048)`、`Return to Cached (Seq=1024)`、`Sidecar Route-2 + Inductor`），纵轴为 `Stall Latency (s)`，按 `Graph Reconfiguration`、`Inductor Forward Compile`、`Inductor Backward Compile`、`Bind & State Migration` 四段堆叠，柱顶标注总耗时与缓存命中状态（`Cache Hit` / `Cold`）。
        - 右子图（**Steady-State Throughput & Peak Memory (`Seq=2048` & `Seq=4096` AC)**）：分组柱状图对比 `Eager Baseline`、`TorchInductor (Standard)`、`TorchInductor + Selective AC`、`Loki Route-2 + Inductor`，左纵轴为 `Throughput (tokens/s)`，右纵轴折线/标记点展示 `Peak Memory (GiB)`，并在图中标注 `Seq=4096 + Selective AC` 的实测状态（`PASS` 数值或 `OOM`）。
4. **量化汇总报告**：
   - 在最终回复中输出 3 张清晰的 Markdown 对比表（分别对应 `E7` 分场景排序审计结果、`E8-1/E8-2` 官方编译与缓存命中结果、`E8-3/E8-4` 路线 2 衔接与预热结果），明确写出两个唯一判定代码及真实根因拆解，禁止使用“尚不能说明”、“仅供参考”等模棱两可的推诿性措辞。
