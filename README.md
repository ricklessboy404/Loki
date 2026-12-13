# Loki：面向动态大模型训练的在线参数化自动并行重配置系统

> **当前阶段（2026-12-13）**：已完成 Stage 1（`E5–E8`、`P2-A/B/C`）、控制面三阶段统一原型（`Loki Unified`）及 Stage 1.5 初审量化审计；2026-12 ～ 2027-01 中旬优先完成课程/期末考试，1 月中旬起按 [LOKI_DESIGN_AND_ROADMAP.md](docs/LOKI_DESIGN_AND_ROADMAP.md) 推进模块化 `loki/` 代码库建设，主攻 **EuroSys 2028 Spring（CCF-A）**（2027-04-20 Go/No-Go，保底 PACT/ICPP 2027）。

---

## 一、最新文档速查（从这里看起）

| 想看什么 | 权威文档 | 说明 |
| :--- | :--- | :--- |
| **总体设计、最新实测与投稿路线** | [docs/LOKI_DESIGN_AND_ROADMAP.md](docs/LOKI_DESIGN_AND_ROADMAP.md) | **主文档**（合并了主线设计、部分隐藏带宽预算、最新实测与 4 阶段工期） |
| **EuroSys 初审方向体检报告** | [docs/reviews/EURO_SYS_DIRECTION_REVIEW.md](docs/reviews/EURO_SYS_DIRECTION_REVIEW.md) | 2026-12-10 独立审稿意见（直面三分支分裂、`1D FSDP` 基线、补丁剥离与强基线缺口） |
| **待办清单与验收门槛** | [CHECKLIST.md](CHECKLIST.md) | 按 Stage 1 / 1.5 / 2 / 3 / 4 追踪全部待办与主动放弃边界 |
| **按时间线的研发流水账** | [RESEARCH_LOG.md](RESEARCH_LOG.md) | 每次实验设计、变更、正负面实测与决策记录 |
| **上游版本锁定与重叠边界** | [UPSTREAM_PINS.md](UPSTREAM_PINS.md) | 说明 `b374f7f`（GPU）、`099ba29`（CPU Unified）与 `d10ad59`（`loki-base`）三者边界 |
| **项目规范与红线** | [AGENTS.md](AGENTS.md) | 沟通、科研诚信、泛化性、图表规范及算家云 SSH 规范 |

---

## 二、最新权威实验结果速查

详情与全部文件清单见 [**experiment_results/README.md**](experiment_results/README.md)（严格区分以下两套环境，**不混表对比**）：

- **本地 CPU 控制面（`099ba29` + `FakeStore`，`Qwen3-0.6B`）**：
  - [unified_3stage_clean_stats.json](experiment_results/unified_3stage_clean_stats.json)：3 次重复中位数——原生 `S=2048` `138.75 s` → Unified **`30.55 s`**（**4.54×**）；原生 `S=4096` `130.85 s` → Unified **`28.07 s`**（**4.66×**）；切回已见 `4096→2048` **`18.84 s`**（**7.37×**）。
  - [stage15_cpu_audits.json](experiment_results/stage15_cpu_audits.json)：PyTorch 补丁 vs IR 复用归因拆解（CR-3），及 LLaMA-3-8B 32 卡 2D/3D 扩展性（`2.42×` / `3.51×`）。
- **远端 `4 × RTX 3090` GPU 底座（`b374f7f`，`Qwen3-0.6B`）**：
  - [phase1_quantitative_audits.json](experiment_results/phase1_quantitative_audits.json)：统一三段式口径 `T_event → T_commit → T_first_correct_step`、`E5` 字节分解（实测 BF16 参数占 **`1/3`**）、`E7` 分 Eager（$\rho=0.400$）与 Compiled（$\rho=1.000$）对照及 L0/L1/L2 等价性。
  - [e8_followup.json](experiment_results/e8_followup.json)：`torch.compile()` 闭环消融（关闭通信重叠后三阶段动态切换通过，开启 `autofix_cycles` 触发 NCCL 死锁，`S=4096` 因输出词表 `4.64 GiB` OOM）。

---

## 三、仓库目录结构

| 目录 | 定位与内容 |
| :--- | :--- |
| [local_repro/](local_repro/) | 本地可复现源码与实验脚本（含 `loki_unified_graph.py`、`loki_reconfig_graph.py`、`loki_plan.py`、`loki_trace.py`、`loki_apply.py`、`exp_*.py` 及绘图脚本） |
| [docs/](docs/) | 活跃设计文档、审稿报告及归档目录（历史提案/任务书/早期 Sepia 文档均已移入 [docs/archive/](docs/archive/README.md)） |
| [experiment_results/](experiment_results/) | 活跃权威结果 JSON、论文图表 `figures/` / `figures_en/`，以及归档目录 `archive/`（完整保留噪声/早期的/OOM/失败记录） |
| [figures/](figures/) | 架构示意图（`fig_async_sidecar_timeline.png`）及已归档的 2026-11-30 组会幻灯片 |
| [remote_backup/](remote_backup/) | 远端 `4 × RTX 3090` 实验源码备份（`E0–E8`、Sidecar `loki_e6_route2.py`、`loki_handoff_code.py` 等） |
| [paper/](paper/) | 论文 LaTeX 草稿（待 Stage 4 按统一主线重写） |
| [handoff/](handoff/) | 架构/执行交接记录与桥接脚本 |
| [third_party/](third_party/) | 上游 `meta-pytorch/autoparallel` 镜像（`loki-base` 锁定在 `d10ad59`） |
