# Experiment Results Index (`experiment_results/`)

> **管理原则**：顶层仅保留**最新权威结果**与**当前绘图脚本直接读取的数据**；早期 Sepia (`E0–E4`)、被干净复测替代的噪声跑分、以及原始 `.log` 全部移入 [`archive/`](archive/)，**不删除任何失败、OOM 或反面消融证据**（严守 [AGENTS.md](../AGENTS.md) §3）。

---

## 一、活跃权威结果（顶层文件）

### 1. Stage 1.5 审计与干净统计（2026-12-10 最新）
| 文件 | 环境与上游 | 状态 | 核心内容 |
| :--- | :--- | :---: | :--- |
| [unified_3stage_clean_stats.json](unified_3stage_clean_stats.json) | 本地 CPU `FakeStore` (`099ba29`), `Qwen3-0.6B` | PASS (n=3) | **控制面 Unified 权威中位数**：`1024→2048` `30.55 s` (`4.54×`)，`2048→4096` `28.07 s` (`4.66×`)，`4096→2048` `18.84 s` (`7.37×`) |
| [stage15_cpu_audits.json](stage15_cpu_audits.json) | 本地 CPU `FakeStore` (`099ba29`) | 部分 PASS | CR-3 补丁 vs IR 复用归因（`unified_ir_only` vs `unified_full`）；CR-10 32 卡 8B 2D/3D 扩展性 PASS；注：`cr1_8b_constrained` 因缺少 `autoparallel.apply_ac` 报错 `ERROR` |
| [phase1_quantitative_audits.json](phase1_quantitative_audits.json) | 汇总审计 `E0–E8` / `P2` | PASS | `E5` 字节分解（BF16 参数占 `1/3`）、`E0–E8` 统一三段式时间线、`E7` Eager/Compiled 并列审计与候选数曲线、L0/L1/L2 等价性口径 |
| [e8_followup.json](e8_followup.json) | `4 × RTX 3090` (`b374f7f`) | 混合 | `autofix_cycles=True` 触发 NCCL 死锁 (`FAIL_NCCL_DEADLOCK_SIGABRT`)；关 overlap 后动态切换 `1024→2048→1024` `PASS`；`S=4096` 词表 `4.64 GiB` `OOM` |

### 2. 远端 `4 × RTX 3090` 真机底座（`b374f7f`, `Qwen3-0.6B`）
| 文件 | 对应阶段 | 状态 | 核心内容 |
| :--- | :---: | :---: | :--- |
| [e5_online_migration.json](e5_online_migration.json) | E5 | PASS | 显存内增量状态迁移（`25%` 改动量 `-84.1%`、`0.569 s`）与 `4↔2` 纯显存内弹性切换（`1.73 s / 1.93 s`），10 步 Loss 误差 `0.0` |
| [e6_async_overlap.json](e6_async_overlap.json) | E6 | 混合 | `Async-Multi` (`+2,087%`) 与 `Async-Rank0` (`+1,634%`) 干扰实测，以及 Sidecar 隔离对比（绘图脚本 `plot_fig8_fig9.py` 依赖） |
| [e6_handoff_routes_summary.json](e6_handoff_routes_summary.json) | E6 | 对比汇总 | `GraphPickler` 失败、路线 1 PG 崩溃、路线 2 源码级交付 `0.706 s` 提交停顿汇总（绘图脚本依赖） |
| [e6_sidecar_route2_rank0.json](e6_sidecar_route2_rank0.json) | E6 | PASS | Sidecar 路线 2 静态切换 `1024→2048` 详细步时轨迹（提交停顿 `0.706 s`、后台 `39.00 s`） |
| [e6_sidecar_dyn_route2_rank0.json](e6_sidecar_dyn_route2_rank0.json) | E6 | PASS | 双向切换 `1024→2048→1024`（回切含 `2.805 s` 迁移 + `4.329 s` 首步预热，绘图脚本依赖） |
| [e7_estimator_audit.json](e7_estimator_audit.json) | E7 | 审计 | `S1/S2/S3` 候选排名体检（1D FSDP vs 2D、`S3 B=2` 7/8 失败、Eager vs Compiled 相关性，绘图脚本依赖） |
| [e8_compile_probe.json](e8_compile_probe.json) | E8 | 混合 | `torch.compile()` 稳态 `6,752.8 tokens/s`、冷/暖 Inductor 停顿 `168.65 / 36.62 s`、`S=4096` OOM（绘图脚本依赖） |
| [stage1_report.md](stage1_report.md) | E7/E8 | 报告 | Stage 1 真机体检文字报告 |

### 3. 本地 CPU 诊断与 8B 模拟（`099ba29`）
| 文件 | 对应阶段 | 状态 | 核心内容 |
| :--- | :---: | :---: | :--- |
| [p2a_diagnostics.json](p2a_diagnostics.json) | P2-A | PASS | 早期错配诊断（`+323` 次集合通信 / `+72%` 字节）与 `759→192` 零通信验证（`plot_p2_results.py` 依赖） |
| [p2b_cpu_scaling.json](p2b_cpu_scaling.json) | P2-B | PASS | `0.6B / 4B / 8B` 两阶段精修后提速 `2.89×–6.34×`，8B 差距 `-0.34%～-0.14%`（`plot_p2_results.py` 依赖） |
| [p2c_expressiveness_ceiling.json](p2c_expressiveness_ceiling.json) | P2-C | PASS | `8 × H100` 代价模型下 8B 表达力边界分析（`plot_p2_results.py` 依赖） |

### 4. 已生成图表目录
- [figures/](figures/)：`fig1`–`fig14` 中文/原始版论文与报告配图
- [figures_en/](figures_en/)：`fig1`–`fig4` 英文版 Loki 配图

---

## 二、归档目录说明（`archive/`）

| 归档子目录 | 包含内容 | 归档原因 |
| :--- | :--- | :--- |
| [archive/noisy_or_superseded/](archive/noisy_or_superseded/) | `unified_3stage_mvp.json`、`reconfig_graph_mvp.json`、`e2_plan_and_oom.byte_freeze_002.json`、`e3_nccl_*.run1_no_control.json` | 12/09 含游戏后台 CPU 干扰的单次运行（已被 `unified_3stage_clean_stats.json` 替代）、单阶段旧原型、已淘汰 `+111.92%` 硬冻结反面消融、早期无对照组 run1 |
| [archive/early_sepia_e0_e4/](archive/early_sepia_e0_e4/) | `e0_baseline.json` ～ `e4_elastic_4to2_gpu.json`、`gpu_2k_*.json`、`gpu_oom_4k/8k_*.json`、`_all_summary_results.json`、`canonical-source-hashes.json` | 早期 Sepia 命名阶段 `E0–E4` 实验与 `4K/8K` OOM 历史原始记录（完整保留供溯源） |
| [archive/raw_logs/](archive/raw_logs/) | `e5_e6_run.log`、`e6_*.log`、`e7_e8_run_summary.txt`、`_e4_e2e_4gpu_log_tail.txt`、`e8_followup_raw/`、`debug.log` | 原始训练控制台日志与子实验原始 JSON 碎片（汇总结论已提炼至顶层文件） |
