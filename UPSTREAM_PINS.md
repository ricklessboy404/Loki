# Upstream `meta-pytorch/autoparallel` Version Pins & Overlap Boundaries

本文档记录 Loki 项目所依赖的上游 `meta-pytorch/autoparallel` 具体分支/commit 状态，以及本项目与上游之间的功能边界划分。

---

## 1. 当前已审计的 3 处上游快照分布（2026-12-07 核查）

| 所在位置 | 实际用途 | 上游分支与 Commit Hash | 日期 | 包含/缺失的关键上游能力 |
| :--- | :--- | :--- | :---: | :--- |
| **远端 4× RTX 3090 服务器**<br>`/root/sj-tmp/sepia-20261129/upstream` | 全部真机实验 **`E0–E8`** | `origin/kaijian/final_optimize`<br>`b374f7f`（自 `main` `a54c252` 分叉） | 2026-07-26 | 含 `repeated_subgraphs`、`fast_build`、懒构造 TRW-S（`ApproximateShardingSolver`）、`solve_lp_relaxation`、`apply_prefetch_discount`；缺 `skipped_clusters`（#547）、按字节显存约束（#551）、`MeasuredCommTable`、HiGHS（#599）、`flex_local_map`。 |
| **本地纸面复现副本**<br>`local_repro/upstream_paper/` | 本地 CPU **`P2-A/B/C`** 与 `LokiSolver` 8B 修复 | `origin/kaijian/paper-submission`<br>`099ba293586192f7978cc419902d26e492d1bb53` | 2026-10-12 | 含 TRW-S、`fast_build`、`solve_lp_relaxation`、H100 通信表、早期 `_local_map_regions.py`（含 `flex_local_map` 透传）；缺 `skipped_clusters`（#547）、按字节显存约束（#551）、HiGHS（#599）。 |
| **本地主线镜像**<br>`third_party/autoparallel/` & `local_repro/upstream/` | 本地静态参考目录 | `origin/main`<br>`2bac0ef59652abf5204f3b72502398bff7ffcb54`（PR #594） | 2026-11-20 | 含 `repeated_subgraphs`（#432）、`skipped_clusters`（#545/#547）、`apply_prefetch_discount`（#550）、按字节显存约束（#551）；该快照尚无 `approximate_sharding.py`、HiGHS（#599）与 `flex_local_map` 自动估价。 |

> **说明**：为保障 `E0–E8` 与 `P2` 历史实验可复现性，严禁覆盖修改 `local_repro/upstream_paper/` 与 `remote_backup/` 基线脚本。

---

## 2. 模块化 `loki/` 目标统一上游基线（待第 2 步更新）

- **目标拉取分支**：`meta-pytorch/autoparallel` `origin/main`（将在拉取审计后更新具体 commit hash、日期及功能矩阵）。
- **状态**：`PENDING_FETCH_AUDIT`

---

## 3. 功能边界与代码标注规范

1. **直接复用 `autoparallel` 基线（不重写、不包装为核心创新）**：
   - 单次图内重复子图折叠（`repeated_subgraphs` / `get_identical_regions`）与未折叠簇诊断（`skipped_clusters`）
   - 底层单次静态求解引擎（懒构造 TRW-S / LP relaxation / HiGHS / PuLP-CBC）
   - 按字节加权参数显存约束、`apply_prefetch_discount`、实测通信校准表（`MeasuredCommTable`）、`flex_local_map`
2. **系统工程底座（自研配套，不包装为论文核心创新）**：
   - 显存内增量状态迁移（`E5`）
   - 面向变长防 OOM 的动态激活峰值显存守卫与显存感知激活重计算
3. **Loki 核心差异化机制（上游明确不解决的问题）**：
   - 跨形状/跨网格的在线编译缓存与轻量形状热更新（`T_trace` 免重追，封装调用上游构图，不再整段复制 `ShardingOptimizer.__init__`）
   - 降图期代表层模板化拼接（`T_apply`，对接上游 `cluster_links` / `skipped_clusters`）
   - 独立第 5 进程 Sidecar CPU 隔离 + 源码级跨进程交付（`pack_code`/`bind_code`）+ 通用符号分片算子 `loki::select_shard`
   - 面向在线切换的 `P_old` 迁移代价软摊销与暖启动增量求解
   - `torch.distributed.pipelining` PP + 分层 3D 动态重配置规划（上游已在 PR #439 移除 `graph_pp`）
