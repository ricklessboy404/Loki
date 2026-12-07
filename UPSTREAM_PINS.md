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

## 2. 模块化 `loki/` 统一上游基线（已锁定）

- **状态**：`LOCKED`（2026-12-07 拍板锁定）
- **上游 Ref**：`origin/kaijian/final-opt-split`（`third_party/autoparallel/` 本地锁定分支 `loki-base`）
- **精确 Commit**：`d10ad59b9bd47cff50a3b185f5bff0df241f649b`（2026-11-05，`Add corrected split-dimension seed search`）
- **与 `origin/main` 的关系**：已变基至 2026-10-19 的 `main`（merge-base `5e0ab948b6a9eaf8ce09da1ee0cf7b7250ba84cc`），较当前 `origin/main`（`2bac0ef`，2026-11-20）落后 25 个修复提交（含 `#536` 重叠调度耗时毫秒单位修复、`#561` 跨桶循环依赖校验等）。
- **本地验证环境（`.venv_repro`）**：`torch 2.11.0+cu128`、`pulp 3.0.2`、`scipy 1.17.1`、`highspy` 未安装（远端 4×3090 环境为 `PyTorch 2.14.1+cu126`）。

### 上游能力分布对比表

| 上游特性 | `loki-base` (`d10ad59`) | `origin/main` (`2bac0ef`) | 其他未合入 Open PR / 分支 |
| :--- | :---: | :---: | :--- |
| `repeated_subgraphs` + `skipped_clusters`（#545/#547） | ✅ 已包含 | ✅ 已包含 | — |
| `apply_prefetch_discount`（#550）+ 按字节显存约束（#551） | ✅ 已包含 | ✅ 已包含 | — |
| `fast_build` + `solve_lp_relaxation` + 懒构造 TRW-S（`ApproximateShardingSolver`） | ✅ 已包含 | ❌ 尚未合入 | PR #521 / #522 |
| `MeasuredCommTable`（用户实测通信校准表） | ❌ 未包含 | ❌ 尚未合入 | `aa0fbcc`（`fmassa` 分支） |
| `HiGHS` MILP 后端 | ❌ 未包含 | ❌ 尚未合入 | Open PR #599 |
| `flex_local_map`（MoE 多候选择优） | ❌ 未包含 | ❌ 尚未合入 | Open PR #518 / #525 |

- **后续升级触发条件**：待上游 PR #521/#522（TRW-S / LP）与 PR #599（HiGHS）正式合入 `meta-pytorch/autoparallel` `main` 后，将 `loki-base` 整体重定基（re-pin）至 `origin/main`。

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
