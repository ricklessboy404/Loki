# EuroSys PC Direction Review: Loki (Online Reconfiguration for Operator-Level Auto-Parallel Training)

- **Reviewer Role**: Role B — Independent EuroSys (CCF-A) Program Committee Direction Reviewer
- **Review Date**: 2026-12-10
- **Reviewed Materials**:
  - Planning & Design Docs: `docs/LOKI_REVIEW_PROPOSAL.md`, `docs/LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md`, `CHECKLIST.md`, `RESEARCH_LOG.md`, `UPSTREAM_PINS.md`, `paper/main.tex`, `AGENTS.md`
  - Source Code: `local_repro/loki_unified_graph.py`, `local_repro/loki_plan.py`, `local_repro/loki_trace.py`, `local_repro/loki_apply.py`, `local_repro/loki_reconfig_graph.py`, `local_repro/loki_e5.py`, `local_repro/loki_common.py`, `local_repro/exp_e4_e2e_and_elastic.py`, `local_repro/exp_unified_3stage_mvp.py`, `remote_backup/loki_handoff.py`, `remote_backup/loki_handoff_code.py`, `remote_backup/loki_e6_route2.py`, `remote_backup/runtime_helpers.py`, `third_party/autoparallel/`
  - Archived Results: `experiment_results/stage1_report.md`, `e0_baseline.json`, `e5_online_migration.json`, `e6_async_overlap.json`, `e6_handoff_routes_summary.json`, `e6_sidecar_route2_rank0.json`, `e6_sidecar_dyn_route2_rank0.json`, `e7_estimator_audit.json`, `e8_compile_probe.json`, `p2a_diagnostics.json`, `p2b_cpu_scaling.json`, `p2c_expressiveness_ceiling.json`, `unified_3stage_mvp.json`, `_all_summary_results.json`

---

## 1. Executive Verdict & Overall EuroSys Bar Assessment

**Overall Verdict (Current State): REJECT (Clear Reject as currently constituted; Weak Reject / Borderline ceiling even after planned Stage 1.5 fixes unless core architecture and motivation are rebuilt).**

At EuroSys (CCF-A), a systems paper must demonstrate (1) a **real, unavoidable systems problem** backed by hardware reality rather than an artificial constraint, (2) a **coherent, general, unified system abstraction** (not a bag of framework-specific workarounds), and (3) **end-to-end empirical proof** on realistic multi-GPU / multi-node workloads against strong same-backend baselines.

In its current state, **Loki fails all three criteria** for five top-line reasons:

1. **[Fatal] The System Described in `LOKI_REVIEW_PROPOSAL.md` Does Not Exist as One Runnable System (Three-Way Codebase Split + Unbuilt Pillar 2)**:
   Control-plane numbers (`16.34 s` / `21.31 s` / `43.33 s`) come from `local_repro/loki_unified_graph.py` running **only on Windows CPU `FakeStore`** against `upstream_paper` (`099ba29`), whereas GPU async handoff numbers (`0.706 s`) come from `remote_backup/loki_e6_route2.py` running on **`4 × RTX 3090`** against `b374f7f`, `third_party/autoparallel` is pinned to a third commit `d10ad59`, `loki_e5.py` uses an unintegrated Rank-0 gather/scatter `relay()`, and **Pillar 2's core algorithms** ($\lambda_{\text{old}}^*$ warm-start, bound pruning, delta refinement, bucketed double-buffered migration, contention-discounted partial hiding) **are not implemented anywhere** (`last_lam` is a dead key at `loki_unified_graph.py:773`, and `amortize_steps=30` is hardcoded).
2. **[Fatal] Motivating Premise Is Contradicted by Loki's Own GPU (`E7`) and 8B (`P2-C`) Measurements**:
   Loki's GPU experiments (`E0`, `E4`, `E6`, `E8`, `unified_3stage_mvp.py`) hardcode a 2D mesh `(2, 2)` and `[(Shard(0), Replicate())]`. Yet in `experiment_results/e7_estimator_audit.json`, simple **1D FSDP (`Mesh=(4,)`, `C1`)** achieves **`2,603.87 tokens/s`** (`S1: L=1024`) and **`4,676.98 tokens/s` eager / `8,435.86 tokens/s` compiled** (`S2: L=2048`, peak `8.48 GiB`), outperforming Loki's forced 2D `(2, 2)` plan (`6,752.84 tokens/s` compiled, `10.94 GiB` in `E8-3`) by **+24.9% throughput while using 2.46 GiB less memory** — with **zero** cross-shape reconfiguration needed between `L=1024` and `L=2048`! Similarly, in `p2c_expressiveness_ceiling.json` (`8×H100`, `LLaMA-3-8B`, `Batch=8`, Selective AC), `Free Per-Op` ties pure `FSDP` (`DP=8, TP=1`) within **`0.00073%`** at `16K` and **`0.00031%`** at `32K`.
3. **[Fatal] Severe "Frankenstein Stitching" and "Engineering Patch Dressed as Academic Innovation"**:
   A line-by-line audit of `loki_trace.py`, `loki_plan.py`, `loki_apply.py`, `loki_handoff_code.py`, and `loki_unified_graph.py` reveals at least **9 PyTorch/AutoParallel bug workarounds and monkey-patches** (e.g., `fast_fx_namespace` fixing FX $O(N^2)$ naming, `skip_redundant_gm_recompile` no-op-ing `GraphModule.recompile`, `pack_code`/`bind_code` bypassing `GraphPickler`'s `_opaque_obj0` / PG `'1'` crash, `loki::select_shard` bypassing PyTorch's broken `compile_on_one_rank=True` `AssertionError`, `fast_estimate_strategy_runtime_cost` skipping `FlopCounterMode` on 0-FLOP ops). Packaging PyTorch-version-specific workarounds as Pillar 1 violates `AGENTS.md` §9.2 and will be rejected immediately by a EuroSys PC.
4. **[Fatal] Missing Strong Same-Condition Baselines & Masked `T_first_correct_step` Latency**:
   `LOKI_REVIEW_PROPOSAL.md` compares `0.706 s` commit pause against `34.913 s` synchronous reconfiguration, without testing the most obvious baseline: **`Async Full Recompile`** (running unmodified upstream AutoParallel in the same CPU-isolated Sidecar!) or a **budgeted `HotSPa`-style multi-graph cache** or **`Pinned` fixed-parameter layout** or **`1D FSDP`**. Furthermore, `0.706 s` only holds on `1024->2048` Eager when parameters were already pre-sharded (`high=0.25`, moving only `12 MB` in `0.159 s`). On `2048->1024`, commit pause jumps to `3.336 s` plus a **`4.329 s` step-0 warmup spike** (`7.665 s` total), and under `torch.compile()` (`E8-3`/`E8-4`), `T_inductor_stall_s` is **`168.648 s`** cold and **`36.616 s`** even with `4/4` disk cache hits.
5. **[Major] Widespread Quantitative Inconsistencies & Evaluation Thinness**:
   `1/6` vs `1/3` parameter bytes; `16.34 s` (unarchived) vs `21.31 s` (external path) vs `43.33 s` (`unified_3stage_mvp.json`); `+3.1%–4.9%` worse analytical objective vs claimed `+6.7%` GPU throughput gain (`4,821.7 vs 4,519.3 tokens/s` where `13.11 GB` vs `11.95 GB` was used); `E7` Eager `ρ=0.400` / `MAPE=48.4%` and `S3` (`B=2`) 7/8 crashes downplayed behind `n=3` Compiled `ρ=1.000`; `4×RTX 3090` PCIe-only `0.6B` single GPU model; no `S=4096/8192` working GPU run (all `4K/8K` GPU runs OOMed).

---

## 2. Dimension 1: Problem Definition & Motivation

### 2.1 Is Online Operator-Level Auto-Parallel Reconfiguration Truly Compelling?

The proposal motivates Loki with three dynamic regimes (`LOKI_REVIEW_PROPOSAL.md` §1.1, `paper/main.tex` §1): (1) GRPO/RLHF variable-length rollouts, (2) long-context curriculum / multimodal token-ratio shifts, and (3) 30–120 s cloud spot preemption grace periods. While dynamic workloads are real, **Loki has not yet established why operator-level auto-parallel *recompilation* is necessary or superior to simpler alternatives**:

1. **Against Pure 1D FSDP / Context Parallelism**:
   - On `4 × RTX 3090` (`Qwen3-0.6B`), `e7_estimator_audit.json` proves that `1D FSDP` (`C1`, `Mesh=(4,)`) dominates `2D Auto` (`Mesh=(2,2)`) at both `S=1024` (`2,603.9 vs 2,042.6 tokens/s`, **+27.5%**) and `S=2048` (`8,435.9 vs 6,662.1 tokens/s` compiled, **+26.6%**; `8.48 GiB vs 11.95–12.60 GiB`).
   - On `8 × H100` (`LLaMA-3-8B`, `Batch=8`, Selective AC), `p2c_expressiveness_ceiling.json` shows `Free Per-Op` improves over `1D FSDP` (`DP=8, TP=1`) by only `+2.17%` at `2K`, `+0.53%` at `8K`, `+0.0007%` at `16K`, and `+0.0003%` at `32K`.
   - **PC Verdict**: If simple `1D FSDP` matches or beats 2D operator-level auto-parallelism on both `0.6B` (GPU) and `8B` (CPU model), then **no cross-shape compiler reconfiguration is needed at all** — dynamic shapes can just use `dynamic=True` FSDP/CP! Loki MUST demonstrate regimes where 1D FSDP *provably fails or degrades severely* (e.g., `Batch < world_size` forcing TP/SP, tight memory forcing activation/parameter trade-offs without OOM, or asymmetric multi-node bandwidths where 2D/3D beats FSDP) AND prove its auto-parallelizer actually stays stable there (note that in `E7 S3` where `Batch=2 < world_size=4`, **7 out of 8 candidates failed**, with `C3/C4/C6/C7` producing non-finite loss!).
2. **Against Offline Multi-Graph Bucketing (HotSPa-style)**:
   - `LOKI_REVIEW_PROPOSAL.md` §1.2 dismisses HotSPa as unable to handle continuous variable lengths or elastic meshes. However:
     - First, in RL/GRPO, sequences are almost universally padded/packed to discrete buckets (e.g., `1K, 2K, 4K, 8K`) or micro-batched via Sequence/Context Packing (e.g., `ByteScale`), because `torch.compile()` itself cannot handle arbitrary unseen shapes without a `168.65 s` cold Inductor stall (`E8-3`) or `36.62 s` cached stall (`E8-4`)!
     - Second, Loki's own Unified control plane incurs an **`82.11 s` cold start** (`65.71 s + 16.40 s` on CPU; `152.05 s` = `122.99 s + 29.06 s` in `unified_3stage_mvp.json`), plus `30–39 s` Sidecar prep (`e6_handoff_routes_summary.json`) per unseen shape, plus `168.6 s` if Inductor is used. If there are only `4–8` common buckets or `2–3` phase transitions in a training run, offline bucketing or even `Async Full Recompile` amortizes easily. Loki must quantitatively show the **workload regime** (number of transitions, unseen shape/mesh combinations, memory budget of keeping $k$ graphs vs 1 persistent graph) where online reconfiguration beats a budgeted HotSPa cache.
3. **Against Manual 3D + Live Handoff (Megatron-LM + LiveR / Parcae / TrainMover)**:
   - Manual 3D systems have ~0 s planning time (`paper/main.tex` line 58 admits this!). So why pay an `82 s` cold start and `10–20 s` background compilation tax + `+3.1%–10.96%` planner approximation gap (`P2-B`)? The only legitimate answer is **model generality without manual parallelization rewrites** (and heterogeneous/constrained regimes where per-op sharding beats uniform 3D templates, e.g. `Named TP+SP` in `P2-C`). Yet Loki only ever ran **one standard dense model (`Qwen3-0.6B`)** on GPU!

---

## 3. Dimension 2: Core System Innovation & Anti-Frankenstein / Anti-Engineering-Patch Audit

### 3.1 Anti-Frankenstein Audit: One Unified Abstraction or Seven Stitched Prototypes?

The design documents claim Loki has one unified thesis: *"Parameterized Delta Evolution"* (`LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md` §2.2), cleanly split into Pillar 1 (Persistent Parameterized IR + Sidecar) and Pillar 2 (Old-State-Guided Delta Search + Partial Hiding). **Inspecting the actual code reveals that this unity exists only on paper.** Currently, Loki is a **Frankenstein stitching of disconnected, version-incompatible prototypes**:

| Component | Actual Code Location | Upstream Commit Dependency | Integrated with Rest of Loki? | Actual Mechanism & Reality |
| :--- | :--- | :--- | :--- | :--- |
| **`T_trace` Cache** | `local_repro/loki_trace.py` | `b374f7f` / `099ba29` | Used by `E4`/`E6` (`b374f7f`), partially replaced in `loki_unified_graph.py` | Captures `dynamic=True` graph, mutates `sym_size` nodes into concrete ints (`loki_trace.py:197-202`), manually allocates `ShardingOptimizer.__new__` (`loki_trace.py:228-262`). |
| **`LokiSolver`** | `local_repro/loki_plan.py` | `b374f7f` / `099ba29` | Used by `E4`/`E6`/`P2`, subclassed by `UnifiedLokiSolver` | Weak-op contraction (`_STRONG_OP_NAMES`), two-stage coarsen->refine, hardcoded `amortize_steps=30` (`line 182`), heuristic `estimate_adaptive_param_budget_high`. |
| **`T_apply` Template** | `local_repro/loki_apply.py` | `b374f7f` | Used by `E4`/`E6`, **abandoned/replaced** in `loki_unified_graph.py` | Regex-parses module paths (`_INDEXED_BLOCK_RE`), runs 2-pass `make_fx` per unique block, monkey-patches `GraphModule.recompile` to no-op. |
| **Unified 3-Stage IR** | `local_repro/loki_unified_graph.py` + `loki_reconfig_graph.py` | **`099ba29` ONLY** (`p2_compat.py`) | **ISOLATED**: Does NOT run on GPU (`b374f7f`), NO Sidecar, NO Route 2, NO `select_shard` | 1,679-line rewrite replacing `loki_apply` with micro-GM caches (`collective_cache`, `decomp_op_cache`, `view_op_cache`) + 6 ad-hoc solver dicts + dead `last_lam` (`line 773`). |
| **Sidecar + Route 2** | `remote_backup/loki_e6_route2.py` + `loki_handoff_code.py` | **`b374f7f` ONLY** | **ISOLATED**: Uses old `loki_trace`/`loki_apply`, NOT `UnifiedReconfigurableGraph` | Spawns 5th CPU process (`FakeStore`), monkey-patches `Shard._replicate_to_shard`, exports `gm.code` Python strings, `.replace()`s PG names & `select_shard`, runs `exec(compile())` on ranks. Hardcoded 2D `(outer, inner)` mesh (`lines 44-48`). |
| **State Migration** | `local_repro/loki_e5.py` vs `remote_backup/runtime_helpers.py` | `b374f7f` | **DISCONNECTED**: `E5` `relay()` is NOT used in `E6` or `E4`! | `loki_e5.py:63-94` implements a **centralized Rank-0 gather/scatter `relay()`** over P2P `send`/`recv`. Meanwhile `E6`/`E4` call `runtime_helpers.py:99` `migrate()`, which simply calls `DTensor.redistribute()` per tensor sequentially! |
| **Pillar 2 & PP/AC** | `docs/LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md`, `CHECKLIST.md` Stage 2 | `d10ad59` (planned) | **UNBUILT** | Dual warm-start $\lambda_{\text{old}}^*$, bound pruning, delta-neighborhood refinement, bucketed double-buffering, contention-discounted partial hiding, `torch.distributed.pipelining` PP, 2-level 3D, memory-aware AC — **zero lines implemented**. |

**Why this is fatal for EuroSys**: A reviewer opening the artifact will immediately see that `UnifiedReconfigurableGraph` (CPU `FakeStore` on `099ba29`), `Sidecar + Route 2` (GPU on `b374f7f`), `loki_e5.py` (Rank-0 relay), and `third_party/autoparallel` (`d10ad59`) are **four separate islands**. Worse, the planned additions (`PP`, `2-level 3D`, `AC`, `double-buffered migration`, `dual warm-start`, `bound pruning`) read like taking one piece from Alpa (2-level DP+ILP), one piece from HotSPa/PipeSwitch (bucketed async migration), one piece from LiveR (background process handoff), and wrapping them around PyTorch AutoParallel patches.

### 3.2 Anti-Engineering-Patch Audit: Bug Workarounds Dressed as Academic Innovation

`AGENTS.md` §9.2 explicitly prohibits packaging "bypassing third-party library bugs, internal serialization errors, or implementation limitations" as core academic contributions. Inspecting the codebase exposes **nine concrete instances** where Loki is currently patching around PyTorch / AutoParallel limitations:

1. **Source-Level Handoff (`pack_code` / `bind_code`, `loki_handoff_code.py:127-287`) — Workaround for `GraphPickler` & `RegionalOutputCode` Bugs**:
   - In `e6_handoff_routes_summary.json:26,102`, `E6-Async-Sidecar` failed with `AttributeError: 'GraphModule' object has no attribute '_opaque_obj0'` (caused by `FakeTensorMode` `WeakValueDictionary` closures inside `node.meta['val']`), and `Route 1` (`pack_stripped`) failed on Rank 1 with `RuntimeError: Could not resolve the process group registered under the name 1` (because PyTorch's `BundledAOTAutogradSerializableCallable` embeds Rank 0's local PG name `'1'`/`'3'` in opaque serialized bytes).
   - **Audit Finding**: Extracting `gm.code` as a Python string, doing `.replace(repr(PG_OUTER), ...)` (`loki_handoff_code.py:181-186`), and running `exec(compile(code_str))` wrapped in `torch.autograd.Function` is an **ad-hoc serialization bypass for PyTorch `2.14.1` `GraphPickler`/`RegionalOutputCode` defects**, not a fundamental compiler IR contribution. Note also that `.replace()` on generated Python source strings is brittle (what if `PG_OUTER` is absent or a model has 1D/3D mesh or PP stages?).
2. **`loki::select_shard` & `rank_generic_sharding` (`loki_handoff_code.py:17-93`) — Workaround for Broken `compile_on_one_rank=True`**:
   - Upstream PyTorch *already intends* rank-generic single-rank lowering via `torch.compiler.config.compile_on_one_rank=True` (used in `loki_common.py:245`!). It crashed in PyTorch `2.14.1` `torch/_functorch/partitioners.py:1756` with `AssertionError: Expected current_device_default to be a tensor` (`e6_handoff_routes_summary.json:51`).
   - **Audit Finding**: Monkey-patching `Shard._replicate_to_shard`, `_StridedShard._replicate_to_strided_shard`, and `Shard._to_partial_tensor` (`loki_handoff_code.py:84-86`) to emit a custom op `loki::select_shard(..., axis_id, ...)` and later string-replacing `"torch.ops.loki.select_shard.default"` (`line 201`) is **re-implementing PyTorch's broken `compile_on_one_rank=True` via global monkey-patching**. Moreover, `rank_generic_sharding` hardcodes `group_to_axis` to 3 groups (`outer`, `inner`, `WORLD`, `lines 44-48`), breaking on 1D meshes, 3D meshes, and Pipeline Parallelism!
3. **`skip_redundant_gm_recompile` (`loki_apply.py:591-611`) & `_fast_copy_descriptors_and_rename_placeholders` (`loki_unified_graph.py:141-155`) — Upstream Codegen Waste Fix**:
   - Globally monkey-patching `torch.fx.GraphModule.recompile` to return a dummy `PythonCode("", {}, {})` because `autoparallel` uses `torch.fx.Interpreter.boxed_run` (`loki_apply.py:595-597`) and calls `recompile()` ~9 times uselessly. That is a textbook upstream PR bugfix (`19.63 s -> 16.71 s` in `e3_aot_skip_recompile.json`), NOT a research contribution.
4. **`fast_fx_namespace` (`loki_unified_graph.py:94-138`) — PyTorch FX $O(N^2)$ Naming Bugfix**:
   - Monkey-patching `torch.fx.graph._Namespace.create_name` to use `_base_count[base]` instead of linear probing. Pure PyTorch FX performance bugfix.
5. **`_fast_cleanup_graph_no_recompile` (`loki_apply.py:53-65`) — Inductor `patterns.apply(g)` API Fix**:
   - Passing `gm.graph` instead of `gm` to `patterns.apply()` to avoid per-match `gm.recompile()`. Pure engineering fix.
6. **`fast_estimate_strategy_runtime_cost` + `compute_dedup` (`loki_plan.py:66-97`, `loki_unified_graph.py:186-247`) — Upstream Uncached Loop Fix**:
   - Upstream `ApproximateShardingSolver` calls `FlopCounterMode` / `tree_flatten` repeatedly inside Python loops for 0-FLOP ops (`mul`, `view`, `unsqueeze`) and recomputes `estimate_strategy_comms_cost` across identical `(placements, bytes, contig, mesh)` tuples (`_edge_matrix_lazy`, `loki_unified_graph.py:429-496`). Memoizing pure functions and short-circuiting 0-FLOP ops is standard Python optimization of an unoptimized prototype (`upstream`), not an algorithmic insight.
7. **Sidecar Single-Process Broadcast (`loki_e6_route2.py`, `LOKI_REVIEW_PROPOSAL.md:38`) — Fixing Upstream's Non-Deterministic Rank Split**:
   - `stage1_report.md` / `RESEARCH_LOG.md:139` admits `E7 S2/C4` exposed that upstream running 4 independent heuristic solvers caused NCCL deadlock (`1,048,576` vs `512` elements). Solving once in one process and broadcasting is basic distributed systems hygiene, not a novel contribution. (Furthermore, `E6-Async-Multi` failed `+2,087%` simply because 4 unconstrained solver processes thrashed CPU cores without `taskset`; it still achieved **`0.187 s` commit pause** with `0.0` loss error — faster than Route 2's `0.706 s`!)
8. **Fixing Loki's Own Coarsening Bugs (`loki_plan.py:326`, `RESEARCH_LOG.md:121-125`)**:
   - The 8B `+2.2%–+24.7%` degradation fix (`set(mapping.values()) == set(v_outs)` and removing the `domain <= 1` BP skip) was fixing defects introduced by Loki's own Stage-1 coarsening.
9. **`overlap_scheduling_autofix_cycles=True` (`e8_compile_probe.json`, `RESEARCH_LOG.md:142`)**:
   - `E8` failed at `L=1024` due to PyTorch Inductor's experimental overlap scheduler bug (`cyclic extra dep`).

**Summary on Innovation**: Stripping away the 9 PyTorch/AutoParallel bugfixes and unbuilt Stage-2 plans leaves only **three real technical mechanisms**:
1. **Cross-shape persistent symbolic-to-concrete IR + `ShardingOptimizer` strategy-skeleton/factor caching** (`loki_trace.py` + `loki_unified_graph.py` Stage 1 & Stage 2 memoization),
2. **Repeated-block micro-template / slot-instantiated sharding lowering** (`loki_apply.py` + `loki_unified_graph.py` Stage 3),
3. **Migration-cost-amortized, memory-bounded online planning + asynchronous Sidecar overlap** (`loki_plan.py` + `loki_e6_route2.py`).

To meet the **EuroSys bar**, these must be unified into **one clean, PyTorch-version-agnostic abstraction** (e.g., *Reuse & Invalidation Contract for Persistent Parameterized Parallel IR* + *Cost- and Contention-Aware Online Transition Decision: Pin-vs-Migrate & Switch-or-Skip*) — and **not** sold via `GraphPickler` / `recompile()` / `create_name()` patches.

---

## 4. Dimension 3: Story Logic & Internal Self-Consistency

Cross-checking `docs/LOKI_REVIEW_PROPOSAL.md`, `docs/LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md`, `CHECKLIST.md`, `RESEARCH_LOG.md`, `paper/main.tex`, code, and JSONs exposes **10 concrete internal contradictions**:

1. **Three Incompatible Reported Control-Plane Speeds (`43.33 s` vs `21.31 s` vs `16.34 s`)**:
   - Committed repo artifact `experiment_results/unified_3stage_mvp.json` reports Unified `T1 (1024->2048)` = **`43.33 s`** (`edge_dedup_cache_size: 0`, `cold_build_s: 122.99 s`, `init_solve_s: 29.06 s`).
   - `RESEARCH_LOG.md:192` reports **`21.31 s`** (stored outside the repo at `C:\Users\Administrator\Documents\Codex\2026-12-09\...`).
   - `LOKI_REVIEW_PROPOSAL.md:75` and `RESEARCH_LOG.md:222` report **`16.34 s`** (`cold_build_s = 65.71 s + 16.40 s = 82.11 s`), which is **not bound to any JSON file in the repository**, and all three are `n=1` single runs on a Windows laptop CPU (`i7-12700H`) with `FakeStore`.
2. **Dead State & Unimplemented Claims in `loki_unified_graph.py`**:
   - `LOKI_REVIEW_PROPOSAL.md:47` and `LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md:54` claim dual warm-start of both $\lambda_{\text{old}}^*$ and `msg_old`. Yet in `loki_unified_graph.py:773`, `"last_lam": None` is initialized and **never read or written anywhere in the file** (`UnifiedLokiSolver` still runs 12-round Lagrangian bisection from scratch via inherited `LokiSolver._solve`).
   - Furthermore, `LOKI_REVIEW_PROPOSAL.md:52` claims to replace hardcoded `amortize_steps=30` with contention-discounted bandwidth budgets, while `loki_plan.py:182` and `loki_unified_graph.py:1093,1114` still hardcode `amortize_steps=30`.
3. **Analytical Objective Degradation (`+3.1%–4.9%`) vs Claimed GPU Throughput Gain (`+6.7%`)**:
   - In `unified_3stage_mvp.json`, Loki's `objective_us` at `S=2048` (`1,084,733.3 us`) and `S=4096` (`1,654,917.9 us`) is **`+3.13%`** and **`+4.90%` worse** than Native (`1,051,810.9 us` and `1,577,576.4 us`). `LOKI_REVIEW_PROPOSAL.md:83` attributes this to "migration cost and coarsening" (noting `Unified` and `Loki Current` get identical objectives), even though `B1-Full` vs `E2a-Coarsen` without migration already differed by `+1.76%` (`1,002,305 vs 1,019,970 us`) and `P2-B` differed by `+5.71%–+10.96%`.
   - Contradictorily, `RESEARCH_LOG.md:88` / `CHECKLIST.md:63` claims `E2a/E2b` achieves **`4,821.7 / 4,818.9 tokens/s`** on GPU — **`+6.7%` faster** than `B1-Full`'s `4,519.3 tokens/s` (`_all_summary_results.json:1169,1263`)! Worse, `_all_summary_results.json:1216` shows that running the **exact same `full.exact.json` plan** with `use_sepia_apply=True` (`4,647.8 tokens/s`) vs `False` (`4,519.3 tokens/s`) changes GPU throughput by `+2.84%`, and `E2a` used `13.108 GiB` peak memory vs `11.950 GiB` for `B1-Full` (`+1.16 GiB`!). Comparing step times across different memory footprints and different lowering codepaths while claiming a `+6.7%` win undermines credibility.
4. **Cherry-Picked `0.706 s` Commit Pause vs `3.336 s + 4.329 s` (Return) and `168.648 s / 36.616 s` (Compiled)**:
   - `LOKI_REVIEW_PROPOSAL.md:89` headlines **`0.706 s` (`49.4×`)** pause for `1024 -> 2048`. Yet in the same `E6` dynamic run (`e6_sidecar_dyn_route2_rank0.json`), switching back `2048 -> 1024` incurs **`3.336 s`** commit pause (`2.805 s` migration) **followed immediately by a `4.329 s` first-step warmup spike** (`post[0].seconds = 4.329 s` vs steady `0.870 s`), totaling **`7.665 s`** before reaching steady-state speed!
   - Under `torch.compile()` (`E8-3`/`E8-4`, `e8_compile_probe.json`), `T_commit_pause_s = 0.742 s` is followed by **`T_inductor_stall_s = 168.648 s`** cold (`T_step0_total_s = 169.861 s`) and **`36.616 s`** even with `4/4` disk cache hits (`T_step0_total_s = 37.822 s`). Thus `T_first_correct_step` is **169.9 s / 37.8 s**, NOT `0.742 s`.
5. **Hidden `high=0.25` Constraint Bias Masking `Pinned vs Migrate` on `1024 -> 2048`**:
   - Why was `migrate_s` only `0.159 s` (`1024 -> 2048`) in `E6` (`e6_sidecar_route2_rank0.json`) and `12 MB` (`3` params) in `E0` (`B1-Full`, `e0_baseline.json`)? Because `loki_common.py:182` hardcodes `high=0.25` at `S=1024`, and `loki_e6_route2.py:75` explicitly clamps `rec_high = min(0.25, ...)` at `target_L == 2048`! Both `1024` and `2048` are already forced to fully shard parameters across `(2, 2)`, so **`Pinned` and `Migrate` barely differ on `1024 -> 2048`**! Conversely, on `2048 -> 1024`, `loki_e6_route2.py:75` stops clamping (`budget_info["recommended_high"] = 1.0`), triggering `2.805 s` of unsharding migration (`migrate_s`) for unclear throughput benefit (remember in `E0`, `B2-FrozenHT-Pinned` with `0 B` migration actually got `4,470.9 tokens/s` vs `B1-Full` `4,277.2 tokens/s`!).
6. **`1/6` vs `1/3` Migration Byte Ratio**:
   - `LOKI_REVIEW_PROPOSAL.md:51` and `LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md:75` claim BF16 weights are **`1/6`** of total state and AdamW states are `66%–85%`. Yet `e5_online_migration.json` (`e5_1_all`) measures `param_bytes = 1,101,166,080` (`1,050.15 MB`) and `opt_bytes = 2,202,335,880` (`2,100.31 MB`) — weights are **`1/3` (`33.3%`)** of total bytes, and `loki_plan.py:183` uses `adam_state_byte_factor = 3.0` (`1 + 2 = 3×`). (The `1/6` figure assumes FP32 master weights, which PyTorch `BF16` AdamW without AMP/Megatron-FP32-optimizer does not store in `adam.state`.)
7. **`E7` Estimator Audit Cherry-Picking (`ρ=1.000` on `n=3` vs `ρ=0.400` Eager & `S3` Crashes)**:
   - `LOKI_REVIEW_PROPOSAL.md:95` cites only "Top-1 regret 0%, compiled MAPE 12.4% (`n=3`)" while omitting that in the actual Eager execution path used by `E0–E6`, `S2 (B=4, L=2048)` dedup Spearman $\rho$ is **`0.400`** with **`MAPE = 48.40%`** (`PIR = 33.3%`, `PIR>5% = 20.0%`), `S1` dedup MAPE is **`60.51%`** (`ρ=0.700`), and `S3 (B=2, L=2048)` failed **7 out of 8 candidates** (`stage1_report.md:48-54`, including 4 non-finite losses)!
8. **`loki_e5.py` Centralized Rank-0 Relay vs `runtime_helpers.py` `DTensor.redistribute()`**:
   - `LOKI_REVIEW_PROPOSAL.md` §3.2 presents `E5` (`0.569 s`, `-84.1%`) as Loki's incremental migration engine, while `loki_e5.py:63-94` implements a custom Rank-0 gather/scatter `relay()` that is **never called** by `loki_e6_route2.py` or `exp_e4_e2e_and_elastic.py` (which call `runtime_helpers.py:99` `migrate()`, doing per-tensor `DTensor.redistribute()`).
9. **Stale `paper/main.tex` (`Sepia`, PPoPP 10-page template, `[TODO]`s)**:
   - `paper/main.tex` still claims "sub-5-second reconfiguration" for synchronous `Sepia` (`line 111`), calls `solver="approx"` `"ILP"` (`line 73`, `92`), and has `[TODO]` in Abstract and Sections 3–8.
10. **Missing `e4_e2e_4gpu_trajectory.json` & Unverified `S=4096/8192` GPU Execution**:
    - `exp_e4_e2e_and_elastic.py:342` writes `e4_e2e_4gpu_trajectory.json`, which is absent from `experiment_results/`; meanwhile `gpu_oom_4k_*` and `gpu_oom_8k_*` in `_all_summary_results.json` all ended in `OOM`, and `E8` `L=4096` with `AC=on` also ended in `OOM` (`4.64 GiB` FP32 logits vs `2.53 GiB` free). Thus **no non-OOM `S=4096` or `S=8192` GPU training run exists in the entire archive**.

---

## 5. Dimension 4: Essential Distinction from Prior Work

`LOKI_REVIEW_PROPOSAL.md` §1.2 and `paper/main.tex` §7 currently draw overly sweeping boundaries that will not survive EuroSys PC scrutiny (many PC members are co-authors or close readers of these systems). Below is the true technical positioning:

| Prior System | Paradigm / Core Mechanism | What It Already Solves | Where Loki Actually Differs (and Where Loki Currently Fails to Beat It) |
| :--- | :--- | :--- | :--- |
| **Alpa / Tofu / PartIR** | Offline operator-level ILP/DP auto-parallelism (2-level inter-op DP + intra-op ILP). | Automated intra-/inter-op sharding discovery for arbitrary graphs. | **Offline once-before-training**: incurs `88–387 s` (`P2-B`) per reconfiguration. **Loki's PP/2-level 3D plan explicitly reuses Alpa's idea** (must NOT be claimed novel). Loki differs only in **online cross-shape/cross-mesh incremental graph/solver/lowering reuse**. |
| **PyTorch AutoParallel (`d10ad59` / `099ba29`)** | FX + AOTAutograd + DTensor + `repeated_subgraphs` + `ApproximateShardingSolver` (TRW-S + Lagrangian). | Single-graph repeated-region folding, lazy TRW-S, memory byte budget, measured comm table. | **Upstream explicitly solves only single static compilation** (`UPSTREAM_PINS.md` §3). Loki adds cross-transition persistence (`T_trace`/`T_plan`/`T_apply` across shapes/meshes) + Sidecar handoff + migration-aware `P_old` objective. **Danger**: must prove Loki is not just upstream PRs (`fast_build`, memoization, bugfixes). |
| **HotSPa** | Pre-compiles $K$ hybrid-parallel graphs offline for 1D sequence buckets; switches intra-/inter-step. | Zero compiler latency on bucket hits; handles known 1D seqlen distributions cleanly. | **Loki's §1.2 claim ("HotSPa cannot handle RL/elastic") is overclaimed**: HotSPa *can* cache `4–8` buckets + pad/pack. Loki wins only when **unseen multidimensional shapes or elastic mesh changes** exceed pre-compilation memory/time budgets — **must be empirically compared against a budgeted HotSPa cache**. |
| **ByteScale** | Communication-balanced DP+CP for variable sequence lengths (hybrid sharding/packing). | Eliminates length stragglers via token packing & balanced CP/DP without full per-op re-search. | Assumes fixed model-parallel template + DP/CP balancing; does not re-search arbitrary per-op tensor/activation layouts under tight memory or elastic node loss. |
| **LiveR / TrainMover / Parcae / Bamboo / Oobleck / ElasWave** | Live handoff / shadow-world NCCL & weight streaming atop **manual 3D (Megatron-LM)** or pipeline templates. | Sub-5 s commit pauses (`2–6 s` in LiveR), zero-downtime elastic scaling, non-blocking state streaming. | Manual 3D frameworks have **~0 s compiler search/lowering time** (`paper/main.tex:58`). Loki tackles the **compiler reconfiguration tax** ($T_{\text{trace}} + T_{\text{plan}} + T_{\text{apply}}$) unique to operator-level auto-parallelism, which exceeds 30 s grace periods even asynchronously unless compressed + decoupled. |
| **Tenplex / DynaTrain / FlexTrain / Hydraulis** | Elastic/dynamic LLM training with state checkpointing, layout pinning (`Hydraulis`), or runtime re-sharding (`DynaTrain`, `FlexTrain`). | Online state redistribution, fixed-parameter / layout-pinned switching, elastic world resizing. | `Hydraulis`-style `Pinned` layouts avoid parameter migration completely; `DynaTrain`/`FlexTrain` handle runtime re-sharding for specific templates. **Loki must explicitly test against `Pinned` (`Pin vs Migrate` crossover) and theoretical bandwidth lower bounds** rather than ignoring them. |

---

## 6. Dimension 5: Evaluation Coverage & Threats to Validity

1. **Single Small Model (`Qwen3-0.6B`) on Single PCIe Node (`4 × RTX 3090`, No NVLink)**:
   - `0.6B` parameters are only `1.05 GB` (`BF16`) / `3.15 GB` (`param+AdamW`). On `4 × RTX 3090` PCIe, `1024->2048` migrated only `12 MB` (`0.159 s`), and even `2048->1024` migrated ~`1.5–3 GB` in `2.81 s`. Scaling to `8B` (`~16 GB` weights + `~32 GB` AdamW states) across slow inter-node Ethernet/IB is completely unmeasured on real GPUs.
   - `profile-0.json` shows PCIe `allreduce` `64 MB` takes `22.5–25.4 ms`, making `1D FSDP` and `2D TP` behave differently from NVLink/NVSwitch (`8×H100`) used in `P2-C`! Mixing `4×RTX 3090` (0.6B) and `8×H100` cost-model simulation (8B) creates a hardware-regime gap.
2. **Missing Critical Baselines**:
   - **No `Async Full Recompile`**: Never tested whether running unmodified Native AutoParallel in the same Sidecar (`~88–125 s` background) already hides reconfiguration in long steady-state runs (`lead_time > 0`), or exactly where `Loki` wins (`lead_time = 0` or transitions every `<40` steps).
   - **No `HotSPa`-style Budgeted Cache**, **No `Pinned` Layout**, **No `1D FSDP`**, **No `Static Optimal 3D`**, **No `Checkpoint-Restart`** end-to-end Goodput trajectory comparison.
3. **Zero Real-GPU `S=4096 / 8192` Passing Runs & Missing `torch.compile()` Round-Trip**:
   - Every `S=4096` and `S=8192` GPU run in the archive (`_all_summary_results.json:1323-1482`, `e8_compile_probe.json`) **OOMed**.
   - `E8-2` dynamic `torch.compile()` failed at Phase 1 (`L=1024`), so Phase 2/3 dynamic round-trip (`1024 -> 2048 -> 1024`) was never executed.
4. **Statistical Rigor & Measurement Hygiene**:
   - Control-plane `Unified` benchmarks (`unified_3stage_mvp.json` vs `21.31 s` vs `16.34 s`) are all **`n=1`** on a noisy Windows laptop (`21.9%` background CPU load, `Win+L` throttling, game interference).
   - `E7` Compiled correlation (`ρ=1.000`) has only **`n=3`** deduplicated points (`C1, C3, C5`).
   - `E8` Route 2 (`168.65 s` cold, `36.62 s` prewarmed) shows `torch.compile()` completely dominates reconfiguration latency — meaning in Compiled mode, Loki's `39 s -> 0.7 s` Sidecar saving is dwarfed by Inductor's `36.6–168.6 s` foreground stall!
5. **Unbuilt Stage 2 Claims**:
   - `PP=1 <-> PP=2`, `2-level 3D`, `AC` memory guard, `dual warm-start` ($\lambda_{\text{old}}^*$), `bound pruning`, `delta-neighborhood refinement`, `bucketed double-buffering`, and `partial-hiding contention model` have **zero real-machine data** today.

---

## 7. Numbered Critique & Actionable Path (`[CR-1]` – `[CR-10]`)

### `[CR-1]` Motivating Premise Contradiction: `1D FSDP` Dominates Loki's Forced `2×2` Mesh on Both `0.6B` GPU and `8B` Simulation
- **Severity**: **Fatal**
- **Grounded Evidence**:
  - `experiment_results/e7_estimator_audit.json` (`scenarios.S1`, `scenarios.S2`): `C1 (1D FSDP, Mesh=[4])` achieves **`2,603.87 tokens/s`** (`1,573.04 ms`, `8.56 GiB`) at `S=1024` and **`4,676.98 tokens/s` eager / `8,435.86 tokens/s` compiled** (`971.09 ms`, `8.48 GiB`) at `S=2048`. By contrast, `C3 (2D Auto, Mesh=[2,2])` achieves only `2,042.62 tokens/s` (`S=1024`, `9.50 GiB`) and `6,662.11 tokens/s` compiled (`S=2048`); `E8-3` Route 2 on `(2,2)` achieves `6,752.84 tokens/s` (`10.94 GiB`).
  - `experiment_results/p2c_expressiveness_ceiling.json`: Under `8×H100`, `Batch=8`, Selective AC, `Free Per-Op` beats `DP=8, TP=1` (`FSDP`) by only `0.00073%` (`16K`) and `0.00031%` (`32K`).
  - `remote_backup/loki_e6_route2.py:44-76` and `local_repro/exp_unified_3stage_mvp.py:94,129,343` hardcode `2×2` and `[(Shard(0), Replicate())]`.
- **Why It Blocks EuroSys Acceptance**: Reviewers will ask: *"Why use Loki's complex 2D operator-level reconfiguration at all when `1D FSDP` on `(4,)` is 25% faster, uses 2.5 GiB less memory, and requires zero graph reconfiguration between 1K and 2K?"*
- **Concrete Story / Design Restructuring**: Stop motivating with `1024 <-> 2048` at `Batch=4` where `1D FSDP` wins! Anchor the motivation and main evaluation on **constrained regimes where `1D FSDP` provably fails or loses**: (a) `Batch < world_size` (e.g., `Batch=1` or `2` on `4` GPUs, forcing intra-layer TP/SP — **after fixing `E7 S3`'s non-finite loss / constraint bugs!**), (b) memory-tight regimes (`S=4096` / `8192` or tight `param_memory_high` / AC-off) where 1D FSDP OOMs or thrashes without activation-aware TP/SP/AC switching, and (c) multi-node asymmetric bandwidths (`8–16` GPUs) where 2D/3D beats pure FSDP. Always include `1D FSDP` as an explicit baseline!
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) On `4 × RTX 3090`, run `1D FSDP` (`Mesh=(4,)`) vs `Loki 2D (2,2)` across `Batch=4, L ∈ {1024, 2048, 4096}` (with AC) and `Batch=2, L ∈ {1024, 2048}` (diagnosing and reporting why `E7 S3` failed/diverged on `C1–C8` vs working `C5`). (2) On Local CPU (`exp_p2c` style), sweep `LLaMA-3-8B` under `Batch=2 / 4 < 8 GPUs` and `AC=off / memory-tight` to establish where 2D/3D auto-parallelism beats `1D FSDP` by $>15–30\%$.
  - **`Requires Stage 2 Code / Cloud 8-16 GPUs`**: Real `8B` multi-node `(2×4×2)` / `(4×2)` experiments comparing `1D FSDP` vs `Loki 3D`.

---

### `[CR-2]` "Frankenstein" Three-Way Codebase Split & Unbuilt Pillar 2
- **Severity**: **Fatal**
- **Grounded Evidence**:
  - `UPSTREAM_PINS.md` §1: GPU `E0–E8` run on `b374f7f`; CPU `P2` + `UnifiedReconfigurableGraph` (`local_repro/loki_unified_graph.py`) run on `099ba29`; `third_party/autoparallel` is pinned to `d10ad59` (contains neither!).
  - `local_repro/loki_unified_graph.py:773`: `"last_lam": None` is never read/written anywhere. `loki_plan.py:182` and `loki_unified_graph.py:1114` hardcode `amortize_steps=30`.
  - `local_repro/loki_e5.py:63-94` (`relay()` through Rank 0) is disconnected from `remote_backup/runtime_helpers.py:99` (`migrate()` via `DTensor.redistribute()`).
  - `CHECKLIST.md` Stage 2 (PP, 2-level 3D, dual warm-start, bound pruning, delta refinement, bucketed double-buffering, partial-hiding planner, dynamic AC) is 100% unimplemented.
- **Why It Blocks EuroSys Acceptance**: EuroSys evaluates a **working, integrated end-to-end system**, not three incompatible prototypes plus a future-work roadmap. Right now, no single binary/package in the repo can run both `UnifiedReconfigurableGraph` and `Sidecar Route 2` on GPUs.
- **Concrete Story / Design Restructuring**: Consolidate onto **one unified `loki/` codebase** atop `loki-base` (`d10ad59`) before submission. Drop dead/redundant prototypes (`loki_reconfig_graph.py` vs `loki_apply.py` duplication; Rank-0 `relay()`). Narrow Pillar 2 claims strictly to what is actually built and measured: either implement real dual warm-start + bound pruning + Pin-vs-Migrate / Switch-or-Skip decision + contention-aware partial hiding in `loki_plan.py`, OR remove unbuilt algorithms from the paper's claims.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: Clearly segregate in all reports: (a) local CPU `Unified` (`099ba29` `FakeStore`, `3–5×` clean repeats in `unified_3stage_clean_stats.json`) from (b) remote GPU `Route 2` (`b374f7f` on `4×RTX 3090`), and explicitly label Stage 2 integration items as deferred per `SPEC.md` §2.3.
  - **`Requires Stage 2 Code / Cloud 8-16 GPUs`**: Port `UnifiedReconfigurableGraph` + `Sidecar` + `PP` + `loki_plan.py` upgrades onto `d10ad59` (`loki/`) and run end-to-end GPU integration tests.

---

### `[CR-3]` Engineering Bug Workarounds Dressed Up as Core Academic Innovation (`pack_code`, `select_shard`, `skip_recompile`, `fast_fx_namespace`, 0-FLOP Memoization)
- **Severity**: **Fatal**
- **Grounded Evidence**:
  - `remote_backup/loki_handoff_code.py:17-93,127-287`: `rank_generic_sharding` monkey-patches `Shard._replicate_to_shard` / `_StridedShard._replicate_to_strided_shard` to inject `loki::select_shard` because PyTorch's native `compile_on_one_rank=True` crashed with `AssertionError: Expected current_device_default to be a tensor` (`e6_handoff_routes_summary.json:51`). `pack_code`/`bind_code` dumps `gm.code` strings and `.replace()`s PG tokens because `GraphPickler` / `BundledAOTAutogradSerializableCallable` crashed with `_opaque_obj0` (`line 26`) and hardcoded PG `'1'` (`line 102`).
  - `local_repro/loki_apply.py:53-65,591-611`: `skip_redundant_gm_recompile` monkey-patches `GraphModule.recompile`; `_fast_cleanup_graph_no_recompile` passes `Graph` instead of `GraphModule` to `patterns.apply()`.
  - `local_repro/loki_unified_graph.py:94-138,186-247`: `fast_fx_namespace` patches `fx_graph._Namespace.create_name`; `_self_cost_vec_lazy` and `loki_plan.py:66-97` bypass uncached `FlopCounterMode` / `tree_flatten` loops.
  - `AGENTS.md` §9.2 explicitly forbids dressing third-party library bug workarounds as core academic contributions.
- **Why It Blocks EuroSys Acceptance**: Systems PCs immediately distinguish **fundamental systems abstractions** from **PyTorch-version-specific monkey-patches**. If `pack_code` and `loki::select_shard` are presented as "core innovations", reviewers will ask why fixing `GraphPickler` / `compile_on_one_rank` upstream in PyTorch wouldn't render half of Pillar 1 obsolete (and `bind_code` hardcoding `outer/inner/WORLD` already breaks on 1D/3D/PP!).
- **Concrete Story / Design Restructuring**:
  1. Demote **all** FX/PyTorch patches (`fast_fx_namespace`, `skip_redundant_gm_recompile`, `patterns.apply(g)`, `GraphPickler` text bypass, `FlopCounterMode` short-circuit, rank-0 broadcast) to a 1-paragraph **"Implementation Notes & Framework Workarounds"** subsection (honoring `AGENTS.md` §9.2).
  2. Elevate the **architectural abstraction** as Pillar 1: a **Reuse & Invalidation Contract for Persistent Parameterized Parallel IR** — formally defining what invariants survive shape/mesh/strategy transitions (operator graph topology, parameterized collective edge templates, block-level lowering micro-templates, rank/PG-polymorphic lowering) vs what invalidates them (control-flow guards, memory/placement constraints, compiler/backend version), with a clean fallback path.
  3. Frame Sidecar decoupling around **CPU-isolated single-flight planning + rank-polymorphic lowering** (explaining *why* `E6-Async-Multi` suffers `+2,087%` interference and *why* `Rank0` suffers `+1,634%` interference, while ensuring Sidecar produces a single rank-polymorphic artifact).
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: Benchmark a breakdown attributing `T_trace`/`T_plan`/`T_apply` speedups cleanly between **algorithmic/IR persistence** (block-folded shape prop, cross-shape edge templates, block lowering templates) vs **pure Python/PyTorch overhead fixes** (`skip_redundant_gm_recompile`, `fast_fx_namespace`, 0-FLOP short-circuit) so the paper reports honest attribution without inflating patch speedups as IR gains.
  - **`Requires Stage 2 Code / Cloud 8-16 GPUs`**: Generalize rank-polymorphic lowering (`select_shard` / PG binding) cleanly across arbitrary N-D meshes and PP stages without hardcoded `PG_OUTER`/`PG_INNER` string `.replace()`.

---

### `[CR-4]` Missing Same-Condition Strong Baselines (`Async Full Recompile`, `HotSPa` Cache, `Pinned`, `Static Optimal`, `Checkpoint-Restart`)
- **Severity**: **Fatal**
- **Grounded Evidence**:
  - `LOKI_REVIEW_PROPOSAL.md` §3.2 and `e6_handoff_routes_summary.json` only compare Route 2 (`0.706 s`) against `sync_baseline_base` (`34.913 s`) and `sidecar_fallback_no_handoff` (`24.623 s`).
  - `CHECKLIST.md` Stage 1.5 (lines 33–36) acknowledges all strong baselines (`Async Full Recompile`, `HotSPa`-style budgeted cache, `Hydraulis`-style `Pinned`, `Static Optimal`, `Checkpoint-Restart`) are **PENDING**.
  - `e6_async_overlap.json` shows `E6-Async-Multi` (`4` ranks doing local apply) achieved `pause_s = 0.187 s` (only penalized by `+2,087%` CPU thrashing because it didn't isolate CPU cores or share one Sidecar).
- **Why It Blocks EuroSys Acceptance**: Comparing an asynchronous system (`Loki Sidecar`) only against a *synchronous* baseline (`34.913 s`) is an apples-to-oranges baseline mismatch. If `Async Full Recompile` (unmodified AutoParallel running in the exact same CPU-isolated Sidecar!) already hides `88–125 s` behind `60` training steps (`~90 s`), then **every second Loki shaved off `T_trace + T_plan + T_apply` only matters when `lead_time` is zero/short or switches happen every `<50` steps**.
- **Concrete Story / Design Restructuring**: Make **same-condition `Async Full Recompile`** (same Sidecar, same CPU isolation, same `lead_time=0` and short `lead_time`, same migration engine) and **budgeted `HotSPa` multi-graph cache** the primary end-to-end Goodput baselines, plotted as dual-panel Gantt + cumulative Goodput trajectories with explicit break-even points against `Unreconfigured Replay` and `1D FSDP`.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: Implement and run on `4 × RTX 3090` (`Qwen3-0.6B`, 3 repeats p50/p99, reporting Sidecar RSS/CPU) a head-to-head dynamic trajectory comparing: (1) `Unreconfigured Replay`, (2) `1D FSDP`, (3) `Pinned` (fixed param layout), (4) `Async Full Recompile` (Sidecar running Native AutoParallel + Route 2 / local bind), (5) `HotSPa`-style budgeted multi-graph cache (hit vs miss -> background recompile), (6) `Checkpoint-Restart`, and (7) `Loki (Route 2)`. Measure under `lead_time = 0` (reactive switch on unseen length) and short `lead_time` (`5–10` steps).

---

### `[CR-5]` Misleading `0.706 s` Pause Reporting: Hiding `3.336 s` + `4.329 s` Return Warmup and `168.648 s / 36.616 s` `torch.compile()` Stalls
- **Severity**: **Fatal**
- **Grounded Evidence**:
  - `LOKI_REVIEW_PROPOSAL.md:89` claims `0.706 s` (`49.4×`) pause.
  - `experiment_results/e6_sidecar_dyn_route2_rank0.json`: Phase 2 (`2048 -> 1024`) has `pause_s = 3.336 s` (`migrate_s = 2.805 s`) AND `post[0].seconds = 4.328969 s` (vs steady `0.870 s`, a `+3.46 s` step-0 CUDA/allocator warmup spike!). Total time to first steady step is **`7.665 s`**, not `0.706 s` or `3.336 s`.
  - `experiment_results/e8_compile_probe.json`: `E8-3` (`Route 2 + torch.compile`, `L=2048`) has `T_commit_pause_s = 0.742 s`, **`T_step0_total_s = 169.861 s`** (`T_inductor_stall_s = 168.648 s`). `E8-4` (with `4/4` cross-process disk cache hits) still has **`T_inductor_stall_s = 36.616 s`** (`T_step0_total_s = 37.822 s`), failing the paper's `<5 s` / `30 s` grace-period claim by **7×** (Inductor recompiles on every new `bind_code` module / device / shape).
  - `experiment_results/e8_compile_probe.json` (`E8-2`): Dynamic `torch.compile()` crashed in Phase 1 (`L=1024`) due to `overlap_scheduling` cyclic dependencies.
- **Why It Blocks EuroSys Acceptance**: Reporting `0.706 s` commit pause while omitting a `36.6–168.6 s` `torch.compile()` freeze on the very next line (`step 0`) or a `4.33 s` warmup spike is a classic "hidden reconfiguration tax" that EuroSys reviewers penalize harshly. Moreover, Eager mode (`6.75×` slower than `1D FSDP Compiled`!) is unrepresentative of modern PyTorch training.
- **Concrete Story / Design Restructuring**: Enforce the strict three-milestone timeline **`T_event -> T_commit -> T_first_correct_step`** (and `T_steady_resumed` showing step-0 warmup) across BOTH Eager and Compiled backends separately. For Compiled mode, either (a) evaluate the **"Two-Phase Progressive Promotion"** mentioned in `RESEARCH_LOG.md:150` (`0.74 s` Eager fallback + async/deferred Inductor compilation, OR pre-compiled Triton/Inductor kernel cache elimination) or (b) honestly scope Compiled-mode applicability to trajectories where Inductor cache hits or step savings amortize `36.6 s`.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) Re-run `E8-2` (`1024 -> 2048 -> 1024`) with `torch._inductor.config.aten_distributed_optimizations.overlap_scheduling_autofix_cycles = True` to measure real Phase 2/3 dynamic `torch.compile()` stalls and cache hit rates (`SPEC.md` `A2.2`). (2) Measure and report the full step-by-step trace (`post[0..19]`) including the `2048 -> 1024` `4.33 s` warmup root cause (e.g., `cudaMalloc` / cuBLAS workspace / DTensor cache).

---

### `[CR-6]` Masked `Pinned vs Migrate` Bias (`high=0.25` Clamping) & `1/6` vs `1/3` State Accounting Conflict
- **Severity**: **Major**
- **Grounded Evidence**:
  - `local_repro/loki_common.py:182` hardcodes `high=0.25` at `S=1024`; `remote_backup/loki_e6_route2.py:75` clamps `rec_high = min(0.25, ...)` when `target_L == 2048`, but leaves `rec_high = budget_info["recommended_high"]` (`1.0`) when `target_L == 1024`.
  - Consequently, `e0_baseline.json` (`1024 -> 2048`) migrated only `3` params (`12 MB`, `0.165 s`), and `e6_sidecar_route2_rank0.json` had `migrate_s = 0.159 s`. Meanwhile, `e6_sidecar_dyn_route2_rank0.json` (`2048 -> 1024`) triggered `migrate_s = 2.805 s` solely because `high` jumped from `0.25` to `1.0`!
  - `LOKI_REVIEW_PROPOSAL.md:51` and `LOKI_DELTA_DESIGN_AND_VENUE_PLAN.md:75` claim weights are `1/6` of total state (`params + opt`), whereas `e5_online_migration.json` measures `1,101,166,080 B` (`1,050.15 MB`) BF16 params and `2,202,335,880 B` (`2,100.31 MB`) AdamW states — weights are **`1/3` (`33.3%`)** of total bytes, matching `loki_plan.py:183` (`adam_state_byte_factor = 3.0`).
- **Why It Blocks EuroSys Acceptance**: First, claiming `1/6` synchronous weight commit when actual PyTorch BF16 AdamW weights are `1/3` overstates async hiding potential by 2× (on 8B, `1/3` sync weight migration is `~5.3 GB`, not `~2.6 GB`). Second, `1024 -> 2048` in `E6` looks fast (`0.159 s`) only because both sides were pre-clamped to `high=0.25` (`Pinned` achieves `0 s` migration and higher throughput in `E0`: `4,470.9 vs 4,277.2 tokens/s`!).
- **Concrete Story / Design Restructuring**: Fix the `params × dtype` accounting to `1/3` (explicitly noting when FP32 master weights are absent vs present). Reframe Pillar 2 as an online **`Pin-vs-Migrate` + `Switch-or-Skip`** optimization: when `Pinned` (`0 B` migration) is within $\epsilon$ of `Migrate` after accounting for `T_mig` and break-even window $W$, **stay pinned**; migrate parameters/optimizer states *only* when memory constraints (OOM prevention) or topology changes (`4 <-> 2` GPUs, `TP` degree shift) force re-sharding.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) Build the exact `params × dtype` migration byte audit table from `E5` (`1,101,166,080 B` vs `2,202,335,880 B`). (2) Run a controlled **`Pinned vs Migrate` crossover sweep** on `4 × RTX 3090`: vary `high` (e.g., `1.0 -> 0.25` when `S=1024 -> 4096` with AC, or `4 -> 2` / `2 -> 4` elastic resharding, and `Batch=2` tight-memory transitions) and window length $W \in [5, 100]$ steps to empirically locate the break-even crossover where `Migrate` beats `Pinned` vs where `Pin`/`Skip` wins.

---

### `[CR-7]` Unreproducible / Unarchived Control-Plane Timings & Contradictory Objective-vs-Throughput Metrics
- **Severity**: **Major**
- **Grounded Evidence**:
  - `experiment_results/unified_3stage_mvp.json` records Unified `T1 = 43.33 s` (`edge_dedup_cache_size: 0`, `cold_build_s: 122.99 s`), `RESEARCH_LOG.md:192` records `21.31 s` (saved outside repo), and `LOKI_REVIEW_PROPOSAL.md:75` records `16.34 s` (`cold_build_s: 65.71 s + 16.40 s = 82.11 s`, not in any repo JSON). All are `n=1` on Windows laptop CPU (`FakeStore`).
  - `unified_3stage_mvp.json` shows Loki's `objective_us` is **`+3.13%`** (`S=2048`) and **`+4.90%`** (`S=4096`) worse than Native; `P2-B` shows `+5.71%–+10.96%` worse; yet `_all_summary_results.json` (`E4` `gpu_2k_e2a_coarsen.json` vs `gpu_2k_b1_full_native.json`) claims `+6.7%` faster GPU throughput (`4,821.7 vs 4,519.3 tokens/s`), while using `+1.16 GiB` more memory (`13.11 vs 11.95 GiB`) and while changing `use_sepia_apply` alone on the *same* `full.exact.json` plan shifted throughput from `4,519.3` to `4,647.8 tokens/s` (`+2.84%`)!
- **Why It Blocks EuroSys Acceptance**: Reviewers inspecting the artifact will find mismatched numbers between `unified_3stage_mvp.json` (`43.33 s`) and the paper (`16.34 s`), single-run (`n=1`) CPU laptop measurements, and unexplained inversions between solver objectives and GPU throughput.
- **Concrete Story / Design Restructuring**: Freeze one reproducible clean-load multi-repeat JSON in `experiment_results/` for Unified CPU results (`3–5` repeats, median/min/max), strictly separated from GPU tables. Recompute all solver-quality gaps (`Loki` vs `Native`) under the **exact same pure steady-state objective** (without mixing migration regularization into steady-state step cost), and report exact analytical-vs-GPU step times side by side.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) Re-run `exp_unified_3stage_mvp.py` `3–5` times on clean CPU load and archive as `experiment_results/unified_3stage_clean_stats.json` (`SPEC.md` `A2.1`). (2) Re-audit `gpu_2k_b1_full_native.json` vs `gpu_2k_b1_full_sepia_apply.json` vs `gpu_2k_e2a_coarsen.json` under identical memory budgets and `3` repeats on `4 × RTX 3090` to eliminate measurement drift and explain any real kernel/memory difference.

---

### `[CR-8]` Estimator (`E7`) Weak Eager Fidelity (`ρ=0.400`, `MAPE=48.4%`) & `S3` (`B=2`) Divergence Undermine Cost-Model-Driven Reconfiguration
- **Severity**: **Major**
- **Grounded Evidence**:
  - `experiment_results/e7_estimator_audit.json` (`S2: B=4, L=2048`): Eager dedup (`n=4`: `C1, C3, C5, C8`) gives **`ρ = 0.400`**, **`MAPE = 48.395%`**, **`PIR = 33.3%`**, **`PIR>5% = 20.0%`**. Specifically, `C8` (stale replay) is predicted at `1,035.0 ms` vs `2,609.7 ms` actual; `C3` vs `C5` are predicted `257.1 ms` apart (`1,002.3 vs 1,259.4 ms`) but measured `3.1 ms` apart in reverse order (`1,861.1 vs 1,857.9 ms`). Compiled `ρ = 1.000` has only **`n=3`** distinct plans (`C1, C3, C5`).
  - `S3 (B=2, L=2048)` had **7/8 failures** (`C1, C2` constraint `RuntimeError`; `C3, C4, C6, C7` **non-finite loss**; `C8` `ValueError`).
- **Why It Blocks EuroSys Acceptance**: Loki's entire `Switch-or-Skip` / `Pin-vs-Migrate` / break-even story relies on the analytical cost model predicting whether a new plan is genuinely faster than the old plan (`paper/main.tex:105` already noticed the cost model predicted only `+3.27%` for a `+40–46%` Eager gain!). If `E7` has `ρ=0.400` and `48%` MAPE in Eager and crashes `7/8` plans when `Batch < world_size`, a planner using that cost model for online switching decisions will make miscalibrated choices.
- **Concrete Story / Design Restructuring**: Report `E7` Eager and Compiled side by side with the full candidate regret curve (`regret_top1_pct`, `ρ`, `MAPE`, `n`), explicitly acknowledging that AutoParallel's analytical model tracks **Compiled** execution (`MAPE=12.4%`) much better than un-fused **Eager** (`MAPE=48.4%`, due to Python FX dispatch & view overhead), and investigate/fix the `S3` (`B=2`) non-finite loss bug before claiming constrained `Batch < world_size` support.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) Extract the full `E7` Eager vs Compiled side-by-side table and candidate regret curve from `e7_estimator_audit.json` (`SPEC.md` `A2.4`). (2) Expand `E7` Compiled sample size beyond `n=3` (e.g., `6–10` distinct feasible 1D/2D plans across `L=1024/2048` with `autofix_cycles=True` so `L=1024` compiles), AND root-cause the 4 non-finite loss failures in `S3` (`B=2, L=2048`).

---

### `[CR-9]` Zero Passing Long-Sequence (`S=4096 / 8192`) GPU Runs & Missing Dynamic Memory Guard
- **Severity**: **Major**
- **Grounded Evidence**:
  - `_all_summary_results.json:1323-1482`: `gpu_oom_4k_replay_high1.json`, `gpu_oom_4k_sepia_adaptive.json`, `gpu_oom_8k_replay_high1.json`, and `gpu_oom_8k_sepia_adaptive.json` ALL failed with `CUDA out of memory. Tried to allocate 4.64 GiB` in FP32 cross-entropy logits.
  - `stage1_report.md:26,57`: `E8` `cold L=4096 on` (AC enabled) also failed with the exact same `4.64 GiB` OOM (`2.53 GiB` free out of `23.69 GiB`).
  - `local_repro/loki_plan.py:114-169` (`estimate_adaptive_param_budget_high`) computes `avail_for_persistent` = `-6.35 GB` at `S=8192` (`_all_summary_results.json:262`), proving parameter-sharding alone (`high=0.25`) cannot prevent activation OOM without real activation checkpointing / TP / chunked CE loss!
- **Why It Blocks EuroSys Acceptance**: Avoiding OOM on sequence-length spikes (`1024 -> 4096/8192`) is half of Loki's motivation (`LOKI_REVIEW_PROPOSAL.md` §1.1, `paper/main.tex` §1). Right now, **100% of `4K` and `8K` GPU runs in the repo crash with OOM**.
- **Concrete Story / Design Restructuring**: Do not claim OOM prevention at `4K/8K` until it passes on GPU. Implement memory-aware activation checkpointing (and/or vocabulary/CE chunking or TP/SP sharding of logits) cleanly as engineering infrastructure and prove `1024 -> 2048 -> 4096` runs end-to-end on `4 × RTX 3090` without OOM.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: Run `E8`'s `L=4096` diagnostic with tighter `param_memory_constraint` / `AC=on` / existing `TP` constraints (`SPEC.md` `A2.2`) to verify whether `4.64 GiB` logits OOM resolves under existing knobs or requires Stage-2 memory-aware AC / chunked CE.
  - **`Requires Stage 2 Code / Cloud 8-16 GPUs`**: Full Stage-2 dynamic peak memory guard + selective layer-wise AC enabling `S=4096/8192` on `4×3090` and `16K/32K` on `8B`.

---

### `[CR-10]` Scale, Workload, and Pipeline Parallelism Gap (`0.6B` Single-Node PCIe Only; No `PP`, No `8B` GPU, No Contention Data)
- **Severity**: **Major**
- **Grounded Evidence**:
  - All real GPU runs (`E0–E8`) use only `Qwen3-0.6B` on `1 node × 4 × RTX 3090` (PCIe, no NVLink).
  - `p2b_cpu_scaling.json:424-458` (`16 GPU 2×4×2 3D` unconstrained) timed out at `480 s` for both Native and Loki.
  - `LOKI_REVIEW_PROPOSAL.md` §2.2, §4.1, §5.1 admits `PP` (`torch.distributed.pipelining`), `2-level 3D`, `bucketed double-buffered async migration`, and `NCCL contention / partial-hiding measurement` are all unimplemented and unmeasured.
  - `remote_backup/loki_handoff_code.py:44-48,128-132` hardcodes `outer`, `inner`, `WORLD` PG names — incompatible with PP stage subgroups and 3D meshes.
- **Why It Blocks EuroSys Acceptance**: EuroSys reviewers will reject a "large model training system" evaluated solely on a `0.6B` model on `4` PCIe GPUs without Pipeline Parallelism (`PP`), without multi-node cross-machine switching, and without measuring the NCCL contention of async optimizer migration (where `0.6B` optimizer state is `2.1 GB` vs `8B`'s `~32 GB`).
- **Concrete Story / Design Restructuring**: Make `2-node × 8-GPU` (or `16-GPU`) `LLaMA-3-8B` with real `3D` (`DP × TP × PP` via `torch.distributed.pipelining` + stage-polymorphic `loki::select_shard`) and measured `Contention Overhead %` / `Hidden %` the **mandatory Stage-2/3 Go/No-Go gate** (`2027-04-20`). Meanwhile, stop claiming 3D/PP/partial-hiding as existing capabilities in any current draft.
- **Actionable Experiment Proposal**:
  - **`Executable Now (4×RTX 3090 / CPU)`**: (1) On `4 × RTX 3090`, run a lightweight **NCCL Contention Microbenchmark** (foreground `all_gather`/`reduce_scatter` training step concurrent with a background NCCL `all_to_all` / `send-recv` stream transferring `1–3 GB` at different bucket sizes) to quantify PCIe contention slowdown (`Contention Overhead %`) and achievable `Hidden %` — providing real hardware grounding for Pillar 2's partial-hiding equation before Stage 2 is built! (2) On Local CPU, extend `exp_p2b` to `32/64` GPUs (2D and 2-level 3D) and `exp_p2c` to constrained `Batch < world_size` `8B` topologies.
  - **`Requires Stage 2 Code / Cloud 8-16 GPUs`**: End-to-end `PP=1 <-> PP=2` on `4 × RTX 3090`, bucketed double-buffered async optimizer migration with real partial-hiding budget in `loki_plan.py`, and `8B` `2-node × 8-GPU` dynamic trajectory Goodput evaluation.

---

## 8. Summary Path to a EuroSys-Acceptable Paper

To turn Loki from a **Reject** into a competitive **EuroSys 2028 Spring** submission:
1. **Unify the Codebase**: Merge `UnifiedReconfigurableGraph` + `Sidecar` + stage-polymorphic `loki::select_shard` onto `loki-base` (`d10ad59`) so one real system runs end-to-end on GPUs.
2. **Fix the Motivation**: Ground the entire evaluation in regimes where `1D FSDP` genuinely loses (`Batch < world_size`, tight activation memory, heterogeneous/multi-node 3D), not `1024 <-> 2048` on `4×3090` where `1D FSDP` beats Loki by `+25%`.
3. **Strip Patch-Dressing**: Put FX/Inductor/`GraphPickler`/`compile_on_one_rank` workarounds into a brief Implementation Notes section; center the paper on **(a) the Reuse & Invalidation Contract for Persistent Parameterized Parallel IR** and **(b) Contention- & Deadline-Aware Online Transition Control (`Pin-vs-Migrate` + `Switch-or-Skip`)**.
4. **Win Honest Same-Backend Comparisons**: Beat `Async Full Recompile`, budgeted `HotSPa` cache, `Pinned`, `1D FSDP`, and `Checkpoint-Restart` on cumulative Goodput under the full `T_event -> T_commit -> T_first_correct_step` timeline, including `8B` across `8–16` GPUs with real `PP` and measured partial hiding.
