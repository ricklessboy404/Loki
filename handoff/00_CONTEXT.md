# Loki Project Context Card (Architect → Executor)

> **Role**: Mandatory pre-read for the AI Executor (GPT) before starting any task. Maintained exclusively by the Architect (Antigravity). Do **NOT** edit this file during task execution.

---

## 1. Project Identity & Current Phase

- **Project Name**: **Loki** (formerly **Sepia**; all active code, classes, and experiment scripts have been unified to `Loki`).
- **System Goal**: Dynamic operator-level automatic parallel reconfiguration on PyTorch + Meta `AutoParallel`, eliminating online reconfiguration pauses (`T_trace + T_plan + T_apply + T_migrate`) and planning bottlenecks under dynamic sequence-length changes and elastic GPU scaling.
- **Completed Milestones (`E0–E6` + Local `P2` + 8B Solver Fix)**:
  - **Synchronous Reconfiguration (`E0–E4`)**: On `4 × RTX 3090` (`Qwen3-0.6B`, `S=1024 → 2048`), total pause reduced from native `124.64 s` to `34.00 s` (`3.67×`); `4 → 2` elastic shrink reduced from `95.04 s` to `19.89 s` (`4.78×`); steady-state throughput `4,821.7 tokens/s`.
  - **Online In-Memory State Migration (`E5`)**: Incremental diff migration (`25%` layer change) reduced transferred bytes by `-84.1%` (`4,958.42 MB → 787.62 MB`), total migration time `0.569 s` (`3.67×` speedup), `0.0` loss error; `4 ↔ 2` elastic online migration passed (`1.731 s` / `1.933 s`, `0.0` error).
  - **Async Sidecar + Route-2 Source Handoff (`E6`)**: Independent 5th-process CPU-isolated Sidecar (`os.nice(10)` + `taskset`) + pure source-level `fw_code`/`bw_code` handoff (`loki_handoff_code.py`) + symbolic sharding op `loki::select_shard` cut foreground commit pause from `34.91 s` to **`0.706 s`** (`49.4×`), with foreground step slowdown `-1.92%～+0.19%` and 20-step `max_loss_error = 0.0`.
  - **Local `P2` Diagnostics & `LokiSolver` 8B Quality Fix**: Root-caused and fixed `LokiSolver` 8B plan degradation (`+2.2%～+24.7%` → `-0.14%～-0.34%` vs `Free Per-Op` across 16 configs in `4.4～19.8 s`) via output-strategy preservation in `_build_groups`, removing `domain <= 1` BP skip, and two-stage coarsen-then-uncoarsened TRW-S refinement (`local_repro/loki_plan.py`).
- **Current Active Milestone (`CHECKLIST.md` Stage 1)**:
  - Execute **E7 (Cost Estimator Real-GPU Ranking Audit)** and **E8 (`torch.compile` / TorchInductor Integration & Cache Probe)** on `4 × RTX 3090`.
- **Future Stages (OUT OF SCOPE — DO NOT START)**:
  - Stage 2: PP (`torch.distributed.pipelining`) + Hierarchical 3D planning.
  - Stage 3: Selective AC for `S=4096/8192`, constrained 8B boundaries, and long-trace Goodput comparison.
  - Stage 4: Rewrite `paper/main.tex` under Loki narrative and generate final paper figures.

---

## 2. Environment & Directory Map

### 2.1 Local Workspace (`e:\Auto Parallel Gemini`)
- OS / Compute: Windows, 20-core CPU (used for CPU planning/simulation, git management, plotting, and storing synced results).
- `local_repro/`: Latest renamed `Loki` codebase, including the local `loki_plan.py` two-stage 8B fix, `loki_trace.py`, `loki_apply.py`, `exp_p2*.py`. **Note**: Do NOT overwrite remote `E0–E6` baseline scripts with `local_repro/` files unless explicitly instructed.
- `remote_backup/`: Local mirror of remote GPU scripts (`loki_handoff_code.py`, `loki_e5.py`, `loki_e6_route2.py`, `plan_3090.py`, `runtime_helpers.py`, `profile-0.json`–`profile-3.json`).
- `experiment_results/` & `experiment_results/figures/`: Canonical local destinations for all synced JSON outputs, execution logs, and publication figures.

### 2.2 Remote Training Server (Execution Target)
- Hardware: Single node `4 × NVIDIA GeForce RTX 3090 (24 GiB)`.
- Software: Python `3.13.5`, PyTorch `2.14.1+cu126`, CUDA `12.6`, NCCL `2.29.3`, Meta `AutoParallel` + Loki code.
- Remote Working Directory: `/root/sj-tmp/sepia-20261129` (deployed without `.git` metadata), local model weights under `qwen/` (`Qwen3-0.6B`, 28 layers).
- **SSH Connection Protocol**: The Suanjiayun jump gateway disables the `exec` channel and requires a 2nd confirmation newline plus container mount delay. **MUST** use Python `paramiko` `invoke_shell` with the exact 6-step handshake defined in `AGENTS.md` §4 and `task_loki_stage1_audit_and_compile_for_gpt.md` §0.1 (credentials are stored in `task_loki_stage1_audit_and_compile_for_gpt.md` §0.1).

---

## 3. Known Dead Ends & Non-Negotiable Invariants

1. **Seed & Determinism Invariant**:
   - Weight initialization seed is **`20261126`**; deterministic input token seed is **`53000 + step`** (via `runtime_helpers.py`'s `initialize` and `local_tokens`). **NEVER** use placeholder `seed = 42`.
2. **Cross-Process Handoff Invariant**:
   - **MUST** use **Route 2** (`loki_handoff_code.py`: `pack_code` + `bind_code` + `loki::select_shard`).
   - **Route 1 (`loki_handoff.py` / `GraphPickler`) is PROVEN FAIL**: `GraphPickler` fails on `FakeTensorMode` `WeakValueDictionary` closures, and `BundledAOTAutogradSerializableCallable` hardcodes Rank 0 sub-process-group names (`'1'`/`'3'`) causing Rank 1–3 crash.
   - **NEVER** enable native `compile_on_one_rank=True`: triggers `AssertionError: Expected current_device_default to be a tensor` inside PyTorch `default_partition`.
3. **Framework & Hardware Boundaries**:
   - PyTorch/AutoParallel natively rejects `k=1` (no 1-GPU DTensor sharding) and `k=3` with `Batch=4` (`unevenly sharded tensor`). Do not waste time trying to bypass these.
   - Without Activation Checkpointing (AC), `S=4096` OOMs on 24 GiB RTX 3090 (`float32 logits` alone take `4.64 GiB`).
4. **Solver & Graph Coarsening Invariants**:
   - Hard-freezing `<2%` byte groups is **eliminated** (`+111.92%` cost regression).
   - Coarsening must never prune valid output strategies (`set(mapping.values()) == set(v_outs)`).
5. **Scientific Integrity & Visualization Rules (`AGENTS.md` §3 & §6)**:
   - Never cherry-pick favorable samples, hide negative/OOM/fail results, or alter baselines/thresholds to force a `PASS`.
   - In all figure titles, axis labels, legends, and bar annotations: **FORBIDDEN** to use internal IDs (`E7`, `E8`, `S1`, `S2`, `S3`, `C1`–`C8`, `E8-1`–`E8-4`). Use human-readable semantic English labels with explicit physical units (e.g., `Step Time (ms)`, `Throughput (tokens/s)`, `Stall Latency (s)`).

---

## 4. Executor Authority & Circuit Breaker Protocol

### Safe Mode Two-Phase Execution Protocol
All multi-GPU or complex tasks follow a strict two-phase handoff so the Architect reviews experiment code **before** burning GPU hours and audits final code + data **after** execution:
- **Phase A (Pre-Flight & Script Authoring → Stop for Review)**:
  1. Run lightweight remote pre-flight checks (GPU idle status, software versions, baseline file presence/hashes, unit checks).
  2. Write the experiment scripts, sync local copies into `remote_backup/`, and run syntax checks (`python -m py_compile ...`).
  3. Write pre-flight metadata and review notes into `handoff/02_EXEC_REPORT.md` with **`STATUS: READY_FOR_REVIEW`** and **STOP**. Do **NOT** launch full multi-GPU sweeps before Architect approval.
- **Phase B (Full GPU Execution → Joint Code & Data Audit)**:
  1. Proceed **ONLY** after `handoff/03_ARCHITECT_REPLY.md` shows `STATUS: APPROVED_TO_RUN`.
  2. Run the full GPU experiments, sync the **final actually-executed `.py` scripts** (to `remote_backup/`), JSON outputs, logs, and figures back to local `experiment_results/`, and write `STATUS: DONE` in `handoff/02_EXEC_REPORT.md`.

### Tier 1 — Green Light (Fix Locally & Continue)
- Script syntax errors, typos, missing standard imports, local/remote file path mismatches.
- Transient SSH disconnects (retry using the mandatory 6-step `paramiko` handshake).
- Cleaning up stale Python/NCCL GPU processes before starting or after an aborted trial (`nvidia-smi` check).
- Matplotlib layout, font size, legend placement, or figure export formatting adjustments.

### Tier 2 — Red Light Circuit Breaker (STOP IMMEDIATELY & Report `STATUS: BLOCKED`)
If **ANY** of the following triggers occurs, **STOP EXECUTION IMMEDIATELY**. Do **NOT** improvise workarounds, relax tolerances, alter control variables, or burn retries. Write a complete Blocker Diagnostic Packet to `handoff/02_EXEC_REPORT.md` with `STATUS: BLOCKED` and return control to the user/Architect:
1. **Repeated Failure**: The same non-syntax error fails after **2 repair attempts**.
2. **Spec / Invariant Conflict**: Making a test pass would require modifying control variables, the experiment matrix, acceptance thresholds, existing baseline files (`plan_3090.py`, `runtime_helpers.py`, `loki_handoff_code.py`, `E0–E6`), or upstream `third_party/autoparallel` source.
3. **Deep Internal Framework Failure**: Unresolved PyTorch / AutoParallel / TorchInductor / NCCL internal crash, deadlock, or unsupported op conflict not explicitly covered by a `FAIL` recording branch in the active task spec.
4. **Severe Structural / Quantitative Anomaly**: Measured results contradict physical assumptions or collapse statistical validity (e.g., candidate strategy collapse leaving too few unique deduplicated plans to evaluate ranking).
5. **Explicit Task Gate**: Any `STOP_AND_REPORT` rule defined in `handoff/01_CURRENT_TASK.md` is triggered.

> **Core Rule**: Stopping cleanly with an exact, verifiable `BLOCKED` diagnostic packet is a **successful execution**; guessing or silently degrading the experiment is a protocol violation.
