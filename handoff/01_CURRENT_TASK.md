# Active Task Dispatch: Stage 1 — Estimator Audit (E7) & `torch.compile` Probe (E8)

> **Task ID**: `stage1_e7_e8`  
> **Canonical Specification**: [task_loki_stage1_audit_and_compile_for_gpt.md](file:///e:/Auto%20Parallel%20Gemini/task_loki_stage1_audit_and_compile_for_gpt.md)  
> **Report Target**: [handoff/02_EXEC_REPORT.md](file:///e:/Auto%20Parallel%20Gemini/handoff/02_EXEC_REPORT.md)

---

## 1. Mandatory Pre-Execution Read Order

Read these files in exact order before running any command or editing any script:
1. `handoff/00_CONTEXT.md` (Project context, invariants, and Tier-1 / Tier-2 circuit breakers)
2. `handoff/01_CURRENT_TASK.md` (This dispatch wrapper and stage-specific decision gates)
3. `task_loki_stage1_audit_and_compile_for_gpt.md` (Full locked specification for E7 & E8)
4. `handoff/03_ARCHITECT_REPLY.md` (Check for Architect rulings/patches; ignore if `STATUS: NONE`)

---

## 2. Locked Execution Scope

- Implement and run **ONLY** the two independent remote experiment scripts specified in `task_loki_stage1_audit_and_compile_for_gpt.md`:
  - `exp_e7_estimator_audit.py`
  - `exp_e8_compile_probe.py`
- Sync all required outputs back to local `e:\Auto Parallel Gemini\`:
  - `remote_backup/exp_e7_estimator_audit.py` (both Phase A draft for review and final actually-executed script in Phase B)
  - `remote_backup/exp_e8_compile_probe.py` (both Phase A draft for review and final actually-executed script in Phase B)
  - `experiment_results/e7_estimator_audit.json`
  - `experiment_results/e8_compile_probe.json`
  - `experiment_results/e7_e8_run.log`
  - `experiment_results/figures/fig13_estimator_rank_audit.png`
  - `experiment_results/figures/fig14_torch_compile_overhead_and_cache.png`
- **Strictly Forbidden**:
  - Modifying or overwriting remote `E0–E6` scripts, `plan_3090.py`, `runtime_helpers.py`, `loki_handoff_code.py`, or `third_party/autoparallel`.
  - Testing unrequested models (e.g., 4B/8B) or unrequested long trajectories.

---

## 3. Stage-1 Decision Tree & Circuit Breakers (`STOP_AND_REPORT`)

Apply these rules **on top of** `handoff/00_CONTEXT.md` §4:

0. **Gate 0 — Phase A Pre-Run Review Gate (`STATUS: READY_FOR_REVIEW`)**:
   - Complete the remote Pre-Flight check (`nvidia-smi`, Python/PyTorch/CUDA/NCCL versions, presence + SHA-256/mtime of `plan_3090.py`, `runtime_helpers.py`, `loki_handoff_code.py`, `profile-0.json`–`profile-3.json`, and `autoparallel/cost_models/` + `optimize_sharding.py` cost unit verification `us` vs `ms`).
   - Draft `exp_e7_estimator_audit.py` and `exp_e8_compile_probe.py`, sync copies to `remote_backup/exp_e7_estimator_audit.py` and `remote_backup/exp_e8_compile_probe.py`, and verify Python syntax (`python -m py_compile ...`).
   - **STOP BEFORE RUNNING FULL GPU SWEEPS.** Populate Section 1.5 (Phase A Code Review Packet) in `handoff/02_EXEC_REPORT.md` with `STATUS: READY_FOR_REVIEW` and await Architect approval.

1. **Gate 1 — Phase B Execution Gate (`STATUS: APPROVED_TO_RUN`)**:
   - Proceed to GPU execution **ONLY** when `handoff/03_ARCHITECT_REPLY.md` sets `STATUS: APPROVED_TO_RUN`.
   - Apply any requested changes from `03_ARCHITECT_REPLY.md`, execute E7 & E8 on `4 × RTX 3090`, and ensure the final actually-executed `.py` scripts are synced back to `remote_backup/` alongside all `experiment_results/` outputs for joint code+data audit.
   - If `autoparallel/cost_models/` unit check or `plan_3090.py` / `profile-*.json` verification fails, **STOP_AND_REPORT (`STATUS: BLOCKED`)**.

2. **E7 `C7` (2D Tensor-Parallel Biased) & Deduplication Gate**:
   - Construct and hash (`plan_hash`) all 8 candidates (`C1`–`C8`) per scenario (`S1`, `S2`, `S3`) before running long GPU timing loops if feasible, or during E7 preparation.
   - **Trigger `STOP_AND_REPORT (STATUS: BLOCKED)`** if:
     - `C7` construction fails after **2 attempts**, **OR**
     - In the primary scenario **`S2 (Batch=4, S=2048)`**, the number of **unique deduplicated feasible strategies** is **`< 4`** (too few distinct points to compute a valid Spearman ranking audit).
   - In the `BLOCKED` packet, include all 8 `(candidate_id, plan_hash, duplicate_of, pred_total_ms, constraint_notes)` rows so the Architect can refine candidate diversity without wasting GPU time.

3. **E8-3 (`loki::select_shard` + TorchInductor) Gate**:
   - Wrap `fw_fn` and `bw_fn` inside `exp_e8_compile_probe.py` without editing `loki_handoff_code.py`.
   - If `loki::select_shard` or `_dtensor` ops trigger an Inductor/Dynamo crash or graph break:
     - Capture the verbatim traceback + `TORCH_LOGS="graph_breaks"` output.
     - If the specification (§3.2 / §3.3 `DEFER_COMPILE`) cleanly classifies it as an expected framework boundary and all remaining E8 cases can complete, record `FAIL` + full evidence and proceed.
     - If you are uncertain whether a minor fake/meta registration inside `exp_e8_compile_probe.py` resolves it without violating invariants, **STOP_AND_REPORT (`STATUS: BLOCKED`)** after at most 2 clean attempts.

4. **E8-4 (Inductor Disk Cache Prewarm) Gate**:
   - **NEVER** modify PyTorch Inductor's internal cache-key generation source code.
   - Execute the exact fallback chain in §3.2: attempt `sidecar_cpu` prewarm first; if CUDA/Triton context is required, record raw error (`CACHE_PREWARM_BLOCKED`) and test `gpu_prewarm_cross_rank` cross-process cache sharing.

5. **Post-Completion Stop Gate**:
   - Once all 5 artifacts in §4 of the canonical spec are generated locally and both `decision_code` values (`E7` and `E8`) are determined strictly from the threshold rules in §2.4 and §3.3:
     - Write the full summary + 3 quantitative Markdown tables into `handoff/02_EXEC_REPORT.md` with `STATUS: DONE`.
     - **STOP IMMEDIATELY**. Do **NOT** implement a Profile LUT, do **NOT** start PP/3D work, and do **NOT** modify `RESEARCH_LOG.md`, `CHECKLIST.md`, or `paper/main.tex` (Architect owns log/plan updates).
