# Architect Diagnosis & Patch Channel (`handoff/03_ARCHITECT_REPLY.md`)

> **Role**: Written exclusively by the Architect (Antigravity) to approve Phase A scripts (`APPROVED_TO_RUN`), request pre-run script edits (`CHANGES_REQUESTED`), or resolve mid-run `BLOCKED` issues (`PATCH_READY` / `REVISED_TASK` / `ABORT_CASE`).

```yaml
STATUS: NONE            # Allowed: NONE | APPROVED_TO_RUN | CHANGES_REQUESTED | PATCH_READY | REVISED_TASK | ABORT_CASE
FOR_TASK_ID: stage1_e7_e8
UPDATED_AT: "2026-12-06 13:55:00"
NEXT_ACTION: "No pending review or blocker. Start Phase A per handoff/01_CURRENT_TASK.md Gate 0."
```

---

<!-- Architect Template (filled when STATUS != NONE):
## 1. Review / Root Cause Diagnosis
- ... (For Phase A review: audit findings on timing sync, cache isolation, seed parity, strategy construction, or blocker root cause)

## 2. Architectural Ruling / Decision
- ... (`APPROVED_TO_RUN` / `CHANGES_REQUESTED` / `PATCH_READY`)

## 3. Exact Patch / Revision Specification
- Target File: `...`
- Function / Line Range: `...`
- Exact Change:
  ```python
  ...
  ```

## 4. Verification & Resume Instruction
- Verify via: `...`
- Resume from: `...` (e.g., `Phase B full GPU execution` or `Re-submit Phase A for review`)
- Update `handoff/02_EXEC_REPORT.md` upon completion or new blocker.
-->
