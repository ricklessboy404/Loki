"""Zero-cloud-cost local CPU diagnostic for Loki Unified:
1. Guard deduplication + per-shape caching microbenchmark & validation
2. Stage 1 / Stage 2 / tight / bp_iters breakdown across 1024 -> 2048 -> 4096 -> 2048 -> 3072
3. Root-cause comparison for 4K -> 2K steady-state slowdown (first_2k vs back_2k variants)
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_REPRO = ROOT / "local_repro"
UPSTREAM = ROOT / "third_party" / "autoparallel"

for p in (str(UPSTREAM), str(ROOT), str(LOCAL_REPRO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(LOCAL_REPRO)


def _apply_local_torch211_shims():
    import torch
    import torch.distributed.tensor._dtensor_spec as dts
    import torch.distributed.tensor._ops.utils as dtu
    import torch.distributed.tensor._redistribute as red
    from torch.distributed.tensor._sharding_prop import _SingleDimStrategyInfo

    if not hasattr(dts, "_StridedShardNotDecodableError"):
        class _StridedShardNotDecodableError(Exception):
            pass
        dts._StridedShardNotDecodableError = _StridedShardNotDecodableError
    if not hasattr(red, "_redistribute_cost_sort_key"):
        red._redistribute_cost_sort_key = lambda cost: float(cost)
    if not hasattr(_SingleDimStrategyInfo, "allow_uneven_sharding"):
        _SingleDimStrategyInfo.allow_uneven_sharding = False
    if "allow_uneven_sharding" not in inspect.signature(dtu.expand_to_full_mesh_op_strategy).parameters:
        _orig_exp = dtu.expand_to_full_mesh_op_strategy

        def _wrapped_exp(*args, allow_uneven_sharding=None, **kwargs):
            return _orig_exp(*args, **kwargs)

        dtu.expand_to_full_mesh_op_strategy = _wrapped_exp

    import attention_mode
    from transformers.integrations import sdpa_attention

    attention_mode.repeat_kv_explicitly = lambda *a, **k: False
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    torch.cuda.get_device_name = lambda device=None: "NVIDIA GeForce RTX 3090"
    torch.cuda.get_device_capability = lambda device=None: (8, 6)
    torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True


def _code_op_counts(code_str: str) -> dict[str, int]:
    targets = {
        "all_gather": r"all_gather_into_tensor",
        "reduce_scatter": r"reduce_scatter_tensor",
        "all_reduce": r"_c10d_functional\.all_reduce",
        "shard_dim_alltoall": r"shard_dim_alltoall",
        "wait_tensor": r"wait_tensor\.default",
        "select_shard": r"loki\.select_shard",
        "clone": r"aten\.clone\.default",
        "slice": r"aten\.slice\.Tensor",
        "cat": r"aten\.cat\.default",
        "copy_": r"aten\.copy_\.default",
    }
    return {k: len(re.findall(pat, code_str)) for k, pat in targets.items()}


def _param_summary(sp_params: dict) -> dict[str, str]:
    return {name: ",".join(repr(p) for p in dtensor.placements) for name, dtensor in sp_params.items()}


def _run_case(
    urg,
    cfg,
    mesh,
    seq_len: int,
    old_assign: dict | None,
    amortize_steps: int,
    reset_bp: bool = False,
    migration_mode: str = "plan_gate",
    batch_size: int = 4,
):
    import torch
    from loki.handoff import make_pack_compilers, rank_generic_sharding
    from loki.models import TrainingLossMemorySafe

    with torch.device("meta"):
        m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")
    s1 = urg.stage1_update(m, lambda: torch.randint(cfg.vocab_size, (batch_size, seq_len), device="cuda"))

    if reset_bp:
        urg.solver_state["last_bp_msgs"] = None
        urg.solver_state["last_bp_msgs_stage2"] = None
        urg.solver_state["last_bp_meta"] = None
        urg.solver_state["last_bp_meta_stage2"] = None
        if "bp_msg_cache" in urg.solver_state:
            urg.solver_state["bp_msg_cache"].clear()

    opt = urg.persistent_opt
    t_old0 = time.perf_counter()
    from loki.small_batch_guard import compute_even_allowed_out
    _r_old = compute_even_allowed_out(opt, deduplicate=False)
    t_guard_old = time.perf_counter() - t_old0

    t_new0 = time.perf_counter()
    _r_new = compute_even_allowed_out(opt, deduplicate=True)
    t_guard_new = time.perf_counter() - t_new0
    assert _r_old == _r_new, "Dedup guard mismatch!"

    sp, obj_us, s2 = urg.stage2_solve(
        old_assign,
        amortize_steps=amortize_steps,
        mem_high=0.25,
        even_shard_guard=True,
        migration_mode=migration_mode,
    )
    fw_c, bw_c, finalize_pkg = make_pack_compilers(mesh)
    with rank_generic_sharding(mesh):
        _, sp_params, sp_bufs, _, s3 = urg.stage3_apply_and_partition(
            sp, fw_c, bw_c, reshard_after_forward=True, skip_recompile=False
        )
    pkg = finalize_pkg(urg.current_jwd, sp_params, sp_bufs)

    ps = _param_summary(sp_params)
    strided_count = sum(1 for v in ps.values() if "_StridedShard" in v)
    rec = {
        "seq_len": seq_len,
        "amortize_steps": amortize_steps,
        "reset_bp": reset_bp,
        "guard_full_scan_s": t_guard_old,
        "guard_dedup_scan_s": t_guard_new,
        "T_trace_s": s1["T_trace_s"],
        "s2": {k: v for k, v in s2.items() if k != "assign_by_name"},
        "s3": s3,
        "obj_us": float(obj_us),
        "strided_shard_params": strided_count,
        "fw_lines": len(pkg["fw_code"].splitlines()),
        "bw_lines": len(pkg["bw_code"].splitlines()),
        "fw_ops": _code_op_counts(pkg["fw_code"]),
        "bw_ops": _code_op_counts(pkg["bw_code"]),
    }
    return rec, s2["assign_by_name"], ps


def main():
    _apply_local_torch211_shims()
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    import plan_3090
    from loki.models import TrainingLossMemorySafe
    from loki.unified_graph import UnifiedReconfigurableGraph

    torch.set_num_threads(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    plan_3090.calibrated_model(4)
    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def meta_fn():
        with torch.device("meta"):
            return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    urg = UnifiedReconfigurableGraph(mesh, mp, cost_model="measured")
    t_cold = urg.build_once(
        meta_fn,
        lambda: torch.randint(cfg.vocab_size, (4, 1024), device="cuda"),
        [(Shard(0), Replicate())],
        mem_high=0.25,
        even_shard_guard=True,
    )
    from loki.small_batch_guard import compute_even_allowed_out
    assert compute_even_allowed_out(urg.persistent_opt, deduplicate=False) == compute_even_allowed_out(
        urg.persistent_opt, deduplicate=True
    ), "Cold init_s2 dedup guard mismatch!"

    sp0, obj0, s2_0 = urg.stage2_solve(None, mem_high=0.25, even_shard_guard=True)
    assign = s2_0["assign_by_name"]

    trajectory_records = []
    # 1K -> 2K
    r_2k_first, assign_2k_first, ps_2k_first = _run_case(
        urg, cfg, mesh, 2048, assign, amortize_steps=30, migration_mode="plan_gate"
    )
    r_2k_first["name"] = "1K->2K (first_2k, plan_gate)"
    trajectory_records.append(r_2k_first)

    # 2K -> 4K
    r_4k, assign_4k, ps_4k = _run_case(
        urg, cfg, mesh, 4096, assign_2k_first, amortize_steps=30, migration_mode="plan_gate"
    )
    r_4k["name"] = "2K->4K (plan_gate)"
    r_4k["param_diffs_vs_first_2k"] = sum(1 for k in ps_4k if ps_4k[k] != ps_2k_first[k])
    trajectory_records.append(r_4k)

    # Save exact solver_state BP msgs & cache at 4K so all 4K->2K ablations branch fairly from 4K
    from collections import OrderedDict
    bp1_4k = {k: v.copy() for k, v in (urg.solver_state.get("last_bp_msgs") or {}).items()}
    bp2_4k = {k: v.copy() for k, v in (urg.solver_state.get("last_bp_msgs_stage2") or {}).items()}
    meta1_4k = urg.solver_state.get("last_bp_meta")
    meta2_4k = urg.solver_state.get("last_bp_meta_stage2")
    bpcache_4k = OrderedDict(urg.solver_state.get("bp_msg_cache") or {})

    def _restore_4k_bp():
        urg.solver_state["last_bp_msgs"] = {k: v.copy() for k, v in bp1_4k.items()}
        urg.solver_state["last_bp_msgs_stage2"] = {k: v.copy() for k, v in bp2_4k.items()}
        urg.solver_state["last_bp_meta"] = meta1_4k
        urg.solver_state["last_bp_meta_stage2"] = meta2_4k
        urg.solver_state["bp_msg_cache"] = OrderedDict(bpcache_4k)

    # 4K -> 2K variants
    _restore_4k_bp()
    r_2k_pg, assign_2k_pg, ps_2k_pg = _run_case(
        urg, cfg, mesh, 2048, assign_4k, amortize_steps=30, reset_bp=False, migration_mode="plan_gate"
    )
    r_2k_pg["name"] = "4K->2K (default plan_gate, amortize=30)"
    r_2k_pg["param_diffs_vs_first_2k"] = sum(1 for k in ps_2k_pg if ps_2k_pg[k] != ps_2k_first[k])
    r_2k_pg["param_diffs_vs_4k"] = sum(1 for k in ps_2k_pg if ps_2k_pg[k] != ps_4k[k])
    trajectory_records.append(r_2k_pg)

    _restore_4k_bp()
    r_2k_leg, _, ps_2k_leg = _run_case(
        urg, cfg, mesh, 2048, assign_4k, amortize_steps=30, reset_bp=False, migration_mode="legacy_unary"
    )
    r_2k_leg["name"] = "4K->2K (legacy_unary control, amortize=30)"
    r_2k_leg["param_diffs_vs_first_2k"] = sum(1 for k in ps_2k_leg if ps_2k_leg[k] != ps_2k_first[k])
    r_2k_leg["param_diffs_vs_4k"] = sum(1 for k in ps_2k_leg if ps_2k_leg[k] != ps_4k[k])
    trajectory_records.append(r_2k_leg)

    _restore_4k_bp()
    r_2k_nomig, _, ps_2k_nomig = _run_case(
        urg, cfg, mesh, 2048, assign_4k, amortize_steps=0, reset_bp=False, migration_mode="none"
    )
    r_2k_nomig["name"] = "4K->2K (none, amortize=0)"
    r_2k_nomig["param_diffs_vs_first_2k"] = sum(1 for k in ps_2k_nomig if ps_2k_nomig[k] != ps_2k_first[k])
    r_2k_nomig["param_diffs_vs_4k"] = sum(1 for k in ps_2k_nomig if ps_2k_nomig[k] != ps_4k[k])
    trajectory_records.append(r_2k_nomig)

    r_2k_cold, _, ps_2k_cold = _run_case(
        urg, cfg, mesh, 2048, None, amortize_steps=0, reset_bp=True, migration_mode="plan_gate"
    )
    r_2k_cold["name"] = "4K->2K (cold: old_assign=None, reset BP)"
    r_2k_cold["param_diffs_vs_first_2k"] = sum(1 for k in ps_2k_cold if ps_2k_cold[k] != ps_2k_first[k])
    r_2k_cold["param_diffs_vs_4k"] = sum(1 for k in ps_2k_cold if ps_2k_cold[k] != ps_4k[k])
    trajectory_records.append(r_2k_cold)

    # Unseen non-power-of-two length: 2K -> 3072
    _restore_4k_bp()
    r_3072, _, ps_3072 = _run_case(
        urg, cfg, mesh, 3072, assign_2k_first, amortize_steps=30, reset_bp=False, migration_mode="plan_gate"
    )
    r_3072["name"] = "2K->3072 (unseen non-pow2, plan_gate)"
    r_3072["param_diffs_vs_first_2k"] = sum(1 for k in ps_3072 if ps_3072[k] != ps_2k_first[k])
    trajectory_records.append(r_3072)

    # Small-batch Batch=2 safety check: 1024 -> 2048 -> 1024
    r_b2_1k, assign_b2_1k, _ = _run_case(
        urg, cfg, mesh, 1024, assign_2k_first, amortize_steps=30, migration_mode="plan_gate", batch_size=2
    )
    r_b2_1k["name"] = "Batch=2: 1K (from B4_2K)"
    trajectory_records.append(r_b2_1k)

    r_b2_2k, assign_b2_2k, _ = _run_case(
        urg, cfg, mesh, 2048, assign_b2_1k, amortize_steps=30, migration_mode="plan_gate", batch_size=2
    )
    r_b2_2k["name"] = "Batch=2: 1K->2K"
    trajectory_records.append(r_b2_2k)

    r_b2_back, _, _ = _run_case(
        urg, cfg, mesh, 1024, assign_b2_2k, amortize_steps=30, migration_mode="plan_gate", batch_size=2
    )
    r_b2_back["name"] = "Batch=2: 2K->1K"
    trajectory_records.append(r_b2_back)

    out = {
        "cold_build_s": t_cold,
        "init_s2": {k: v for k, v in s2_0.items() if k != "assign_by_name"},
        "cases": trajectory_records,
    }
    out_path = ROOT / "experiment_results" / "local_diag_plan_and_4k2k_after.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("SAVED_LOCAL_DIAG:", out_path)
    print(
        f"[init_s2 1K] guard={s2_0['even_guard_s']:.4f}s viol={s2_0['even_solution_violations']} | "
        f"S2={s2_0['T_plan_s']:.2f}s (s1={s2_0['stage1_build_s']:.2f}[u={s2_0['stage1_unary_build_s']:.2f},e={s2_0['stage1_edge_build_s']:.2f}]+{s2_0['stage1_solve_s']:.2f}[it={s2_0['bp_iters_stage1']},act={s2_0['bp_active_updates']}/{s2_0['bp_possible_updates']}]) | obj={obj0:.0f}"
    )
    for r in trajectory_records:
        s2 = r["s2"]
        s3 = r["s3"]
        pg = s2.get("plan_gate", {})
        print(
            f"[{r['name']}] guard={r['guard_full_scan_s']:.3f}s->{r['guard_dedup_scan_s']:.4f}s (used={s2['even_guard_s']:.4f}s, viol={s2['even_solution_violations']}) | "
            f"S1={r['T_trace_s']:.2f}s | S2={s2['T_plan_s']:.2f}s (s1={s2['stage1_build_s']:.2f}[u={s2.get('stage1_unary_build_s') or 0:.2f},e={s2.get('stage1_edge_build_s') or 0:.2f}]+{s2['stage1_solve_s']:.2f}"
            f"[hit={s2.get('bp_cache_hit')},chg={s2.get('bp_changed_groups')},it={s2['bp_iters_stage1']},act={s2.get('bp_active_updates')}/{s2.get('bp_possible_updates')}], "
            f"s2={s2['stage2_build_s']:.2f}+{s2['stage2_solve_s']:.2f}[t={s2['tight_stage2']},it={s2['bp_iters_stage2']}]) | "
            f"gate={pg.get('migration_mode')}(keep={pg.get('keep_old_plan')},chgP={pg.get('changed_params_opt')},a2a={pg.get('alltoall_edges_opt')}->{pg.get('alltoall_edges_old')}) | "
            f"S3={s3['T_apply_total_s']:.2f}s (aot={s3['T_apply_aot_s']:.2f}s) | "
            f"obj={r['obj_us']:.0f} strided={r['strided_shard_params']} diff_2k={r.get('param_diffs_vs_first_2k')} diff_4k={r.get('param_diffs_vs_4k')} | "
            f"fw_a2a={r['fw_ops']['shard_dim_alltoall']} bw_a2a={r['bw_ops']['shard_dim_alltoall']}"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
