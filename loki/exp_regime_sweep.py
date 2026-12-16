"""Fine-grained (Batch, SeqLen) regime sweep on local CPU (0 cloud cost).

Measures:
1. Per-(B, S) independent optimal strategy (old_assign=None, amortize_steps=0)
   across fine-grained sequence lengths (stride=256 from 512..4096, plus 4608..8192)
   and Batch in {4, 2}.
2. Exact cross-evaluation matrix: for each candidate representative plan P_rep,
   evaluates its objective_us, feasibility, and parameter migration bytes/cost
   at every target (B, S) point without re-solving.
3. Greedy regime covering analysis: minimum number of regimes needed to cover
   the entire (B, S) space within max regret <= 1%, 2%, 5%.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOCAL_REPRO = ROOT / "local_repro"
UPSTREAM = ROOT / "third_party" / "autoparallel"

for p in (str(UPSTREAM), str(ROOT), str(LOCAL_REPRO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(LOCAL_REPRO)


def _apply_local_torch211_shims():
    import inspect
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


def _extract_param_placements(opt, assign_by_name: dict[str, int]) -> dict[str, tuple[str, ...]]:
    from torch._functorch._aot_autograd.fx_utils import get_param_nodes

    out = {}
    for pnode in get_param_nodes(opt.graph):
        idx = assign_by_name.get(pnode.name)
        if idx is None:
            continue
        strats = opt.strats[pnode].strategies
        if idx < len(strats):
            spec = strats[idx].output_specs
            out[pnode.name] = tuple(repr(p) for p in spec.placements)
    return out


def _summarize_param_placements(param_layouts: dict[str, tuple[str, ...]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for plc in param_layouts.values():
        counts[str(plc)] += 1
    return dict(sorted(counts.items()))


def _eval_candidate_on_current_opt(urg, cand_assign: dict[str, int], cand_param_specs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate a candidate assign_by_name on the current urg.persistent_opt using Stage-2 uncoarsened solver."""
    from torch._functorch._aot_autograd.fx_utils import get_param_nodes
    from torch.distributed.tensor._dtensor_spec import DTensorSpec
    from autoparallel.cost_models.collective_runtime_estimation import redistribute_cost
    from loki.plan import BIG, INF
    from loki.unified_graph import UnifiedLokiSolver

    opt = urg.persistent_opt
    with urg.persistent_fake_mode, urg.mesh:
        eng = UnifiedLokiSolver(
            opt,
            persistent_state=urg.solver_state,
            migration_mode="none",
            old_assign=None,
            enable_coarsening=False,
            enable_fast_cost=True,
            amortize_steps=0,
            byte_freeze_threshold=0.0,
        )
        eng._build_problem()
        eng._build_factors()

        # Map cand_assign (by node name) to current opt node ids
        cand_by_vid = {}
        for n in opt.strats:
            if n.op == "output":
                continue
            v = opt.node_map[n]
            idx = cand_assign.get(n.name)
            if idx is None or idx >= len(opt.strats[n].strategies):
                return {"feasible": False, "reason": f"missing_or_oob:{n.name}", "obj_us": None}
            cand_by_vid[v] = idx

        snap = []
        for g in eng.groups:
            ci = next(
                (i for i, c in enumerate(g.choices) if all(cand_by_vid.get(m) == o for m, o in c.items())),
                None,
            )
            if ci is None:
                return {"feasible": False, "reason": "choice_not_in_group_domain", "obj_us": None}
            snap.append(ci)

        for gid, ci in enumerate(snap):
            eng._set_group(gid, ci)

        obj_us = float(eng.total_objective())
        feasible = math.isfinite(obj_us) and obj_us < BIG * 0.5
        mem_frac = None
        if eng._memory is not None:
            mem_frac = float(eng._current_memory())
            if feasible:
                feasible = eng._memory["budget_low"] - 1e-6 <= mem_frac <= eng._memory["budget_high"] + 1e-6

        a2a_edges = eng._count_shard_to_shard_edges() if feasible else None

        # Migration cost vs cand_param_specs if provided
        mig_us = 0.0
        changed_params = 0
        if cand_param_specs is not None:
            order_axes = list(range(opt.mesh.ndim))
            for pnode in get_param_nodes(opt.graph):
                if pnode.name not in cand_param_specs:
                    continue
                v = opt.node_map[pnode]
                cur_idx = cand_by_vid.get(v)
                if cur_idx is None:
                    continue
                cur_spec = opt.strats[pnode].strategies[cur_idx].output_specs
                old_spec = cand_param_specs[pnode.name]
                if isinstance(old_spec, DTensorSpec) and isinstance(cur_spec, DTensorSpec):
                    if old_spec.placements != cur_spec.placements:
                        changed_params += 1
                        c_us = redistribute_cost(old_spec, cur_spec, order_axes)
                        mig_us += c_us * 3.0 if math.isfinite(c_us) else INF

        return {
            "feasible": bool(feasible),
            "obj_us": obj_us if math.isfinite(obj_us) else None,
            "mem_frac": mem_frac,
            "a2a_edges": a2a_edges,
            "changed_params": changed_params,
            "mig_us": mig_us if math.isfinite(mig_us) else None,
        }


def _greedy_regime_cover(points: list[dict], cross_matrix: list[list[dict]], regret_tol_pct: float) -> dict[str, Any]:
    """Find minimum subset of candidate points covering all target points within regret_tol_pct."""
    n = len(points)
    cover_sets: list[set[int]] = []
    for i in range(n):
        s = set()
        for j in range(n):
            cell = cross_matrix[i][j]  # candidate i evaluated on target j
            opt_j = points[j]["objective_us"]
            if cell["feasible"] and cell["obj_us"] is not None and opt_j > 0:
                regret_pct = (cell["obj_us"] - opt_j) / opt_j * 100.0
                if regret_pct <= regret_tol_pct:
                    s.add(j)
        cover_sets.append(s)

    uncovered = set(range(n))
    chosen: list[int] = []
    while uncovered:
        best_i = max(range(n), key=lambda i: (len(cover_sets[i] & uncovered), -points[i]["seq_len"]))
        gain = cover_sets[best_i] & uncovered
        if not gain:
            break
        chosen.append(best_i)
        uncovered -= gain

    # Compute worst & mean regret using chosen set (pick best feasible among chosen for each j)
    regrets = []
    assignments = []
    for j in range(n):
        opt_j = points[j]["objective_us"]
        best_regret = float("inf")
        best_rep = None
        for i in chosen:
            cell = cross_matrix[i][j]
            if cell["feasible"] and cell["obj_us"] is not None:
                reg = (cell["obj_us"] - opt_j) / opt_j * 100.0
                if reg < best_regret:
                    best_regret = reg
                    best_rep = points[i]["label"]
        regrets.append(best_regret)
        assignments.append({"target": points[j]["label"], "assigned_regime": best_rep, "regret_pct": best_regret})

    return {
        "regret_tol_pct": regret_tol_pct,
        "num_regimes": len(chosen),
        "uncovered_count": len(uncovered),
        "representatives": [points[i]["label"] for i in chosen],
        "max_regret_pct": max(regrets) if regrets else None,
        "mean_regret_pct": sum(regrets) / len(regrets) if regrets else None,
        "assignments": assignments,
    }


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

    t_start = time.perf_counter()
    torch.set_num_threads(8)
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

    grid: list[tuple[int, int]] = []
    # Fine-grained SeqLen sweep for Batch=4 (stride=256 up to 4096, then 512/1024 up to 8192)
    b4_seqs = [512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096, 4608, 5120, 6144, 7168, 8192]
    for s in b4_seqs:
        grid.append((4, s))
    # Fine-grained SeqLen sweep for Batch=2 (< world_size=4)
    b2_seqs = [512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096]
    for s in b2_seqs:
        grid.append((2, s))

    points: list[dict[str, Any]] = []
    assigns: list[dict[str, int]] = []
    param_layouts_list: list[dict[str, tuple[str, ...]]] = []

    for idx, (b, s) in enumerate(grid):
        with torch.device("meta"):
            m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")
        s1 = urg.stage1_update(m, lambda b=b, s=s: torch.randint(cfg.vocab_size, (b, s), device="cuda"))
        # Reset BP warm-start so each point reflects clean independent optimal policy
        urg.solver_state["last_bp_msgs"] = None
        urg.solver_state["last_bp_msgs_stage2"] = None
        urg.solver_state["last_bp_meta"] = None
        urg.solver_state["last_bp_meta_stage2"] = None
        if "bp_msg_cache" in urg.solver_state:
            urg.solver_state["bp_msg_cache"].clear()

        _, obj_us, s2 = urg.stage2_solve(
            None, amortize_steps=0, mem_high=0.25, even_shard_guard=True, migration_mode="none"
        )
        assign = s2["assign_by_name"]
        playouts = _extract_param_placements(urg.persistent_opt, assign)
        psum = _summarize_param_placements(playouts)
        label = f"B{b}_S{s}"
        pt = {
            "idx": idx,
            "label": label,
            "batch": b,
            "seq_len": s,
            "T_trace_s": round(s1["T_trace_s"], 3),
            "T_plan_s": round(s2["T_plan_s"], 3),
            "objective_us": float(obj_us),
            "even_violations": int(s2["even_solution_violations"]),
            "param_placement_summary": psum,
        }
        points.append(pt)
        assigns.append(assign)
        param_layouts_list.append(playouts)
        print(f"[{idx+1:2d}/{len(grid)}] {label:10s} | obj={obj_us:10.1f} us | T_trace={s1['T_trace_s']:.2f}s T_plan={s2['T_plan_s']:.2f}s | params={psum}", flush=True)

    # Group by exact param layout & exact full assign
    unique_param_layouts: dict[str, list[str]] = defaultdict(list)
    unique_full_assigns: dict[str, list[str]] = defaultdict(list)
    unique_assign_reps: list[int] = []
    assign_key_to_rep: dict[str, int] = {}
    point_to_unique_idx: list[int] = []
    for idx_p, (pt, assign, playouts) in enumerate(zip(points, assigns, param_layouts_list)):
        pkey = json.dumps(sorted(playouts.items()))
        fkey = json.dumps(sorted(assign.items()))
        unique_param_layouts[pkey].append(pt["label"])
        unique_full_assigns[fkey].append(pt["label"])
        if fkey not in assign_key_to_rep:
            assign_key_to_rep[fkey] = len(unique_assign_reps)
            unique_assign_reps.append(idx_p)
        point_to_unique_idx.append(assign_key_to_rep[fkey])

    print(f"\nUnique param layouts: {len(unique_param_layouts)} | Unique full assigns: {len(unique_full_assigns)}", flush=True)
    for k_idx, (_, labels) in enumerate(unique_param_layouts.items()):
        print(f"  ParamCluster-{k_idx}: {labels}", flush=True)

    # Cross-evaluation: evaluate ONLY unique_assign_reps against all target points, then expand to n x n
    n_pts = len(points)
    n_uniq = len(unique_assign_reps)
    print(f"\nRunning exact {n_uniq}x{n_pts} unique-candidate cross-evaluation matrix...", flush=True)
    uniq_cross: list[list[dict]] = [[{} for _ in range(n_pts)] for _ in range(n_uniq)]

    from loki.plan import BIG, INF
    from loki.unified_graph import UnifiedLokiSolver

    for j, (b, s) in enumerate(grid):
        with torch.device("meta"):
            m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")
        urg.stage1_update(m, lambda b=b, s=s: torch.randint(cfg.vocab_size, (b, s), device="cuda"))
        opt = urg.persistent_opt
        with urg.persistent_fake_mode, urg.mesh:
            eng = UnifiedLokiSolver(
                opt,
                persistent_state=urg.solver_state,
                migration_mode="none",
                old_assign=None,
                enable_coarsening=False,
                enable_fast_cost=True,
                amortize_steps=0,
                byte_freeze_threshold=0.0,
            )
            eng._build_problem()
            eng._build_factors()

            for u_idx, i in enumerate(unique_assign_reps):
                cand_assign = assigns[i]
                cand_by_vid = {}
                ok = True
                for n in opt.strats:
                    if n.op == "output":
                        continue
                    v = opt.node_map[n]
                    cidx = cand_assign.get(n.name)
                    if cidx is None or cidx >= len(opt.strats[n].strategies):
                        ok = False
                        break
                    cand_by_vid[v] = cidx

                if not ok:
                    uniq_cross[u_idx][j] = {"feasible": False, "obj_us": None, "regret_pct": None}
                    continue

                snap = []
                for g in eng.groups:
                    ci = next(
                        (k for k, c in enumerate(g.choices) if all(cand_by_vid.get(mv) == mo for mv, mo in c.items())),
                        None,
                    )
                    if ci is None:
                        ok = False
                        break
                    snap.append(ci)
                if not ok:
                    uniq_cross[u_idx][j] = {"feasible": False, "obj_us": None, "regret_pct": None}
                    continue

                for gid, ci in enumerate(snap):
                    eng._set_group(gid, ci)
                obj_us = float(eng.total_objective())
                feasible = math.isfinite(obj_us) and obj_us < BIG * 0.5
                mem_frac = None
                if eng._memory is not None:
                    mem_frac = float(eng._current_memory())
                    if feasible:
                        feasible = eng._memory["budget_low"] - 1e-6 <= mem_frac <= eng._memory["budget_high"] + 1e-6

                opt_j = points[j]["objective_us"]
                regret_pct = ((obj_us - opt_j) / opt_j * 100.0) if (feasible and opt_j > 0) else None
                uniq_cross[u_idx][j] = {
                    "feasible": bool(feasible),
                    "obj_us": float(obj_us) if math.isfinite(obj_us) else None,
                    "mem_frac": mem_frac,
                    "regret_pct": regret_pct,
                }
        print(f"  [cross {j+1:2d}/{n_pts}] {points[j]['label']} done", flush=True)

    cross_matrix: list[list[dict]] = [uniq_cross[point_to_unique_idx[i]] for i in range(n_pts)]

    # Greedy cover for tol = 0.5%, 1.0%, 2.0%, 5.0%
    covers = {
        f"tol_{tol}pct": _greedy_regime_cover(points, cross_matrix, tol)
        for tol in (0.5, 1.0, 2.0, 5.0)
    }

    # Also compute per-Batch-4-only and per-Batch-2-only covers
    b4_idx = [i for i, p in enumerate(points) if p["batch"] == 4]
    b2_idx = [i for i, p in enumerate(points) if p["batch"] == 2]
    b4_pts = [points[i] for i in b4_idx]
    b4_mat = [[cross_matrix[i][j] for j in b4_idx] for i in b4_idx]
    b2_pts = [points[i] for i in b2_idx]
    b2_mat = [[cross_matrix[i][j] for j in b2_idx] for i in b2_idx]

    covers_b4 = {f"tol_{tol}pct": _greedy_regime_cover(b4_pts, b4_mat, tol) for tol in (0.5, 1.0, 2.0, 5.0)}
    covers_b2 = {f"tol_{tol}pct": _greedy_regime_cover(b2_pts, b2_mat, tol) for tol in (0.5, 1.0, 2.0, 5.0)}

    out = {
        "cold_build_s": t_cold,
        "total_wall_s": time.perf_counter() - t_start,
        "num_points": n_pts,
        "unique_param_layout_clusters": list(unique_param_layouts.values()),
        "unique_full_assign_clusters": list(unique_full_assigns.values()),
        "points": points,
        "covers_all": covers,
        "covers_batch4": covers_b4,
        "covers_batch2": covers_b2,
        "cross_matrix_labels": [p["label"] for p in points],
        "cross_matrix": cross_matrix,
    }
    out_path = ROOT / "experiment_results" / "exp_regime_sweep.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {out_path} (total {out['total_wall_s']:.1f}s)")

    for scope_name, cov_dict in (("ALL (B4+B2)", covers), ("Batch=4", covers_b4), ("Batch=2", covers_b2)):
        print(f"\n=== Regime Cover [{scope_name}] ===")
        for k, v in cov_dict.items():
            print(
                f"  {k}: num_regimes={v['num_regimes']}, reps={v['representatives']}, "
                f"max_regret={v['max_regret_pct']:.3f}%, mean_regret={v['mean_regret_pct']:.3f}%"
            )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
