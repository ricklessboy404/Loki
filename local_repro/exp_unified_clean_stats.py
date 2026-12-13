"""Clean-load 3x repeat runner & pure steady-state objective audit for UnifiedReconfigurableGraph.

Runs on local Windows CPU (FakeStore + local_repro/upstream_paper 099ba29 + p2_compat.py).
Invokes exp_unified_3stage_mvp.py --worker in isolated subprocesses (never overwriting
experiment_results/unified_3stage_mvp.json) and writes:
  experiment_results/unified_3stage_clean_stats.json
"""
from __future__ import annotations

import ctypes
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

OUT_PATH = WORK.parent / "experiment_results" / "unified_3stage_clean_stats.json"
MVP_SCRIPT = WORK / "exp_unified_3stage_mvp.py"


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def measure_cpu_util_pct(sample_s: float = 1.0) -> float | None:
    """Measure total Windows CPU utilization over `sample_s` seconds."""
    try:
        k32 = ctypes.windll.kernel32
        idle1, kern1, user1 = _FILETIME(), _FILETIME(), _FILETIME()
        idle2, kern2, user2 = _FILETIME(), _FILETIME(), _FILETIME()
        if not k32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
            return None
        time.sleep(sample_s)
        if not k32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
            return None
        idle = _ft_to_int(idle2) - _ft_to_int(idle1)
        tot = (_ft_to_int(kern2) - _ft_to_int(kern1)) + (_ft_to_int(user2) - _ft_to_int(user1))
        if tot <= 0:
            return None
        return max(0.0, min(100.0, 100.0 * (1.0 - idle / tot)))
    except Exception:
        return None


def _run_mvp_worker(args: list[str]) -> dict:
    cmd = [sys.executable, str(MVP_SCRIPT), "--worker", *args]
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker {args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(f"No RESULT_JSON in {args}:\n{proc.stdout}\n{proc.stderr}")


def _decompose_solver_objective(eng, opt, old_map: dict | None, amortize_steps: int) -> dict:
    """Decompose an already-solved engine assignment into pure steady-state vs transition vs migration."""
    from torch._functorch._aot_autograd.fx_utils import get_param_nodes
    from torch.distributed.tensor._dtensor_spec import DTensorSpec
    from autoparallel.cost_models.collective_runtime_estimation import redistribute_cost

    compute_us = 0.0
    comm_us = 0.0
    trans_us = 0.0
    for v in eng.cost_bearing:
        node = opt.nodes[v]
        o = eng.cur_out[v]
        strat = opt.strats[node].strategies[o]
        prod = eng._arg_prod.get(v, {})
        n_args = len(strat.redistribute_cost)
        mult = eng.node_mult[v]
        compute_us += mult * eng._compute_cost(v, o) * n_args
        for argi in range(n_args):
            p = prod.get(argi)
            if p is None:
                continue
            inp = eng.cur_out[p]
            c_cost, t_cost = eng._edge_cost(v, argi, o, inp, p)
            comm_us += mult * c_cost
            trans_us += mult * t_cost

    raw_param_mig_us = 0.0
    amort_penalty_us = 0.0
    changed_param_nodes = 0
    changed_param_bytes = 0
    total_param_bytes = 0
    adam_factor = getattr(eng, "adam_state_byte_factor", 3.0)

    param_nodes = get_param_nodes(opt.graph)
    order_axes = list(range(opt.mesh.ndim))
    for pnode in param_nodes:
        val = pnode.meta.get("val")
        if hasattr(val, "numel") and hasattr(val, "dtype"):
            total_param_bytes += int(val.numel()) * int(val.dtype.itemsize)
        if pnode not in opt.node_map or old_map is None:
            continue
        v = opt.node_map[pnode]
        if v not in old_map or v not in eng.cur_out:
            continue
        old_o = old_map[v]
        new_o = eng.cur_out[v]
        strats = opt.strats[pnode].strategies
        if old_o >= len(strats) or new_o >= len(strats):
            continue
        old_spec = strats[old_o].output_specs
        new_spec = strats[new_o].output_specs
        if isinstance(old_spec, DTensorSpec) and isinstance(new_spec, DTensorSpec) and old_spec.placements != new_spec.placements:
            changed_param_nodes += 1
            if hasattr(val, "numel") and hasattr(val, "dtype"):
                changed_param_bytes += int(val.numel()) * int(val.dtype.itemsize)
            c_us = redistribute_cost(old_spec, new_spec, order_axes)
            if math.isfinite(c_us):
                raw_param_mig_us += c_us
                if amortize_steps > 0:
                    amort_penalty_us += (c_us * adam_factor) / amortize_steps + 1.0

    pure_steady_us = compute_us + comm_us
    native_obj_us = pure_steady_us + trans_us
    return {
        "compute_us": compute_us,
        "comm_us": comm_us,
        "pure_steady_us": pure_steady_us,
        "transition_reg_us": trans_us,
        "native_objective_us": native_obj_us,
        "solver_reported_objective_us": float(eng.result.objective),
        "raw_param_mig_us": raw_param_mig_us,
        "raw_full_state_mig_us": raw_param_mig_us * adam_factor,
        "adam_state_byte_factor": adam_factor,
        "amortize_steps": amortize_steps,
        "amortized_mig_penalty_us": amort_penalty_us,
        "search_objective_incl_mig_us": native_obj_us + amort_penalty_us,
        "changed_param_nodes": changed_param_nodes,
        "changed_param_bytes": changed_param_bytes,
        "total_param_bytes": total_param_bytes,
    }


def _eval_objectives_worker() -> dict:
    """Deterministic objective decomposition for Native, Unified (amortize=30), and Unified (amortize=0)."""
    import p2_compat

    p2_compat.setup_env()
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    from autoparallel.approximate_sharding import ApproximateShardingSolver
    from controlled import finalize
    from exp_unified_3stage_mvp import _build_qwen_meta, _init_dist_and_mesh
    from loki_unified_graph import UnifiedLokiSolver, UnifiedReconfigurableGraph

    mesh = _init_dist_and_mesh()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)

    results = {"native": {}, "unified_amort30": {}, "unified_amort0": {}}

    # Native S=2048 and S=4096
    for s in (2048, 4096):
        in_fn = lambda s=s: torch.randint(qcfg.vocab_size, (4, s), device="cuda")
        with AutoParallel(
            _build_qwen_meta(qcfg),
            in_fn,
            mesh,
            mp,
            cost_model="measured",
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=None,
        ) as ap:
            ap.add_input_constraints([(Shard(0), Replicate())])
            ap.add_parameter_memory_constraint(high=0.25)
            eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
            eng.get_solution(verbose=False)
            finalize(eng)
            results["native"][str(s)] = _decompose_solver_objective(eng, ap.sharding_optimizer, None, 0)

    # Unified with amortize_steps=30 and amortize_steps=0
    for tag, amort in (("unified_amort30", 30), ("unified_amort0", 0)):
        urg = UnifiedReconfigurableGraph(mesh=mesh, mp_policy=mp, cost_model="measured")
        urg.build_once(
            lambda: _build_qwen_meta(qcfg),
            lambda: torch.randint(qcfg.vocab_size, (4, 1024), device="cuda"),
            in_constraint=[(Shard(0), Replicate())],
            mem_high=0.25,
        )
        # Initial S=1024
        opt = urg.persistent_opt
        with urg.persistent_fake_mode, urg.mesh:
            eng0 = UnifiedLokiSolver(
                opt,
                persistent_state=urg.solver_state,
                old_assign=None,
                enable_coarsening=True,
                enable_fast_cost=True,
                amortize_steps=amort,
                byte_freeze_threshold=0.0,
                bp_patience=35,
            )
            urg._finalize_solver(eng0)
        old_by_name = {
            n.name: eng0.cur_out[opt.node_map[n]]
            for n in opt.strats
            if n.op != "output" and opt.node_map[n] in eng0.cur_out
        }
        results[tag]["init_1024"] = _decompose_solver_objective(eng0, opt, None, amort)

        for label, s in (("T1_1024_to_2048", 2048), ("T2_2048_to_4096", 4096), ("T3_4096_to_2048", 2048)):
            in_fn = lambda s=s: torch.randint(qcfg.vocab_size, (4, s), device="cuda")
            urg.stage1_update(_build_qwen_meta(qcfg), in_fn)
            old_map = {
                opt.node_map[n]: old_by_name[n.name]
                for n in opt.nodes
                if n.name in old_by_name and n.op != "output" and old_by_name[n.name] < len(opt.strats[n].strategies)
            }
            with urg.persistent_fake_mode, urg.mesh:
                eng = UnifiedLokiSolver(
                    opt,
                    persistent_state=urg.solver_state,
                    old_assign=old_map,
                    enable_coarsening=True,
                    enable_fast_cost=True,
                    amortize_steps=amort,
                    byte_freeze_threshold=0.0,
                    bp_patience=35,
                )
                urg._finalize_solver(eng)
            results[tag][label] = _decompose_solver_objective(eng, opt, old_map, amort)
            old_by_name = {
                n.name: eng.cur_out[opt.node_map[n]]
                for n in opt.strats
                if n.op != "output" and opt.node_map[n] in eng.cur_out
            }

    return results


def _agg(vals: list[float]) -> dict:
    return {
        "median": statistics.median(vals),
        "mean": statistics.mean(vals),
        "min": min(vals),
        "max": max(vals),
        "values": vals,
    }


def _extract_timing_fields(d: dict) -> dict:
    return {
        "T_trace_s": d["T_trace_s"],
        "T_plan_s": d["T_plan_s"],
        "T_plan_build_s": d["T_plan_build_s"],
        "T_plan_solve_s": d["T_plan_solve_s"],
        "T_apply_common_s": d["T_apply_common_s"],
        "T_apply_aot_s": d["T_apply_aot_s"],
        "T_apply_s": d["T_apply_s"],
        "T_total_s": d["T_total_s"],
        "objective_us": d["objective_us"],
    }


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--eval-objectives":
        os.chdir(WORK)
        res = _eval_objectives_worker()
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return

    repeats = 3
    if len(sys.argv) >= 2 and sys.argv[1] == "--repeats":
        repeats = int(sys.argv[2])

    print(f"=== Running {repeats} clean-load repeats (local Windows CPU FakeStore) ===", flush=True)
    runs = []
    for r in range(repeats):
        cpu_before = measure_cpu_util_pct(1.0)
        print(f"\n--- Repeat {r + 1}/{repeats} (pre-run CPU util: {cpu_before:.1f}%) ---", flush=True)
        t0 = time.perf_counter()
        nat_2048 = _run_mvp_worker(["native", "2048"])
        nat_4096 = _run_mvp_worker(["native", "4096"])
        loki_cur = _run_mvp_worker(["loki_current"])
        unified = _run_mvp_worker(["unified"])
        cpu_after = measure_cpu_util_pct(0.5)
        wall_s = time.perf_counter() - t0
        run_rec = {
            "repeat_index": r,
            "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "cpu_util_before_pct": cpu_before,
            "cpu_util_after_pct": cpu_after,
            "wall_s": wall_s,
            "native_2048": _extract_timing_fields(nat_2048),
            "native_4096": _extract_timing_fields(nat_4096),
            "loki_current": {
                "cold_build_s": loki_cur["cold_build_s"],
                "transitions": {k: _extract_timing_fields(v) for k, v in loki_cur["transitions"].items()},
            },
            "loki_unified": {
                "cold_build_s": unified["cold_build_s"],
                "init_solve_s": unified["init_solve_s"],
                "transitions": {k: _extract_timing_fields(v) for k, v in unified["transitions"].items()},
                "equiv": unified["equiv"],
            },
        }
        runs.append(run_rec)
        print(
            f"  Repeat {r + 1} done in {wall_s:.1f}s | "
            f"Native2k={nat_2048['T_total_s']:.2f}s | Loki2k={loki_cur['transitions']['1024_to_2048']['T_total_s']:.2f}s | "
            f"Unified T1={unified['transitions']['T1_1024_to_2048']['T_total_s']:.2f}s "
            f"T2={unified['transitions']['T2_2048_to_4096']['T_total_s']:.2f}s "
            f"T3={unified['transitions']['T3_4096_to_2048']['T_total_s']:.2f}s | "
            f"Equiv T1={unified['equiv']['T1_1024_to_2048']['all_pass']} T2={unified['equiv']['T2_2048_to_4096']['all_pass']}",
            flush=True,
        )

    print("\n=== Running objective decomposition worker ===", flush=True)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--eval-objectives"],
        cwd=str(WORK),
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"eval-objectives failed:\n{proc.stdout}\n{proc.stderr}")
    obj_decomp = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            obj_decomp = json.loads(line[len("RESULT_JSON:") :])
            break
    if obj_decomp is None:
        raise RuntimeError(f"Missing RESULT_JSON from eval-objectives:\n{proc.stdout}")

    # Aggregate statistics
    fields = [
        "T_trace_s",
        "T_plan_s",
        "T_plan_build_s",
        "T_plan_solve_s",
        "T_apply_common_s",
        "T_apply_aot_s",
        "T_apply_s",
        "T_total_s",
        "objective_us",
    ]
    summary = {
        "native_2048": {f: _agg([r["native_2048"][f] for r in runs]) for f in fields},
        "native_4096": {f: _agg([r["native_4096"][f] for r in runs]) for f in fields},
        "loki_current": {
            "cold_build_s": _agg([r["loki_current"]["cold_build_s"] for r in runs]),
            "transitions": {
                k: {f: _agg([r["loki_current"]["transitions"][k][f] for r in runs]) for f in fields}
                for k in ("1024_to_2048", "2048_to_4096")
            },
        },
        "loki_unified": {
            "cold_build_s": _agg([r["loki_unified"]["cold_build_s"] for r in runs]),
            "init_solve_s": _agg([r["loki_unified"]["init_solve_s"] for r in runs]),
            "transitions": {
                k: {f: _agg([r["loki_unified"]["transitions"][k][f] for r in runs]) for f in fields}
                for k in ("T1_1024_to_2048", "T2_2048_to_4096", "T3_4096_to_2048")
            },
        },
    }

    # Equivalence summary (7/7 checks per transition per repeat)
    equiv_summary = {}
    for tkey in ("T1_1024_to_2048", "T2_2048_to_4096"):
        checks_passed = []
        for r in runs:
            eq = r["loki_unified"]["equiv"][tkey]
            bools = [
                eq["stage1_folded_shape_mismatches"] == 0,
                eq["parallel_out_shapes_match"],
                eq["parallel_collectives_match"],
                eq["fw_collectives_match"],
                eq["bw_collectives_match"],
                eq["fw_out_multiset_match"],
                eq["bw_out_multiset_match"],
            ]
            checks_passed.append(sum(1 for b in bools if b))
        equiv_summary[tkey] = {
            "checks_per_repeat": checks_passed,
            "all_repeats_7_of_7": all(c == 7 and r["loki_unified"]["equiv"][tkey]["all_pass"] for c, r in zip(checks_passed, runs)),
        }

    # Pure steady-state objective comparison & break-even calculations
    comparisons = {}
    pairs = [
        ("T1_1024_to_2048", "2048", "native_2048"),
        ("T2_2048_to_4096", "4096", "native_4096"),
        ("T3_4096_to_2048", "2048", "native_2048"),
    ]
    for tkey, skey, nsum_key in pairs:
        nat_d = obj_decomp["native"][skey]
        nat_med_reconfig = summary["native_2048" if skey == "2048" else "native_4096"]["T_total_s"]["median"]
        uni_med_reconfig = summary["loki_unified"]["transitions"][tkey]["T_total_s"]["median"]
        reconfig_saved_s = nat_med_reconfig - uni_med_reconfig

        comp_entry = {"native_reconfig_median_s": nat_med_reconfig, "unified_reconfig_median_s": uni_med_reconfig, "reconfig_saved_s": reconfig_saved_s}
        for mode_tag in ("unified_amort30", "unified_amort0"):
            ud = obj_decomp[mode_tag][tkey]
            pure_delta_us = ud["pure_steady_us"] - nat_d["pure_steady_us"]
            pure_delta_pct = 100.0 * pure_delta_us / nat_d["pure_steady_us"]
            native_obj_delta_pct = 100.0 * (ud["native_objective_us"] - nat_d["native_objective_us"]) / nat_d["native_objective_us"]
            # Break-even: if Unified steady step is slower (pure_delta_us > 0), how many steps until Native
            # catches up to Unified's reconfiguration time saving.
            if pure_delta_us > 0 and reconfig_saved_s > 0:
                catchup_steps = reconfig_saved_s / (pure_delta_us * 1e-6)
            else:
                catchup_steps = None
            comp_entry[mode_tag] = {
                "native_pure_steady_us": nat_d["pure_steady_us"],
                "unified_pure_steady_us": ud["pure_steady_us"],
                "pure_steady_delta_us": pure_delta_us,
                "pure_steady_delta_pct": pure_delta_pct,
                "native_obj_incl_trans_delta_pct": native_obj_delta_pct,
                "amortized_mig_penalty_us": ud["amortized_mig_penalty_us"],
                "raw_full_state_mig_us": ud["raw_full_state_mig_us"],
                "changed_param_nodes": ud["changed_param_nodes"],
                "changed_param_bytes": ud["changed_param_bytes"],
                "native_catchup_breakeven_steps_cpu_reconfig": catchup_steps,
            }
        comparisons[tkey] = comp_entry

    # Cold-build amortization against Native reconfig savings (T1 median)
    cold_uni = summary["loki_unified"]["cold_build_s"]["median"] + summary["loki_unified"]["init_solve_s"]["median"]
    t1_saved = comparisons["T1_1024_to_2048"]["reconfig_saved_s"]
    cold_amort_reconfigs = cold_uni / t1_saved if t1_saved > 0 else None

    payload = {
        "meta": {
            "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "environment": "Local Windows CPU (FakeStore 2x2 Mesh, local_repro/upstream_paper 099ba29 + p2_compat.py)",
            "segregation_note": "Strictly local CPU control-plane benchmark; never merged into remote 4xRTX 3090 GPU tables.",
            "workload": "Qwen3-0.6B (28 layers, Batch=4, rtx3090_calibrated, high=0.25)",
            "repeats": repeats,
        },
        "summary": summary,
        "equivalence_summary": equiv_summary,
        "objective_decomposition": obj_decomp,
        "pure_steady_and_breakeven": comparisons,
        "cold_build_amortization_reconfigs_at_T1": cold_amort_reconfigs,
        "raw_repeats": runs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
