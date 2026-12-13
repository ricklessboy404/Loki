"""E8 Compile Follow-up on 4x RTX 3090 (Phase 1 A2.2).

Matches exp_e8_compile_probe.py & stage1_common.py controls exactly:
  - Qwen3-0.6B (28 layers), Mesh=(2,2), Batch=4
  - MixedPrecisionPolicy(bf16, fp32), AdamW(lr=1e-4, foreach=True)
  - Seeds: 20261126 (weights) and 53000+step (tokens)
  - Timing: 5 warmup + 20 synchronized measured steps per phase

Sub-experiments:
  1) dynamic_eager: 1024 -> 2048 -> 1024 eager control (saves losses & final params)
  2) dynamic_compiled: 1024 -> 2048 -> 1024 with overlap_scheduling_autofix_cycles=True
     (reports T_event -> T_commit -> T_first_correct_step, steady ms, tokens/s,
      cache hit/miss, max_loss_error & relative_l2 vs dynamic_eager)
  3) s4096_diag: S=4096 with enable_ac=True, autofix_cycles=True, and parameterized
     ac_stage_size_in_GiB + param_memory_constraint (low, high)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

from stage1_common import (
    AutoParallel,
    ApproximateShardingSolver,
    MixedPrecisionPolicy,
    R,
    Replicate,
    Shard,
    TrainingLoss,
    adam,
    autoparallel_backend,
    build,
    cache_delta,
    cache_stats,
    calibrated_model,
    choices,
    dist,
    failure,
    finalize,
    init,
    local_tokens,
    log,
    maximum,
    migrate,
    save,
    set_assignment,
    setup,
    stamp,
    strategy_key,
    sync,
    torch,
)


def _enable_autofix_cycles() -> dict:
    info = {}
    ind_cfg = torch._inductor.config
    if hasattr(ind_cfg, "aten_distributed_optimizations") and hasattr(
        ind_cfg.aten_distributed_optimizations, "overlap_scheduling_autofix_cycles"
    ):
        ind_cfg.aten_distributed_optimizations.overlap_scheduling_autofix_cycles = True
        info["aten_distributed_optimizations.overlap_scheduling_autofix_cycles"] = True
    else:
        info["aten_distributed_optimizations.overlap_scheduling_autofix_cycles"] = "MISSING"

    if hasattr(ind_cfg, "overlap_scheduling_autofix_cycles"):
        ind_cfg.overlap_scheduling_autofix_cycles = True
        info["overlap_scheduling_autofix_cycles"] = True
    else:
        info["overlap_scheduling_autofix_cycles"] = "NOT_TOPLEVEL_IN_THIS_TORCH"
    return info


def _relative_l2_vs_disk(pm, ref_path: Path) -> float:
    ref = torch.load(ref_path, map_location="cpu", weights_only=True)
    norms = torch.zeros(2, dtype=torch.float64, device="cuda")
    for name, p in pm.named_parameters():
        x = p.detach().to_local().float()
        y = ref[name].to("cuda").float()
        norms[0] += (x - y).square().sum(dtype=torch.float64)
        norms[1] += y.square().sum(dtype=torch.float64)
    dist.all_reduce(norms)
    return (norms[0] / norms[1]).sqrt().item()


def _measure_phase(pm, opt, cfg, grid, batch: int, length: int, warmup: int, count: int, start: int) -> dict:
    from stage1_common import measure

    res = measure(pm, opt, cfg, grid, batch, length, warmup=warmup, count=count, start=start, require_cache_hit=False)
    ss_ms = res["step_times_ms"]
    sorted_ms = sorted(ss_ms)
    res["p99_step_ms"] = sorted_ms[max(0, math.ceil(0.99 * len(sorted_ms)) - 1)]
    return res


def _run_dynamic(
    compiled_mode: bool,
    cfg,
    grid,
    data: dict,
    out_dir: Path,
    warmup: int = 5,
    count: int = 20,
    overlap_scheduling: bool = True,
):
    rank = dist.get_rank()
    if compiled_mode and overlap_scheduling:
        data["autofix_config"] = _enable_autofix_cycles()
    data["overlap_scheduling"] = overlap_scheduling

    old = oldopt = None
    phases = []
    data["phases"] = phases
    total_steps = warmup + count
    eager_ref_json = out_dir / "e8_followup_dynamic_eager.json"
    eager_data = json.loads(eager_ref_json.read_text()) if (compiled_mode and eager_ref_json.exists()) else None

    for phase, length in enumerate((1024, 2048, 1024), 1):
        start_step = (phase - 1) * total_steps
        if rank == 0:
            log("PHASE_BEGIN", "compiled" if compiled_mode else "eager", phase, length, "start_step", start_step)
        entry = {
            "phase": phase,
            "length": length,
            "start_step": start_step,
            "warmup": warmup,
            "count": count,
            "status": "RUNNING",
            "cache_before": cache_stats(),
        }
        phases.append(entry)
        try:
            sync()
            t0 = time.perf_counter()
            pm, plan = build(cfg, grid, 4, length, 0.25)
            t_build_plan_apply = maximum(plan["T_autoparallel_compile_s"])
            if old is None:
                opt = init(pm, cfg, grid)
                t_migrate_s = 0.0
            else:
                pm.to_empty(device="cuda")
                opt = adam(pm)
                t_m0 = time.perf_counter()
                migrate(old, oldopt, pm, opt)
                sync()
                t_migrate_s = maximum(time.perf_counter() - t_m0)
            entry["plan_hash"] = plan["plan_hash"]
            entry["strategy_semantic_hash"] = plan["strategy_semantic_hash"]
            entry["pred_total_ms"] = plan["pred_total_ms"]
            entry["pred_compute_ms"] = plan["pred_compute_ms"]
            entry["pred_comm_ms"] = plan["pred_comm_ms"]
            entry["T_autoparallel_compile_s"] = t_build_plan_apply
            entry["T_migrate_s"] = t_migrate_s
            old = oldopt = None

            if compiled_mode:
                fn = torch.compile(
                    pm,
                    backend=autoparallel_backend(
                        enable_ac=False, ac_stage_size_in_GiB="auto", overlap_scheduling=overlap_scheduling
                    ),
                )
            else:
                fn = pm

            gc.collect()
            torch.cuda.empty_cache()
            sync()
            t_commit = maximum(time.perf_counter() - t0)
            entry["T_event_to_commit_s"] = t_commit
            entry["T_graph_reconfig_s"] = t_commit

            mres = _measure_phase(fn, opt, cfg, grid, 4, length, warmup=warmup, count=count, start=start_step)
            entry.update(mres)
            entry["T_commit_to_first_correct_step_s"] = entry["T_step0_total_s"]
            entry["T_event_to_first_correct_step_s"] = t_commit + entry["T_step0_total_s"]
            entry["all_step_times_ms"] = [v["seconds"] * 1000 for v in entry["steps"]]
            entry["cache_after"] = cache_stats()
            evidence = cache_delta(entry["cache_before"], entry["cache_after"])
            entry["cache_delta"] = evidence
            entry["graph_break"] = bool(entry["cache_after"]["counters"].get("graph_break"))

            if phase == 3 and compiled_mode:
                data["phase3_cache_hit"] = evidence["cache_hit"]
                data["phase3_cache_evidence"] = evidence
                if phases[0].get("T_inductor_stall_s"):
                    data["stall_reduction_pct"] = 100.0 * (
                        1.0 - entry["T_inductor_stall_s"] / phases[0]["T_inductor_stall_s"]
                    )

            if eager_data is not None and phase <= len(eager_data.get("phases", [])):
                ep = eager_data["phases"][phase - 1]
                all_err = max(abs(a["loss"] - b["loss"]) for a, b in zip(entry["steps"], ep["steps"]))
                steady_err = max(
                    abs(a["loss"] - b["loss"]) for a, b in zip(entry["steps"][warmup:], ep["steps"][warmup:])
                )
                entry["max_loss_error_all_steps_vs_eager"] = maximum(all_err)
                entry["max_loss_error_steady_vs_eager"] = maximum(steady_err)

            if rank == 0:
                log(
                    "PHASE_END",
                    phase,
                    entry["status"],
                    f"commit={t_commit:.3f}s",
                    f"step0={entry['T_step0_total_s']:.3f}s",
                    f"med={entry['median_step_ms']:.2f}ms",
                    f"tps={entry['throughput_tps']:.2f}",
                )
            old, oldopt = pm, opt
        except BaseException as exc:
            entry.update(failure(exc))
            data.update(failure(exc))
            raise

    ref_ckpt = Path(f"/tmp/e8_followup_eager_ref_rank{rank}.pt")
    if not compiled_mode:
        state = {n: p.detach().to_local().cpu().clone() for n, p in old.named_parameters()}
        torch.save(state, ref_ckpt)
        data["saved_ref_ckpt"] = str(ref_ckpt)
    elif ref_ckpt.exists():
        data["final_relative_l2_vs_eager"] = _relative_l2_vs_disk(old, ref_ckpt)

    data["status"] = "PASS"


def _build_with_low_high(cfg, grid, batch: int, length: int, low: float, high: float):
    start = time.perf_counter()
    with torch.device("meta"):
        model = TrainingLoss(cfg)
    ap = AutoParallel(
        model,
        lambda: torch.randint(cfg.vocab_size, (batch, length), device="cuda"),
        grid,
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        cost_model="measured",
        solver="approx",
        repeated_subgraphs=True,
    )
    with ap:
        ap.add_input_constraints([(Shard(0),) + (Replicate(),) * (grid.ndim - 1)])
        ap.add_parameter_memory_constraint(low=low, high=high)
        opt = ap.sharding_optimizer
        engine = ApproximateShardingSolver(opt)
        placement = engine.get_solution(verbose=False)
        chosen = choices(opt)
        if dist.is_initialized() and dist.get_backend() == "nccl":
            from torch._subclasses.fake_tensor import unset_fake_temporarily

            with unset_fake_temporarily():
                selected = [chosen if dist.get_rank() == 0 else None]
                dist.broadcast_object_list(selected, src=0)
            if chosen != selected[0]:
                set_assignment(engine, {opt.node_map[n]: selected[0][n.name] for n in opt.nodes if n.name in selected[0]})
                placement, _ = finalize(engine)
                chosen = choices(opt)
        compute = comm = trans = 0.0
        for v in engine.cost_bearing:
            o = engine.cur_out[v]
            s = opt.strats[opt.nodes[v]].strategies[o]
            mult = engine.node_mult[v]
            compute += mult * engine._compute_cost(v, o) * len(s.redistribute_cost)
            for arg, pred in engine._arg_prod.get(v, {}).items():
                c_us, t_us = engine._edge_cost(v, arg, o, engine.cur_out[pred], pred)
                comm += mult * c_us
                trans += mult * t_us
        ph = hashlib.sha256(json.dumps(list(chosen.items()), separators=(",", ":")).encode()).hexdigest()
        pm = ap.apply_placement(placement)
    info = {
        "plan_hash": ph,
        "pred_total_ms": (compute + comm + trans) / 1000.0,
        "pred_compute_ms": compute / 1000.0,
        "pred_comm_ms": comm / 1000.0,
        "pred_transition_ms": trans / 1000.0,
        "T_autoparallel_compile_s": maximum(time.perf_counter() - start),
    }
    return pm, info


def _run_s4096_diag(cfg, grid, data: dict, ac_stage: str, mem_low: float, mem_high: float, warmup: int = 5, count: int = 20):
    data["autofix_config"] = _enable_autofix_cycles()
    data["ac_stage_size_in_GiB"] = ac_stage
    data["mem_low"] = mem_low
    data["mem_high"] = mem_high

    ac_arg = ac_stage if ac_stage == "auto" else float(ac_stage)
    pm, plan = _build_with_low_high(cfg, grid, 4, 4096, low=mem_low, high=mem_high)
    data.update(plan)
    opt = init(pm, cfg, grid)
    fn = torch.compile(
        pm,
        backend=autoparallel_backend(enable_ac=True, ac_stage_size_in_GiB=ac_arg, overlap_scheduling=True),
    )
    data["cache_before"] = cache_stats()
    mres = _measure_phase(fn, opt, cfg, grid, 4, 4096, warmup=warmup, count=count, start=0)
    data.update(mres)
    data["cache_after"] = cache_stats()
    data["status"] = "PASS"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["dynamic_eager", "dynamic_compiled", "s4096_diag"])
    p.add_argument("--ac-stage", default="auto")
    p.add_argument("--mem-low", type=float, default=0.0)
    p.add_argument("--mem-high", type=float, default=0.25)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--no-overlap", action="store_true")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    out_dir = Path("experiment_results/e8_followup_raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"e8_followup_{a.case}" + (f"_{a.tag}" if a.tag else "")

    rank, grid, cfg = setup((2, 2))
    data = {
        "case": a.case,
        "tag": a.tag,
        "status": "RUNNING",
        "started_at": stamp(),
        "cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        if a.case == "dynamic_eager":
            _run_dynamic(False, cfg, grid, data, out_dir, warmup=a.warmup, count=a.count)
        elif a.case == "dynamic_compiled":
            _run_dynamic(
                True,
                cfg,
                grid,
                data,
                out_dir,
                warmup=a.warmup,
                count=a.count,
                overlap_scheduling=not a.no_overlap,
            )
        elif a.case == "s4096_diag":
            _run_s4096_diag(cfg, grid, data, a.ac_stage, a.mem_low, a.mem_high, warmup=a.warmup, count=a.count)
    except BaseException as exc:
        data.update(failure(exc))
        traceback.print_exc()
    finally:
        data["finished_at"] = stamp()
        save(out_dir / f"{key}_rank{rank}.json", data)
        if rank == 0:
            save(out_dir / f"{key}.json", data)
            log("RESULT", key, data["status"])
        if data["status"] in ("FAIL", "OOM"):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
