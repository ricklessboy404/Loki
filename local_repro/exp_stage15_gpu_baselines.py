"""Stage 1.5 Remote GPU Strong-Baseline & E4 Re-Verification Harness (4 x RTX 3090, b374f7f).

Runs on sz-s.suanjiayun.com:2020 inside /root/sj-tmp/sepia-20261129.
Never modifies frozen baseline files (loki_*.py, upstream/, E0-E8, etc.).

Trajectory for dynamic baselines:
  Phase 0: S=1024 (5 warmup + 20 measured = 25 steps)
  Phase 1: S=2048 (5 warmup + 20 measured = 25 steps)
  Phase 2: S=1024 (5 warmup + 20 measured = 25 steps)
Seeds: 20261126 (weights), 53000 + step (tokens via local_tokens).
"""
from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
import os
import pickle
import resource
import statistics
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

WORK = Path("/root/sj-tmp/sepia-20261129")
if str(WORK / "upstream") not in sys.path:
    sys.path[:0] = [str(WORK / "upstream"), str(WORK)]
os.chdir(WORK)

from autoparallel.approximate_sharding import ApproximateShardingSolver
from controlled import assignment, set_assignment
from loki_common import (
    AutoConfig,
    AutoParallel,
    MixedPrecisionPolicy,
    Replicate,
    SepiaSolver,
    Shard,
    TrainingLoss,
    calibrated_model,
    cold,
    estimate_adaptive_param_budget_high,
    finalize,
    init_device_mesh,
    initialize,
    local_tokens,
    mark_fsdp_all_gather_recomputation,
    migrate,
    templated_apply_placement_common,
)
from loki_apply import skip_redundant_gm_recompile
from loki_handoff_code import bind_code, pack_code, rank_generic_sharding
from torch._functorch._aot_autograd.fx_utils import get_param_nodes
from torch.distributed.tensor import DTensor


def make_optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=1e-4, foreach=True)


def gpu_step(model, adam, config, grid, length, index, epoch, batch=4, useful_length=None):
    torch.cuda.synchronize()
    start = time.monotonic()
    x = local_tokens(config, batch, length, index, grid, "cuda")
    adam.zero_grad(set_to_none=True)
    loss = model(x)
    loss.backward()
    adam.step()
    torch.cuda.synchronize()
    dist.barrier()
    end = time.monotonic()
    return dict(
        start=start - epoch,
        end=end - epoch,
        seconds=end - start,
        loss=float(loss.detach().item()),
        length=length,
        useful_length=useful_length if useful_length is not None else length,
        index=index,
    )


def summarize_steps(steps_list, batch=4, warmup=5):
    measured = steps_list[warmup:] if len(steps_list) > warmup else steps_list
    secs = [s["seconds"] for s in measured]
    med = statistics.median(secs)
    mean = statistics.mean(secs)
    p90 = sorted(secs)[max(0, int(0.9 * len(secs)) - 1)]
    useful_toks = batch * measured[0]["useful_length"] if measured else 0
    return {
        "total_steps": len(steps_list),
        "warmup_steps": min(warmup, len(steps_list)),
        "measured_steps": len(measured),
        "step0_s": steps_list[0]["seconds"] if steps_list else None,
        "mean_step_s": mean,
        "median_step_s": med,
        "p90_step_s": p90,
        "min_step_s": min(secs),
        "max_step_s": max(secs),
        "goodput_tokens_per_s": useful_toks / mean if mean > 0 else 0.0,
        "median_goodput_tps": useful_toks / med if med > 0 else 0.0,
        "first_loss": steps_list[0]["loss"] if steps_list else None,
        "last_loss": steps_list[-1]["loss"] if steps_list else None,
        "all_finite": all(torch.isfinite(torch.tensor(s["loss"])).item() for s in steps_list),
        "step_times_s": [s["seconds"] for s in steps_list],
    }


def _extract_choices_by_name(opt_new, eng_new=None):
    if eng_new is not None:
        return {
            n.name: eng_new.cur_out[opt_new.node_map[n]]
            for n in opt_new.strats
            if n.op != "output" and opt_new.node_map[n] in eng_new.cur_out
        }
    return {
        n.name: opt_new.strats[n].strategies.index(v)
        for n, v in opt_new._extract_and_validate_solution().items()
    }


def publish_loki_route2(cache, mesh, target_L, old_assign_by_name, pin_params=False):
    t_start = time.perf_counter()
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    make_in = lambda L: (lambda: torch.randint(config.vocab_size, (4, L), device="cuda"))

    with torch.device("meta"):
        m_new = TrainingLoss(config)
    ap_new = AutoParallel(
        m_new, make_in(target_L), mesh, mp,
        cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    cache.materialize_concrete_graph_from_symbolic(ap_new)
    with ap_new.fake_mode, mesh:
        opt_new, _ = cache.fast_build_sharding_optimizer(ap_new.gm, mesh, True)
        ap_new.sharding_optimizer = opt_new
        ap_new.input_constraints = None
        ap_new.output_constraints = None
        ap_new.active = True
        t_trace = time.perf_counter() - t_start

        t_p0 = time.perf_counter()
        ap_new.add_input_constraints([(Shard(0), Replicate())])
        budget_info = estimate_adaptive_param_budget_high(opt_new)
        rec_high = min(0.25, budget_info["recommended_high"]) if target_L == 2048 else budget_info["recommended_high"]
        ap_new.add_parameter_memory_constraint(high=rec_high)
        old_map = {
            opt_new.node_map[n]: old_assign_by_name[n.name]
            for n in opt_new.nodes
            if n.name in old_assign_by_name
            and n.op != "output"
            and old_assign_by_name[n.name] < len(opt_new.strats[n].strategies)
        }
        if pin_params and old_assign_by_name:
            for pnode in get_param_nodes(opt_new.graph):
                if pnode.name in old_assign_by_name and pnode in opt_new.node_map:
                    old_o = old_assign_by_name[pnode.name]
                    if old_o < len(opt_new.strats[pnode].strategies):
                        old_pl = opt_new.strats[pnode].strategies[old_o].output_specs.placements
                        opt_new.add_node_constraint(pnode, old_pl, constraint_name="pinned_param")
        eng_new = SepiaSolver(
            opt_new,
            old_assign=old_map,
            enable_coarsening=True,
            enable_fast_cost=True,
            amortize_steps=30,
            byte_freeze_threshold=0.0,
            bp_patience=35,
        )
        eng_new.get_solution(verbose=False)
        sp_new, obj_us = finalize(eng_new)
        choices = {
            n.name: opt_new.strats[n].strategies.index(v)
            for n, v in opt_new._extract_and_validate_solution().items()
        }
        t_plan = time.perf_counter() - t_p0

        t_a0 = time.perf_counter()
        with rank_generic_sharding(mesh):
            sharded_params, sharded_buffers = templated_apply_placement_common(ap_new, sp_new)
            mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)
            pkg = pack_code(ap_new.joint_with_descriptors, sharded_params, sharded_buffers, mesh)
        t_apply = time.perf_counter() - t_a0

    return choices, (t_trace, t_plan, t_apply), pkg, float(obj_us)


def publish_full_recompile(mesh, target_L):
    t_start = time.perf_counter()
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    make_in = lambda L: (lambda: torch.randint(config.vocab_size, (4, L), device="cuda"))

    with torch.device("meta"):
        m_new = TrainingLoss(config)
    ap_new = AutoParallel(
        m_new, make_in(target_L), mesh, mp,
        cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap_new:
        t_trace = time.perf_counter() - t_start
        t_p0 = time.perf_counter()
        ap_new.add_input_constraints([(Shard(0), Replicate())])
        ap_new.add_parameter_memory_constraint(high=0.25)
        eng_new = ApproximateShardingSolver(ap_new.sharding_optimizer, candidate_limit=None)
        eng_new.get_solution(verbose=False)
        sp_new, obj_us = finalize(eng_new)
        choices = {
            n.name: ap_new.sharding_optimizer.strats[n].strategies.index(v)
            for n, v in ap_new.sharding_optimizer._extract_and_validate_solution().items()
        }
        t_plan = time.perf_counter() - t_p0

        t_a0 = time.perf_counter()
        with rank_generic_sharding(mesh):
            sharded_params, sharded_buffers = ap_new._apply_placement_common(sp_new)
            mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)
            pkg = pack_code(ap_new.joint_with_descriptors, sharded_params, sharded_buffers, mesh)
        t_apply = time.perf_counter() - t_a0

    return choices, (t_trace, t_plan, t_apply), pkg, float(obj_us)


def sidecar_worker(pipe, cores, planner_kind):
    try:
        os.sched_setaffinity(0, cores)
        os.nice(10)
        torch.set_num_threads(min(4, len(cores)))
        from torch.testing._internal.distributed.fake_pg import FakeStore
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
        calibrated_model(4)
        cache = None
        if planner_kind in ("loki_route2", "pinned"):
            cache, _, _ = cold(grid)
        pipe.send(("ready", os.getpid()))
        while True:
            req = pipe.recv()
            if req is None:
                break
            length, old = req
            start = time.monotonic()
            if planner_kind == "loki_route2":
                indices, parts, pkg, obj_us = publish_loki_route2(cache, grid, length, old, pin_params=False)
            elif planner_kind == "pinned":
                indices, parts, pkg, obj_us = publish_loki_route2(cache, grid, length, old, pin_params=True)
            elif planner_kind == "async_full":
                indices, parts, pkg, obj_us = publish_full_recompile(grid, length)
            else:
                raise ValueError(planner_kind)
            end = time.monotonic()
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            pipe.send(("ok", (indices, parts, start, end, rss, pkg, obj_us)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def _init_dist_affinity(isolate_cores=True):
    local_rank = int(os.environ["LOCAL_RANK"])
    cores = sorted(os.sched_getaffinity(0))
    reserved = cores[-4:] if len(cores) > 4 else cores[-2:]
    if isolate_cores:
        os.sched_setaffinity(0, set(cores) - set(reserved))
    torch.set_num_threads(4)
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15), device_id=torch.device("cuda", local_rank))
    return local_rank, cores, reserved


def _build_initial_2d(grid, config, target_L=1024, use_loki=True):
    if use_loki:
        cache, model, old = cold(grid)
        return cache, model, old, 0.0
    t0 = time.perf_counter()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    with torch.device("meta"):
        m = TrainingLoss(config)
    ap = AutoParallel(
        m, lambda: torch.randint(config.vocab_size, (4, target_L), device="cuda"),
        grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap:
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)
        eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
        eng.get_solution(verbose=False)
        sp, _ = finalize(eng)
        old = {
            n.name: ap.sharding_optimizer.strats[n].strategies.index(v)
            for n, v in ap.sharding_optimizer._extract_and_validate_solution().items()
        }
        pm = ap.apply_placement(sp)
    return None, pm, old, time.perf_counter() - t0


def run_sidecar_trajectory(case_name, wait_at_switch=False, hotspa_k2=False):
    rank, cores, reserved = _init_dist_affinity(isolate_cores=True)
    planner_kind = {
        "loki_route2": "loki_route2",
        "loki_route2_lt0": "loki_route2",
        "async_full_recompile": "async_full",
        "hotspa_cache_k2": "async_full",
        "pinned": "pinned",
    }[case_name]

    pipe = proc = None
    if rank == 0:
        ctx = multiprocessing.get_context("spawn")
        pipe, child = ctx.Pipe()
        proc = ctx.Process(target=sidecar_worker, args=(child, reserved, planner_kind))
        proc.daemon = True
        proc.start()
        child.close()

    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)

    t_cold0 = time.perf_counter()
    cache, model, old, cold_s = _build_initial_2d(
        grid, config, target_L=1024, use_loki=(planner_kind in ("loki_route2", "pinned"))
    )
    if planner_kind in ("loki_route2", "pinned"):
        cold_s = time.perf_counter() - t_cold0

    # For HotSPa k=2, pre-populate rank0 pkg cache with initial S=1024 code pkg
    cpu_pkg_cache = {}
    if hotspa_k2 and rank == 0:
        _, _, pkg_1024, _ = publish_full_recompile(grid, 1024)
        cpu_pkg_cache[1024] = pkg_1024

    model.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(model, TrainingLoss(config), grid, "cuda")
    adam = make_optimizer(model)

    if pipe:
        tag, data = pipe.recv()
        if tag != "ready":
            raise RuntimeError(data)
    dist.barrier()

    epoch = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    # Phase 0: S=1024 (25 steps)
    p0_steps = [gpu_step(model, adam, config, grid, 1024, i, epoch) for i in range(25)]
    p0_clean = statistics.mean(s["seconds"] for s in p0_steps[5:])
    p0_peak = torch.cuda.max_memory_allocated()

    phases = []
    length = 1024
    for phase_idx, target in enumerate([2048, 1024], start=1):
        torch.cuda.reset_peak_memory_stats()
        clean_src = p0_clean if length == 1024 else statistics.mean(s["seconds"] for s in phases[-1]["post"][5:])

        cache_hit = bool(hotspa_k2 and target in cpu_pkg_cache)
        during = []
        t_event = time.monotonic()

        if cache_hit:
            # Immediate hit on cached compiled graph -> no Sidecar compile wait!
            if rank == 0:
                pkg = cpu_pkg_cache[target]
                meta = [(old, (0.0, 0.0, 0.0), t_event, t_event, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, pkg, None)]
            else:
                meta = [None]
        else:
            if rank == 0:
                pipe.send((target, old))
            if wait_at_switch:
                # True lead_time=0: GPU pauses immediately at T_event until Sidecar finishes
                while True:
                    ready = pipe.poll() if pipe else True
                    flag = torch.tensor(int(ready), device="cuda")
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    if flag.item():
                        break
                    time.sleep(0.05)
            else:
                # Overlapping steps while Sidecar runs concurrently (measures during slowdown + lead_time dynamics)
                while True:
                    idx = (p0_steps[-1]["index"] + 1) if not phases else (phases[-1]["post"][-1]["index"] + 1)
                    idx = idx + len(during)
                    row = gpu_step(model, adam, config, grid, length, idx, epoch)
                    during.append(row)
                    ready = pipe.poll() if pipe else True
                    flag = torch.tensor(int(ready), device="cuda")
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    if flag.item():
                        break
            meta = [None]
            if pipe:
                tag, msg = pipe.recv()
                if tag != "ok":
                    raise RuntimeError(msg)
                meta[0] = msg

        pause_start = time.monotonic()
        dist.barrier()
        cast_start = time.monotonic()
        dist.broadcast_object_list(meta, src=0)
        cast_end = time.monotonic()
        indices, parts, beg, end, sidecar_rss, pkg, obj_us = meta[0]
        if hotspa_k2 and rank == 0 and target not in cpu_pkg_cache:
            cpu_pkg_cache[target] = pkg
        ser_bytes = len(pickle.dumps(pkg)) if pkg is not None else 0

        res_start = time.monotonic()
        new = bind_code(pkg, config, grid)
        res_end = time.monotonic()

        mig_start = time.monotonic()
        new.to_empty(device="cuda")
        next_adam = make_optimizer(new)
        mig_info = migrate(model, adam, new, next_adam)
        torch.cuda.synchronize()
        mig_end = time.monotonic()
        dist.barrier()
        finish = time.monotonic()

        del model, adam
        torch.cuda.empty_cache()
        model, adam, old, length = new, next_adam, indices, target

        post = [gpu_step(model, adam, config, grid, target, i, epoch) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()

        inside = [v["seconds"] for v in during if v["start"] + epoch < end and v["end"] + epoch > beg]
        during_avg = statistics.mean(inside) if inside else None
        phases.append({
            "phase_idx": phase_idx,
            "source": 1024 if target == 2048 else 2048,
            "target": target,
            "cache_hit": cache_hit,
            "wait_at_switch": wait_at_switch,
            "T_event_rel": t_event - epoch,
            "bg_s": end - beg,
            "bg_parts": list(parts),
            "T_commit_rel": finish - epoch,
            "pause_s": finish - pause_start,
            "bcast_s": cast_end - cast_start,
            "residual_bind_s": res_end - res_start,
            "migrate_s": mig_end - mig_start,
            "serialized_bytes": ser_bytes,
            "objective_us": obj_us,
            "mig_info": mig_info,
            "clean_src_s": clean_src,
            "during_steps_count": len(during),
            "during_avg_s": during_avg,
            "during_slowdown_pct": (100.0 * (during_avg / clean_src - 1.0)) if during_avg else 0.0,
            "post_summary": summarize_steps(post, batch=4, warmup=5),
            "post": post,
            "sidecar_peak_rss_kib": sidecar_rss,
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_gpu_bytes": peak_bytes,
        })

    if pipe:
        pipe.send(None)
        proc.join(timeout=10)

    out = {
        "case": case_name,
        "world_size": 4,
        "mesh": [2, 2],
        "cores_total": len(cores),
        "cores_sidecar": reserved,
        "cold_init_s": cold_s,
        "phase0_1024": {
            "summary": summarize_steps(p0_steps, batch=4, warmup=5),
            "peak_gpu_bytes": p0_peak,
        },
        "phases": phases,
        "rank": rank,
        "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    dist.destroy_process_group()
    return rank, out


def run_fsdp2_1d():
    rank, cores, _ = _init_dist_affinity(isolate_cores=False)
    from torch.distributed.fsdp import fully_shard

    grid = init_device_mesh("cuda", (4,), mesh_dim_names=("dp",))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    t0 = time.perf_counter()
    torch.manual_seed(20261126)
    model = TrainingLoss(config).to(device="cuda", dtype=torch.bfloat16)
    for layer in model.model.model.layers:
        fully_shard(layer, mesh=grid, mp_policy=mp)
    fully_shard(model, mesh=grid, mp_policy=mp)
    adam = make_optimizer(model)
    torch.cuda.synchronize()
    dist.barrier()
    t_init = time.perf_counter() - t0

    epoch = time.monotonic()
    phases_out = []
    for pidx, L in enumerate([1024, 2048, 1024]):
        torch.cuda.reset_peak_memory_stats()
        steps = [gpu_step(model, adam, config, grid, L, i, epoch) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()
        phases_out.append({
            "phase_idx": pidx,
            "target": L,
            "T_event_to_commit_s": 0.0,
            "pause_s": 0.0,
            "summary": summarize_steps(steps, batch=4, warmup=5),
            "peak_gpu_bytes": peak_bytes,
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })

    dist.destroy_process_group()
    return rank, {
        "case": "fsdp2_1d",
        "mesh": [4],
        "cold_init_s": t_init,
        "phases": phases_out,
        "rank": rank,
        "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def run_ap_1d_static():
    rank, _, _ = _init_dist_affinity(isolate_cores=False)
    grid = init_device_mesh("cuda", (4,), mesh_dim_names=("dp",))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    calibrated_model(4)

    res = {}
    for L in (1024, 2048):
        t0 = time.perf_counter()
        with torch.device("meta"):
            m = TrainingLoss(config)
        ap = AutoParallel(
            m, lambda L=L: torch.randint(config.vocab_size, (4, L), device="cuda"),
            grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
        )
        with ap:
            t_tr = time.perf_counter() - t0
            tp0 = time.perf_counter()
            ap.add_input_constraints([(Shard(0),)])
            ap.add_parameter_memory_constraint(high=0.25)
            eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
            eng.get_solution(verbose=False)
            sp, obj_us = finalize(eng)
            t_pl = time.perf_counter() - tp0
            ta0 = time.perf_counter()
            pm = ap.apply_placement(sp)
            t_ap = time.perf_counter() - ta0
        pm.to_empty(device="cuda")
        torch.manual_seed(20261126)
        initialize(pm, TrainingLoss(config), grid, "cuda")
        adam = make_optimizer(pm)
        torch.cuda.reset_peak_memory_stats()
        epoch = time.monotonic()
        steps = [gpu_step(pm, adam, config, grid, L, i, epoch) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()
        res[f"L{L}"] = {
            "T_trace_s": t_tr, "T_plan_s": t_pl, "T_apply_s": t_ap,
            "T_compile_total_s": t_tr + t_pl + t_ap,
            "objective_us": float(obj_us),
            "summary": summarize_steps(steps, batch=4, warmup=5),
            "peak_gpu_bytes": peak_bytes,
        }
        del pm, adam, ap
        torch.cuda.empty_cache()

    dist.destroy_process_group()
    return rank, {"case": "ap_1d_static", "mesh": [4], "lengths": res, "rank": rank}


def run_static_2048pad():
    rank, _, _ = _init_dist_affinity(isolate_cores=False)
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)

    _, pm, _, cold_s = _build_initial_2d(grid, config, target_L=2048, use_loki=False)
    pm.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm, TrainingLoss(config), grid, "cuda")
    adam = make_optimizer(pm)
    epoch = time.monotonic()

    phases_out = []
    for pidx, useful_L in enumerate([1024, 2048, 1024]):
        torch.cuda.reset_peak_memory_stats()
        steps = [gpu_step(pm, adam, config, grid, 2048, i, epoch, useful_length=useful_L) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()
        phases_out.append({
            "phase_idx": pidx,
            "target": useful_L,
            "executed_seq_len": 2048,
            "T_event_to_commit_s": 0.0,
            "pause_s": 0.0,
            "summary": summarize_steps(steps, batch=4, warmup=5),
            "peak_gpu_bytes": peak_bytes,
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })

    dist.destroy_process_group()
    return rank, {
        "case": "static_2048pad",
        "mesh": [2, 2],
        "cold_init_s": cold_s,
        "phases": phases_out,
        "rank": rank,
    }


def _build_native_from_choices(grid, config, target_L, old_choices=None, solve=True):
    t0 = time.perf_counter()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    with torch.device("meta"):
        m = TrainingLoss(config)
    ap = AutoParallel(
        m, lambda: torch.randint(config.vocab_size, (4, target_L), device="cuda"),
        grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap:
        t_tr = time.perf_counter() - t0
        tp0 = time.perf_counter()
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)
        opt = ap.sharding_optimizer
        if solve:
            eng = ApproximateShardingSolver(opt, candidate_limit=None)
            eng.get_solution(verbose=False)
            sp, obj_us = finalize(eng)
            choices = {n.name: opt.strats[n].strategies.index(v) for n, v in opt._extract_and_validate_solution().items()}
        else:
            eng = ApproximateShardingSolver(opt, candidate_limit=None)
            assign_map = {opt.node_map[n]: old_choices[n.name] for n in opt.nodes if n.name in old_choices and n.op != "output"}
            set_assignment(eng, assign_map)
            sp, obj_us = finalize(eng)
            choices = old_choices
        t_pl = time.perf_counter() - tp0
        ta0 = time.perf_counter()
        pm = ap.apply_placement(sp)
        t_ap = time.perf_counter() - ta0
    return pm, choices, (t_tr, t_pl, t_ap), float(obj_us)


def run_unreconfigured_replay():
    rank, _, _ = _init_dist_affinity(isolate_cores=False)
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)

    pm, old_choices, parts0, _ = _build_native_from_choices(grid, config, 1024, solve=True)
    pm.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm, TrainingLoss(config), grid, "cuda")
    adam = make_optimizer(pm)
    epoch = time.monotonic()

    # Probe raw 0-apply replay failure on (4, 2048)
    raw_replay_err = None
    try:
        x_bad = local_tokens(config, 4, 2048, 0, grid, "cuda")
        _ = pm(x_bad)
    except Exception as e:
        raw_replay_err = f"{type(e).__name__}: {str(e)[:200]}"

    torch.cuda.reset_peak_memory_stats()
    p0_steps = [gpu_step(pm, adam, config, grid, 1024, i, epoch) for i in range(25)]
    p0_peak = torch.cuda.max_memory_allocated()

    phases = []
    for pidx, target in enumerate([2048, 1024], start=1):
        torch.cuda.reset_peak_memory_stats()
        t_sw0 = time.monotonic()
        pm_new, _, parts, obj_us = _build_native_from_choices(grid, config, target, old_choices=old_choices, solve=False)
        t_mig0 = time.monotonic()
        pm_new.to_empty(device="cuda")
        adam_new = make_optimizer(pm_new)
        mig_info = migrate(pm, adam, pm_new, adam_new)
        torch.cuda.synchronize()
        dist.barrier()
        t_sw1 = time.monotonic()
        del pm, adam
        torch.cuda.empty_cache()
        pm, adam = pm_new, adam_new
        post = [gpu_step(pm, adam, config, grid, target, i, epoch) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()
        phases.append({
            "phase_idx": pidx,
            "target": target,
            "T_trace_s": parts[0],
            "T_plan_s": parts[1],
            "T_apply_s": parts[2],
            "T_migrate_s": t_sw1 - t_mig0,
            "pause_s": t_sw1 - t_sw0,
            "objective_us": obj_us,
            "mig_info": mig_info,
            "post_summary": summarize_steps(post, batch=4, warmup=5),
            "post": post,
            "peak_gpu_bytes": peak_bytes,
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })

    dist.destroy_process_group()
    return rank, {
        "case": "unreconfigured_replay",
        "raw_zero_apply_replay_error": raw_replay_err,
        "phase0_1024": {"summary": summarize_steps(p0_steps, batch=4, warmup=5), "peak_gpu_bytes": p0_peak},
        "phases": phases,
        "rank": rank,
    }


def _save_checkpoint_disk(model, adam, path: Path):
    params = {n: p.detach().to_local().cpu() for n, p in model.named_parameters()}
    param_pls = {n: (p.placements if isinstance(p, DTensor) else None) for n, p in model.named_parameters()}
    opt_state = {}
    for n, p in model.named_parameters():
        st = adam.state.get(p, {})
        opt_state[n] = {
            k: (v.detach().to_local().cpu() if isinstance(v, DTensor) else (v.detach().cpu() if isinstance(v, torch.Tensor) else v))
            for k, v in st.items()
        }
    bufs = {n: b.detach().to_local().cpu() for n, b in model.named_buffers()}
    with open(path, "wb") as f:
        torch.save({"params": params, "param_pls": param_pls, "opt_state": opt_state, "bufs": bufs}, f)
        f.flush()
        os.fsync(f.fileno())
    return path.stat().st_size


@torch.no_grad()
def _load_checkpoint_disk(path: Path, new_model, new_adam, grid):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for n, q in new_model.named_parameters():
        loc = ckpt["params"][n].to("cuda")
        old_pl = ckpt["param_pls"][n]
        if isinstance(q, DTensor) and old_pl is not None and old_pl != q.placements:
            dt = DTensor.from_local(loc, grid, old_pl, run_check=False).redistribute(placements=q.placements)
            q.copy_(dt)
        elif isinstance(q, DTensor):
            q.to_local().copy_(loc)
        else:
            q.copy_(loc)
        st_saved = ckpt["opt_state"].get(n, {})
        st_new = {}
        for k, v in st_saved.items():
            if k in ("exp_avg", "exp_avg_sq") and isinstance(q, DTensor) and old_pl is not None:
                vt = v.to("cuda")
                if old_pl != q.placements:
                    st_new[k] = DTensor.from_local(vt, grid, old_pl, run_check=False).redistribute(placements=q.placements).clone()
                else:
                    st_new[k] = DTensor.from_local(vt, grid, q.placements, run_check=False).clone()
            elif isinstance(v, torch.Tensor):
                st_new[k] = v.clone()
            else:
                st_new[k] = v
        new_adam.state[q] = st_new
    for n, b in new_model.named_buffers():
        if n in ckpt["bufs"]:
            bt = ckpt["bufs"][n].to("cuda")
            if isinstance(b, DTensor):
                b.to_local().copy_(bt)
            else:
                b.copy_(bt)


def run_checkpoint_restart():
    rank, _, _ = _init_dist_affinity(isolate_cores=False)
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)

    pm, _, parts0, _ = _build_native_from_choices(grid, config, 1024, solve=True)
    pm.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm, TrainingLoss(config), grid, "cuda")
    adam = make_optimizer(pm)
    epoch = time.monotonic()

    torch.cuda.reset_peak_memory_stats()
    p0_steps = [gpu_step(pm, adam, config, grid, 1024, i, epoch) for i in range(25)]
    p0_peak = torch.cuda.max_memory_allocated()

    ckpt_path = Path(f"/tmp/ckpt_s15_rank{rank}.pt")
    phases = []
    for pidx, target in enumerate([2048, 1024], start=1):
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        t0 = time.monotonic()
        ckpt_bytes = _save_checkpoint_disk(pm, adam, ckpt_path)
        dist.barrier()
        t_save = time.monotonic() - t0

        del pm, adam
        torch.cuda.empty_cache()

        t_b0 = time.monotonic()
        pm_new, _, parts, obj_us = _build_native_from_choices(grid, config, target, solve=True)
        t_build = time.monotonic() - t_b0

        t_l0 = time.monotonic()
        pm_new.to_empty(device="cuda")
        adam_new = make_optimizer(pm_new)
        _load_checkpoint_disk(ckpt_path, pm_new, adam_new, grid)
        torch.cuda.synchronize()
        dist.barrier()
        t_load = time.monotonic() - t_l0
        t_tot = time.monotonic() - t0

        pm, adam = pm_new, adam_new
        post = [gpu_step(pm, adam, config, grid, target, i, epoch) for i in range(25)]
        peak_bytes = torch.cuda.max_memory_allocated()
        phases.append({
            "phase_idx": pidx,
            "target": target,
            "ckpt_save_s": t_save,
            "cold_build_s": t_build,
            "cold_parts": list(parts),
            "ckpt_load_s": t_load,
            "pause_s": t_tot,
            "ckpt_bytes_rank": ckpt_bytes,
            "objective_us": obj_us,
            "post_summary": summarize_steps(post, batch=4, warmup=5),
            "post": post,
            "peak_gpu_bytes": peak_bytes,
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })

    if ckpt_path.exists():
        ckpt_path.unlink()
    dist.destroy_process_group()
    return rank, {
        "case": "checkpoint_restart",
        "phase0_1024": {"summary": summarize_steps(p0_steps, batch=4, warmup=5), "peak_gpu_bytes": p0_peak},
        "phases": phases,
        "rank": rank,
    }


def run_e4_reverify(subcase: str):
    """[CR-7] Re-verify B1-Full Native vs B1-Full LokiApply vs E2a-Coarsen LokiApply at S=2048, high=0.25."""
    rank, _, _ = _init_dist_affinity(isolate_cores=False)
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    calibrated_model(4)

    t0 = time.perf_counter()
    with torch.device("meta"):
        m = TrainingLoss(config)
    ap = AutoParallel(
        m, lambda: torch.randint(config.vocab_size, (4, 2048), device="cuda"),
        grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap:
        t_tr = time.perf_counter() - t0
        tp0 = time.perf_counter()
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)
        opt = ap.sharding_optimizer
        if subcase in ("b1_full_native", "b1_full_loki_apply"):
            eng = ApproximateShardingSolver(opt, candidate_limit=None)
        elif subcase == "e2a_coarsen_loki_apply":
            eng = SepiaSolver(opt, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        else:
            raise ValueError(subcase)
        eng.get_solution(verbose=False)
        sp, obj_us = finalize(eng)
        t_pl = time.perf_counter() - tp0

        ta0 = time.perf_counter()
        if subcase == "b1_full_native":
            pm = ap.apply_placement(sp)
        else:
            sp_p, sp_b = templated_apply_placement_common(ap, sp)
            mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
            fw_fn = functools.partial(ap.compiler_fn, tag_forward=True)
            # Build ParallelModule cleanly via upstream aot_compile_joint_with_descriptors + make_parallel_module
            from autoparallel.api import (
                _check_forward_args,
                aot_compile_joint_with_descriptors,
                flatten_and_convert_inputs_to_local_shapes,
                make_parallel_module,
            )
            from torch._functorch._aot_autograd.fx_utils import get_plain_input_and_grad_nodes
            from torch.export._tree_utils import reorder_kwargs
            with skip_redundant_gm_recompile():
                parallel_model_fn = aot_compile_joint_with_descriptors(
                    ap.joint_with_descriptors, fw_compiler=fw_fn, bw_compiler=ap.compiler_fn
                )
            graph_param_fqns = list(ap.joint_with_descriptors.params_spec)
            graph_buffer_fqns = list(ap.joint_with_descriptors.buffers_spec)
            input_nodes = get_plain_input_and_grad_nodes(ap.gm.graph)
            solved_input_placements = [
                tuple(sp[input_nodes[d][0]].output_specs.placements)
                for d in sorted(input_nodes, key=lambda x: x.idx)
            ]
            expected_inputs, dynamic_dims = flatten_and_convert_inputs_to_local_shapes(
                ap._traced_inputs, solved_input_placements, ap.mesh
            )
            trace_in_spec = torch.utils._pytree.tree_flatten((tuple(ap._traced_inputs.args), ap._traced_inputs.kwargs))[1]
            has_kwargs = bool(ap._traced_inputs.kwargs)
            def forward(self, *args, **kwargs):
                if has_kwargs or kwargs:
                    if kwargs:
                        kwargs = reorder_kwargs(kwargs, trace_in_spec)
                    flat_args, _ = torch.utils._pytree.tree_flatten((args, kwargs))
                else:
                    flat_args, _ = torch.utils._pytree.tree_flatten(args)
                    if len(flat_args) != len(expected_inputs):
                        flat_args, _ = torch.utils._pytree.tree_flatten((args, kwargs))
                _check_forward_args(flat_args, expected_inputs, dynamic_dims)
                params = [self.get_parameter(fqn).to_local() for fqn in graph_param_fqns] + [
                    self.get_buffer(fqn).to_local() for fqn in graph_buffer_fqns
                ]
                out = parallel_model_fn([*params, *flat_args])
                del params
                return out
            pm = make_parallel_module(ap.model, sp_p, sp_b, forward_fn=forward)
        t_ap = time.perf_counter() - ta0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    pm.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm, TrainingLoss(config), grid, "cuda")
    torch.cuda.synchronize()
    param_mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    adam = make_optimizer(pm)
    epoch = time.monotonic()
    steps = [gpu_step(pm, adam, config, grid, 2048, i, epoch) for i in range(25)]
    peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    dist.destroy_process_group()
    return rank, {
        "case": f"e4_reverify_{subcase}",
        "subcase": subcase,
        "seq_len": 2048,
        "batch": 4,
        "high": 0.25,
        "T_trace_s": t_tr,
        "T_plan_s": t_pl,
        "T_apply_s": t_ap,
        "objective_us": float(obj_us),
        "param_mem_gb": param_mem_gb,
        "peak_mem_gb": peak_mem_gb,
        "summary": summarize_steps(steps, batch=4, warmup=5),
        "rank": rank,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=[
        "loki_route2", "loki_route2_lt0", "async_full_recompile", "hotspa_cache_k2",
        "fsdp2_1d", "ap_1d_static", "static_2048pad", "pinned",
        "unreconfigured_replay", "checkpoint_restart", "e4_reverify",
    ])
    p.add_argument("--subcase", default="b1_full_native")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.case in ("loki_route2", "loki_route2_lt0", "async_full_recompile", "hotspa_cache_k2", "pinned"):
        rank, res = run_sidecar_trajectory(
            args.case,
            wait_at_switch=(args.case == "loki_route2_lt0"),
            hotspa_k2=(args.case == "hotspa_cache_k2"),
        )
    elif args.case == "fsdp2_1d":
        rank, res = run_fsdp2_1d()
    elif args.case == "ap_1d_static":
        rank, res = run_ap_1d_static()
    elif args.case == "static_2048pad":
        rank, res = run_static_2048pad()
    elif args.case == "unreconfigured_replay":
        rank, res = run_unreconfigured_replay()
    elif args.case == "checkpoint_restart":
        rank, res = run_checkpoint_restart()
    elif args.case == "e4_reverify":
        rank, res = run_e4_reverify(args.subcase)
    else:
        raise ValueError(args.case)

    res["repeat"] = args.repeat
    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"SAVED_BASELINE_JSON:{out_p}", flush=True)


if __name__ == "__main__":
    main()
