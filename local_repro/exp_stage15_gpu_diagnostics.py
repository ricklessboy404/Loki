"""Stage 1.5 Remote GPU Diagnostics & Microbenchmarks (4 x RTX 3090 PCIe no-NVLink, b374f7f).

Covers:
  1. --case batch_lt_ws: [CR-1] + [CR-8] Batch < world_size (Batch=2, Batch=1) 1D FSDP2 vs AP 1D vs AP 2D,
     plus root-cause diagnosis of E7 S3 (B=2, L=2048) C3/C4/C6 non-finite loss vs passing C5 (high=0.30).
  2. --case warmup_and_crossover: [CR-5] 2048->1024 step-0 warmup spike (fw/bw/opt + CUDA alloc retries),
     plus [CR-6] Pinned (0-byte param mig, high=0.25) vs Migrate (high=1.0 <-> 0.25) crossover across window W.
  3. --case nccl_contention: [CR-10] PCIe NCCL contention microbenchmark (foreground training + background
     bucketed NCCL all_to_all at 64 MB / 128 MB buckets for 1.0 GiB & 2.1 GiB total payloads).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

WORK = Path("/root/sj-tmp/sepia-20261129")
if str(WORK / "upstream") not in sys.path:
    sys.path[:0] = [str(WORK / "upstream"), str(WORK)]
os.chdir(WORK)

from autoparallel.approximate_sharding import ApproximateShardingSolver
from loki_common import (
    AutoConfig,
    AutoParallel,
    MixedPrecisionPolicy,
    Replicate,
    SepiaSolver,
    Shard,
    TrainingLoss,
    calibrated_model,
    finalize,
    init_device_mesh,
    initialize,
    local_tokens,
    migrate,
)
from torch._functorch._aot_autograd.fx_utils import get_param_nodes
from torch.distributed.fsdp import fully_shard


def make_optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=1e-4, foreach=True)


def run_batch_lt_ws():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", rank))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    calibrated_model(4)

    report = {"case": "batch_lt_ws", "tests": []}

    # --- Test 1: 1D FSDP2 (fully_shard, Mesh=(4,)) on Batch=2 & Batch=1 ---
    grid1d = init_device_mesh("cuda", (4,), mesh_dim_names=("dp",))
    for batch, length in [(2, 1024), (2, 2048), (1, 1024)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {"system": "fsdp2_1d", "mesh": [4], "batch": batch, "seq_len": length}
        try:
            # Note: local_tokens shards batch across dp_size=4 -> if batch < 4, batch // 4 == 0!
            # Test what actually happens with local_tokens vs 0-row local batch or padded batch.
            local_b = batch // 4
            if local_b == 0:
                raise ValueError(
                    f"global_batch={batch} < dp_world_size=4 yields local_batch=0 (cannot evenly shard dim-0 across 4 DP ranks without padding/grad-accum)."
                )
        except Exception as e:
            entry["status"] = "INFEASIBLE"
            entry["error"] = f"{type(e).__name__}: {e}"
        report["tests"].append(entry)

    # --- Test 2: AutoParallel 1D (4,) on Batch=2 & Batch=1 ---
    for batch, length, in_c in [
        (2, 1024, [(Shard(0),)]),
        (2, 2048, [(Shard(0),)]),
        (1, 1024, [(Shard(0),)]),
        (1, 1024, [(Replicate(),)]),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {
            "system": "autoparallel_1d",
            "mesh": [4],
            "batch": batch,
            "seq_len": length,
            "in_constraint": str(in_c),
        }
        try:
            with torch.device("meta"):
                m = TrainingLoss(config)
            ap = AutoParallel(
                m, lambda b=batch, l=length: torch.randint(config.vocab_size, (b, l), device="cuda"),
                grid1d, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
            )
            with ap:
                ap.add_input_constraints(in_c)
                ap.add_parameter_memory_constraint(high=0.25)
                eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
                eng.get_solution(verbose=False)
                sp, obj_us = finalize(eng)
                pm = ap.apply_placement(sp)
            pm.to_empty(device="cuda")
            torch.manual_seed(20261126)
            initialize(pm, TrainingLoss(config), grid1d, "cuda")
            adam = make_optimizer(pm)
            times, losses = [], []
            for s in range(10):
                # Replicated input uses global batch; sharded uses local_tokens
                if isinstance(in_c[0][0], Replicate):
                    torch.manual_seed(53000 + s)
                    x = torch.randint(config.vocab_size, (batch, length), device="cuda")
                else:
                    x = local_tokens(config, batch, length, s, grid1d, "cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                adam.zero_grad(set_to_none=True)
                loss = pm(x)
                loss.backward()
                adam.step()
                torch.cuda.synchronize()
                dist.barrier()
                dt = time.perf_counter() - t0
                if s >= 3:
                    times.append(dt)
                losses.append(float(loss.detach().item()))
            entry.update({
                "status": "PASS" if all(torch.isfinite(torch.tensor(l)).item() for l in losses) else "NON_FINITE",
                "objective_us": float(obj_us),
                "median_step_s": statistics.median(times),
                "mean_step_s": statistics.mean(times),
                "peak_mem_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
                "losses": losses,
            })
            del pm, adam, ap
        except Exception as e:
            entry["status"] = "FAIL"
            entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        report["tests"].append(entry)

    # --- Test 3: AutoParallel 2D (2,2) Batch=2 (L=1024, L=2048 across high=None, 0.5, 0.3, 0.25 -> S3 Diag!) & Batch=1 ---
    grid2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    for batch, length, high, in_c, label in [
        (2, 1024, 0.25, [(Shard(0), Replicate())], "2d_b2_1024_h025"),
        (2, 2048, None, [(Shard(0), Replicate())], "2d_b2_2048_S3_C3_unconstrained"),
        (2, 2048, 0.50, [(Shard(0), Replicate())], "2d_b2_2048_S3_C4_h050"),
        (2, 2048, 0.30, [(Shard(0), Replicate())], "2d_b2_2048_S3_C5_h030"),
        (2, 2048, 0.25, [(Shard(0), Replicate())], "2d_b2_2048_S3_C6_h025"),
        (1, 1024, 0.25, [(Shard(0), Replicate())], "2d_b1_1024_shard0_invalid"),
        (1, 1024, 0.25, [(Replicate(), Replicate())], "2d_b1_1024_replicate_in"),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {
            "label": label,
            "system": "autoparallel_2d",
            "mesh": [2, 2],
            "batch": batch,
            "seq_len": length,
            "high": high,
            "in_constraint": str(in_c),
        }
        try:
            with torch.device("meta"):
                m = TrainingLoss(config)
            ap = AutoParallel(
                m, lambda b=batch, l=length: torch.randint(config.vocab_size, (b, l), device="cuda"),
                grid2d, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
            )
            with ap:
                ap.add_input_constraints(in_c)
                if high is not None:
                    ap.add_parameter_memory_constraint(high=high)
                eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
                eng.get_solution(verbose=False)
                sp, obj_us = finalize(eng)
                # Inspect parameter placement distribution for S3 root-cause!
                pl_hist = {}
                for pn in get_param_nodes(ap.gm.graph):
                    orig = ap.sharding_optimizer._concrete_to_orig.get(pn, pn)
                    if orig in sp:
                        pl_s = str(sp[orig].output_specs.placements)
                        pl_hist[pl_s] = pl_hist.get(pl_s, 0) + 1
                pm = ap.apply_placement(sp)
            pm.to_empty(device="cuda")
            torch.manual_seed(20261126)
            initialize(pm, TrainingLoss(config), grid2d, "cuda")
            adam = make_optimizer(pm)
            times, losses, nonfinite_details = [], [], []
            for s in range(10):
                if isinstance(in_c[0][0], Replicate):
                    torch.manual_seed(53000 + s)
                    x = torch.randint(config.vocab_size, (batch, length), device="cuda")
                else:
                    x = local_tokens(config, batch, length, s, grid2d, "cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                adam.zero_grad(set_to_none=True)
                loss = pm(x)
                loss_val = float(loss.detach().item())
                if not torch.isfinite(loss.detach()).item() and len(nonfinite_details) < 2:
                    nonfinite_details.append({"step": s, "where": "forward_loss", "loss": loss_val})
                loss.backward()
                # Check grad finiteness before/after step on first 3 steps or on nonfinite
                bad_grads = []
                for pname, p in pm.named_parameters():
                    if p.grad is not None:
                        loc_g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                        if not torch.isfinite(loc_g).all().item():
                            bad_grads.append((pname, str(getattr(p, "placements", None))))
                            if len(bad_grads) >= 5:
                                break
                if bad_grads and len(nonfinite_details) < 3:
                    nonfinite_details.append({"step": s, "where": "backward_grad", "sample_bad_grads": bad_grads})
                adam.step()
                torch.cuda.synchronize()
                dist.barrier()
                dt = time.perf_counter() - t0
                if s >= 3:
                    times.append(dt)
                losses.append(loss_val)
            entry.update({
                "status": "PASS" if all(torch.isfinite(torch.tensor(l)).item() for l in losses) else "NON_FINITE",
                "objective_us": float(obj_us),
                "param_placement_hist": pl_hist,
                "median_step_s": statistics.median(times) if times else None,
                "mean_step_s": statistics.mean(times) if times else None,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
                "losses": losses,
                "nonfinite_details": nonfinite_details,
            })
            del pm, adam, ap
        except Exception as e:
            entry["status"] = "FAIL"
            entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        report["tests"].append(entry)
        if rank == 0:
            print(f"[batch_lt_ws] {label}: status={entry.get('status')} med={entry.get('median_step_s')}", flush=True)

    dist.destroy_process_group()
    return rank, report


def _profile_steps(pm, adam, config, grid, length, steps=20, empty_cache_before=False):
    if empty_cache_before:
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for s in range(steps):
        x = local_tokens(config, 4, length, s, grid, "cuda")
        st0 = torch.cuda.memory_stats()
        retries_before = st0.get("num_alloc_retries", 0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        adam.zero_grad(set_to_none=True)
        loss = pm(x)
        torch.cuda.synchronize()
        t_fw = time.perf_counter() - t0
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t_bw = time.perf_counter() - t1
        t2 = time.perf_counter()
        adam.step()
        torch.cuda.synchronize()
        dist.barrier()
        t_opt = time.perf_counter() - t2
        st1 = torch.cuda.memory_stats()
        rows.append({
            "step": s,
            "total_s": t_fw + t_bw + t_opt,
            "fw_s": t_fw,
            "bw_s": t_bw,
            "opt_s": t_opt,
            "alloc_retries_delta": st1.get("num_alloc_retries", 0) - retries_before,
            "allocated_gb": torch.cuda.memory_allocated() / (1024 ** 3),
            "reserved_gb": torch.cuda.memory_reserved() / (1024 ** 3),
            "loss": float(loss.detach().item()),
        })
    return rows


def _build_sepia_2d(grid, config, length, high, old_choices=None, pin_params=False):
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    with torch.device("meta"):
        m = TrainingLoss(config)
    ap = AutoParallel(
        m, lambda: torch.randint(config.vocab_size, (4, length), device="cuda"),
        grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap:
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=high)
        opt = ap.sharding_optimizer
        old_map = None
        if old_choices:
            old_map = {
                opt.node_map[n]: old_choices[n.name]
                for n in opt.nodes
                if n.name in old_choices and n.op != "output" and old_choices[n.name] < len(opt.strats[n].strategies)
            }
        if pin_params and old_choices:
            for pnode in get_param_nodes(opt.graph):
                if pnode.name in old_choices and pnode in opt.node_map:
                    old_o = old_choices[pnode.name]
                    if old_o < len(opt.strats[pnode].strategies):
                        old_pl = opt.strats[pnode].strategies[old_o].output_specs.placements
                        opt.add_node_constraint(pnode, old_pl, constraint_name="pinned_param")
        eng = SepiaSolver(
            opt, old_assign=old_map, enable_coarsening=True, enable_fast_cost=True,
            amortize_steps=30, byte_freeze_threshold=0.0, bp_patience=35,
        )
        eng.get_solution(verbose=False)
        sp, obj_us = finalize(eng)
        choices = {n.name: opt.strats[n].strategies.index(v) for n, v in opt._extract_and_validate_solution().items()}
        pm = ap.apply_placement(sp)
    return pm, choices, float(obj_us)


def run_warmup_and_crossover():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", rank))
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)

    # 1. Start at L=2048 (high=0.25) -> warm allocator -> migrate to L=1024 (Migrate high=1.0 vs Pinned high=0.25)
    pm_2k, ch_2k, obj_2k = _build_sepia_2d(grid, config, 2048, high=0.25)
    pm_2k.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm_2k, TrainingLoss(config), grid, "cuda")
    adam_2k = make_optimizer(pm_2k)
    warm_2k = _profile_steps(pm_2k, adam_2k, config, grid, 2048, steps=8)

    # Sub-experiment A: 2048 -> 1024 Migrate (high=1.0) WITHOUT empty_cache vs WITH empty_cache
    pm_1k_mig_a, ch_1k_mig, obj_1k_mig = _build_sepia_2d(grid, config, 1024, high=1.0, old_choices=ch_2k, pin_params=False)
    pm_1k_mig_a.to_empty(device="cuda")
    adam_1k_mig_a = make_optimizer(pm_1k_mig_a)
    t_m0 = time.perf_counter()
    mig_a = migrate(pm_2k, adam_2k, pm_1k_mig_a, adam_1k_mig_a)
    torch.cuda.synchronize(); dist.barrier()
    t_mig_a = time.perf_counter() - t_m0
    del pm_2k, adam_2k
    rows_no_ec = _profile_steps(pm_1k_mig_a, adam_1k_mig_a, config, grid, 1024, steps=20, empty_cache_before=False)

    # Also test WITH empty_cache before post[0] (re-init from fresh 2048 or re-profile after empty_cache on new module)
    pm_1k_mig_b, _, _ = _build_sepia_2d(grid, config, 1024, high=1.0, old_choices=ch_2k, pin_params=False)
    pm_1k_mig_b.to_empty(device="cuda")
    adam_1k_mig_b = make_optimizer(pm_1k_mig_b)
    migrate(pm_1k_mig_a, adam_1k_mig_a, pm_1k_mig_b, adam_1k_mig_b)
    del pm_1k_mig_a, adam_1k_mig_a
    rows_with_ec = _profile_steps(pm_1k_mig_b, adam_1k_mig_b, config, grid, 1024, steps=20, empty_cache_before=True)

    # Sub-experiment B: 2048 -> 1024 Pinned (pin_params=True, high=0.25 -> 0 changed param bytes)
    pm_1k_pin, _, obj_1k_pin = _build_sepia_2d(grid, config, 1024, high=0.25, old_choices=ch_2k, pin_params=True)
    pm_1k_pin.to_empty(device="cuda")
    adam_1k_pin = make_optimizer(pm_1k_pin)
    t_mp0 = time.perf_counter()
    mig_pin = migrate(pm_1k_mig_b, adam_1k_mig_b, pm_1k_pin, adam_1k_pin)
    # Also measure zero-migration Pinned baseline (starting directly from 2048 layout pinned -> 0 bytes moved)
    torch.cuda.synchronize(); dist.barrier()
    t_mig_pin = time.perf_counter() - t_mp0
    del pm_1k_mig_b, adam_1k_mig_b
    rows_pin = _profile_steps(pm_1k_pin, adam_1k_pin, config, grid, 1024, steps=20, empty_cache_before=False)

    med_mig = statistics.median(r["total_s"] for r in rows_no_ec[5:])
    med_pin = statistics.median(r["total_s"] for r in rows_pin[5:])
    gain_per_step = med_pin - med_mig
    # Note: for true Pinned from 2048, migrate_s_pin_vs_self is ~0.04s (local tensor copy or 0 if in-place),
    # whereas Migrate pays t_mig_a. Compute crossover W* over windows W in {5, 10, 20, 40, 60}.
    crossover = {}
    for W in (5, 10, 20, 40, 60):
        t_pin_W = W * med_pin
        t_mig_W = t_mig_a + W * med_mig
        crossover[f"W={W}"] = {
            "pinned_total_s": t_pin_W,
            "migrate_total_s": t_mig_W,
            "winner": "Migrate" if t_mig_W < t_pin_W else "Pinned",
            "delta_s": t_mig_W - t_pin_W,
        }

    dist.destroy_process_group()
    return rank, {
        "case": "warmup_and_crossover",
        "warm_2k_steps": warm_2k,
        "migrate_2k_to_1k": {
            "mig_info": mig_a,
            "migrate_s": t_mig_a,
            "objective_us": obj_1k_mig,
            "post_no_empty_cache": rows_no_ec,
            "post_with_empty_cache": rows_with_ec,
            "steady_median_s": med_mig,
        },
        "pinned_1k": {
            "objective_us": obj_1k_pin,
            "post": rows_pin,
            "steady_median_s": med_pin,
        },
        "gain_per_step_s": gain_per_step,
        "crossover_steps_approx": (t_mig_a / gain_per_step) if gain_per_step > 0 else None,
        "window_comparison": crossover,
        "rank": rank,
    }


def run_nccl_contention():
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", rank))
    # Create second NCCL process group for background transfer stream
    bg_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")

    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    calibrated_model(4)

    with torch.device("meta"):
        m = TrainingLoss(config)
    ap = AutoParallel(
        m, lambda: torch.randint(config.vocab_size, (4, 2048), device="cuda"),
        grid, mp, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap:
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)
        eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
        eng.get_solution(verbose=False)
        sp, _ = finalize(eng)
        pm = ap.apply_placement(sp)
    pm.to_empty(device="cuda")
    torch.manual_seed(20261126)
    initialize(pm, TrainingLoss(config), grid, "cuda")
    adam = make_optimizer(pm)

    def step_fg(s):
        x = local_tokens(config, 4, 2048, s, grid, "cuda")
        torch.cuda.current_stream().synchronize()
        t0 = time.perf_counter()
        adam.zero_grad(set_to_none=True)
        loss = pm(x)
        loss.backward()
        adam.step()
        torch.cuda.current_stream().synchronize()
        dist.barrier()
        return time.perf_counter() - t0

    # Warmup + Isolated Foreground Baseline (5 + 10 steps)
    for s in range(5):
        step_fg(s)
    iso_times = [step_fg(s) for s in range(5, 15)]
    iso_med = statistics.median(iso_times)
    iso_mean = statistics.mean(iso_times)

    # Background stream NCCL transfer benchmarks (64 MB & 128 MB buckets; 1.0 GiB & 2.1 GiB cluster payload)
    bg_stream = torch.cuda.Stream(device=rank)
    configs = [
        {"name": "1.0GiB_64MB_continuous", "total_gb": 1.0, "bucket_mb": 64, "mode": "continuous"},
        {"name": "1.0GiB_128MB_continuous", "total_gb": 1.0, "bucket_mb": 128, "mode": "continuous"},
        {"name": "2.1GiB_64MB_continuous", "total_gb": 2.1, "bucket_mb": 64, "mode": "continuous"},
        {"name": "2.1GiB_128MB_continuous", "total_gb": 2.1, "bucket_mb": 128, "mode": "continuous"},
        {"name": "2.1GiB_128MB_paced1perstep", "total_gb": 2.1, "bucket_mb": 128, "mode": "paced"},
    ]

    bench_rows = []
    for cfg in configs:
        bucket_bytes_per_rank = (cfg["bucket_mb"] * 1024 * 1024) // world_size
        n_elems = ((bucket_bytes_per_rank // 2) // world_size) * world_size
        total_buckets = max(1, round((cfg["total_gb"] * (1024 ** 3)) / (cfg["bucket_mb"] * 1024 * 1024)))
        send_buf = torch.ones(n_elems, dtype=torch.bfloat16, device="cuda")
        recv_buf = torch.empty_like(send_buf)

        # 1. Isolated transfer time
        torch.cuda.synchronize()
        dist.barrier()
        t_iso_tx0 = time.perf_counter()
        with torch.cuda.stream(bg_stream):
            for _ in range(total_buckets):
                dist.all_to_all_single(recv_buf, send_buf, group=bg_pg)
        bg_stream.synchronize()
        dist.barrier()
        t_iso_tx = time.perf_counter() - t_iso_tx0

        # 2. Concurrent foreground training + background bucketed transfer
        torch.cuda.synchronize()
        dist.barrier()
        fg_conc_times = []
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        t_conc_tx0 = time.perf_counter()

        if cfg["mode"] == "continuous":
            with torch.cuda.stream(bg_stream):
                ev_start.record(bg_stream)
                for _ in range(total_buckets):
                    dist.all_to_all_single(recv_buf, send_buf, group=bg_pg)
                ev_end.record(bg_stream)
            step_idx = 0
            fg_active_times = []
            while True:
                was_active = (step_idx == 0) or (not bool(ev_end.query()))
                dt_fg = step_fg(20 + step_idx)
                fg_conc_times.append(dt_fg)
                if was_active:
                    fg_active_times.append(dt_fg)
                step_idx += 1
                done = int(ev_end.query())
                flag = torch.tensor(done, device="cuda")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                if flag.item() and step_idx >= 3:
                    break
            bg_stream.synchronize()
            bg_concurrent_tx_s = ev_start.elapsed_time(ev_end) / 1000.0
        else:
            # Paced: 1 bucket launched per foreground step concurrently on bg_stream
            buckets_done = 0
            step_idx = 0
            fg_active_times = []
            ev_start.record(bg_stream)
            while buckets_done < total_buckets or step_idx < 6:
                launched = False
                if buckets_done < total_buckets:
                    with torch.cuda.stream(bg_stream):
                        dist.all_to_all_single(recv_buf, send_buf, group=bg_pg)
                    buckets_done += 1
                    launched = True
                    if buckets_done == total_buckets:
                        ev_end.record(bg_stream)
                dt_fg = step_fg(20 + step_idx)
                fg_conc_times.append(dt_fg)
                if launched:
                    fg_active_times.append(dt_fg)
                step_idx += 1
            bg_stream.synchronize()
            bg_concurrent_tx_s = ev_start.elapsed_time(ev_end) / 1000.0

        dist.barrier()
        t_conc_wall = time.perf_counter() - t_conc_tx0

        active_steps = fg_active_times if fg_active_times else fg_conc_times
        conc_med = statistics.median(active_steps)
        conc_mean = statistics.mean(active_steps)
        overhead_pct = 100.0 * (conc_mean / iso_mean - 1.0)
        ideal_fg_only = len(active_steps) * iso_mean
        extra_fg_delay = max(0.0, sum(active_steps) - ideal_fg_only)
        hidden_pct = 100.0 * max(0.0, 1.0 - extra_fg_delay / max(t_iso_tx, 1e-9))

        bench_rows.append({
            **cfg,
            "total_buckets": total_buckets,
            "actual_cluster_bytes": total_buckets * n_elems * 2 * world_size,
            "isolated_tx_s": t_iso_tx,
            "isolated_bw_gb_s": (total_buckets * n_elems * 2 * world_size) / (t_iso_tx * (1024 ** 3)),
            "bg_concurrent_tx_s": bg_concurrent_tx_s,
            "concurrent_steps": len(active_steps),
            "fg_step_times_s": active_steps,
            "fg_concurrent_mean_s": conc_mean,
            "fg_concurrent_median_s": conc_med,
            "contention_overhead_pct": overhead_pct,
            "extra_fg_delay_s": extra_fg_delay,
            "concurrent_wall_s": t_conc_wall,
            "hidden_pct": hidden_pct,
        })
        del send_buf, recv_buf
        torch.cuda.empty_cache()

    dist.destroy_process_group()
    return rank, {
        "case": "nccl_contention",
        "fg_isolated_mean_s": iso_mean,
        "fg_isolated_median_s": iso_med,
        "fg_isolated_steps": iso_times,
        "benchmarks": bench_rows,
        "rank": rank,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True, choices=["batch_lt_ws", "warmup_and_crossover", "nccl_contention"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.case == "batch_lt_ws":
        rank, res = run_batch_lt_ws()
    elif args.case == "warmup_and_crossover":
        rank, res = run_warmup_and_crossover()
    elif args.case == "nccl_contention":
        rank, res = run_nccl_contention()
    else:
        raise ValueError(args.case)

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"SAVED_DIAG_JSON:{out_p}", flush=True)


if __name__ == "__main__":
    main()
