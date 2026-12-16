"""End-to-end 4x RTX 3090 verification for Loki Unified (and Async Full Recompile)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import resource
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

WORK = Path("/root/sj-tmp/loki_unified_gpu")
if str(WORK / "upstream_d10ad59") not in sys.path:
    sys.path.insert(0, str(WORK / "upstream_d10ad59"))
if str(WORK) not in sys.path:
    sys.path.insert(1, str(WORK))

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard
from transformers import AutoConfig

from plan_3090 import TrainingLoss, calibrated_model
from runtime_helpers import initialize, local_tokens

from loki.handoff import bind_code
from loki.migrate import delta_migrate
from loki.models import TrainingLossMemorySafe
from loki.sidecar import SidecarManager

_MODEL_CFG = {"variant": "standard", "num_loss_chunks": 8, "ac_mode": "selective"}


def build_qwen_model() -> torch.nn.Module:
    cfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    if _MODEL_CFG["variant"] == "memory_safe":
        return TrainingLossMemorySafe(
            cfg,
            num_loss_chunks=_MODEL_CFG["num_loss_chunks"],
            ac_mode=_MODEL_CFG["ac_mode"],
        )
    return TrainingLoss(cfg)


def build_qwen_memory_safe_selective_8() -> torch.nn.Module:
    cfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")


def build_qwen_memory_safe_full_8() -> torch.nn.Module:
    cfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="full")


def build_qwen_memory_safe_none_8() -> torch.nn.Module:
    cfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="none")


def calibrate_3090(cards: int) -> None:
    os.chdir(WORK)
    calibrated_model(cards)


def make_optimizer(module: torch.nn.Module):
    return torch.optim.AdamW(module.parameters(), lr=1e-4, foreach=True)


def gpu_step(model, adam, config, grid, batch: int, length: int, index: int, epoch: float):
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
    return {
        "index": index,
        "length": length,
        "batch": batch,
        "start_s": start - epoch,
        "end_s": end - epoch,
        "seconds": end - start,
        "loss": float(loss.detach().item()),
    }


def summarize_steps(steps_list: list[dict], batch: int, seq_len: int, warmup: int = 5) -> dict:
    measured = steps_list[warmup:] if len(steps_list) > warmup else steps_list
    secs = [s["seconds"] for s in measured]
    med = statistics.median(secs) if secs else 0.0
    mean = statistics.mean(secs) if secs else 0.0
    toks = batch * seq_len
    return {
        "total_steps": len(steps_list),
        "warmup_steps": min(warmup, len(steps_list)),
        "measured_steps": len(measured),
        "step0_s": steps_list[0]["seconds"] if steps_list else None,
        "mean_step_s": mean,
        "median_step_s": med,
        "mean_tokens_per_s": toks / mean if mean > 0 else 0.0,
        "median_tokens_per_s": toks / med if med > 0 else 0.0,
        "first_loss": steps_list[0]["loss"] if steps_list else None,
        "last_loss": steps_list[-1]["loss"] if steps_list else None,
        "all_finite": all(torch.isfinite(torch.tensor(s["loss"])).item() for s in steps_list),
        "losses": [s["loss"] for s in steps_list],
        "step_times_s": [s["seconds"] for s in steps_list],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("unified", "async_full_recompile"), default="unified")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq-trajectory", default="1024,2048,1024")
    parser.add_argument("--steps-per-phase", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--mem-high", type=float, default=0.25)
    parser.add_argument("--model-variant", choices=("standard", "memory_safe"), default="standard")
    parser.add_argument("--ac-mode", choices=("none", "selective", "full"), default="selective")
    parser.add_argument("--num-loss-chunks", type=int, default=8)
    parser.add_argument("--pin-mem-high", action="store_true")
    parser.add_argument("--even-shard-guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", default="results/unified_gpu_e2e.json")
    args = parser.parse_args()

    _MODEL_CFG["variant"] = args.model_variant
    _MODEL_CFG["ac_mode"] = args.ac_mode
    _MODEL_CFG["num_loss_chunks"] = args.num_loss_chunks
    if args.model_variant == "standard":
        model_fn = build_qwen_model
    elif args.ac_mode == "selective" and args.num_loss_chunks == 8:
        model_fn = build_qwen_memory_safe_selective_8
    elif args.ac_mode == "full" and args.num_loss_chunks == 8:
        model_fn = build_qwen_memory_safe_full_8
    elif args.ac_mode == "none" and args.num_loss_chunks == 8:
        model_fn = build_qwen_memory_safe_none_8
    else:
        model_fn = build_qwen_model

    os.chdir(WORK)
    seq_traj = [int(x.strip()) for x in args.seq_trajectory.split(",") if x.strip()]
    assert len(seq_traj) >= 2, "Need at least initial and 1 target length"

    rank = int(os.environ["LOCAL_RANK"])
    cores = sorted(os.sched_getaffinity(0))
    reserved = cores[-4:] if len(cores) > 4 else cores[-2:]
    sidecar = None
    if rank == 0:
        sidecar = SidecarManager(
            mode=args.mode,
            mesh_shape=(2, 2),
            mesh_dim_names=("outer", "inner"),
            init_batch=args.batch,
            init_len=seq_traj[0],
            in_constraint=[(Shard(0), Replicate())],
            mem_high=args.mem_high,
            vocab_size=AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True).vocab_size,
            model_factory=model_fn,
            calibrate_fn=calibrate_3090,
            cores=reserved,
            upstream_path=str(WORK / "upstream_d10ad59"),
            work_dir=str(WORK),
            even_shard_guard=args.even_shard_guard,
        )
    gpu_cores = sorted(set(cores) - set(reserved))
    if gpu_cores:
        os.sched_setaffinity(0, gpu_cores)
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", rank))

    config = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    calibrate_3090(4)

    init_box = [None]
    if sidecar is not None:
        init_box[0] = sidecar.wait_ready()
    dist.barrier()
    t_bcast0 = time.monotonic()
    dist.broadcast_object_list(init_box, src=0)
    t_bcast_init = time.monotonic() - t_bcast0
    init_payload = init_box[0]

    model = bind_code(init_payload["init_pkg"], model_fn, grid)
    model.to_empty(device="cuda")
    torch.manual_seed(20261126)
    with torch.device("cpu"):
        ref = model_fn()
    initialize(model, ref, grid, "cuda")
    del ref
    adam = make_optimizer(model)
    old_assign = init_payload["init_choices"]

    dist.barrier()
    epoch = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    init_steps = [
        gpu_step(model, adam, config, grid, args.batch, seq_traj[0], i, epoch)
        for i in range(args.steps_per_phase)
    ]
    init_summary = summarize_steps(init_steps, args.batch, seq_traj[0], warmup=args.warmup)
    clean_step_s = init_summary["mean_step_s"]

    cur_len = seq_traj[0]
    step_cursor = args.steps_per_phase
    phases = []

    for p_idx, target_len in enumerate(seq_traj[1:], start=1):
        t_event = time.monotonic()
        if sidecar is not None:
            sidecar.submit(
                args.batch,
                target_len,
                old_assign=old_assign,
                mem_high=(args.mem_high if args.pin_mem_high else None),
            )

        during = []
        while True:
            row = gpu_step(model, adam, config, grid, args.batch, cur_len, step_cursor, epoch)
            during.append(row)
            step_cursor += 1
            ready = sidecar.poll() if sidecar is not None else True
            flag = torch.tensor(int(ready), device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if flag.item():
                break

        pause_start = time.monotonic()
        dist.barrier()
        msg_box = [None]
        if sidecar is not None:
            tag, payload = sidecar.recv()
            if tag != "ok":
                raise RuntimeError(f"Sidecar phase {p_idx} failed: {payload}")
            msg_box[0] = payload

        cast_start = time.monotonic()
        dist.broadcast_object_list(msg_box, src=0)
        cast_end = time.monotonic()
        res = msg_box[0]
        pkg = res["pkg"]
        ser_bytes = len(pickle.dumps(pkg))

        torch.cuda.reset_peak_memory_stats()
        bind_start = time.monotonic()
        new_model = bind_code(pkg, model_fn, grid)
        new_model.to_empty(device="cuda")
        bind_end = time.monotonic()

        mig_start = time.monotonic()
        next_adam = make_optimizer(new_model)
        mig_stats = delta_migrate(model, adam, new_model, next_adam)
        torch.cuda.synchronize()
        dist.barrier()
        commit_end = time.monotonic()

        del model, adam
        torch.cuda.empty_cache()

        post_steps = []
        for j in range(args.steps_per_phase):
            post_steps.append(
                gpu_step(new_model, next_adam, config, grid, args.batch, target_len, step_cursor, epoch)
            )
            step_cursor += 1
        t_first_correct = post_steps[0]["end_s"] - (t_event - epoch)
        post_summary = summarize_steps(post_steps, args.batch, target_len, warmup=args.warmup)

        bg_start, bg_end = res["bg_start"], res["bg_end"]
        inside = [v["seconds"] for v in during if (v["start_s"] + epoch) < bg_end and (v["end_s"] + epoch) > bg_start]
        avg_during = statistics.mean(inside) if inside else None
        prev_steady = clean_step_s if p_idx == 1 else phases[-1]["post_summary"]["mean_step_s"]
        slowdown_pct = 100.0 * (avg_during / prev_steady - 1.0) if (avg_during and prev_steady > 0) else None

        phase_rec = {
            "phase_idx": p_idx,
            "source_len": cur_len,
            "target_len": target_len,
            "batch": args.batch,
            "T_event_to_commit_s": pause_start - t_event,
            "T_commit_pause_s": commit_end - pause_start,
            "T_first_correct_step_s": t_first_correct,
            "bcast_s": cast_end - cast_start,
            "bind_s": bind_end - bind_start,
            "migrate_s": commit_end - mig_start,
            "serialized_bytes": ser_bytes,
            "bg_total_s": bg_end - bg_start,
            "bg_parts_s": {
                "T_trace_s": res["parts"][0],
                "T_plan_s": res["parts"][1],
                "T_apply_s": res["parts"][2],
            },
            "obj_us": res["obj_us"],
            "extra": res.get("extra"),
            "migrate_stats": mig_stats,
            "steps_during_count": len(during),
            "during_mean_step_s": avg_during,
            "prev_steady_step_s": prev_steady,
            "foreground_slowdown_pct": slowdown_pct,
            "sidecar_peak_rss_kib": res["rss_kib"],
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024**3),
            "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "post_summary": post_summary,
        }
        phases.append(phase_rec)
        if rank == 0:
            print(
                f"[{args.mode}] {cur_len}->{target_len} bg={phase_rec['bg_total_s']:.2f}s "
                f"(trace={res['parts'][0]:.2f}, plan={res['parts'][1]:.2f}, apply={res['parts'][2]:.2f}) "
                f"commit={phase_rec['T_commit_pause_s']:.3f}s step0={post_summary['step0_s']:.3f}s "
                f"tok/s={post_summary['median_tokens_per_s']:.1f} mem={phase_rec['peak_gpu_gib']:.2f}GiB "
                f"finite={post_summary['all_finite']}",
                flush=True,
            )

        model, adam, old_assign, cur_len = new_model, next_adam, res["choices"], target_len

    if rank == 0:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_data = {
            "mode": args.mode,
            "model_variant": args.model_variant,
            "ac_mode": args.ac_mode,
            "num_loss_chunks": args.num_loss_chunks,
            "batch": args.batch,
            "seq_trajectory": seq_traj,
            "mem_high": args.mem_high,
            "pin_mem_high": args.pin_mem_high,
            "even_shard_guard": args.even_shard_guard,
            "init_bcast_s": t_bcast_init,
            "cold_info": init_payload["cold_info"],
            "init_summary": init_summary,
            "phases": phases,
        }
        out_path.write_text(json.dumps(out_data, indent=2))
        print(f"SAVED_JSON: {out_path}", flush=True)

    if sidecar is not None:
        sidecar.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
