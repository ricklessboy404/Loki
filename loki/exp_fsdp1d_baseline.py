"""Fair 1D FSDP2 baseline on 4x RTX 3090 matching TrainingLossMemorySafe / TrainingLoss."""
from __future__ import annotations

import argparse
import json
import os
import resource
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
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoConfig

from plan_3090 import TrainingLoss
from runtime_helpers import local_tokens

from loki.exp_unified_gpu_e2e import make_optimizer, summarize_steps
from loki.models import TrainingLossMemorySafe


def fsdp_step(model, adam, config, grid, batch: int, length: int, index: int, epoch: float):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq-trajectory", default="1024,2048,4096,2048")
    parser.add_argument("--steps-per-phase", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--model-variant", choices=("standard", "memory_safe"), default="memory_safe")
    parser.add_argument("--ac-mode", choices=("none", "selective", "full"), default="selective")
    parser.add_argument("--num-loss-chunks", type=int, default=8)
    parser.add_argument("--out", default="results/phase3_s4096_fsdp1d.json")
    args = parser.parse_args()

    os.chdir(WORK)
    seq_traj = [int(x.strip()) for x in args.seq_trajectory.split(",") if x.strip()]
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", rank))
    world_size = dist.get_world_size()

    if args.batch < world_size:
        msg = f"INFEASIBLE: global batch={args.batch} < 1D FSDP dp_world_size={world_size}"
        if rank == 0:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_data = {
                "mode": "fsdp2_1d",
                "mesh": [world_size],
                "model_variant": args.model_variant,
                "ac_mode": args.ac_mode,
                "num_loss_chunks": args.num_loss_chunks,
                "batch": args.batch,
                "seq_trajectory": seq_traj,
                "status": "INFEASIBLE",
                "error": msg,
                "phases": [],
            }
            out_path.write_text(json.dumps(out_data, indent=2))
            print(f"[fsdp2_1d] {msg}; SAVED_JSON: {out_path}", flush=True)
        dist.destroy_process_group()
        return

    config = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    grid = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    t0 = time.perf_counter()
    torch.manual_seed(20261126)
    if args.model_variant == "memory_safe":
        model = TrainingLossMemorySafe(config, num_loss_chunks=args.num_loss_chunks, ac_mode=args.ac_mode)
    else:
        model = TrainingLoss(config)
    model = model.to(device="cuda", dtype=torch.bfloat16)
    for layer in model.model.model.layers:
        fully_shard(layer, mesh=grid, mp_policy=mp)
    fully_shard(model, mesh=grid, mp_policy=mp)
    adam = make_optimizer(model)
    torch.cuda.synchronize()
    dist.barrier()
    cold_init_s = time.perf_counter() - t0

    epoch = time.monotonic()
    phases = []
    status = "OK"
    err_msg = None

    for p_idx, seq_len in enumerate(seq_traj):
        torch.cuda.reset_peak_memory_stats()
        try:
            steps = [
                fsdp_step(model, adam, config, grid, args.batch, seq_len, i, epoch)
                for i in range(args.steps_per_phase)
            ]
            summary = summarize_steps(steps, args.batch, seq_len, warmup=args.warmup)
            peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
            rec = {
                "phase_idx": p_idx,
                "target_len": seq_len,
                "batch": args.batch,
                "status": "OK",
                "T_event_to_commit_s": 0.0,
                "T_commit_pause_s": 0.0,
                "peak_gpu_gib": peak_gib,
                "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "post_summary": summary,
            }
            phases.append(rec)
            if rank == 0:
                print(
                    f"[fsdp2_1d] S={seq_len} step0={summary['step0_s']:.3f}s "
                    f"tok/s={summary['median_tokens_per_s']:.1f} mem={peak_gib:.2f}GiB "
                    f"loss={summary['first_loss']} finite={summary['all_finite']}",
                    flush=True,
                )
        except Exception as e:
            status = "OOM_OR_ERROR"
            err_msg = f"{type(e).__name__}: {str(e)[:400]}"
            phases.append({
                "phase_idx": p_idx,
                "target_len": seq_len,
                "batch": args.batch,
                "status": "FAILED",
                "error": err_msg,
                "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024**3),
            })
            if rank == 0:
                print(f"[fsdp2_1d] S={seq_len} FAILED: {err_msg}", flush=True)
            break

    if rank == 0:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_data = {
            "mode": "fsdp2_1d",
            "mesh": [world_size],
            "model_variant": args.model_variant,
            "ac_mode": args.ac_mode,
            "num_loss_chunks": args.num_loss_chunks,
            "batch": args.batch,
            "seq_trajectory": seq_traj,
            "status": status,
            "error": err_msg,
            "cold_init_s": cold_init_s,
            "phases": phases,
        }
        out_path.write_text(json.dumps(out_data, indent=2))
        print(f"SAVED_JSON: {out_path}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
