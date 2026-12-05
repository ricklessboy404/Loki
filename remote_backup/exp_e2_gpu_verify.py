"""Isolated cold-process real GPU NCCL benchmark for steady-state throughput & OOM boundary tests."""
import argparse
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

WORK = Path(__file__).resolve().parent
sys.path[:0] = [str(WORK / "upstream"), str(WORK)]

import torch
import torch.distributed as dist
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import Replicate, Shard
from transformers import AutoConfig

from autoparallel.api import AutoParallel
from controlled import assignment
from exp_e3_consistency_and_speed import apply_no_fwd
from plan_3090 import TrainingLoss, calibrated_model
from runtime_helpers import initialize, local_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, help="Path to exact.json sharding plan")
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--use-sepia-apply", action="store_true")
    p.add_argument("--replay-from-old", action="store_true",
                   help="Allow replaying a plan saved at a different seq_len by matching node names/param placements")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.chdir(WORK)
    torch.set_num_threads(4)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=600))

    calibrated_model(world_size)
    if world_size == 4:
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
        in_constraint = [(Shard(0), Replicate())]
    elif world_size == 2:
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("outer",))
        in_constraint = [(Shard(0),)]
    else:
        raise ValueError(f"Unsupported world_size={world_size}")

    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    result = {
        "plan": str(args.plan),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "world_size": world_size,
        "steps": args.steps,
        "warmup": args.warmup,
        "use_sepia_apply": args.use_sepia_apply,
        "status": "INIT",
    }

    try:
        with torch.device("meta"):
            model = TrainingLoss(config)

        def in_fn():
            return torch.randint(config.vocab_size, (args.batch_size, args.seq_len), device="cuda")

        t_build0 = time.perf_counter()
        with AutoParallel(
            model, in_fn, mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
        ) as ap:
            ap.add_input_constraints(in_constraint)
            opt = ap.sharding_optimizer
            assign = assignment(opt, Path(args.plan))
            sharding_placement = {
                opt._concrete_to_orig.get(opt.nodes[i], opt.nodes[i]): opt.strats[opt.nodes[i]].strategies[idx]
                for i, idx in assign.items()
            }
            t_apply0 = time.perf_counter()
            if args.use_sepia_apply:
                parallel_model, timings = apply_no_fwd(ap, sharding_placement, use_sepia_template=True)
            else:
                parallel_model, timings = apply_no_fwd(ap, sharding_placement, use_sepia_template=False)
            t_apply1 = time.perf_counter()
            result["apply_wall_s"] = t_apply1 - t_apply0
            result["apply_timings"] = {k: v for k, v in timings.items() if k != "aot_profile"}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        device = torch.device(f"cuda:{local_rank}")
        parallel_model.to_empty(device=device)
        torch.manual_seed(20261126)
        ref_model = TrainingLoss(config)
        initialize(parallel_model, ref_model, mesh, device)
        del ref_model
        torch.cuda.synchronize()
        param_mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        result["param_mem_gb"] = param_mem_gb

        optimizer = torch.optim.AdamW(parallel_model.parameters(), lr=1e-4, foreach=True)

        step_times = []
        losses = []
        total_iters = args.warmup + args.steps
        for step in range(total_iters):
            x = local_tokens(config, args.batch_size, args.seq_len, step, mesh, device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = parallel_model(x)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if step >= args.warmup:
                step_times.append(dt)
                losses.append(float(loss.detach().item()))

        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        mean_s = statistics.mean(step_times)
        med_s = statistics.median(step_times)
        tokens_per_step = args.batch_size * args.seq_len
        result.update({
            "status": "OK",
            "mean_step_s": mean_s,
            "median_step_s": med_s,
            "min_step_s": min(step_times),
            "max_step_s": max(step_times),
            "tokens_per_s": tokens_per_step / mean_s,
            "median_tokens_per_s": tokens_per_step / med_s,
            "peak_mem_gb": peak_mem_gb,
            "first_loss": losses[0] if losses else None,
            "last_loss": losses[-1] if losses else None,
        })
    except torch.cuda.OutOfMemoryError as e:
        peak_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        result.update({
            "status": "OOM",
            "peak_mem_gb": peak_mem_gb,
            "error": str(e)[:400],
        })
    except Exception as e:
        result.update({
            "status": "ERROR",
            "error": f"{type(e).__name__}: {str(e)[:400]}",
        })

    # Gather status and peak memory across ranks
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, {"status": result["status"], "peak_mem_gb": result.get("peak_mem_gb", 0.0)})
    if rank == 0:
        result["all_ranks_status"] = [g["status"] for g in gathered]
        result["max_rank_peak_mem_gb"] = max(g["peak_mem_gb"] for g in gathered)
        if any(g["status"] == "OOM" for g in gathered):
            result["status"] = "OOM"
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        print("GPU_VERIFY_RESULT:", json.dumps(result), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
