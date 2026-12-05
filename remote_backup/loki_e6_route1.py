"""E6 Route 1: Sidecar async reconfiguration via node.meta['val']-stripped Bundle serialization."""
import concurrent.futures
import json
import multiprocessing
import os
import resource
import statistics
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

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
    prepare,
    templated_apply_placement_common,
)
from loki_handoff import bind, pack_stripped


def optimizer(module):
    return torch.optim.AdamW(module.parameters(), lr=1e-4, foreach=True)


def publish_route1(cache, mesh, target_L, old_assign_by_name):
    t_start = time.perf_counter()
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def make_in(L):
        return lambda: torch.randint(config.vocab_size, (4, L), device="cuda")

    with torch.device("meta"):
        m_new = TrainingLoss(config)
    ap_new = AutoParallel(
        m_new,
        make_in(target_L),
        mesh,
        mp,
        cost_model="measured",
        solver="approx",
        repeated_subgraphs=True,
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
        sp_new, _ = finalize(eng_new)
        choices = {
            n.name: opt_new.strats[n].strategies.index(v)
            for n, v in opt_new._extract_and_validate_solution().items()
        }
        t_plan = time.perf_counter() - t_p0

        t_a0 = time.perf_counter()
        sharded_params, sharded_buffers = templated_apply_placement_common(ap_new, sp_new)
        mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)

        class _DummyModel:
            def named_parameters(self):
                return sharded_params.items()
            def named_buffers(self):
                return sharded_buffers.items()

        pkg = pack_stripped(ap_new.joint_with_descriptors, _DummyModel())
        t_apply = time.perf_counter() - t_a0

    return None, choices, (t_trace, t_plan, t_apply), pkg, None


def sidecar(pipe, cores):
    try:
        os.sched_setaffinity(0, cores)
        os.nice(10)
        torch.set_num_threads(min(4, len(cores)))
        from torch.testing._internal.distributed.fake_pg import FakeStore
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
        grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
        calibrated_model(4)
        cache, _, _ = cold(grid)
        pipe.send(("ready", os.getpid()))
        while True:
            request = pipe.recv()
            if request is None:
                break
            length, old = request
            start = time.monotonic()
            try:
                _, indices, parts, pkg, reason = publish_route1(cache, grid, length, old)
            except Exception:
                reason = traceback.format_exc()
                print("Route1 publish_route1 failed:", reason, flush=True)
                _, indices, parts = prepare(cache, grid, length, old)
                pkg = None
            pipe.send(("ok", (indices, parts, start, time.monotonic(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, pkg, reason)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def gpu_step(model, adam, config, grid, length, index, epoch):
    start = time.monotonic()
    x = local_tokens(config, 4, length, index, grid, "cuda")
    adam.zero_grad(set_to_none=True)
    loss = model(x)
    loss.backward()
    adam.step()
    torch.cuda.synchronize()
    dist.barrier()
    end = time.monotonic()
    return dict(start=start - epoch, end=end - epoch, seconds=end - start, loss=loss.item(), length=length, index=index)


def run(mode):
    rank = int(os.environ["LOCAL_RANK"])
    cores = sorted(os.sched_getaffinity(0))
    reserved = cores[-4:]
    pipe = proc = None
    if rank == 0:
        ctx = multiprocessing.get_context("spawn")
        pipe, child = ctx.Pipe()
        proc = ctx.Process(target=sidecar, args=(child, reserved))
        proc.daemon = True
        proc.start()
        child.close()
    os.sched_setaffinity(0, set(cores) - set(reserved))
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=8), device_id=torch.device("cuda", rank))
    grid = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    calibrated_model(4)
    cache, model, old = cold(grid)
    model.to_empty(device="cuda")

    def reset():
        torch.manual_seed(20261126)
        ref = TrainingLoss(config)
        initialize(model, ref, grid, "cuda")
        return optimizer(model)

    if pipe:
        tag, data = pipe.recv()
        if tag != "ready":
            raise RuntimeError(data)
    dist.barrier()
    epoch = time.monotonic()
    adam = reset()
    clean = [gpu_step(model, adam, config, grid, 1024, i, epoch) for i in range(25)][5:]
    adam = reset()
    seq = [gpu_step(model, adam, config, grid, 1024, i, epoch) for i in range(5)]
    phases = []
    controls = []
    raw_base = torch.load(f"experiment_results/base_rank{rank}.pt", map_location="cpu", weights_only=True)

    def relative(mod, reference):
        norm = torch.zeros(2, dtype=torch.float64, device="cuda")
        for n, p in mod.named_parameters():
            a = p.detach().to_local().float()
            b = reference[n].to("cuda").float()
            norm[0] += (a - b).square().sum(dtype=torch.float64)
            norm[1] += b.square().sum(dtype=torch.float64)
        dist.all_reduce(norm)
        return (norm[0] / norm[1]).sqrt().item()

    length = 1024
    for target in ([2048, 1024] if mode == "sidecar_dyn" else [2048]):
        if rank == 0:
            pipe.send((target, old))
        during = []
        stable_clean = statistics.mean(v["seconds"] for v in (clean if length == 1024 else seq[-10:]))
        while True:
            idx = seq[-1]["index"] + 1
            row = gpu_step(model, adam, config, grid, length, idx, epoch)
            during.append(row)
            seq.append(row)
            ready = pipe.poll() if pipe else True
            flag = torch.tensor(int(ready), device="cuda")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if flag.item():
                break
        if rank == 0:
            print("background ready route1", mode, length, target, len(during), flush=True)
        pause_start = time.monotonic()
        dist.barrier()
        meta = [None]
        new = None
        if pipe:
            tag, msg = pipe.recv()
            if tag != "ok":
                raise RuntimeError(msg)
            meta[0] = msg
        cast_start = time.monotonic()
        dist.broadcast_object_list(meta, src=0)
        cast_end = time.monotonic()
        indices, parts, beg, end, rss, pkg, reason = meta[0]
        residual_start = time.monotonic()
        if pkg is not None:
            try:
                new = bind(pkg, config, grid)
            except Exception:
                reason = traceback.format_exc()
                print("Rank-local graph binding required", rank, reason, flush=True)
        if new is None:
            new, _, _ = prepare(cache, grid, target, old, received=indices)
        residual = time.monotonic() - residual_start
        mig_start = time.monotonic()
        new.to_empty(device="cuda")
        next_adam = optimizer(new)
        migrate(model, adam, new, next_adam)
        torch.cuda.synchronize()
        mig = time.monotonic() - mig_start
        dist.barrier()
        finish = time.monotonic()
        count = 15 if mode == "sidecar_dyn" else 20
        post = [gpu_step(new, next_adam, config, grid, target, i, epoch) for i in range(count)]
        seq.extend(post)
        actual = {n: p.detach().to_local().cpu().clone() for n, p in new.named_parameters()}
        raw = relative(new, raw_base) if target == 2048 and count == 20 else None
        controls.append((model, adam, target, old, actual, post))
        inside = [v["seconds"] for v in during if v["start"] + epoch < end and v["end"] + epoch > beg]
        avg = statistics.mean(inside) if inside else None
        phase = dict(
            graph_export_error=reason,
            serialized_bytes=len(pkg["data"]) if pkg else 0,
            source=length,
            target=target,
            pause_s=finish - pause_start,
            commit_start=pause_start - epoch,
            commit_end=finish - epoch,
            bg_s=end - beg,
            bg_start=beg - epoch,
            bg_end=end - epoch,
            bg_parts=parts,
            bcast_s=cast_end - cast_start,
            residual_s=residual,
            migrate_s=mig,
            clean_s=stable_clean,
            during_s=avg,
            slowdown_pct=100 * (avg / stable_clean - 1) if avg else None,
            steps_during=during,
            post=post,
            unmatched_baseline_l2=raw,
            sidecar_peak_rss_kib=rss,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            rank_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        phases.append(phase)
        Path(f"experiment_results/e6_{mode}_route1_rank{rank}.json").write_text(
            json.dumps(dict(phases=phases, steps=seq, clean=clean))
        )
        old, model, adam, length = indices, new, next_adam, target

    for phase, (model, adam, target, old, actual, post) in zip(phases, controls):
        count = len(post)
        ctrl, _, _ = prepare(cache, grid, target, old)
        ctrl.to_empty(device="cuda")
        ctrl_adam = optimizer(ctrl)
        migrate(model, adam, ctrl, ctrl_adam)
        control = [gpu_step(ctrl, ctrl_adam, config, grid, target, i, epoch) for i in range(count)]
        matched = relative(ctrl, actual)
        err = max(abs(a["loss"] - b["loss"]) for a, b in zip(post, control))
        del ctrl, ctrl_adam
        phase.update(paired_losses=[v["loss"] for v in control], max_loss_error=err, relative_l2=matched)
    Path(f"experiment_results/e6_{mode}_route1_rank{rank}.json").write_text(
        json.dumps(dict(phases=phases, steps=seq, clean=clean))
    )
    if pipe:
        pipe.send(None)
        proc.join()
    dist.destroy_process_group()


if __name__ == "__main__":
    run(sys.argv[1])
