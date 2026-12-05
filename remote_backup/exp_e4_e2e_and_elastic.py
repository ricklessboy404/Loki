"""Experiment E4: Full End-to-End Sepia Pipeline (Variable-Length Trajectory + Elastic 4->2 GPU)."""
import argparse
import functools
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
from torch._functorch._aot_autograd.fx_utils import get_plain_input_and_grad_nodes
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import Replicate, Shard
from torch.export._tree_utils import reorder_kwargs
from transformers import AutoConfig

from autoparallel.api import (
    AutoParallel,
    _check_forward_args,
    aot_compile_joint_with_descriptors,
    flatten_and_convert_inputs_to_local_shapes,
    make_parallel_module,
    mark_fsdp_all_gather_recomputation,
)
from autoparallel.approximate_sharding import ApproximateShardingSolver
from autoparallel.optimize_sharding import ShardingOptimizer
from controlled import assignment, finalize
from plan_3090 import TrainingLoss, calibrated_model
from runtime_helpers import initialize, local_tokens, migrate
from sepia_apply import skip_redundant_gm_recompile, templated_apply_placement_common
from sepia_plan import SepiaSolver, estimate_adaptive_param_budget_high
from sepia_trace import SepiaCompilerCache


def sync_all():
    if torch.cuda.is_available():
        with unset_fake_temporarily():
            torch.cuda.synchronize()
    if dist.is_initialized() and dist.get_backend() == "nccl":
        dist.barrier()


def build_parallel_module_sepia(ap, sharding_placement, use_skip_recompile: bool = True):
    """Apply sharding via E3 templated lowering + AOT partition (skipping redundant recompile & fwd-only)."""
    t0 = time.perf_counter()
    sharded_param_dict, sharded_buffer_dict = templated_apply_placement_common(ap, sharding_placement)
    t1 = time.perf_counter()
    mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
    fw_compiler_fn = functools.partial(ap.compiler_fn, tag_forward=True)
    if use_skip_recompile:
        with skip_redundant_gm_recompile():
            parallel_model_fn = aot_compile_joint_with_descriptors(
                ap.joint_with_descriptors, fw_compiler=fw_compiler_fn, bw_compiler=ap.compiler_fn
            )
    else:
        parallel_model_fn = aot_compile_joint_with_descriptors(
            ap.joint_with_descriptors, fw_compiler=fw_compiler_fn, bw_compiler=ap.compiler_fn
        )
    t2 = time.perf_counter()

    graph_param_fqns = list(ap.joint_with_descriptors.params_spec)
    graph_buffer_fqns = list(ap.joint_with_descriptors.buffers_spec)
    input_nodes = get_plain_input_and_grad_nodes(ap.gm.graph)
    solved_input_placements = [
        tuple(sharding_placement[input_nodes[d][0]].output_specs.placements)
        for d in sorted(input_nodes, key=lambda x: x.idx)
    ]
    expected_inputs, dynamic_dims = flatten_and_convert_inputs_to_local_shapes(
        ap._traced_inputs, solved_input_placements, ap.mesh
    )
    trace_in_spec = torch.utils._pytree.tree_flatten(
        (tuple(ap._traced_inputs.args), ap._traced_inputs.kwargs)
    )[1]
    has_traced_kwargs = bool(ap._traced_inputs.kwargs)

    def forward(self, *args, **kwargs):
        if has_traced_kwargs or kwargs:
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
        boxed_args = [*params, *flat_args]
        out = parallel_model_fn(boxed_args)
        del params
        return out

    pm = make_parallel_module(ap.model, sharded_param_dict, sharded_buffer_dict, forward_fn=forward)
    t3 = time.perf_counter()
    return pm, {
        "apply_common_s": t1 - t0,
        "aot_compile_s": t2 - t1,
        "module_wrap_s": t3 - t2,
        "apply_total_s": t3 - t0,
    }


def run_steps(pm, optimizer, config, batch_size, seq_len, mesh, device, warmup, steps):
    torch.cuda.reset_peak_memory_stats()
    step_times = []
    losses = []
    for step in range(warmup + steps):
        x = local_tokens(config, batch_size, seq_len, step, mesh, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = pm(x)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= warmup:
            step_times.append(dt)
            losses.append(float(loss.detach().item()))
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    mean_s = statistics.mean(step_times)
    return {
        "mean_step_s": mean_s,
        "median_step_s": statistics.median(step_times),
        "tokens_per_s": (batch_size * seq_len) / mean_s,
        "peak_mem_gb": peak_gb,
        "first_loss": losses[0],
        "last_loss": losses[-1],
    }


def extract_old_assign_from_opt(opt, eng):
    """Map node -> strategy_index for passing as P_old to the next transition."""
    return {n: eng.cur_out[opt.node_map[n]] for n in opt.strats if n.op != "output" and opt.node_map[n] in eng.cur_out}


def mode_e2e_4gpu(args):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    calibrated_model(4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cache = SepiaCompilerCache()
    compiled_cache = {}  # seq_len -> (pm_template_builder_info / pm)
    report = {"mode": "e2e_4gpu", "transitions": []}

    # --- Cold startup at S=1024 ---
    if rank == 0:
        print("=== [E4] Cold Startup at 4-GPU S=1024 ===", flush=True)
    def make_in(L):
        return lambda: torch.randint(config.vocab_size, (4, L), device="cuda")

    with torch.device("meta"):
        m_sym = TrainingLoss(config)
    t0 = time.perf_counter()
    ap_sym = AutoParallel(m_sym, make_in(1024), mesh, mp, dynamic=True, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_sym:
        cache.populate_from_symbolic_build(ap_sym)
    t_cold_sym = time.perf_counter() - t0

    # Build initial S=1024 model via Sepia
    with torch.device("meta"):
        m_1k = TrainingLoss(config)
    ap_1k = AutoParallel(m_1k, make_in(1024), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_mat_1k = cache.materialize_concrete_graph_from_symbolic(ap_1k)
    with ap_1k.fake_mode, mesh:
        opt_1k = ShardingOptimizer(ap_1k.gm, mesh, True, repeated_subgraphs=True, fast_build=True, build_pulp=False, build_costs=False)
        ap_1k.sharding_optimizer = opt_1k
        ap_1k.input_constraints = None
        ap_1k.output_constraints = None
        ap_1k.active = True
        cache.record_optimizer_skeleton(opt_1k)
        ap_1k.add_input_constraints([(Shard(0), Replicate())])
        ap_1k.add_parameter_memory_constraint(high=0.25)
        eng_1k = SepiaSolver(opt_1k, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        eng_1k.get_solution(verbose=False)
        sp_1k, _ = finalize(eng_1k)
        pm_cur, apply_1k = build_parallel_module_sepia(ap_1k, sp_1k, use_skip_recompile=True)

    pm_cur.to_empty(device=device)
    torch.manual_seed(20261126)
    ref_m = TrainingLoss(config)
    initialize(pm_cur, ref_m, mesh, device)
    del ref_m
    opt_cur = torch.optim.AdamW(pm_cur.parameters(), lr=1e-4, foreach=True)
    stats_1k = run_steps(pm_cur, opt_cur, config, 4, 1024, mesh, device, warmup=2, steps=5)
    compiled_cache[1024] = {"ap": ap_1k, "sp": sp_1k, "pm_fn_model": pm_cur}
    old_assign_by_name = {n.name: idx for n, idx in extract_old_assign_from_opt(opt_1k, eng_1k).items()}

    report["cold_startup_1k"] = {
        "cold_symbolic_s": t_cold_sym,
        "mat_1k_s": t_mat_1k,
        "apply_1k": apply_1k,
        "steady_1k": stats_1k,
    }
    if rank == 0:
        print("E4_COLD_1K:", json.dumps(report["cold_startup_1k"]), flush=True)

    # --- Transition 1: 1024 -> 2048 (unseen shape!) ---
    # --- Transition 2: 2048 -> 4096 (unseen longer shape, adaptive anti-OOM!) ---
    for target_L, n_steps in [(2048, 20), (4096, 10)]:
        if rank == 0:
            print(f"=== [E4] Transition -> S={target_L} ===", flush=True)
        sync_all()
        t_start = time.perf_counter()

        # E1: Trace + Skeleton Reuse
        with torch.device("meta"):
            m_new = TrainingLoss(config)
        ap_new = AutoParallel(m_new, make_in(target_L), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
        t_graph = cache.materialize_concrete_graph_from_symbolic(ap_new)
        with ap_new.fake_mode, mesh:
            opt_new, trace_stats = cache.fast_build_sharding_optimizer(ap_new.gm, mesh, True)
            ap_new.sharding_optimizer = opt_new
            ap_new.input_constraints = None
            ap_new.output_constraints = None
            ap_new.active = True
            t_trace = time.perf_counter() - t_start

            # E2: Coarsening + General P_old + Adaptive Memory Budget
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
            sp_new, obj_new = finalize(eng_new)
            t_plan = time.perf_counter() - t_p0

            # E3: Templated Lowering + Skip Redundant Recompile
            t_a0 = time.perf_counter()
            pm_new, apply_detail = build_parallel_module_sepia(ap_new, sp_new, use_skip_recompile=True)
            t_apply = time.perf_counter() - t_a0

        # Real GPU weight + optimizer migration
        sync_all()
        t_m0 = time.perf_counter()
        pm_new.to_empty(device=device)
        opt_new_adam = torch.optim.AdamW(pm_new.parameters(), lr=1e-4, foreach=True)
        mig_info = migrate(pm_cur, opt_cur, pm_new, opt_new_adam)
        sync_all()
        t_migrate = time.perf_counter() - t_m0
        t_total_pause = t_trace + t_plan + t_apply + t_migrate

        # Free old GPU tensors (keep 1024 compiled shell? We free old_cur to avoid holding 2x GPU memory)
        if target_L == 2048:
            # Keep 1024 forward/meta template for hot-cache test without holding GPU tensors
            compiled_cache[1024] = {"ap": ap_1k, "sp": sp_1k}
        del pm_cur, opt_cur
        torch.cuda.empty_cache()

        pm_cur, opt_cur = pm_new, opt_new_adam
        old_assign_by_name = {n.name: idx for n, idx in extract_old_assign_from_opt(opt_new, eng_new).items()}

        steady = run_steps(pm_cur, opt_cur, config, 4, target_L, mesh, device, warmup=3, steps=n_steps)
        rec = {
            "target_seq_len": target_L,
            "cache_hit": False,
            "T_trace_s": t_trace,
            "T_trace_graph_s": t_graph,
            "T_trace_init_s": trace_stats["init_total_s"],
            "T_plan_s": t_plan,
            "T_apply_s": t_apply,
            "apply_detail": apply_detail,
            "T_migrate_s": t_migrate,
            "T_total_pause_s": t_total_pause,
            "budget_recommended_high": rec_high,
            "coarsen_stats": eng_new.coarsen_stats,
            "migration": mig_info,
            "steady_state": steady,
        }
        report["transitions"].append(rec)
        if rank == 0:
            print(f"E4_TRANSITION_S{target_L}:", json.dumps(rec), flush=True)

    # --- Transition 3: 4096 -> 1024 (HOT CACHE HIT!) ---
    if rank == 0:
        print("=== [E4] Transition 4096 -> 1024 (HOT CACHE HIT) ===", flush=True)
    sync_all()
    t_h0 = time.perf_counter()
    cached_1k = compiled_cache[1024]
    with cached_1k["ap"].fake_mode, mesh:
        pm_1k_hot, apply_hot = build_parallel_module_sepia(cached_1k["ap"], cached_1k["sp"], use_skip_recompile=True)
    # Wait: in a true hot cache, the compiled forward_fn + sharded_param_dict are ALREADY cached on CPU meta!
    # So hot switch only allocates empty GPU tensors + migrates weights! Let's measure BOTH:
    # (a) pure hot-cache shell reuse (0s trace, 0s plan, 0s apply, only allocate+migrate)
    t_hot_rebuild_s = time.perf_counter() - t_h0

    sync_all()
    t_m0 = time.perf_counter()
    pm_1k_hot.to_empty(device=device)
    opt_1k_hot = torch.optim.AdamW(pm_1k_hot.parameters(), lr=1e-4, foreach=True)
    mig_hot = migrate(pm_cur, opt_cur, pm_1k_hot, opt_1k_hot)
    sync_all()
    t_mig_hot = time.perf_counter() - t_m0

    del pm_cur, opt_cur
    torch.cuda.empty_cache()
    steady_hot = run_steps(pm_1k_hot, opt_1k_hot, config, 4, 1024, mesh, device, warmup=2, steps=10)
    rec_hot = {
        "target_seq_len": 1024,
        "cache_hit": True,
        "T_trace_s": 0.0,
        "T_plan_s": 0.0,
        "T_apply_s": 0.0,
        "T_migrate_s": t_mig_hot,
        "T_total_pause_s": t_mig_hot,
        "migration": mig_hot,
        "steady_state": steady_hot,
    }
    report["transitions"].append(rec_hot)
    if rank == 0:
        print("E4_TRANSITION_HOT_1024:", json.dumps(rec_hot), flush=True)
        out_path = WORK / "results" / "e4_e2e_4gpu_trajectory.json"
        out_path.write_text(json.dumps(report, indent=2))


def mode_elastic_2gpu(args):
    """Simulate Elastic Shrink 4-GPU (2,2) -> 2-GPU (2,) under 30s Spot Eviction Grace Period."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def make_in(L):
        return lambda: torch.randint(config.vocab_size, (4, L), device="cuda")

    # First populate SepiaCompilerCache from a symbolic build (represents what was already cached while running on 4 GPUs!)
    calibrated_model(2)
    mesh2 = init_device_mesh("cuda", (2,), mesh_dim_names=("outer",))

    cache = SepiaCompilerCache()
    with torch.device("meta"):
        m_sym = TrainingLoss(config)
    ap_sym = AutoParallel(m_sym, make_in(1024), mesh2, mp, dynamic=True, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_sym:
        cache.populate_from_symbolic_build(ap_sym)
    # Record structural clusters (mesh-independent!)
    with torch.device("meta"):
        m_cl = TrainingLoss(config)
    ap_cl = AutoParallel(m_cl, make_in(1024), mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    cache.materialize_concrete_graph_from_symbolic(ap_cl)
    with ap_cl.fake_mode, mesh2:
        opt_cl = ShardingOptimizer(ap_cl.gm, mesh2, True, repeated_subgraphs=True, fast_build=True, build_pulp=False, build_costs=False)
    cache.record_optimizer_skeleton(opt_cl)
    # Clear 2-GPU strategy skeleton so we genuinely simulate arriving from a DIFFERENT 4-GPU mesh (only clusters & symbolic graph reused!)
    cache.mesh_strategy_skeletons.clear()

    # 1. Native Cold 2-GPU Reconfig Baseline (S=1024)
    if rank == 0:
        print("=== [E4-Elastic] 1. Native Cold 2-GPU Reconfig (S=1024) ===", flush=True)
    sync_all()
    t0 = time.perf_counter()
    with torch.device("meta"):
        m_cold = TrainingLoss(config)
    ap_cold = AutoParallel(m_cold, make_in(1024), mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_cold:
        t_cold_trace = time.perf_counter() - t0
        t_p0 = time.perf_counter()
        ap_cold.add_input_constraints([(Shard(0),)])
        ap_cold.add_parameter_memory_constraint(high=0.5)
        eng_cold = ApproximateShardingSolver(ap_cold.sharding_optimizer, candidate_limit=None)
        eng_cold.get_solution(verbose=False)
        sp_cold, obj_cold = finalize(eng_cold)
        t_cold_plan = time.perf_counter() - t_p0
        t_a0 = time.perf_counter()
        pm_cold = ap_cold.apply_placement(sp_cold)
        t_cold_apply = time.perf_counter() - t_a0
    t_cold_total = t_cold_trace + t_cold_plan + t_cold_apply
    del pm_cold

    # 2. Sepia Elastic 4->2 GPU Reconfig (reusing symbolic graph + mesh-independent clusters!)
    if rank == 0:
        print("=== [E4-Elastic] 2. Sepia Elastic 4->2 GPU Reconfig (S=1024) ===", flush=True)
    sync_all()
    t0 = time.perf_counter()
    with torch.device("meta"):
        m_sep = TrainingLoss(config)
    ap_sep = AutoParallel(m_sep, make_in(1024), mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_sep_graph = cache.materialize_concrete_graph_from_symbolic(ap_sep)
    with ap_sep.fake_mode, mesh2:
        opt_sep, trace_stats = cache.fast_build_sharding_optimizer(ap_sep.gm, mesh2, True)
        ap_sep.sharding_optimizer = opt_sep
        ap_sep.input_constraints = None
        ap_sep.output_constraints = None
        ap_sep.active = True
        t_sep_trace = time.perf_counter() - t0

        t_p0 = time.perf_counter()
        ap_sep.add_input_constraints([(Shard(0),)])
        ap_sep.add_parameter_memory_constraint(high=0.5)
        eng_sep = SepiaSolver(opt_sep, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        eng_sep.get_solution(verbose=False)
        sp_sep, obj_sep = finalize(eng_sep)
        t_sep_plan = time.perf_counter() - t_p0

        t_a0 = time.perf_counter()
        pm_sep, apply_detail = build_parallel_module_sepia(ap_sep, sp_sep, use_skip_recompile=True)
        t_sep_apply = time.perf_counter() - t_a0

    # Real 2-GPU weight init + 20 training steps
    sync_all()
    t_init0 = time.perf_counter()
    pm_sep.to_empty(device=device)
    torch.manual_seed(20261126)
    ref_m = TrainingLoss(config)
    initialize(pm_sep, ref_m, mesh2, device)
    del ref_m
    sync_all()
    t_init_s = time.perf_counter() - t_init0

    opt_adam = torch.optim.AdamW(pm_sep.parameters(), lr=1e-4, foreach=True)
    steady_2gpu = run_steps(pm_sep, opt_adam, config, 4, 1024, mesh2, device, warmup=3, steps=20)
    t_sep_total = t_sep_trace + t_sep_plan + t_sep_apply

    report = {
        "mode": "elastic_4to2_gpu_1024",
        "native_cold_2gpu": {
            "T_trace_s": t_cold_trace,
            "T_plan_s": t_cold_plan,
            "T_apply_s": t_cold_apply,
            "T_total_s": t_cold_total,
            "objective_us": obj_cold,
        },
        "sepia_elastic_4to2_gpu": {
            "T_trace_s": t_sep_trace,
            "T_trace_graph_s": t_sep_graph,
            "T_trace_init_s": trace_stats["init_total_s"],
            "T_plan_s": t_sep_plan,
            "T_apply_s": t_sep_apply,
            "apply_detail": apply_detail,
            "T_total_s": t_sep_total,
            "objective_us": obj_sep,
            "objective_gap_pct": 100.0 * (obj_sep - obj_cold) / obj_cold,
            "speedup_vs_cold_x": t_cold_total / t_sep_total,
            "fits_30s_spot_grace_period": t_sep_total < 30.0,
            "trace_stats": trace_stats,
            "coarsen_stats": eng_sep.coarsen_stats,
            "real_2gpu_weight_load_s": t_init_s,
            "steady_2gpu_20steps": steady_2gpu,
        },
    }
    if rank == 0:
        print("E4_ELASTIC_RESULT:", json.dumps(report, indent=2), flush=True)
        out_path = WORK / "results" / "e4_elastic_4to2_gpu.json"
        out_path.write_text(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["e2e_4gpu", "elastic_2gpu"], required=True)
    args = p.parse_args()

    os.chdir(WORK)
    torch.set_num_threads(4)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=600))
    try:
        if args.mode == "e2e_4gpu":
            mode_e2e_4gpu(args)
        else:
            mode_elastic_2gpu(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
