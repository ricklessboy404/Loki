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
from sepia_apply import skip_redundant_gm_recompile
from loki_apply import templated_apply_placement_common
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


def cold(mesh):
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cache = SepiaCompilerCache()
    compiled_cache = {}  # seq_len -> (pm_template_builder_info / pm)
    report = {"mode": "e2e_4gpu", "transitions": []}

    # --- Cold startup at S=1024 ---
    if False:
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

    old_map = {n.name: idx for n, idx in extract_old_assign_from_opt(opt_1k, eng_1k).items()}
    return cache,pm_cur,old_map
def prepare(cache,mesh,target_L,old_assign_by_name,received=None,portable=False):
    t_start=time.perf_counter()
    config=AutoConfig.from_pretrained('qwen',local_files_only=True)
    mp=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32)
    def make_in(L):
        return lambda: torch.randint(config.vocab_size,(4,L),device='cuda')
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
        if received is None:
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
            choices={n.name:opt_new.strats[n].strategies.index(v) for n,v in opt_new._extract_and_validate_solution().items()}
        else:
            indices={n:opt_new.strats[n].strategies[received[n.name]] for n in opt_new.strats if n.name in received}
            sp_new=opt_new._to_orig_solution(indices)
            choices=received
        t_plan = time.perf_counter() - t_p0

        # E3: Templated Lowering + Skip Redundant Recompile
        t_a0 = time.perf_counter()
        if portable:
            from loki_handoff import pack
            import torch.compiler.config as cc
            with cc.patch(compile_on_one_rank=True):
                pm_new, apply_detail = build_parallel_module_sepia(ap_new, sp_new, use_skip_recompile=True)
                pm_new._loki_bundle = pack(ap_new.joint_with_descriptors,pm_new)
        else:
            pm_new, apply_detail = build_parallel_module_sepia(ap_new, sp_new, use_skip_recompile=True)
        t_apply = time.perf_counter() - t_a0

    return pm_new,choices,(t_trace,t_plan,t_apply)

def publish(cache,grid,length,old):
    try:
        mod,indices,parts=prepare(cache,grid,length,old,portable=True)
        package=mod._loki_bundle
        del mod._loki_bundle
        return mod,indices,parts,package,None
    except Exception as exc:
        import traceback
        reason=traceback.format_exc()
        print("Portable graph export failed; timing local rank binding",reason,flush=True)
    mod,indices,parts=prepare(cache,grid,length,old)
    return mod,indices,parts,None,reason
