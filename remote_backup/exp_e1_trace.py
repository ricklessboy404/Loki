"""Experiment E1: T_trace Compression (Symbolic Graph Reuse + Strategy Skeleton & Cluster Reuse)."""
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
sys.path[:0] = [str(WORK / "upstream"), str(WORK)]

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import AutoConfig

from autoparallel.api import AutoParallel
from autoparallel.optimize_sharding import ShardingOptimizer
from controlled import strategy_key
from plan_3090 import TrainingLoss, calibrated_model
from sepia_trace import SepiaCompilerCache


def tensor_sig(val):
    if isinstance(val, torch.Tensor):
        return ("T", tuple(int(x) for x in val.shape), str(val.dtype))
    if isinstance(val, (list, tuple)):
        return ("S", tuple(tensor_sig(x) for x in val))
    return ("O", str(type(val).__name__))


def compare_optimizers(opt_ref: ShardingOptimizer, opt_fast: ShardingOptimizer):
    nodes_ref = [n for n in opt_ref.nodes if n.op != "output"]
    nodes_fast = [n for n in opt_fast.nodes if n.op != "output"]
    if len(nodes_ref) != len(nodes_fast):
        return {
            "node_count_match": False,
            "ref_nodes": len(nodes_ref),
            "fast_nodes": len(nodes_fast),
            "exact_strategy_match_pct": 0.0,
        }
    shape_matches = 0
    strat_count_matches = 0
    strat_exact_matches = 0
    mismatches = []
    for nr, nf in zip(nodes_ref, nodes_fast):
        sr_val = tensor_sig(nr.meta.get("val"))
        sf_val = tensor_sig(nf.meta.get("val"))
        if sr_val == sf_val:
            shape_matches += 1
        kr = [strategy_key(s) for s in opt_ref.strats[nr].strategies]
        kf = [strategy_key(s) for s in opt_fast.strats[nf].strategies]
        if len(kr) == len(kf):
            strat_count_matches += 1
        if kr == kf:
            strat_exact_matches += 1
        elif len(mismatches) < 5:
            mismatches.append({"node": nr.name, "ref_len": len(kr), "fast_len": len(kf)})
    total = len(nodes_ref)
    return {
        "node_count_match": True,
        "total_strategy_nodes": total,
        "shape_dtype_match_pct": 100.0 * shape_matches / total,
        "strat_count_match_pct": 100.0 * strat_count_matches / total,
        "strat_exact_match_pct": 100.0 * strat_exact_matches / total,
        "cluster_links_ref": len(opt_ref.cluster_links),
        "cluster_links_fast": len(opt_fast.cluster_links),
        "mismatches_sample": mismatches,
    }


def main():
    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)
    calibrated_model(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh4 = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cache = SepiaCompilerCache()
    report = {}

    # 1. Cold startup at S=1024 with dynamic=True to populate symbolic graph template + (2,2) skeleton
    print("=== [E1] Step 1: Cold symbolic startup at 4-GPU S=1024 ===", flush=True)
    with torch.device("meta"):
        m_sym = TrainingLoss(config)
    def in_1k():
        return torch.randint(config.vocab_size, (4, 1024), device="cuda")

    t0 = time.perf_counter()
    ap_sym = AutoParallel(
        m_sym, in_1k, mesh4, mp,
        dynamic=True, cost_model="measured", solver="approx", repeated_subgraphs=True,
    )
    with ap_sym:
        t_cold_sym = time.perf_counter() - t0
        cache.populate_from_symbolic_build(ap_sym)

    # Materialize concrete S=1024 from symbolic template and record its clean static optimizer skeleton
    with torch.device("meta"):
        m_1k = TrainingLoss(config)
    ap_1k_mat = AutoParallel(m_1k, in_1k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_mat_1k = cache.materialize_concrete_graph_from_symbolic(ap_1k_mat)
    with ap_1k_mat.fake_mode, mesh4:
        opt_1k_ref = ShardingOptimizer(
            ap_1k_mat.gm, mesh4, True, repeated_subgraphs=True, fast_build=True, build_pulp=False, build_costs=False
        )
    cache.record_optimizer_skeleton(opt_1k_ref)

    report["cold_symbolic_1k"] = {
        "cold_symbolic_trace_s": t_cold_sym,
        "materialize_1k_s": t_mat_1k,
        "init_1k_cold_s": opt_1k_ref.profile["timings"]["init_total_s"],
        "cluster_links": len(opt_1k_ref.cluster_links),
        "total_nodes": len(list(ap_1k_mat.gm.graph.nodes)),
    }
    print("COLD_SYM_1K:", json.dumps(report["cold_symbolic_1k"]), flush=True)

    # 2. Online transition A: 4-GPU S=1024 -> S=2048 (never saw 2048 before!)
    print("=== [E1] Step 2: 4-GPU S=1024 -> S=2048 (Cold vs Sepia-Trace) ===", flush=True)
    def in_2k():
        return torch.randint(config.vocab_size, (4, 2048), device="cuda")

    # Cold baseline at S=2048
    with torch.device("meta"):
        m_2k_cold = TrainingLoss(config)
    t0 = time.perf_counter()
    ap_2k_cold = AutoParallel(m_2k_cold, in_2k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_2k_cold:
        t_cold_2k_total = time.perf_counter() - t0
        t_cold_2k_init = ap_2k_cold.sharding_optimizer.profile["timings"]["init_total_s"]
        t_cold_2k_graph = t_cold_2k_total - t_cold_2k_init
        opt_2k_cold = ap_2k_cold.sharding_optimizer

    # Sepia-Trace at S=2048 (materialized from symbolic template + skeleton reuse!)
    with torch.device("meta"):
        m_2k_fast = TrainingLoss(config)
    ap_2k_fast = AutoParallel(m_2k_fast, in_2k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_fast_graph_2k = cache.materialize_concrete_graph_from_symbolic(ap_2k_fast)
    with ap_2k_fast.fake_mode, mesh4:
        opt_2k_fast, fast_stats_2k = cache.fast_build_sharding_optimizer(ap_2k_fast.gm, mesh4, True)
    t_fast_total_2k = t_fast_graph_2k + fast_stats_2k["init_total_s"]
    eq_2k = compare_optimizers(opt_2k_cold, opt_2k_fast)

    report["transition_4gpu_1k_to_2k"] = {
        "cold_graph_s": t_cold_2k_graph,
        "cold_init_s": t_cold_2k_init,
        "cold_trace_total_s": t_cold_2k_total,
        "sepia_graph_s": t_fast_graph_2k,
        "sepia_init_s": fast_stats_2k["init_total_s"],
        "sepia_trace_total_s": t_fast_total_2k,
        "speedup_trace_x": t_cold_2k_total / t_fast_total_2k,
        "speedup_init_x": t_cold_2k_init / fast_stats_2k["init_total_s"],
        "sepia_init_detail": fast_stats_2k,
        "equivalence": eq_2k,
    }
    print("E1_4GPU_2K:", json.dumps(report["transition_4gpu_1k_to_2k"], indent=2), flush=True)

    # 3. Online transition B: 4-GPU S=1024 -> S=4096 (unseen longer shape!)
    print("=== [E1] Step 3: 4-GPU S=1024 -> S=4096 (Sepia-Trace vs Cold) ===", flush=True)
    def in_4k():
        return torch.randint(config.vocab_size, (4, 4096), device="cuda")

    with torch.device("meta"):
        m_4k_cold = TrainingLoss(config)
    t0 = time.perf_counter()
    ap_4k_cold = AutoParallel(m_4k_cold, in_4k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_4k_cold:
        t_cold_4k_total = time.perf_counter() - t0
        t_cold_4k_init = ap_4k_cold.sharding_optimizer.profile["timings"]["init_total_s"]
        opt_4k_cold = ap_4k_cold.sharding_optimizer

    with torch.device("meta"):
        m_4k_fast = TrainingLoss(config)
    ap_4k_fast = AutoParallel(m_4k_fast, in_4k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_fast_graph_4k = cache.materialize_concrete_graph_from_symbolic(ap_4k_fast)
    with ap_4k_fast.fake_mode, mesh4:
        opt_4k_fast, fast_stats_4k = cache.fast_build_sharding_optimizer(ap_4k_fast.gm, mesh4, True)
    t_fast_total_4k = t_fast_graph_4k + fast_stats_4k["init_total_s"]
    eq_4k = compare_optimizers(opt_4k_cold, opt_4k_fast)

    report["transition_4gpu_1k_to_4k"] = {
        "cold_trace_total_s": t_cold_4k_total,
        "cold_init_s": t_cold_4k_init,
        "sepia_graph_s": t_fast_graph_4k,
        "sepia_init_s": fast_stats_4k["init_total_s"],
        "sepia_trace_total_s": t_fast_total_4k,
        "speedup_trace_x": t_cold_4k_total / t_fast_total_4k,
        "sepia_init_detail": fast_stats_4k,
        "equivalence": eq_4k,
    }
    print("E1_4GPU_4K:", json.dumps(report["transition_4gpu_1k_to_4k"], indent=2), flush=True)

    dist.destroy_process_group()

    # 4. Elastic device shrink transition C: Mesh (2,2) -> Mesh (2,), S=1024
    print("=== [E1] Step 4: Elastic Mesh (2,2) -> (2,) at S=1024 ===", flush=True)
    calibrated_model(2)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    mesh2 = init_device_mesh("cuda", (2,), mesh_dim_names=("outer",))

    with torch.device("meta"):
        m_2g_cold = TrainingLoss(config)
    t0 = time.perf_counter()
    ap_2g_cold = AutoParallel(m_2g_cold, in_1k, mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    with ap_2g_cold:
        t_cold_2g_total = time.perf_counter() - t0
        t_cold_2g_init = ap_2g_cold.sharding_optimizer.profile["timings"]["init_total_s"]
        opt_2g_cold = ap_2g_cold.sharding_optimizer

    with torch.device("meta"):
        m_2g_fast = TrainingLoss(config)
    ap_2g_fast = AutoParallel(m_2g_fast, in_1k, mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True)
    t_fast_graph_2g = cache.materialize_concrete_graph_from_symbolic(ap_2g_fast)
    with ap_2g_fast.fake_mode, mesh2:
        opt_2g_fast, fast_stats_2g = cache.fast_build_sharding_optimizer(ap_2g_fast.gm, mesh2, True)
    t_fast_total_2g = t_fast_graph_2g + fast_stats_2g["init_total_s"]
    eq_2g = compare_optimizers(opt_2g_cold, opt_2g_fast)

    report["transition_elastic_4gpu_to_2gpu_1k"] = {
        "cold_trace_total_s": t_cold_2g_total,
        "cold_init_s": t_cold_2g_init,
        "sepia_graph_s": t_fast_graph_2g,
        "sepia_init_s": fast_stats_2g["init_total_s"],
        "sepia_trace_total_s": t_fast_total_2g,
        "speedup_trace_x": t_cold_2g_total / t_fast_total_2g,
        "sepia_init_detail": fast_stats_2g,
        "equivalence": eq_2g,
    }
    print("E1_ELASTIC_2GPU:", json.dumps(report["transition_elastic_4gpu_to_2gpu_1k"], indent=2), flush=True)

    (WORK / "results" / "e1_trace_ablation.json").write_text(json.dumps(report, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
