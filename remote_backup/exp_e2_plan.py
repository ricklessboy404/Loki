"""Experiment E2: T_plan Graph Coarsening + General P_old Migration-Aware & Anti-OOM Planning."""
import json
import math
import os
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
sys.path[:0] = [str(WORK / "upstream"), str(WORK)]

import torch
import torch.distributed as dist
from torch._functorch._aot_autograd.fx_utils import get_param_nodes
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import AutoConfig

from autoparallel.api import AutoParallel
from autoparallel.approximate_sharding import ApproximateShardingSolver
from autoparallel.cost_models.compute_estimation import estimate_strategy_runtime_cost
from controlled import assignment, diagnostics, finalize, save_exact
from plan_3090 import TrainingLoss, calibrated_model
from sepia_plan import (
    SepiaSolver,
    estimate_adaptive_param_budget_high,
    fast_estimate_strategy_runtime_cost,
)


def verify_fast_cost_exactness(opt):
    """Verify fast_estimate_strategy_runtime_cost == estimate_strategy_runtime_cost on 80 sample nodes."""
    checked = 0
    max_diff = 0.0
    for node in opt.nodes:
        if node.op != "call_function" or node not in opt.strats:
            continue
        strats = opt.strats[node].strategies
        if not strats:
            continue
        s = strats[0]
        c_ref = float(estimate_strategy_runtime_cost(node, s))
        c_fast = float(fast_estimate_strategy_runtime_cost(node, s))
        max_diff = max(max_diff, abs(c_ref - c_fast))
        checked += 1
        if checked >= 80:
            break
    return {"checked_nodes": checked, "max_abs_diff_us": max_diff}


def main():
    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)
    calibrated_model(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh4 = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    report = {}

    # 1. Standard 4-GPU S=1024 -> S=2048 comparison (B1-Full vs E2a-Coarsen vs E2b-GeneralPold)
    print("=== [E2] Part 1: 4-GPU S=1024 -> S=2048 ===", flush=True)
    with torch.device("meta"):
        model = TrainingLoss(config)
    def in_2k():
        return torch.randint(config.vocab_size, (4, 2048), device="cuda")

    with AutoParallel(
        model, in_2k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap:
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)
        opt = ap.sharding_optimizer
        old = assignment(opt, WORK / "results" / "old.exact.json")

        report["fast_cost_verification"] = verify_fast_cost_exactness(opt)
        print("FAST_COST_VERIFY:", report["fast_cost_verification"], flush=True)

        # B1-Full (uncoarsened baseline)
        t0 = time.perf_counter()
        eng_full = ApproximateShardingSolver(opt, candidate_limit=None)
        eng_full.get_solution(verbose=False)
        t_full = time.perf_counter() - t0
        _, val_full = finalize(eng_full)
        diag_full = diagnostics(opt, eng_full, old, pinned=False)
        report["B1-Full"] = {
            "plan_s": t_full,
            "build_s": eng_full.result.build_s,
            "solve_s": eng_full.result.solve_s,
            "groups": len(eng_full.groups),
            "objective_us": val_full,
            "changed_parameter_nodes": diag_full["changed_parameter_nodes"],
            "changed_parameter_elements": diag_full["changed_parameter_elements"],
            "boundary_comm_us": diag_full["boundary_communication_us"],
        }
        print("E2_B1_FULL:", json.dumps(report["B1-Full"]), flush=True)

        # E2a-Coarsen (coarsening + fast cost, cold start, no P_old)
        t0 = time.perf_counter()
        eng_c = SepiaSolver(
            opt, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35
        )
        eng_c.get_solution(verbose=False)
        t_c = time.perf_counter() - t0
        _, val_c = finalize(eng_c)
        diag_c = diagnostics(opt, eng_c, old, pinned=False)
        save_exact(opt, eng_c, WORK / "results" / "e2a_coarsen.exact.json")
        report["E2a-Coarsen"] = {
            "plan_s": t_c,
            "build_s": eng_c.result.build_s,
            "solve_s": eng_c.result.solve_s,
            "coarsen_stats": eng_c.coarsen_stats,
            "bp_iters_used": getattr(eng_c, "_bp_last_iter", None),
            "objective_us": val_c,
            "objective_gap_pct": 100.0 * (val_c - val_full) / val_full,
            "changed_parameter_nodes": diag_c["changed_parameter_nodes"],
            "changed_parameter_elements": diag_c["changed_parameter_elements"],
            "speedup_vs_full_x": t_full / t_c,
        }
        print("E2a_COARSEN:", json.dumps(report["E2a-Coarsen"]), flush=True)

        # E2b-GeneralPold (coarsening + fast cost + general P_old soft amortized migration cost, NO hardcoded layers/params!)
        t0 = time.perf_counter()
        eng_g = SepiaSolver(
            opt,
            old_assign=old,
            enable_coarsening=True,
            enable_fast_cost=True,
            amortize_steps=30,
            byte_freeze_threshold=0.0,
            bp_patience=35,
        )
        eng_g.get_solution(verbose=False)
        t_g = time.perf_counter() - t0
        _, val_g = finalize(eng_g)
        diag_g = diagnostics(opt, eng_g, old, pinned=False)
        save_exact(opt, eng_g, WORK / "results" / "e2b_general_pold.exact.json")
        report["E2b-GeneralPold"] = {
            "plan_s": t_g,
            "build_s": eng_g.result.build_s,
            "solve_s": eng_g.result.solve_s,
            "coarsen_stats": eng_g.coarsen_stats,
            "bp_iters_used": getattr(eng_g, "_bp_last_iter", None),
            "objective_us": val_g,
            "objective_gap_pct": 100.0 * (val_g - val_full) / val_full,
            "changed_parameter_nodes": diag_g["changed_parameter_nodes"],
            "changed_parameter_elements": diag_g["changed_parameter_elements"],
            "graph_param_strategy_changes": diag_g["graph_parameter_strategy_changes"],
            "speedup_vs_full_x": t_full / t_g,
        }
        print("E2b_GENERAL_POLD:", json.dumps(report["E2b-GeneralPold"]), flush=True)

    # 2. Adaptive Memory Budget & Anti-OOM Scenario:
    # Suppose P_old at S=1024 ran with relaxed param memory (high=1.0, replicated params),
    # then sequence jumps to S=4096 (or S=8192) where activation memory forces sharding params!
    print("=== [E2] Part 2: Adaptive Memory Budget / Anti-OOM at S=1024 -> S=4096 & S=8192 ===", flush=True)
    oom_report = {}
    # First obtain a high=1.0 (replicated-allowed) old plan at S=1024
    with torch.device("meta"):
        m_1k_rep = TrainingLoss(config)
    def in_1k():
        return torch.randint(config.vocab_size, (4, 1024), device="cuda")
    with AutoParallel(m_1k_rep, in_1k, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True) as ap1:
        ap1.add_input_constraints([(Shard(0), Replicate())])
        ap1.add_parameter_memory_constraint(high=1.0)
        opt1 = ap1.sharding_optimizer
        eng1 = SepiaSolver(opt1, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        eng1.get_solution(verbose=False)
        finalize(eng1)
        save_exact(opt1, eng1, WORK / "results" / "old_high1_1k.exact.json")
        oom_report["old_1k_high1_budget_est"] = estimate_adaptive_param_budget_high(opt1)
        oom_report["old_1k_high1_param_mem_ratio"] = eng1._current_memory() / max(len(get_param_nodes(opt1.graph)), 1)

    for seq_len in (2048, 4096, 8192):
        with torch.device("meta"):
            m_s = TrainingLoss(config)
        def in_s(L=seq_len):
            return torch.randint(config.vocab_size, (4, L), device="cuda")
        with AutoParallel(m_s, in_s, mesh4, mp, cost_model="measured", solver="approx", repeated_subgraphs=True) as aps:
            aps.add_input_constraints([(Shard(0), Replicate())])
            opt_s = aps.sharding_optimizer
            budget_info = estimate_adaptive_param_budget_high(opt_s)
            rec_high = budget_info["recommended_high"]
            aps.add_parameter_memory_constraint(high=rec_high)
            old_rep = assignment(opt_s, WORK / "results" / "old_high1_1k.exact.json")

            t0 = time.perf_counter()
            eng_s = SepiaSolver(
                opt_s,
                old_assign=old_rep,
                enable_coarsening=True,
                enable_fast_cost=True,
                amortize_steps=30,
                byte_freeze_threshold=0.0,
                bp_patience=35,
            )
            eng_s.get_solution(verbose=False)
            t_s = time.perf_counter() - t0
            _, val_s = finalize(eng_s)
            diag_s = diagnostics(opt_s, eng_s, old_rep, pinned=False)
            save_exact(opt_s, eng_s, WORK / "results" / f"e2_adaptive_{seq_len}.exact.json")
            oom_report[f"S={seq_len}"] = {
                "budget_est": budget_info,
                "plan_s": t_s,
                "active_groups": eng_s.coarsen_stats["active_groups_domain_gt_1"],
                "avg_param_mem_ratio": eng_s._current_memory() / max(len(get_param_nodes(opt_s.graph)), 1),
                "changed_parameter_nodes": diag_s["changed_parameter_nodes"],
                "changed_parameter_elements": diag_s["changed_parameter_elements"],
                "objective_us": val_s,
            }
            print(f"E2_ADAPTIVE S={seq_len}:", json.dumps(oom_report[f"S={seq_len}"]), flush=True)

    report["adaptive_oom_tests"] = oom_report
    dist.destroy_process_group()

    # 3. Elastic 2-GPU (Mesh=(2,)) Planning Speedup
    print("=== [E2] Part 3: Elastic 2-GPU (Mesh=(2,)) Planning ===", flush=True)
    calibrated_model(2)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=2)
    mesh2 = init_device_mesh("cuda", (2,), mesh_dim_names=("outer",))
    with torch.device("meta"):
        m_2g = TrainingLoss(config)
    with AutoParallel(m_2g, in_1k, mesh2, mp, cost_model="measured", solver="approx", repeated_subgraphs=True) as ap2:
        ap2.add_input_constraints([(Shard(0),)])
        ap2.add_parameter_memory_constraint(high=0.5)
        opt2 = ap2.sharding_optimizer

        t0 = time.perf_counter()
        eng2_full = ApproximateShardingSolver(opt2, candidate_limit=None)
        eng2_full.get_solution(verbose=False)
        t2_full = time.perf_counter() - t0
        _, val2_full = finalize(eng2_full)

        t0 = time.perf_counter()
        eng2_sepia = SepiaSolver(opt2, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        eng2_sepia.get_solution(verbose=False)
        t2_sepia = time.perf_counter() - t0
        _, val2_sepia = finalize(eng2_sepia)
        save_exact(opt2, eng2_sepia, WORK / "results" / "e2_2gpu_1k.exact.json")

        report["elastic_2gpu_1k"] = {
            "full_plan_s": t2_full,
            "full_groups": len(eng2_full.groups),
            "full_obj_us": val2_full,
            "sepia_plan_s": t2_sepia,
            "sepia_coarsen_stats": eng2_sepia.coarsen_stats,
            "sepia_obj_us": val2_sepia,
            "objective_gap_pct": 100.0 * (val2_sepia - val2_full) / val2_full,
            "speedup_x": t2_full / t2_sepia,
        }
        print("E2_ELASTIC_2GPU:", json.dumps(report["elastic_2gpu_1k"]), flush=True)

    (WORK / "results" / "e2_plan_and_oom.json").write_text(json.dumps(report, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
