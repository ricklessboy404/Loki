"""Experiment P2-B: Pure-CPU Large-Model & Multi-GPU Compilation Scaling (0.6B/4-GPU -> 8B/16-GPU)."""
import argparse
import ctypes
from ctypes import wintypes
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import p2_compat

p2_compat.setup_env()

OUT_PATH = WORK.parent / "experiment_results" / "p2b_cpu_scaling.json"

CONFIGS = [
    {
        "id": "qwen3_0.6b_4gpu",
        "label": "Qwen3-0.6B (4 GPU, 2x2)",
        "family": "qwen3",
        "layers": 28,
        "mesh_shape": (2, 2),
        "mesh_names": ("outer", "inner"),
        "batch": 4,
        "s_old": 1024,
        "s_new": 2048,
        "hw": "rtx3090_calibrated",
        "num_nodes": 1,
        "gpus_per_node": 4,
        "ac": False,
        "strategy_radius": None,
    },
    {
        "id": "qwen3_4b_8gpu",
        "label": "Qwen3-4B (8 GPU, 4x2)",
        "family": "qwen3_4b",
        "layers": 36,
        "mesh_shape": (4, 2),
        "mesh_names": ("dp", "tp"),
        "batch": 8,
        "s_old": 2048,
        "s_new": 4096,
        "hw": "h100",
        "num_nodes": 1,
        "gpus_per_node": 8,
        "ac": False,
        "strategy_radius": None,
    },
    {
        "id": "llama3_8b_8gpu",
        "label": "LLaMA-3-8B + AC (8 GPU, 4x2)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (4, 2),
        "mesh_names": ("dp", "tp"),
        "batch": 8,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 1,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
    {
        "id": "llama3_8b_16gpu_2d",
        "label": "LLaMA-3-8B + AC (16 GPU, 8x2, 2 nodes)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (8, 2),
        "mesh_names": ("dp", "tp"),
        "batch": 16,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 2,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
    {
        "id": "llama3_8b_16gpu_3d",
        "label": "LLaMA-3-8B + AC (16 GPU, 2x4x2 3D, 2 nodes)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (2, 4, 2),
        "mesh_names": ("dp_inter", "dp_intra", "tp"),
        "batch": 16,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 2,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
]


def get_peak_rss_mib() -> float:
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    h = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return pmc.PeakWorkingSetSize / (1024 * 1024)


def _build_model_and_vocab(cfg):
    import torch
    from transformers import AutoConfig
    from autoparallel._testing.models.llama3 import Transformer, TransformerModelArgs, apply_ac
    from plan_3090 import TrainingLoss

    if cfg["family"] == "qwen3":
        qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
        with torch.device("meta"):
            m = TrainingLoss(qcfg)
        return m, qcfg.vocab_size

    if cfg["family"] == "qwen3_4b":
        qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
        qcfg.hidden_size = 2560
        qcfg.intermediate_size = 9728
        qcfg.num_hidden_layers = 36
        qcfg.num_attention_heads = 32
        qcfg.num_key_value_heads = 8
        qcfg.head_dim = 128
        qcfg.layer_types = ["full_attention"] * 36
        qcfg.max_position_embeddings = max(40960, cfg["s_new"])
        with torch.device("meta"):
            m = TrainingLoss(qcfg)
        return m, qcfg.vocab_size

    if cfg["family"] == "llama3_8b":
        args = TransformerModelArgs(
            dim=4096,
            n_layers=32,
            n_heads=32,
            n_kv_heads=8,
            ffn_dim_multiplier=1.3,
            multiple_of=1024,
            rope_theta=500000,
            vocab_size=128256,
            max_seq_len=max(cfg["s_old"], cfg["s_new"]),
        )

        class LlamaLoss(torch.nn.Module):
            def __init__(self, margs):
                super().__init__()
                self.model = Transformer(margs)

            def forward(self, tokens):
                logits = self.model(tokens)
                return torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                    tokens[:, 1:].reshape(-1),
                )

        with torch.device("meta"):
            m = LlamaLoss(args)
            if cfg["ac"]:
                apply_ac(m.model, mode="selective", selective_ac_option="op")
        return m, args.vocab_size

    raise ValueError(f"Unknown family: {cfg['family']}")


def _setup_hw_and_pg(cfg):
    import math
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from autoparallel.cost_models.collective_runtime_estimation import set_nccl_topo_config
    from autoparallel.cost_models.nccl_cost_model import h100_topo_config
    from plan_3090 import calibrated_model

    world_size = math.prod(cfg["mesh_shape"])
    if cfg["hw"] == "rtx3090_calibrated":
        p2_compat.set_simulated_device("NVIDIA GeForce RTX 3090")
        calibrated_model(world_size)
        cost_model = "measured"
    else:
        p2_compat.set_simulated_device("NVIDIA H100 80GB HBM3", capability=(9, 0))
        set_nccl_topo_config(
            h100_topo_config(num_nodes=cfg["num_nodes"], gpus_per_node=cfg["gpus_per_node"])
        )
        cost_model = "nccl"

    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world_size)
    mesh = init_device_mesh("cuda", cfg["mesh_shape"], mesh_dim_names=cfg["mesh_names"])
    return mesh, cost_model


def run_worker(cfg_id: str, mode: str):
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from autoparallel.api import (
        AutoParallel,
        aot_compile_joint_with_descriptors,
        mark_fsdp_all_gather_recomputation,
    )
    from autoparallel.approximate_sharding import ApproximateShardingSolver
    from autoparallel.optimize_sharding import ShardingOptimizer
    from controlled import finalize
    from loki_apply import skip_redundant_gm_recompile, templated_apply_placement_common
    from loki_plan import LokiSolver
    from loki_trace import LokiCompilerCache

    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)

    cfg = next(c for c in CONFIGS if c["id"] == cfg_id)
    mesh, cost_model = _setup_hw_and_pg(cfg)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    in_constraint = [(Shard(0),) + (Replicate(),) * (mesh.ndim - 1)]

    if mode == "native":
        m, vocab_size = _build_model_and_vocab(cfg)
        in_fn = lambda: torch.randint(vocab_size, (cfg["batch"], cfg["s_new"]), device="cuda")

        t0 = time.perf_counter()
        with AutoParallel(
            m,
            in_fn,
            mesh,
            mp,
            cost_model=cost_model,
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=cfg["strategy_radius"],
        ) as ap:
            t_trace = time.perf_counter() - t0
            t_opt_init = float(ap.sharding_optimizer.profile["timings"].get("init_total_s", 0.0))
            t_graph = max(0.0, t_trace - t_opt_init)

            ap.add_input_constraints(in_constraint)
            ap.add_parameter_memory_constraint(high=0.25)

            t_p0 = time.perf_counter()
            eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
            eng.get_solution(verbose=False)
            t_plan = time.perf_counter() - t_p0
            sp, obj_us = finalize(eng)

            t_a0 = time.perf_counter()
            ap._apply_placement_common(sp)
            t_ac = time.perf_counter() - t_a0
            mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
            t_aot0 = time.perf_counter()
            fw_fn = functools.partial(ap.compiler_fn, tag_forward=True)
            aot_compile_joint_with_descriptors(
                ap.joint_with_descriptors, fw_compiler=fw_fn, bw_compiler=ap.compiler_fn
            )
            t_aot = time.perf_counter() - t_aot0
            t_apply = time.perf_counter() - t_a0

            out = {
                "mode": "native",
                "cfg_id": cfg_id,
                "fx_nodes": len(ap.gm.graph.nodes),
                "parallel_nodes": len(ap.parallel_gm.graph.nodes),
                "T_trace_s": t_trace,
                "T_trace_graph_s": t_graph,
                "T_trace_init_s": t_opt_init,
                "T_plan_s": t_plan,
                "T_plan_build_s": eng.result.build_s,
                "T_plan_solve_s": eng.result.solve_s,
                "groups": len(eng.groups),
                "objective_us": obj_us,
                "T_apply_s": t_apply,
                "T_apply_common_s": t_ac,
                "T_apply_aot_s": t_aot,
                "T_total_s": t_trace + t_plan + t_apply,
                "peak_rss_mib": get_peak_rss_mib(),
            }
        print("RESULT_JSON:" + json.dumps(out), flush=True)
        return

    if mode == "loki":
        cache = LokiCompilerCache()

        # Cold 1: symbolic build
        m_sym, vocab_size = _build_model_and_vocab(cfg)
        in_old = lambda: torch.randint(vocab_size, (cfg["batch"], cfg["s_old"]), device="cuda")
        t_c0 = time.perf_counter()
        ap_sym = AutoParallel(
            m_sym,
            in_old,
            mesh,
            mp,
            dynamic=True,
            cost_model=cost_model,
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=cfg["strategy_radius"],
        )
        with ap_sym:
            cache.populate_from_symbolic_build(ap_sym)
        t_cold_sym = time.perf_counter() - t_c0

        # Cold 2: initial S_old materialize + skeleton + P_old solve
        m_old, _ = _build_model_and_vocab(cfg)
        ap_old = AutoParallel(
            m_old,
            in_old,
            mesh,
            mp,
            cost_model=cost_model,
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=cfg["strategy_radius"],
        )
        cache.materialize_concrete_graph_from_symbolic(ap_old)
        with ap_old.fake_mode, mesh:
            opt_old = ShardingOptimizer(
                ap_old.gm,
                mesh,
                True,
                repeated_subgraphs=True,
                fast_build=True,
                build_pulp=False,
                build_costs=False,
            )
            ap_old.sharding_optimizer = opt_old
            ap_old.input_constraints = None
            ap_old.output_constraints = None
            ap_old.active = True
            cache.record_optimizer_skeleton(opt_old)
            ap_old.add_input_constraints(in_constraint)
            ap_old.add_parameter_memory_constraint(high=0.25)
            eng_old = LokiSolver(
                opt_old, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35
            )
            eng_old.get_solution(verbose=False)
            old_map_by_name = {
                n.name: eng_old.cur_out[opt_old.node_map[n]]
                for n in opt_old.strats
                if n.op != "output" and opt_old.node_map[n] in eng_old.cur_out
            }

        # Online transition: S_old -> S_new
        m_new, _ = _build_model_and_vocab(cfg)
        in_new = lambda: torch.randint(vocab_size, (cfg["batch"], cfg["s_new"]), device="cuda")

        t0 = time.perf_counter()
        ap_new = AutoParallel(
            m_new,
            in_new,
            mesh,
            mp,
            cost_model=cost_model,
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=cfg["strategy_radius"],
        )
        t_mat = cache.materialize_concrete_graph_from_symbolic(ap_new)
        with ap_new.fake_mode, mesh:
            opt_new, trace_stats = cache.fast_build_sharding_optimizer(ap_new.gm, mesh, True)
            ap_new.sharding_optimizer = opt_new
            ap_new.input_constraints = None
            ap_new.output_constraints = None
            ap_new.active = True
            t_trace = time.perf_counter() - t0

            t_p0 = time.perf_counter()
            ap_new.add_input_constraints(in_constraint)
            ap_new.add_parameter_memory_constraint(high=0.25)
            old_map = {
                opt_new.node_map[n]: old_map_by_name[n.name]
                for n in opt_new.nodes
                if n.name in old_map_by_name
                and n.op != "output"
                and old_map_by_name[n.name] < len(opt_new.strats[n].strategies)
            }
            eng_new = LokiSolver(
                opt_new,
                old_assign=old_map,
                enable_coarsening=True,
                enable_fast_cost=True,
                amortize_steps=30,
                byte_freeze_threshold=0.0,
                bp_patience=35,
            )
            eng_new.get_solution(verbose=False)
            t_plan = time.perf_counter() - t_p0
            sp_new, obj_us = finalize(eng_new)

            t_a0 = time.perf_counter()
            templated_apply_placement_common(ap_new, sp_new)
            t_ac = time.perf_counter() - t_a0
            mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)
            t_aot0 = time.perf_counter()
            fw_fn = functools.partial(ap_new.compiler_fn, tag_forward=True)
            with skip_redundant_gm_recompile():
                aot_compile_joint_with_descriptors(
                    ap_new.joint_with_descriptors, fw_compiler=fw_fn, bw_compiler=ap_new.compiler_fn
                )
            t_aot = time.perf_counter() - t_aot0
            t_apply = time.perf_counter() - t_a0

        out = {
            "mode": "loki",
            "cfg_id": cfg_id,
            "cold_symbolic_build_s": t_cold_sym,
            "fx_nodes": len(ap_new.gm.graph.nodes),
            "parallel_nodes": len(ap_new.parallel_gm.graph.nodes),
            "T_trace_s": t_trace,
            "T_trace_graph_s": t_mat,
            "T_trace_init_s": trace_stats["init_total_s"],
            "trace_stats": trace_stats,
            "T_plan_s": t_plan,
            "T_plan_build_s": eng_new.result.build_s,
            "T_plan_solve_s": eng_new.result.solve_s,
            "coarsen_stats": eng_new.coarsen_stats,
            "objective_us": obj_us,
            "T_apply_s": t_apply,
            "T_apply_common_s": t_ac,
            "T_apply_aot_s": t_aot,
            "apply_stats": getattr(ap_new, "_loki_apply_stats", {}),
            "T_total_s": t_trace + t_plan + t_apply,
            "peak_rss_mib": get_peak_rss_mib(),
        }
        print("RESULT_JSON:" + json.dumps(out), flush=True)
        return

    raise ValueError(f"Unknown mode: {mode}")


def run_child(cfg_id: str, mode: str, timeout_s: int = 480) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", cfg_id, mode]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(WORK),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "timeout_s": timeout_s, "wall_s": time.perf_counter() - t0}

    if proc.returncode != 0:
        return {
            "status": "ERROR",
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-1500:],
            "stdout_tail": proc.stdout[-1000:],
        }

    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            data = json.loads(line[len("RESULT_JSON:") :])
            data["status"] = "OK"
            return data
    return {"status": "ERROR", "stderr_tail": proc.stderr[-1500:], "stdout_tail": proc.stdout[-1000:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("CFG_ID", "MODE"))
    parser.add_argument("--timeout", type=int, default=480)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker[0], args.worker[1])
        return

    results = {"meta": {"host": "Windows 20-core CPU", "torch_threads": 8}, "configs": []}
    for cfg in CONFIGS:
        print(f"=== [P2-B] Running {cfg['label']} ({cfg['s_old']} -> {cfg['s_new']}) ===", flush=True)
        nat = run_child(cfg["id"], "native", timeout_s=args.timeout)
        print(f"  Native: {nat.get('status')} total={nat.get('T_total_s')} rss={nat.get('peak_rss_mib')}", flush=True)
        loki = run_child(cfg["id"], "loki", timeout_s=args.timeout)
        print(f"  Loki:   {loki.get('status')} total={loki.get('T_total_s')} rss={loki.get('peak_rss_mib')}", flush=True)

        summary = {}
        if nat.get("status") == "OK" and loki.get("status") == "OK":
            saved_s = nat["T_total_s"] - loki["T_total_s"]
            summary = {
                "speedup_total_x": nat["T_total_s"] / loki["T_total_s"],
                "speedup_trace_x": nat["T_trace_s"] / loki["T_trace_s"],
                "speedup_plan_x": nat["T_plan_s"] / loki["T_plan_s"],
                "speedup_apply_x": nat["T_apply_s"] / loki["T_apply_s"],
                "objective_gap_pct": 100.0 * (loki["objective_us"] - nat["objective_us"]) / nat["objective_us"],
                "breakeven_switches": (loki["cold_symbolic_build_s"] / saved_s) if saved_s > 0 else None,
            }
            print("  Summary:", json.dumps(summary), flush=True)

        results["configs"].append({
            "config": cfg,
            "native": nat,
            "loki": loki,
            "comparison": summary,
        })
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Saved P2-B scaling results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
