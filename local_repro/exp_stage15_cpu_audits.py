"""Stage 1.5 Local CPU Audits (FakeStore + local_repro/upstream_paper 099ba29).

Covers:
  1. [CR-3] IR Persistence vs Python/FX Patch Attribution on Qwen3-0.6B (1024->2048->4096->2048):
       - unified_full (baseline)
       - unified_no_fx_ns (fast_fx_namespace disabled)
       - unified_no_skip_recomp (skip_redundant_gm_recompile disabled)
       - unified_no_zero_flop (_has_zero_cost short-circuit disabled; compute_dedup retained)
       - unified_ir_only (ALL 3 Python/FX patches disabled; pure IR/template persistence)
  2. [CR-1] Constrained Batch < world_size & AC=off solver sweep on LLaMA-3-8B (8 x H100 NCCL):
       - Batch in {4, 2} across S in {2048, 8192} (AC=True) + Batch=4, S=2048 (AC=False)
       - Meshes: dp8_tp1 (8,), dp4_tp2 (4,2), dp2_tp4 (2,4), dp1_tp8 (1,8)
  3. [CR-10] 32-GPU & 64-GPU CPU Scaling Extension (LLaMA-3-8B + AC, 2048 -> 8192):
       - llama3_8b_32gpu_2d (16, 2), llama3_8b_32gpu_3d (4, 4, 2), llama3_8b_64gpu_3d (8, 4, 2)

Never modifies frozen baseline files or experiment_results/unified_3stage_mvp.json / p2b* / p2c*.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

OUT_PATH = WORK.parent / "experiment_results" / "stage15_cpu_audits.json"


def _get_peak_rss_mib() -> float | None:
    try:
        import ctypes
        from ctypes import wintypes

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

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Worker 1: [CR-3] Attribution on UnifiedReconfigurableGraph
# ---------------------------------------------------------------------------
def worker_attr(mode: str):
    import p2_compat

    p2_compat.setup_env()
    import exp_unified_3stage_mvp as mvp
    import loki_apply
    import loki_plan
    import loki_unified_graph as lug

    if mode == "unified_full":
        pass
    elif mode == "unified_no_fx_ns":
        lug.fast_fx_namespace = contextlib.nullcontext
    elif mode == "unified_no_skip_recomp":
        lug.skip_redundant_gm_recompile = contextlib.nullcontext
        loki_apply.skip_redundant_gm_recompile = contextlib.nullcontext
    elif mode == "unified_no_zero_flop":
        lug._has_zero_cost = lambda node: False
        loki_plan._has_zero_cost = lambda node: False
    elif mode == "unified_ir_only":
        lug.fast_fx_namespace = contextlib.nullcontext
        lug.skip_redundant_gm_recompile = contextlib.nullcontext
        loki_apply.skip_redundant_gm_recompile = contextlib.nullcontext
        lug._has_zero_cost = lambda node: False
        loki_plan._has_zero_cost = lambda node: False
    else:
        raise ValueError(f"Unknown attr mode: {mode}")

    res = mvp._run_unified()
    res["attr_mode"] = mode
    res["peak_rss_mib"] = _get_peak_rss_mib()
    print("RESULT_JSON:" + json.dumps(res), flush=True)


# ---------------------------------------------------------------------------
# Worker 2: [CR-1] LLaMA-3-8B Batch < 8 & AC=off sweep
# ---------------------------------------------------------------------------
MESHES_8 = {
    "dp8_tp1": {"shape": (8,), "names": ("dp",), "label": "DP=8, TP=1"},
    "dp4_tp2": {"shape": (4, 2), "names": ("dp", "tp"), "label": "DP=4, TP=2"},
    "dp2_tp4": {"shape": (2, 4), "names": ("dp", "tp"), "label": "DP=2, TP=4"},
    "dp1_tp8": {"shape": (1, 8), "names": ("dp", "tp"), "label": "DP=1, TP=8"},
}


def worker_8b(mesh_id: str, batch: int, seq_len: int, ac: int, solver_mode: str):
    import p2_compat

    p2_compat.setup_env()
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from autoparallel._testing.models.llama3 import Transformer, TransformerModelArgs, apply_ac
    from autoparallel.api import AutoParallel
    from autoparallel.approximate_sharding import ApproximateShardingSolver
    from autoparallel.cost_models.collective_runtime_estimation import set_nccl_topo_config
    from autoparallel.cost_models.nccl_cost_model import h100_topo_config
    from controlled import finalize
    from loki_plan import LokiSolver
    from exp_p2c_expressiveness_ceiling import _add_tp_sp_constraints

    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)

    p2_compat.set_simulated_device("NVIDIA H100 80GB HBM3", capability=(9, 0))
    set_nccl_topo_config(h100_topo_config(num_nodes=1, gpus_per_node=8))

    mcfg = MESHES_8[mesh_id]
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
    mesh = init_device_mesh("cuda", mcfg["shape"], mesh_dim_names=mcfg["names"])

    args = TransformerModelArgs(
        dim=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        vocab_size=128256,
        ffn_dim_multiplier=1.3,
        multiple_of=1024,
        rope_theta=500000.0,
        max_seq_len=max(8192, seq_len),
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
        if bool(ac):
            apply_ac(m.model, mode="selective", selective_ac_option="op")

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    in_fn = lambda: torch.randint(args.vocab_size, (batch, seq_len), device="cuda")
    in_constraint = [(Shard(0),) + (Replicate(),) * (mesh.ndim - 1)]

    try:
        t_ap0 = time.perf_counter()
        with AutoParallel(
            m, in_fn, mesh, mp, cost_model="nccl", solver="approx", repeated_subgraphs=True
        ) as ap:
            ap.add_input_constraints(in_constraint)
            ap.add_parameter_memory_constraint(high=0.25)
            if solver_mode == "named":
                _add_tp_sp_constraints(ap)
                t_s0 = time.perf_counter()
                eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
                eng.get_solution(verbose=False)
                t_solve = time.perf_counter() - t_s0
                _, obj_us = finalize(eng)
                out = {
                    "status": "OK",
                    "solver_mode": "named",
                    "objective_us": float(obj_us),
                    "objective_ms": float(obj_us) / 1000.0,
                    "solve_s": t_solve,
                    "groups": len(eng.groups),
                    "peak_rss_mib": _get_peak_rss_mib(),
                }
            else:
                opt = ap.sharding_optimizer
                t_f0 = time.perf_counter()
                eng_f = ApproximateShardingSolver(opt, candidate_limit=None)
                eng_f.get_solution(verbose=False)
                t_free = time.perf_counter() - t_f0
                _, val_free = finalize(eng_f)

                t_l0 = time.perf_counter()
                eng_l = LokiSolver(
                    opt, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35
                )
                eng_l.get_solution(verbose=False)
                t_loki = time.perf_counter() - t_l0
                _, val_loki = finalize(eng_l)

                out = {
                    "status": "OK",
                    "solver_mode": "free_loki",
                    "build_plus_trace_s": time.perf_counter() - t_ap0 - t_free - t_loki,
                    "free_per_op": {
                        "objective_us": float(val_free),
                        "objective_ms": float(val_free) / 1000.0,
                        "solve_s": t_free,
                        "groups": len(eng_f.groups),
                    },
                    "loki_coarsened": {
                        "objective_us": float(val_loki),
                        "objective_ms": float(val_loki) / 1000.0,
                        "solve_s": t_loki,
                        "gap_vs_free_pct": 100.0 * (val_loki - val_free) / val_free,
                        "coarsen_stats": eng_l.coarsen_stats,
                    },
                    "peak_rss_mib": _get_peak_rss_mib(),
                }
    except Exception as e:
        out = {
            "status": "INFEASIBLE_OR_ERROR",
            "solver_mode": solver_mode,
            "error_type": type(e).__name__,
            "error": repr(e),
            "peak_rss_mib": _get_peak_rss_mib(),
        }

    print("RESULT_JSON:" + json.dumps(out), flush=True)


# ---------------------------------------------------------------------------
# Worker 3: [CR-10] 32-GPU & 64-GPU CPU Scaling
# ---------------------------------------------------------------------------
SCALE_CONFIGS = [
    {
        "id": "llama3_8b_32gpu_2d",
        "label": "LLaMA-3-8B + AC (32 GPU, 16x2, 4 nodes)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (16, 2),
        "mesh_names": ("dp", "tp"),
        "batch": 32,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 4,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
    {
        "id": "llama3_8b_32gpu_3d",
        "label": "LLaMA-3-8B + AC (32 GPU, 4x4x2 3D, 4 nodes)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (4, 4, 2),
        "mesh_names": ("dp_inter", "dp_intra", "tp"),
        "batch": 32,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 4,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
    {
        "id": "llama3_8b_64gpu_3d",
        "label": "LLaMA-3-8B + AC (64 GPU, 8x4x2 3D, 8 nodes)",
        "family": "llama3_8b",
        "layers": 32,
        "mesh_shape": (8, 4, 2),
        "mesh_names": ("dp_inter", "dp_intra", "tp"),
        "batch": 64,
        "s_old": 2048,
        "s_new": 8192,
        "hw": "h100",
        "num_nodes": 8,
        "gpus_per_node": 8,
        "ac": True,
        "strategy_radius": None,
    },
]


def worker_scale(cfg_id: str, mode: str):
    import p2_compat

    p2_compat.setup_env()
    import exp_p2b_cpu_scaling as p2b

    p2b.CONFIGS.extend(SCALE_CONFIGS)
    p2b.run_worker(cfg_id, mode)


def _run_subproc(worker_args: list[str], timeout_s: int = 900) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *worker_args]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "timeout_s": timeout_s, "wall_s": time.perf_counter() - t0}
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return {
            "status": "ERROR",
            "returncode": proc.returncode,
            "wall_s": wall_s,
            "stderr_tail": proc.stderr[-1500:],
            "stdout_tail": proc.stdout[-1000:],
        }
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            data = json.loads(line[len("RESULT_JSON:") :])
            if "status" not in data:
                data["status"] = "OK"
            data["wall_s"] = wall_s
            return data
    return {"status": "ERROR", "wall_s": wall_s, "stderr_tail": proc.stderr[-1500:], "stdout_tail": proc.stdout[-1000:]}


def run_attr_suite(report: dict):
    modes = [
        "unified_full",
        "unified_no_fx_ns",
        "unified_no_skip_recomp",
        "unified_no_zero_flop",
        "unified_ir_only",
    ]
    out = {"model": "Qwen3-0.6B (2,2) Batch=4", "trajectory": "1024 -> 2048 -> 4096 -> 2048", "modes": {}}
    for m in modes:
        print(f"=== [CR-3 Attr] Running {m} ===", flush=True)
        res = _run_subproc(["--worker-attr", m], timeout_s=900)
        out["modes"][m] = res
        if res.get("status") == "OK":
            trs = list(res["transitions"].values())
            mean_tr = sum(t["T_trace_s"] for t in trs) / len(trs)
            mean_pl = sum(t["T_plan_s"] for t in trs) / len(trs)
            mean_ap = sum(t["T_apply_s"] for t in trs) / len(trs)
            mean_tot = sum(t["T_total_s"] for t in trs) / len(trs)
            print(
                f"  {m}: mean T_trace={mean_tr:.3f}s T_plan={mean_pl:.3f}s "
                f"T_apply={mean_ap:.3f}s T_total={mean_tot:.3f}s",
                flush=True,
            )
        else:
            print(f"  {m}: {res.get('status')} {res.get('stderr_tail', '')[:300]}", flush=True)
        report["cr3_attribution"] = out
        _save(report)


def run_8b_suite(report: dict):
    cases = [
        {"batch": 4, "seq_len": 2048, "ac": 1},
        {"batch": 4, "seq_len": 8192, "ac": 1},
        {"batch": 2, "seq_len": 2048, "ac": 1},
        {"batch": 2, "seq_len": 8192, "ac": 1},
        {"batch": 4, "seq_len": 2048, "ac": 0},
    ]
    out = {"model": "LLaMA-3-8B (32L, 8xH100 NCCL, high=0.25)", "cases": []}
    for c in cases:
        print(f"=== [CR-1 8B] B={c['batch']} S={c['seq_len']} AC={bool(c['ac'])} ===", flush=True)
        meshes = {}
        for mid in MESHES_8:
            fl = _run_subproc(
                ["--worker-8b", mid, str(c["batch"]), str(c["seq_len"]), str(c["ac"]), "free_loki"],
                timeout_s=600,
            )
            if mid != "dp8_tp1" and fl.get("status") == "OK":
                nm = _run_subproc(
                    ["--worker-8b", mid, str(c["batch"]), str(c["seq_len"]), str(c["ac"]), "named"],
                    timeout_s=600,
                )
                fl["named_tp_sp"] = nm
            meshes[mid] = fl
            print(
                f"  [{mid}] status={fl.get('status')} "
                f"free={fl.get('free_per_op', {}).get('objective_ms')}ms "
                f"loki={fl.get('loki_coarsened', {}).get('objective_ms')}ms "
                f"named={fl.get('named_tp_sp', {}).get('objective_ms') if isinstance(fl.get('named_tp_sp'), dict) else None}ms "
                f"err={fl.get('error_type')}",
                flush=True,
            )
        out["cases"].append({**c, "ac": bool(c["ac"]), "meshes": meshes})
        report["cr1_8b_constrained"] = out
        _save(report)


def run_scale_suite(report: dict):
    out = {"model": "LLaMA-3-8B + AC (8xH100 per node, 2048 -> 8192)", "configs": []}
    for cfg in SCALE_CONFIGS:
        print(f"=== [CR-10 Scale] {cfg['label']} ===", flush=True)
        nat = _run_subproc(["--worker-scale", cfg["id"], "native"], timeout_s=900)
        print(f"  Native: {nat.get('status')} total={nat.get('T_total_s')} rss={nat.get('peak_rss_mib')}", flush=True)
        loki = _run_subproc(["--worker-scale", cfg["id"], "loki"], timeout_s=900)
        print(f"  Loki:   {loki.get('status')} total={loki.get('T_total_s')} rss={loki.get('peak_rss_mib')}", flush=True)
        comp = {}
        if nat.get("status") == "OK" and loki.get("status") == "OK":
            saved_s = nat["T_total_s"] - loki["T_total_s"]
            comp = {
                "speedup_total_x": nat["T_total_s"] / loki["T_total_s"],
                "speedup_trace_x": nat["T_trace_s"] / loki["T_trace_s"],
                "speedup_plan_x": nat["T_plan_s"] / loki["T_plan_s"],
                "speedup_apply_x": nat["T_apply_s"] / loki["T_apply_s"],
                "objective_gap_pct": 100.0 * (loki["objective_us"] - nat["objective_us"]) / nat["objective_us"],
                "breakeven_switches": (loki["cold_symbolic_build_s"] / saved_s) if saved_s > 0 else None,
            }
            print("  Summary:", json.dumps(comp), flush=True)
        out["configs"].append({"config": cfg, "native": nat, "loki": loki, "comparison": comp})
        report["cr10_scale_32_64"] = out
        _save(report)


def _save(report: dict):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker-attr", type=str)
    p.add_argument("--worker-8b", nargs=5)
    p.add_argument("--worker-scale", nargs=2)
    p.add_argument("--suite", choices=["all", "attr", "8b", "scale"], default="all")
    args = p.parse_args()

    if args.worker_attr:
        worker_attr(args.worker_attr)
        return
    if args.worker_8b:
        worker_8b(args.worker_8b[0], int(args.worker_8b[1]), int(args.worker_8b[2]), int(args.worker_8b[3]), args.worker_8b[4])
        return
    if args.worker_scale:
        worker_scale(args.worker_scale[0], args.worker_scale[1])
        return

    report = {}
    if OUT_PATH.exists():
        try:
            report = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    report["meta"] = {
        "host": "Local Windows CPU (FakeStore, local_repro/upstream_paper 099ba29 + p2_compat.py)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    if args.suite in ("all", "attr"):
        run_attr_suite(report)
    if args.suite in ("all", "8b"):
        run_8b_suite(report)
    if args.suite in ("all", "scale"):
        run_scale_suite(report)
    print(f"All requested suites completed -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
