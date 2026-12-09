"""Local CPU+FakeStore MVP benchmark & equivalence check for Single Reconfigurable Graph.

Compares three T_apply lowering paths on the exact same Qwen3-0.6B joint FX graph
and sharding placement (2x2 mesh, Batch=4, rtx3090_calibrated):
  1. Native AutoParallel (`_apply_placement_common` + `aot_compile_joint_with_descriptors`)
  2. Loki Templated (`templated_apply_placement_common` + `skip_redundant_gm_recompile`)
  3. Loki Reconfigurable Graph MVP (`reconfig_apply_placement_common` + `skip_redundant_gm_recompile`)
     - Transition 1 (S=2048): cold micro-template cache
     - Transition 2 (S=4096): warm micro-template cache (same ReconfigurableGraphEngine)
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import p2_compat

p2_compat.setup_env()

OUT_PATH = WORK.parent / "experiment_results" / "reconfig_graph_mvp.json"

COLLECTIVE_KEYWORDS = (
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all",
    "shard_dim_alltoall",
    "wait_tensor",
)


def _extract_graph_signature(gm) -> dict:
    coll_counts = Counter()
    total_call_nodes = 0
    for n in gm.graph.nodes:
        if n.op == "call_function":
            total_call_nodes += 1
            tname = str(n.target)
            for kw in COLLECTIVE_KEYWORDS:
                if kw in tname:
                    coll_counts[kw] += 1

    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    from torch.utils._pytree import tree_flatten
    import torch

    flat_out = tree_flatten(out_node.args[0])[0]
    out_shapes = []
    for x in flat_out:
        if isinstance(x, torch.fx.Node):
            v = x.meta.get("val")
            if isinstance(v, torch.Tensor):
                out_shapes.append([list(int(s) for s in v.shape), str(v.dtype)])
            else:
                out_shapes.append(["non_tensor", type(v).__name__])
        else:
            out_shapes.append(["const", repr(x)])

    return {
        "total_nodes": len(gm.graph.nodes),
        "total_call_nodes": total_call_nodes,
        "collective_counts": dict(sorted(coll_counts.items())),
        "num_outputs": len(out_shapes),
        "out_shapes": out_shapes,
    }


def _setup_qwen_and_solve(seq_len: int, batch: int = 4):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    from controlled import finalize
    from loki_plan import LokiSolver
    from plan_3090 import TrainingLoss, calibrated_model

    torch.set_num_threads(8)
    torch.manual_seed(20261126)

    if not dist.is_initialized():
        p2_compat.set_simulated_device("NVIDIA GeForce RTX 3090")
        calibrated_model(4)
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    with torch.device("meta"):
        m = TrainingLoss(qcfg)
    in_fn = lambda: torch.randint(qcfg.vocab_size, (batch, seq_len), device="cuda")

    ap = AutoParallel(
        m,
        in_fn,
        mesh,
        mp,
        cost_model="measured",
        solver="approx",
        repeated_subgraphs=True,
        strategy_radius=None,
    )
    ap.__enter__()
    ap.add_input_constraints([(Shard(0), Replicate())])
    ap.add_parameter_memory_constraint(high=0.25)
    eng = LokiSolver(ap.sharding_optimizer, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
    eng.get_solution(verbose=False)
    sp, obj_us = finalize(eng)
    return ap, sp, obj_us


def _run_aot_with_capture(ap, skip_recompile: bool):
    from autoparallel.api import aot_compile_joint_with_descriptors, mark_fsdp_all_gather_recomputation
    from loki_apply import skip_redundant_gm_recompile

    captured = {}

    def _wrap_compiler(tag_forward: bool):
        base_fn = functools.partial(ap.compiler_fn, tag_forward=tag_forward)

        def _fn(fx_g, example_inputs):
            key = "fw" if tag_forward else "bw"
            captured[key] = _extract_graph_signature(fx_g)
            return base_fn(fx_g, example_inputs)

        return _fn

    mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
    t0 = time.perf_counter()
    if skip_recompile:
        with skip_redundant_gm_recompile():
            aot_compile_joint_with_descriptors(
                ap.joint_with_descriptors,
                fw_compiler=_wrap_compiler(True),
                bw_compiler=_wrap_compiler(False),
            )
    else:
        aot_compile_joint_with_descriptors(
            ap.joint_with_descriptors,
            fw_compiler=_wrap_compiler(True),
            bw_compiler=_wrap_compiler(False),
        )
    t_aot = time.perf_counter() - t0
    return t_aot, captured


def run_worker(mode: str, seq_len: int | None = None):
    os.chdir(WORK)
    if mode == "native":
        assert seq_len is not None
        ap, sp, obj_us = _setup_qwen_and_solve(seq_len)
        try:
            t0 = time.perf_counter()
            ap._apply_placement_common(sp)
            t_common = time.perf_counter() - t0
            t_aot, aot_sigs = _run_aot_with_capture(ap, skip_recompile=False)
            out = {
                "mode": "native",
                "seq_len": seq_len,
                "objective_us": obj_us,
                "T_apply_common_s": t_common,
                "T_apply_aot_s": t_aot,
                "T_apply_total_s": t_common + t_aot,
                "parallel_sig": _extract_graph_signature(ap.parallel_gm),
                "aot_sigs": aot_sigs,
            }
        finally:
            ap.__exit__(None, None, None)
        print("RESULT_JSON:" + json.dumps(out), flush=True)
        return

    if mode == "templated":
        assert seq_len is not None
        from loki_apply import templated_apply_placement_common

        ap, sp, obj_us = _setup_qwen_and_solve(seq_len)
        try:
            t0 = time.perf_counter()
            templated_apply_placement_common(ap, sp)
            t_common = time.perf_counter() - t0
            t_aot, aot_sigs = _run_aot_with_capture(ap, skip_recompile=True)
            out = {
                "mode": "templated",
                "seq_len": seq_len,
                "objective_us": obj_us,
                "T_apply_common_s": t_common,
                "T_apply_aot_s": t_aot,
                "T_apply_total_s": t_common + t_aot,
                "loki_apply_stats": getattr(ap, "_loki_apply_stats", {}),
                "parallel_sig": _extract_graph_signature(ap.parallel_gm),
                "aot_sigs": aot_sigs,
            }
        finally:
            ap.__exit__(None, None, None)
        print("RESULT_JSON:" + json.dumps(out), flush=True)
        return

    if mode == "reconfig":
        from loki_reconfig_graph import ReconfigurableGraphEngine, reconfig_apply_placement_common

        engine = ReconfigurableGraphEngine()
        results = {}
        for label, s in (("T1_cold_2048", 2048), ("T2_warm_4096", 4096), ("T3_repeat_2048", 2048)):
            ap, sp, obj_us = _setup_qwen_and_solve(s)
            try:
                t0 = time.perf_counter()
                reconfig_apply_placement_common(ap, sp, engine, run_patterns=True, run_cse=True)
                t_common = time.perf_counter() - t0
                t_aot, aot_sigs = _run_aot_with_capture(ap, skip_recompile=True)
                results[label] = {
                    "mode": "reconfig",
                    "seq_len": s,
                    "objective_us": obj_us,
                    "T_apply_common_s": t_common,
                    "T_apply_aot_s": t_aot,
                    "T_apply_total_s": t_common + t_aot,
                    "reconfig_stats": getattr(ap, "_loki_reconfig_stats", {}),
                    "parallel_sig": _extract_graph_signature(ap.parallel_gm),
                    "aot_sigs": aot_sigs,
                }
            finally:
                ap.__exit__(None, None, None)

        print("RESULT_JSON:" + json.dumps(results), flush=True)
        return

    raise ValueError(f"Unknown mode: {mode}")


def _run_subproc(args: list[str]) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess {args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(f"No RESULT_JSON in {args}:\n{proc.stdout}\n{proc.stderr}")


def _check_equiv(ref: dict, cand: dict, label: str) -> dict:
    p_ref, p_cand = ref["parallel_sig"], cand["parallel_sig"]
    fw_ref, fw_cand = ref["aot_sigs"]["fw"], cand["aot_sigs"]["fw"]
    bw_ref, bw_cand = ref["aot_sigs"]["bw"], cand["aot_sigs"]["bw"]

    checks = {
        "parallel_out_shapes_match": p_ref["out_shapes"] == p_cand["out_shapes"],
        "parallel_collectives_match": p_ref["collective_counts"] == p_cand["collective_counts"],
        "fw_out_shapes_match": fw_ref["out_shapes"] == fw_cand["out_shapes"],
        "fw_collectives_match": fw_ref["collective_counts"] == fw_cand["collective_counts"],
        "bw_out_shapes_match": bw_ref["out_shapes"] == bw_cand["out_shapes"],
        "bw_collectives_match": bw_ref["collective_counts"] == bw_cand["collective_counts"],
    }
    all_pass = all(checks.values())
    return {
        "label": label,
        "all_pass": all_pass,
        "checks": checks,
        "ref_parallel_collectives": p_ref["collective_counts"],
        "cand_parallel_collectives": p_cand["collective_counts"],
        "ref_fw_collectives": fw_ref["collective_counts"],
        "cand_fw_collectives": fw_cand["collective_counts"],
        "ref_bw_collectives": bw_ref["collective_counts"],
        "cand_bw_collectives": bw_cand["collective_counts"],
    }


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        mode = sys.argv[2]
        seq_len = int(sys.argv[3]) if len(sys.argv) >= 4 else None
        run_worker(mode, seq_len)
        return

    print("=== Running Native baselines (S=2048, S=4096) ===", flush=True)
    nat_2048 = _run_subproc(["--worker", "native", "2048"])
    nat_4096 = _run_subproc(["--worker", "native", "4096"])

    print("=== Running Loki Templated baselines (S=2048, S=4096) ===", flush=True)
    tmpl_2048 = _run_subproc(["--worker", "templated", "2048"])
    tmpl_4096 = _run_subproc(["--worker", "templated", "4096"])

    print("=== Running Loki Reconfigurable Graph MVP (T1 cold 2048 -> T2 warm 4096 -> T3 repeat 2048) ===", flush=True)
    reconfig_res = _run_subproc(["--worker", "reconfig"])

    equiv = {
        "templated_2048_vs_native": _check_equiv(nat_2048, tmpl_2048, "Templated vs Native (S=2048)"),
        "reconfig_T1_2048_vs_native": _check_equiv(nat_2048, reconfig_res["T1_cold_2048"], "Reconfig T1 Cold vs Native (S=2048)"),
        "reconfig_T2_4096_vs_native": _check_equiv(nat_4096, reconfig_res["T2_warm_4096"], "Reconfig T2 Warm vs Native (S=4096)"),
        "reconfig_T3_2048_vs_native": _check_equiv(nat_2048, reconfig_res["T3_repeat_2048"], "Reconfig T3 Repeat vs Native (S=2048)"),
    }

    summary = {
        "native_2048": nat_2048,
        "native_4096": nat_4096,
        "templated_2048": tmpl_2048,
        "templated_4096": tmpl_4096,
        "reconfig": reconfig_res,
        "equivalence": equiv,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EQUIVALENCE CHECKS ===", flush=True)
    for k, v in equiv.items():
        print(f"[{k}] PASS={v['all_pass']} checks={v['checks']}", flush=True)
        if not v["all_pass"]:
            print(f"  ref_p={v['ref_parallel_collectives']} cand_p={v['cand_parallel_collectives']}", flush=True)
            print(f"  ref_fw={v['ref_fw_collectives']} cand_fw={v['cand_fw_collectives']}", flush=True)
            print(f"  ref_bw={v['ref_bw_collectives']} cand_bw={v['cand_bw_collectives']}", flush=True)

    print("\n=== TIMING SUMMARY (seconds) ===", flush=True)
    rows = [
        ("Native (S=2048)", nat_2048),
        ("Templated (S=2048)", tmpl_2048),
        ("Reconfig T1 Cold (S=2048)", reconfig_res["T1_cold_2048"]),
        ("Reconfig T3 Repeat (S=2048)", reconfig_res["T3_repeat_2048"]),
        ("Native (S=4096)", nat_4096),
        ("Templated (S=4096)", tmpl_4096),
        ("Reconfig T2 Warm (S=4096)", reconfig_res["T2_warm_4096"]),
    ]
    for name, d in rows:
        print(
            f"{name:28s} | T_apply_common={d['T_apply_common_s']:6.3f}s "
            f"| T_aot={d['T_apply_aot_s']:6.3f}s | T_apply_total={d['T_apply_total_s']:6.3f}s",
            flush=True,
        )

    print("\n=== RECONFIG BREAKDOWN ===", flush=True)
    for k in ("T1_cold_2048", "T2_warm_4096", "T3_repeat_2048"):
        st = reconfig_res[k]["reconfig_stats"]
        print(f"[{k}] {json.dumps(st)}", flush=True)


if __name__ == "__main__":
    main()
