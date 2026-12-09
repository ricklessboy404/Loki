"""End-to-end 3-stage benchmark & strict equivalence verification for UnifiedReconfigurableGraph.

Compares on Qwen3-0.6B (4 GPU 2x2, Batch=4, rtx3090_calibrated):
  1. Native AutoParallel (T_trace + T_plan + T_apply)
  2. Loki Current (LokiCompilerCache + LokiSolver + templated_apply_placement_common)
  3. Loki Unified 3-Stage Persistent Graph (1024 -> 2048 -> 4096 -> 2048)

Strict verification gates:
  - Stage 1: Symbolic/folded shape prop matches full FastShapeProp 100% across all nodes
  - Stage 2: Unified solver objective_us vs Native & LokiSolver
  - Stage 3: On the exact same sharding_placement, parallel_gm / fw / bw collectives
             and output (shape, dtype) multisets match Native 100%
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

OUT_PATH = WORK.parent / "experiment_results" / "unified_3stage_mvp.json"

COLLECTIVE_KEYWORDS = (
    "all_gather",
    "reduce_scatter",
    "all_reduce",
    "all_to_all",
    "shard_dim_alltoall",
    "wait_tensor",
)


def _extract_graph_signature(gm) -> dict:
    import torch
    from torch.utils._pytree import tree_flatten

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


def _init_dist_and_mesh():
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from plan_3090 import calibrated_model

    torch.set_num_threads(8)
    torch.manual_seed(20261126)
    if not dist.is_initialized():
        p2_compat.set_simulated_device("NVIDIA GeForce RTX 3090")
        calibrated_model(4)
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    return init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))


def _build_qwen_meta(qcfg):
    import torch
    from plan_3090 import TrainingLoss

    with torch.device("meta"):
        return TrainingLoss(qcfg)


def _run_native(seq_len: int, batch: int = 4) -> dict:
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from transformers import AutoConfig
    from autoparallel.api import (
        AutoParallel,
        aot_compile_joint_with_descriptors,
        mark_fsdp_all_gather_recomputation,
    )
    from autoparallel.approximate_sharding import ApproximateShardingSolver
    from controlled import finalize

    mesh = _init_dist_and_mesh()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    m = _build_qwen_meta(qcfg)
    in_fn = lambda: torch.randint(qcfg.vocab_size, (batch, seq_len), device="cuda")

    t0 = time.perf_counter()
    with AutoParallel(
        m, in_fn, mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True, strategy_radius=None
    ) as ap:
        t_trace = time.perf_counter() - t0
        ap.add_input_constraints([(Shard(0), Replicate())])
        ap.add_parameter_memory_constraint(high=0.25)

        t_p0 = time.perf_counter()
        eng = ApproximateShardingSolver(ap.sharding_optimizer, candidate_limit=None)
        eng.get_solution(verbose=False)
        t_plan = time.perf_counter() - t_p0
        sp, obj_us = finalize(eng)

        t_a0 = time.perf_counter()
        ap._apply_placement_common(sp)
        t_common = time.perf_counter() - t_a0
        mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)

        aot_sigs = {}

        def _wrap(tag_fwd):
            base = functools.partial(ap.compiler_fn, tag_forward=tag_fwd)

            def _fn(fx_g, ex):
                aot_sigs["fw" if tag_fwd else "bw"] = _extract_graph_signature(fx_g)
                return base(fx_g, ex)

            return _fn

        t_aot0 = time.perf_counter()
        aot_compile_joint_with_descriptors(
            ap.joint_with_descriptors, fw_compiler=_wrap(True), bw_compiler=_wrap(False)
        )
        t_aot = time.perf_counter() - t_aot0
        t_apply = time.perf_counter() - t_a0

        return {
            "mode": "native",
            "seq_len": seq_len,
            "T_trace_s": t_trace,
            "T_plan_s": t_plan,
            "T_plan_build_s": eng.result.build_s,
            "T_plan_solve_s": eng.result.solve_s,
            "objective_us": obj_us,
            "T_apply_common_s": t_common,
            "T_apply_aot_s": t_aot,
            "T_apply_s": t_apply,
            "T_total_s": t_trace + t_plan + t_apply,
            "parallel_sig": _extract_graph_signature(ap.parallel_gm),
            "aot_sigs": aot_sigs,
        }


def _run_loki_current() -> dict:
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from transformers import AutoConfig
    from autoparallel.api import (
        AutoParallel,
        aot_compile_joint_with_descriptors,
        mark_fsdp_all_gather_recomputation,
    )
    from controlled import finalize
    from loki_apply import skip_redundant_gm_recompile, templated_apply_placement_common
    from loki_plan import LokiSolver
    from loki_trace import LokiCompilerCache

    mesh = _init_dist_and_mesh()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)
    cache = LokiCompilerCache()

    # Cold symbolic build
    t_c0 = time.perf_counter()
    ap_sym = AutoParallel(
        _build_qwen_meta(qcfg),
        lambda: torch.randint(qcfg.vocab_size, (4, 1024), device="cuda"),
        mesh,
        mp,
        dynamic=True,
        cost_model="measured",
        solver="approx",
        repeated_subgraphs=True,
        strategy_radius=None,
    )
    with ap_sym:
        cache.populate_from_symbolic_build(ap_sym)
    t_cold = time.perf_counter() - t_c0

    # Cold initial S=1024 solve
    ap_old = AutoParallel(
        _build_qwen_meta(qcfg),
        lambda: torch.randint(qcfg.vocab_size, (4, 1024), device="cuda"),
        mesh,
        mp,
        cost_model="measured",
        solver="approx",
        repeated_subgraphs=True,
        strategy_radius=None,
    )
    cache.materialize_concrete_graph_from_symbolic(ap_old)
    with ap_old.fake_mode, mesh:
        opt_old, _ = cache.fast_build_sharding_optimizer(ap_old.gm, mesh, True)
        ap_old.sharding_optimizer = opt_old
        ap_old.input_constraints = None
        ap_old.output_constraints = None
        ap_old.active = True
        cache.record_optimizer_skeleton(opt_old)
        ap_old.add_input_constraints([(Shard(0), Replicate())])
        ap_old.add_parameter_memory_constraint(high=0.25)
        eng_old = LokiSolver(opt_old, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35)
        eng_old.get_solution(verbose=False)
        old_by_name = {
            n.name: eng_old.cur_out[opt_old.node_map[n]]
            for n in opt_old.strats
            if n.op != "output" and opt_old.node_map[n] in eng_old.cur_out
        }

    out = {"cold_build_s": t_cold, "transitions": {}}
    for label, s in (("1024_to_2048", 2048), ("2048_to_4096", 4096)):
        t0 = time.perf_counter()
        ap_new = AutoParallel(
            _build_qwen_meta(qcfg),
            lambda s=s: torch.randint(qcfg.vocab_size, (4, s), device="cuda"),
            mesh,
            mp,
            cost_model="measured",
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=None,
        )
        cache.materialize_concrete_graph_from_symbolic(ap_new)
        with ap_new.fake_mode, mesh:
            opt_new, _ = cache.fast_build_sharding_optimizer(ap_new.gm, mesh, True)
            ap_new.sharding_optimizer = opt_new
            ap_new.input_constraints = None
            ap_new.output_constraints = None
            ap_new.active = True
            t_trace = time.perf_counter() - t0

            t_p0 = time.perf_counter()
            ap_new.add_input_constraints([(Shard(0), Replicate())])
            ap_new.add_parameter_memory_constraint(high=0.25)
            old_map = {
                opt_new.node_map[n]: old_by_name[n.name]
                for n in opt_new.nodes
                if n.name in old_by_name
                and n.op != "output"
                and old_by_name[n.name] < len(opt_new.strats[n].strategies)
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
            old_by_name = {
                n.name: eng_new.cur_out[opt_new.node_map[n]]
                for n in opt_new.strats
                if n.op != "output" and opt_new.node_map[n] in eng_new.cur_out
            }

            t_a0 = time.perf_counter()
            templated_apply_placement_common(ap_new, sp_new)
            t_common = time.perf_counter() - t_a0
            mark_fsdp_all_gather_recomputation(ap_new.parallel_gm.graph, ap_new.reshard_after_forward)
            t_aot0 = time.perf_counter()
            with skip_redundant_gm_recompile():
                aot_compile_joint_with_descriptors(
                    ap_new.joint_with_descriptors,
                    fw_compiler=functools.partial(ap_new.compiler_fn, tag_forward=True),
                    bw_compiler=ap_new.compiler_fn,
                )
            t_aot = time.perf_counter() - t_aot0
            t_apply = time.perf_counter() - t_a0

            out["transitions"][label] = {
                "seq_len": s,
                "T_trace_s": t_trace,
                "T_plan_s": t_plan,
                "T_plan_build_s": eng_new.result.build_s,
                "T_plan_solve_s": eng_new.result.solve_s,
                "objective_us": obj_us,
                "T_apply_common_s": t_common,
                "T_apply_aot_s": t_aot,
                "T_apply_s": t_apply,
                "T_total_s": t_trace + t_plan + t_apply,
            }
    return out


def _run_unified() -> dict:
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from transformers import AutoConfig
    from autoparallel.api import (
        AutoParallel,
        aot_compile_joint_with_descriptors,
        mark_fsdp_all_gather_recomputation,
    )
    from loki_unified_graph import UnifiedReconfigurableGraph

    mesh = _init_dist_and_mesh()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    qcfg = AutoConfig.from_pretrained(str(WORK / "qwen"), local_files_only=True)

    urg = UnifiedReconfigurableGraph(mesh=mesh, mp_policy=mp, cost_model="measured")
    t_cold = urg.build_once(
        lambda: _build_qwen_meta(qcfg),
        lambda: torch.randint(qcfg.vocab_size, (4, 1024), device="cuda"),
        in_constraint=[(Shard(0), Replicate())],
        mem_high=0.25,
    )

    # Initial S=1024 solve (cold steady state)
    _, _, init_plan_stats = urg.stage2_solve(old_assign_by_name=None, amortize_steps=30)
    old_by_name = init_plan_stats["assign_by_name"]

    out = {"cold_build_s": t_cold, "init_solve_s": init_plan_stats["T_plan_s"], "transitions": {}, "equiv": {}}

    for label, s in (("T1_1024_to_2048", 2048), ("T2_2048_to_4096", 4096), ("T3_4096_to_2048", 2048)):
        in_fn = lambda s=s: torch.randint(qcfg.vocab_size, (4, s), device="cuda")
        st1 = urg.stage1_update(_build_qwen_meta(qcfg), in_fn)
        sp, obj_us, st2 = urg.stage2_solve(old_assign_by_name=old_by_name, amortize_steps=30)
        old_by_name = st2["assign_by_name"]

        aot_sigs = {}

        def _wrap(tag_fwd):
            def _fn(fx_g, ex):
                aot_sigs["fw" if tag_fwd else "bw"] = _extract_graph_signature(fx_g)
                from functorch.compile import make_boxed_func

                return make_boxed_func(fx_g.forward)

            return _fn

        parallel_gm, _, _, _, st3 = urg.stage3_apply_and_partition(
            sp, fw_compiler_fn=_wrap(True), bw_compiler_fn=_wrap(False), reshard_after_forward=True
        )
        p_sig = _extract_graph_signature(parallel_gm)

        out["transitions"][label] = {
            "seq_len": s,
            "T_trace_s": st1["T_trace_s"],
            "trace_stats": st1,
            "T_plan_s": st2["T_plan_s"],
            "T_plan_build_s": st2["T_plan_build_s"],
            "T_plan_solve_s": st2["T_plan_solve_s"],
            "edge_dedup_cache_size": st2["edge_dedup_cache_size"],
            "objective_us": obj_us,
            "T_apply_common_s": st3["T_apply_common_s"],
            "T_apply_aot_s": st3["T_apply_aot_s"],
            "T_apply_s": st3["T_apply_total_s"],
            "apply_stats": st3,
            "T_total_s": st1["T_trace_s"] + st2["T_plan_s"] + st3["T_apply_total_s"],
            "parallel_sig": p_sig,
            "aot_sigs": aot_sigs,
        }

        # Strict equivalence check on the SAME sp_new (for T1 2048 and T2 4096) against Native apply_sharding_to_model
        if label in ("T1_1024_to_2048", "T2_2048_to_4096"):
            # Verify Stage-1 shape propagation matches FastShapeProp 100%
            from loki_trace import FastShapeProp

            def _val_geom(v):
                if isinstance(v, torch.Tensor):
                    return ["T", [int(x) for x in v.shape], [int(x) for x in v.stride()], str(v.dtype)]
                if isinstance(v, (tuple, list)):
                    return [type(v).__name__, [_val_geom(e) for e in v]]
                return repr(v)

            folded_shapes = {
                n.name: _val_geom(n.meta.get("val"))
                for n in urg.persistent_gm.graph.nodes
                if n.op in ("placeholder", "call_function")
            }

            urg._materialize_persistent_shapes(_build_qwen_meta(qcfg), in_fn, full_prop=True)
            full_shapes = {
                n.name: _val_geom(n.meta.get("val"))
                for n in urg.persistent_gm.graph.nodes
                if n.op in ("placeholder", "call_function")
            }
            shape_mismatches = [k for k in folded_shapes if folded_shapes[k] != full_shapes.get(k)]

            # Run Native apply_sharding_to_model + AOT on a copy of the exact same persistent_gm & sp!
            import copy
            from autoparallel.optimize_sharding import _produces_tensor

            ap_ref = AutoParallel(
                _build_qwen_meta(qcfg), in_fn, mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
            )
            with ap_ref:
                gm_ref = copy.deepcopy(urg.persistent_gm)
                for rn in list(gm_ref.graph.nodes):
                    if rn.op == "call_function" and not _produces_tensor(rn.meta.get("val")):
                        rv = rn.meta.get("val")
                        if isinstance(rv, (int, float, bool)):
                            rn.replace_all_uses_with(rv)
                gm_ref.graph.eliminate_dead_code()
                gm_ref.recompile()

                with ap_ref.fake_mode:
                    jwd_orig = ap_ref.joint_with_descriptors
                    ph_vals_ref = list(jwd_orig._aot_state.flat_args) + list(jwd_orig._aot_state.fw_metadata.traced_tangents)
                    FastShapeProp(gm_ref).run(*ph_vals_ref)

                urg_node_by_name = {n.name: n for n in urg.persistent_gm.graph.nodes}
                ref_sp = {}
                for rn in gm_ref.graph.nodes:
                    un = urg_node_by_name.get(rn.name)
                    if un is not None and un in sp:
                        ref_sp[rn] = sp[un]

                ap_ref.gm = gm_ref
                jwd_orig.graph_module = gm_ref
                jwd_orig._aot_graph_capture.graph_module = gm_ref
                ap_ref._apply_placement_common(ref_sp)
                mark_fsdp_all_gather_recomputation(ap_ref.parallel_gm.graph, ap_ref.reshard_after_forward)
                ref_aot_sigs = {}

                def _wrap_ref(tag_fwd):
                    base = functools.partial(ap_ref.compiler_fn, tag_forward=tag_fwd)

                    def _fn(fx_g, ex):
                        ref_aot_sigs["fw" if tag_fwd else "bw"] = _extract_graph_signature(fx_g)
                        return base(fx_g, ex)

                    return _fn

                aot_compile_joint_with_descriptors(
                    ap_ref.joint_with_descriptors, fw_compiler=_wrap_ref(True), bw_compiler=_wrap_ref(False)
                )
                ref_p_sig = _extract_graph_signature(ap_ref.parallel_gm)

            def _ms(shapes):
                return Counter((tuple(s), dt) if isinstance(s, list) else (s, dt) for s, dt in shapes)

            eq = {
                "stage1_folded_shape_mismatches": len(shape_mismatches),
                "parallel_out_shapes_match": p_sig["out_shapes"] == ref_p_sig["out_shapes"],
                "parallel_collectives_match": p_sig["collective_counts"] == ref_p_sig["collective_counts"],
                "fw_collectives_match": aot_sigs["fw"]["collective_counts"] == ref_aot_sigs["fw"]["collective_counts"],
                "bw_collectives_match": aot_sigs["bw"]["collective_counts"] == ref_aot_sigs["bw"]["collective_counts"],
                "fw_out_multiset_match": _ms(aot_sigs["fw"]["out_shapes"]) == _ms(ref_aot_sigs["fw"]["out_shapes"]),
                "bw_out_multiset_match": _ms(aot_sigs["bw"]["out_shapes"]) == _ms(ref_aot_sigs["bw"]["out_shapes"]),
                "urg_parallel_collectives": p_sig["collective_counts"],
                "ref_parallel_collectives": ref_p_sig["collective_counts"],
                "urg_fw_collectives": aot_sigs["fw"]["collective_counts"],
                "ref_fw_collectives": ref_aot_sigs["fw"]["collective_counts"],
                "urg_bw_collectives": aot_sigs["bw"]["collective_counts"],
                "ref_bw_collectives": ref_aot_sigs["bw"]["collective_counts"],
            }
            eq["all_pass"] = (
                eq["stage1_folded_shape_mismatches"] == 0
                and eq["parallel_out_shapes_match"]
                and eq["parallel_collectives_match"]
                and eq["fw_collectives_match"]
                and eq["bw_collectives_match"]
                and eq["fw_out_multiset_match"]
                and eq["bw_out_multiset_match"]
            )
            out["equiv"][label] = eq

    return out


def _run_subproc(args: list[str]) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"Subprocess {args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(f"No RESULT_JSON in {args}:\n{proc.stdout}\n{proc.stderr}")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        os.chdir(WORK)
        mode = sys.argv[2]
        if mode == "native":
            res = _run_native(int(sys.argv[3]))
        elif mode == "loki_current":
            res = _run_loki_current()
        elif mode == "unified":
            res = _run_unified()
        else:
            raise ValueError(mode)
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return

    print("=== Running Native (S=2048, S=4096) ===", flush=True)
    nat_2048 = _run_subproc(["--worker", "native", "2048"])
    nat_4096 = _run_subproc(["--worker", "native", "4096"])

    print("=== Running Loki Current (1024->2048->4096) ===", flush=True)
    loki_cur = _run_subproc(["--worker", "loki_current"])

    print("=== Running Loki Unified 3-Stage Persistent Graph (1024->2048->4096->2048) ===", flush=True)
    unified = _run_subproc(["--worker", "unified"])

    summary = {
        "native_2048": nat_2048,
        "native_4096": nat_4096,
        "loki_current": loki_cur,
        "loki_unified": unified,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== END-TO-END 3-STAGE SUMMARY (seconds) ===", flush=True)
    rows = [
        ("Native (S=2048)", nat_2048),
        ("Loki Current (1024->2048)", loki_cur["transitions"]["1024_to_2048"]),
        ("Unified T1 (1024->2048)", unified["transitions"]["T1_1024_to_2048"]),
        ("Unified T3 (4096->2048)", unified["transitions"]["T3_4096_to_2048"]),
        ("Native (S=4096)", nat_4096),
        ("Loki Current (2048->4096)", loki_cur["transitions"]["2048_to_4096"]),
        ("Unified T2 (2048->4096)", unified["transitions"]["T2_2048_to_4096"]),
    ]
    for name, d in rows:
        print(
            f"{name:28s} | T_trace={d['T_trace_s']:6.3f}s | T_plan={d['T_plan_s']:6.3f}s "
            f"(build={d['T_plan_build_s']:5.3f}, solve={d['T_plan_solve_s']:5.3f}) "
            f"| T_apply={d['T_apply_s']:6.3f}s (common={d['T_apply_common_s']:5.3f}, aot={d['T_apply_aot_s']:5.3f}) "
            f"| TOTAL={d['T_total_s']:6.3f}s | obj={d['objective_us']:.1f}",
            flush=True,
        )

    print("\n=== VERIFICATION GATES ===", flush=True)
    for k, eq in unified["equiv"].items():
        print(f"[{k}] all_pass={eq['all_pass']} details={json.dumps(eq)}", flush=True)


if __name__ == "__main__":
    main()
