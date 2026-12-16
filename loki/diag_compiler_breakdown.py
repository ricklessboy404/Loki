"""Non-invasive Day 1-2 compiler breakdown & canonical equivalence diagnostic (0 cloud cost).

Profiles fine-grained sub-steps inside T_plan (including Batch=2 _build_problem spike,
FlopCounterMode vs key hashing, measured comm interpolation, and factor assembly) and
T_apply (block hits vs misses, splicing, CSE, GraphModule, partitioners, min-cut fallback,
recompile, python_code, and handoff callbacks) without modifying core Loki or third_party/.

Also extracts canonical FX graph topology, collective order, saved-tensor boundaries, and
literal differences across 2048, 3072 (warm & cold), and 4096.
"""
from __future__ import annotations

import functools
import inspect
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOCAL_REPRO = ROOT / "local_repro"
UPSTREAM = ROOT / "third_party" / "autoparallel"

for p in (str(UPSTREAM), str(ROOT), str(LOCAL_REPRO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(LOCAL_REPRO)


def _apply_local_torch211_shims():
    import torch
    import torch.distributed.tensor._dtensor_spec as dts
    import torch.distributed.tensor._ops.utils as dtu
    import torch.distributed.tensor._redistribute as red
    from torch.distributed.tensor._sharding_prop import _SingleDimStrategyInfo

    if not hasattr(dts, "_StridedShardNotDecodableError"):
        class _StridedShardNotDecodableError(Exception):
            pass

        dts._StridedShardNotDecodableError = _StridedShardNotDecodableError
    if not hasattr(red, "_redistribute_cost_sort_key"):
        red._redistribute_cost_sort_key = lambda cost: float(cost)
    if not hasattr(_SingleDimStrategyInfo, "allow_uneven_sharding"):
        _SingleDimStrategyInfo.allow_uneven_sharding = False
    if "allow_uneven_sharding" not in inspect.signature(dtu.expand_to_full_mesh_op_strategy).parameters:
        _orig_exp = dtu.expand_to_full_mesh_op_strategy

        def _wrapped_exp(*args, allow_uneven_sharding=None, **kwargs):
            return _orig_exp(*args, **kwargs)

        dtu.expand_to_full_mesh_op_strategy = _wrapped_exp

    import attention_mode
    from transformers.integrations import sdpa_attention

    attention_mode.repeat_kv_explicitly = lambda *a, **k: False
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    torch.cuda.get_device_name = lambda device=None: "NVIDIA GeForce RTX 3090"
    torch.cuda.get_device_capability = lambda device=None: (8, 6)
    torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True


class _ProfilerState:
    def __init__(self):
        self.timings: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])  # [calls, total_s]
        self.counters: dict[str, int] = defaultdict(int)
        self.events: dict[str, Any] = {}

    def reset(self):
        self.timings.clear()
        self.counters.clear()
        self.events.clear()

    def record(self, name: str, dt: float):
        rec = self.timings[name]
        rec[0] += 1
        rec[1] += dt

    def snapshot(self) -> dict[str, Any]:
        return {
            "timings": {
                k: {"calls": int(v[0]), "total_s": float(v[1])}
                for k, v in sorted(self.timings.items())
            },
            "counters": dict(sorted(self.counters.items())),
            "events": dict(self.events),
        }


PROF = _ProfilerState()


def _timed(metric_name: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            PROF.record(metric_name, time.perf_counter() - t0)

    return wrapper


def _install_instrumentation():
    import torch
    import autoparallel.api as ap_api
    import autoparallel.cost_models.collective_runtime_estimation as comm_mod
    import autoparallel.cost_models.compute_estimation as ce_mod
    from torch._functorch import aot_autograd as aa_mod
    from torch._functorch import partitioners as part_mod
    from torch._functorch._aot_autograd import graph_compile as gc_mod
    import loki.plan as loki_plan
    import loki.unified_graph as ug_mod

    ULS = ug_mod.UnifiedLokiSolver
    URG = ug_mod.UnifiedReconfigurableGraph
    ASS = loki_plan.ApproximateShardingSolver

    # --- T_plan: _build_problem and substeps ---
    orig_bp_prob = ULS._build_problem

    def wrapped_build_problem(self, *args, **kwargs):
        stage = "s1" if self.enable_coarsening else "s2"
        hit_before = len(self._pstate.get("topo_cache", {}))
        t0 = time.perf_counter()
        res = orig_bp_prob(self, *args, **kwargs)
        dt = time.perf_counter() - t0
        PROF.record(f"plan.{stage}._build_problem", dt)
        hit = (len(self._pstate.get("topo_cache", {})) == hit_before) and bool(
            getattr(self, "_build_times", {}).get("reused_persistent_topology")
        )
        PROF.counters[f"plan.{stage}.topo_cache_hit"] = 1 if hit else 0
        return res

    ULS._build_problem = wrapped_build_problem
    ULS._topology_direct = _timed("plan.miss._topology_direct", ULS._topology_direct)
    ASS._build_memory_info = _timed("plan.miss._build_memory_info", ASS._build_memory_info)
    loki_plan.LokiSolver._build_groups = _timed("plan.miss._build_groups", loki_plan.LokiSolver._build_groups)

    # --- T_plan: unary + edge + solver phases ---
    orig_self_vec = ULS._self_cost_vec_lazy
    orig_edge_mat = ULS._edge_matrix_lazy
    orig_build_factors = ULS._build_factors

    def wrapped_build_factors(self, *args, **kwargs):
        stage = "s1" if self.enable_coarsening else "s2"
        t0 = time.perf_counter()
        res = orig_build_factors(self, *args, **kwargs)
        PROF.record(f"plan.{stage}._build_factors", time.perf_counter() - t0)
        return res

    def wrapped_self_vec(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_self_vec(self, *args, **kwargs)
        finally:
            PROF.record("plan._self_cost_vec_lazy", time.perf_counter() - t0)

    def wrapped_edge_mat(self, v, argi, p):
        ekey = (tuple(self.opt.mesh.shape), len(self.opt.nodes), v, argi, p)
        in_r_cache = ekey in self._R_cache
        edge_r_cache = self._pstate.get("edge_R_cache", {})
        tmpl_hit = ekey in self._pstate.get("edge_tmpl_cache", {})
        t0 = time.perf_counter()
        try:
            res = orig_edge_mat(self, v, argi, p)
        finally:
            PROF.record("plan._edge_matrix_lazy", time.perf_counter() - t0)
        if in_r_cache:
            PROF.counters["plan.edge_R_local_hit"] += 1
        elif ekey in edge_r_cache:
            PROF.counters["plan.edge_R_pstate_checked"] += 1
        if tmpl_hit:
            PROF.counters["plan.edge_tmpl_hit"] += 1
        else:
            PROF.counters["plan.edge_tmpl_miss"] += 1
        return res

    ULS._build_factors = wrapped_build_factors
    ULS._self_cost_vec_lazy = wrapped_self_vec
    ULS._edge_matrix_lazy = wrapped_edge_mat

    orig_spec_geom = ug_mod._spec_geom_sig

    def wrapped_spec_geom(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_spec_geom(*args, **kwargs)
        finally:
            PROF.record("plan._spec_geom_sig", time.perf_counter() - t0)

    ug_mod._spec_geom_sig = wrapped_spec_geom

    # fast_estimate_strategy_runtime_cost & FlopCounterMode
    orig_fast_est = loki_plan.fast_estimate_strategy_runtime_cost
    orig_up_est = ce_mod.estimate_strategy_runtime_cost

    def wrapped_up_est(node, strategy):
        t0 = time.perf_counter()
        try:
            return orig_up_est(node, strategy)
        finally:
            PROF.record("plan.upstream_estimate_runtime_cost", time.perf_counter() - t0)

    def wrapped_fast_est(node, strategy):
        t0 = time.perf_counter()
        try:
            return orig_fast_est(node, strategy)
        finally:
            PROF.record("plan.fast_estimate_runtime_cost", time.perf_counter() - t0)

    ce_mod.estimate_strategy_runtime_cost = wrapped_up_est
    loki_plan.estimate_strategy_runtime_cost = wrapped_up_est
    loki_plan.fast_estimate_strategy_runtime_cost = wrapped_fast_est

    # FlopCounterMode direct timing
    orig_compute_flops = ce_mod._compute_flops

    def wrapped_compute_flops(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_compute_flops(*args, **kwargs)
        finally:
            PROF.record("plan._compute_flops", time.perf_counter() - t0)

    ce_mod._compute_flops = wrapped_compute_flops

    # Measured communication estimator & interpolate
    orig_est_comm = comm_mod.estimate_strategy_comms_cost
    orig_coll_comm = comm_mod.collective_comm_cost

    def wrapped_est_comm(src_spec, tgt_spec):
        t0 = time.perf_counter()
        try:
            return orig_est_comm(src_spec, tgt_spec)
        finally:
            PROF.record("plan.estimate_strategy_comms_cost", time.perf_counter() - t0)

    def wrapped_coll_comm(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_coll_comm(*args, **kwargs)
        finally:
            PROF.record("plan.collective_comm_cost", time.perf_counter() - t0)

    comm_mod.estimate_strategy_comms_cost = wrapped_est_comm
    ug_mod.estimate_strategy_comms_cost = wrapped_est_comm
    comm_mod.collective_comm_cost = wrapped_coll_comm

    # Solver refine steps
    ULS._belief_propagation = _timed("plan.solver._belief_propagation", ULS._belief_propagation)
    ASS._memory_repair = _timed("plan.solver._memory_repair", ASS._memory_repair)
    ASS._coordinate_descent = _timed("plan.solver._coordinate_descent", ASS._coordinate_descent)
    ASS._star_block_search = _timed("plan.solver._star_block_search", ASS._star_block_search)
    ULS._post_solve_plan_gate = _timed("plan.solver._post_solve_plan_gate", ULS._post_solve_plan_gate)
    ASS._write_back = _timed("plan.solver._write_back", ASS._write_back)

    # --- T_apply: block lowering, splicing, AOT, partitioners, recompile, python_code ---
    URG._fast_make_local_args = _timed("apply._fast_make_local_args", URG._fast_make_local_args)
    URG._compute_block_sig_fast = _timed("apply._compute_block_sig_fast", URG._compute_block_sig_fast)
    URG._lower_segment_with_local_vals = _timed("apply._lower_segment_miss", URG._lower_segment_with_local_vals)

    orig_splice = URG._splice_block

    def wrapped_splice(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_splice(self, *args, **kwargs)
        finally:
            PROF.record("apply._splice_block", time.perf_counter() - t0)

    URG._splice_block = wrapped_splice

    orig_fx_cse = torch._functorch.partitioners.fx_graph_cse
    torch._functorch.partitioners.fx_graph_cse = _timed("apply.fx_graph_cse", orig_fx_cse)

    # Partitioners & GraphModule recompile/python_code
    orig_default_part = part_mod.default_partition
    orig_min_cut = part_mod.min_cut_rematerialization_partition
    orig_extract = part_mod._extract_graph_with_inputs_outputs

    def wrapped_min_cut(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_min_cut(*args, **kwargs)
        finally:
            PROF.record("aot.min_cut_rematerialization_partition", time.perf_counter() - t0)

    def wrapped_default_part(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_default_part(*args, **kwargs)
        finally:
            PROF.record("aot.default_partition", time.perf_counter() - t0)

    def wrapped_extract(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_extract(*args, **kwargs)
        finally:
            PROF.record("aot._extract_graph_with_inputs_outputs", time.perf_counter() - t0)

    part_mod.min_cut_rematerialization_partition = wrapped_min_cut
    part_mod.default_partition = wrapped_default_part
    part_mod._extract_graph_with_inputs_outputs = wrapped_extract

    orig_gm_recomp = torch.fx.GraphModule.recompile
    orig_g_pycode = torch.fx.Graph.python_code

    def wrapped_gm_recomp(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_gm_recomp(self, *args, **kwargs)
        finally:
            PROF.record("fx.GraphModule.recompile", time.perf_counter() - t0)

    def wrapped_g_pycode(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_g_pycode(self, *args, **kwargs)
        finally:
            PROF.record("fx.Graph.python_code", time.perf_counter() - t0)

    torch.fx.GraphModule.recompile = wrapped_gm_recomp
    torch.fx.Graph.python_code = wrapped_g_pycode

    # Wrap aot_stage2_compile to inspect the actual partition_fn used!
    def _wrap_aot_stage2(orig_fn):
        def wrapped(aot_state, aot_graph_capture, partition_fn, fw_compiler, bw_compiler, *rest, **kw):
            pname = getattr(partition_fn, "__name__", repr(partition_fn))
            PROF.events["aot_partition_fn_arg"] = pname

            def timed_pfn(*pargs, **pkwargs):
                t0 = time.perf_counter()
                try:
                    # Also detect direct default_partition / min_cut inside partition_fn
                    if partition_fn is orig_default_part:
                        return wrapped_default_part(*pargs, **pkwargs)
                    if partition_fn is orig_min_cut:
                        return wrapped_min_cut(*pargs, **pkwargs)
                    return partition_fn(*pargs, **pkwargs)
                finally:
                    PROF.record("aot.partition_fn_outer", time.perf_counter() - t0)

            t_all = time.perf_counter()
            try:
                return orig_fn(aot_state, aot_graph_capture, timed_pfn, fw_compiler, bw_compiler, *rest, **kw)
            finally:
                PROF.record("aot.aot_stage2_compile", time.perf_counter() - t_all)

        return wrapped

    wrapped_s2_aa = _wrap_aot_stage2(aa_mod.aot_stage2_compile)
    aa_mod.aot_stage2_compile = wrapped_s2_aa
    if hasattr(gc_mod, "aot_stage2_compile"):
        gc_mod.aot_stage2_compile = _wrap_aot_stage2(gc_mod.aot_stage2_compile)


def _canonical_arg(arg, node_to_idx: dict) -> Any:
    import torch

    if isinstance(arg, torch.fx.Node):
        return ("N", node_to_idx[arg])
    if isinstance(arg, list):
        return ["L", [_canonical_arg(x, node_to_idx) for x in arg]]
    if isinstance(arg, tuple):
        return ("T", tuple(_canonical_arg(x, node_to_idx) for x in arg))
    if isinstance(arg, slice):
        return ("SL", arg.start, arg.stop, arg.step)
    if isinstance(arg, (int, float, bool, str, type(None))):
        return arg
    return repr(arg)


_COLL_PATTERNS = (
    ("all_gather", "all_gather_into_tensor"),
    ("reduce_scatter", "reduce_scatter_tensor"),
    ("all_reduce", "c10d_functional.all_reduce"),
    ("shard_dim_alltoall", "shard_dim_alltoall"),
    ("wait_tensor", "wait_tensor"),
    ("select_shard", "select_shard"),
)


def _extract_canonical_graph(gm) -> dict[str, Any]:
    nodes = list(gm.graph.nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    canon_nodes = []
    collectives = []
    placeholders = []
    out_items = None

    for i, n in enumerate(nodes):
        tstr = str(n.target)
        c_args = _canonical_arg(n.args, node_to_idx)
        c_kw = tuple(sorted((k, _canonical_arg(v, node_to_idx)) for k, v in n.kwargs.items()))
        canon_nodes.append((n.op, tstr, c_args, c_kw))
        if n.op == "placeholder":
            val = n.meta.get("val")
            is_tensor = hasattr(val, "shape")
            placeholders.append((n.name, "tensor" if is_tensor else type(val).__name__))
        elif n.op == "output":
            out_items = c_args
        elif n.op == "call_function":
            for ckind, sub in _COLL_PATTERNS:
                if sub in tstr:
                    collectives.append((i, ckind, tstr, c_args))
                    break

    return {
        "num_nodes": len(nodes),
        "num_placeholders": len(placeholders),
        "placeholders": placeholders,
        "output_arity": len(nodes[-1].args[0]) if (nodes and nodes[-1].op == "output" and isinstance(nodes[-1].args[0], (tuple, list))) else None,
        "canon_nodes": canon_nodes,
        "collectives": collectives,
    }


def _make_instrumented_pack_compilers(grid):
    from functorch.compile import make_boxed_func
    from loki.handoff import _build_pg_map, _extract_consts, _normalize_c10d_groups

    pg_map = _build_pg_map(grid)
    captured: dict[str, Any] = {}
    canon_graphs: dict[str, Any] = {}

    def make_compiler(role: str):
        def compiler(gm, example_inputs):
            t_cb0 = time.perf_counter()

            t0 = time.perf_counter()
            _normalize_c10d_groups(gm, pg_map)
            PROF.record(f"handoff.{role}.normalize_c10d", time.perf_counter() - t0)

            t0 = time.perf_counter()
            py_code = gm.graph.python_code("self")
            PROF.record(f"handoff.{role}.python_code", time.perf_counter() - t0)

            t0 = time.perf_counter()
            code_str = gm.code
            PROF.record(f"handoff.{role}.gm_code", time.perf_counter() - t0)

            t0 = time.perf_counter()
            consts = _extract_consts(gm)
            PROF.record(f"handoff.{role}.extract_consts", time.perf_counter() - t0)

            t0 = time.perf_counter()
            canon_graphs[role] = _extract_canonical_graph(gm)
            PROF.record(f"diag.{role}.canon_extract", time.perf_counter() - t0)

            t0 = time.perf_counter()
            boxed = make_boxed_func(gm.forward)
            PROF.record(f"handoff.{role}.make_boxed", time.perf_counter() - t0)

            captured[role] = dict(
                code=code_str,
                consts=consts,
                global_keys=[k for k in py_code.globals.keys() if k not in ("torch", "device", "inf", "nan")],
            )
            PROF.record(f"handoff.{role}.compiler_total", time.perf_counter() - t_cb0)
            return boxed

        return compiler

    def finalize_pkg(jwd, sharded_params, sharded_buffers):
        fw_meta = jwd._aot_state.fw_metadata

        def specs(pairs):
            return [(n, tuple(p.shape), p.dtype, tuple(p.placements), p.requires_grad) for n, p in pairs]

        return dict(
            fw_code=captured["fw"]["code"],
            bw_code=captured["bw"]["code"],
            fw_consts=captured["fw"]["consts"],
            bw_consts=captured["bw"]["consts"],
            fw_globals=captured["fw"]["global_keys"],
            bw_globals=captured["bw"]["global_keys"],
            num_fwd_ret=fw_meta.num_forward_returns,
            params=specs(sharded_params.items()),
            buffers=specs(sharded_buffers.items()),
            param_order=jwd.params_spec,
            buffer_order=jwd.buffers_spec,
            out_spec=jwd.out_spec,
            mesh_ndim=grid.ndim,
            _canon_graphs=canon_graphs,
        )

    return make_compiler("fw"), make_compiler("bw"), finalize_pkg


def _diff_canon_literals(a_val, b_val, path: str, out: list):
    if type(a_val) != type(b_val):
        out.append((path, a_val, b_val))
        return
    if isinstance(a_val, (tuple, list)):
        if len(a_val) != len(b_val):
            out.append((path, a_val, b_val))
            return
        for idx, (x, y) in enumerate(zip(a_val, b_val)):
            _diff_canon_literals(x, y, f"{path}[{idx}]", out)
    elif a_val != b_val:
        out.append((path, a_val, b_val))


def _compare_cases(name_a: str, cap_a: dict, name_b: str, cap_b: dict) -> dict[str, Any]:
    assign_a = cap_a["assign_by_name"]
    assign_b = cap_b["assign_by_name"]
    diff_assign = [k for k in assign_a if assign_a.get(k) != assign_b.get(k)]
    diff_params = [k for k in cap_a["param_layouts"] if cap_a["param_layouts"][k] != cap_b["param_layouts"].get(k)]

    result: dict[str, Any] = {
        "pair": f"{name_a} vs {name_b}",
        "assign_all_nodes_identical": len(diff_assign) == 0,
        "diff_assign_node_count": len(diff_assign),
        "diff_param_count": len(diff_params),
        "param_layouts_identical": cap_a["param_layouts"] == cap_b["param_layouts"],
        "num_fwd_ret_a": cap_a["num_fwd_ret"],
        "num_fwd_ret_b": cap_b["num_fwd_ret"],
    }

    for role in ("fw", "bw"):
        ga = cap_a["canon"][role]
        gb = cap_b["canon"][role]
        na = ga["canon_nodes"]
        nb = gb["canon_nodes"]
        same_len = len(na) == len(nb)
        op_seq_identical = same_len and all((x[0], x[1]) == (y[0], y[1]) for x, y in zip(na, nb))
        topo_identical = op_seq_identical
        lit_diff_by_target: Counter = Counter()
        lit_diff_samples: dict[str, list] = defaultdict(list)

        if op_seq_identical:
            # Check edge topology vs literal diffs
            for idx, (xa, xb) in enumerate(zip(na, nb)):
                _, tgt, args_a, kw_a = xa
                _, _, args_b, kw_b = xb
                diffs = []
                _diff_canon_literals(args_a, args_b, "args", diffs)
                _diff_canon_literals(kw_a, kw_b, "kwargs", diffs)
                for dpath, va, vb in diffs:
                    if isinstance(va, tuple) and len(va) == 2 and va[0] == "N":
                        topo_identical = False
                    elif isinstance(vb, tuple) and len(vb) == 2 and vb[0] == "N":
                        topo_identical = False
                    else:
                        lit_diff_by_target[tgt] += 1
                        if len(lit_diff_samples[tgt]) < 4:
                            lit_diff_samples[tgt].append({"node_idx": idx, "path": dpath, "a": va, "b": vb})

        coll_a = [(c[1], c[2]) for c in ga["collectives"]]
        coll_b = [(c[1], c[2]) for c in gb["collectives"]]
        result[role] = {
            "nodes_a": len(na),
            "nodes_b": len(nb),
            "placeholders_a": ga["num_placeholders"],
            "placeholders_b": gb["num_placeholders"],
            "placeholders_identical": ga["placeholders"] == gb["placeholders"],
            "op_seq_identical": op_seq_identical,
            "edge_topology_identical": topo_identical,
            "collective_order_identical": coll_a == coll_b,
            "collective_count_a": len(coll_a),
            "collective_count_b": len(coll_b),
            "literal_diff_counts_by_op": dict(lit_diff_by_target.most_common()),
            "literal_diff_samples": dict(lit_diff_samples),
        }

    result["saved_boundary_identical"] = (
        cap_a["num_fwd_ret"] == cap_b["num_fwd_ret"]
        and result["fw"]["placeholders_identical"]
        and result["bw"]["placeholders_identical"]
        and result["fw"]["edge_topology_identical"]
        and result["bw"]["edge_topology_identical"]
    )
    return result


def _run_case(urg, cfg, mesh, seq_len: int, old_assign: dict | None, amortize_steps: int, reset_bp: bool = False, batch_size: int = 4):
    import torch
    from loki.handoff import rank_generic_sharding
    from loki.models import TrainingLossMemorySafe

    with torch.device("meta"):
        m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")
    s1 = urg.stage1_update(m, lambda: torch.randint(cfg.vocab_size, (batch_size, seq_len), device="cuda"))

    if reset_bp:
        urg.solver_state["last_bp_msgs"] = None
        urg.solver_state["last_bp_msgs_stage2"] = None
        urg.solver_state["last_bp_meta"] = None
        urg.solver_state["last_bp_meta_stage2"] = None
        if "bp_msg_cache" in urg.solver_state:
            urg.solver_state["bp_msg_cache"].clear()

    PROF.reset()
    sp, obj_us, s2 = urg.stage2_solve(
        old_assign, amortize_steps=amortize_steps, mem_high=0.25, even_shard_guard=True, migration_mode="plan_gate"
    )
    prof_plan = PROF.snapshot()

    PROF.reset()
    fw_c, bw_c, finalize_pkg = _make_instrumented_pack_compilers(mesh)
    with rank_generic_sharding(mesh):
        _, sp_params, sp_bufs, _, s3 = urg.stage3_apply_and_partition(
            sp, fw_c, bw_c, reshard_after_forward=True, skip_recompile=False
        )
    pkg = finalize_pkg(urg.current_jwd, sp_params, sp_bufs)
    prof_apply = PROF.snapshot()

    param_layouts = {name: tuple(repr(p) for p in dt.placements) for name, dt in sp_params.items()}
    rec = {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "amortize_steps": amortize_steps,
        "reset_bp": reset_bp,
        "T_trace_s": s1["T_trace_s"],
        "s2": {k: v for k, v in s2.items() if k != "assign_by_name"},
        "s3": s3,
        "obj_us": float(obj_us),
        "prof_plan": prof_plan,
        "prof_apply": prof_apply,
    }
    cap = {
        "assign_by_name": s2["assign_by_name"],
        "param_layouts": param_layouts,
        "num_fwd_ret": pkg["num_fwd_ret"],
        "canon": pkg["_canon_graphs"],
    }
    return rec, cap


def main():
    _apply_local_torch211_shims()
    import torch
    import torch.distributed as dist
    from collections import OrderedDict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    import plan_3090
    from loki.models import TrainingLossMemorySafe
    from loki.unified_graph import UnifiedReconfigurableGraph

    torch.set_num_threads(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    plan_3090.calibrated_model(4)
    _install_instrumentation()

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def meta_fn():
        with torch.device("meta"):
            return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    urg = UnifiedReconfigurableGraph(mesh, mp, cost_model="measured")
    t_cold = urg.build_once(
        meta_fn,
        lambda: torch.randint(cfg.vocab_size, (4, 1024), device="cuda"),
        [(Shard(0), Replicate())],
        mem_high=0.25,
        even_shard_guard=True,
    )
    PROF.reset()
    sp0, obj0, s2_0 = urg.stage2_solve(None, mem_high=0.25, even_shard_guard=True)
    prof_init = PROF.snapshot()

    cases: list[dict[str, Any]] = []
    caps: dict[str, dict[str, Any]] = {}

    # 1) 1K -> 2K
    r_2k, c_2k = _run_case(urg, cfg, mesh, 2048, s2_0["assign_by_name"], amortize_steps=30)
    r_2k["name"] = "1K->2K"
    cases.append(r_2k)
    caps["1K->2K"] = c_2k

    # 2) 2K -> 4K
    r_4k, c_4k = _run_case(urg, cfg, mesh, 4096, c_2k["assign_by_name"], amortize_steps=30)
    r_4k["name"] = "2K->4K"
    cases.append(r_4k)
    caps["2K->4K"] = c_4k

    # Save exact 4K BP state so 4K->3072 and 4K->2K both branch cleanly from 4K
    bp1_4k = {k: v.copy() for k, v in (urg.solver_state.get("last_bp_msgs") or {}).items()}
    bp2_4k = {k: v.copy() for k, v in (urg.solver_state.get("last_bp_msgs_stage2") or {}).items()}
    meta1_4k = urg.solver_state.get("last_bp_meta")
    meta2_4k = urg.solver_state.get("last_bp_meta_stage2")
    bpcache_4k = OrderedDict(urg.solver_state.get("bp_msg_cache") or {})

    def _restore_4k_bp():
        urg.solver_state["last_bp_msgs"] = {k: v.copy() for k, v in bp1_4k.items()}
        urg.solver_state["last_bp_msgs_stage2"] = {k: v.copy() for k, v in bp2_4k.items()}
        urg.solver_state["last_bp_meta"] = meta1_4k
        urg.solver_state["last_bp_meta_stage2"] = meta2_4k
        urg.solver_state["bp_msg_cache"] = OrderedDict(bpcache_4k)

    # 3) Clean 4K -> 3072 (warm from 4K)
    _restore_4k_bp()
    r_3072_w, c_3072_w = _run_case(urg, cfg, mesh, 3072, c_4k["assign_by_name"], amortize_steps=30)
    r_3072_w["name"] = "4K->3072 (warm)"
    cases.append(r_3072_w)
    caps["4K->3072 (warm)"] = c_3072_w

    # 4) Clean cold 3072
    r_3072_c, c_3072_c = _run_case(urg, cfg, mesh, 3072, None, amortize_steps=0, reset_bp=True)
    r_3072_c["name"] = "3072 (cold)"
    cases.append(r_3072_c)
    caps["3072 (cold)"] = c_3072_c

    # 5) Clean 4K -> 2K (return to 2048)
    _restore_4k_bp()
    r_2k_ret, c_2k_ret = _run_case(urg, cfg, mesh, 2048, c_4k["assign_by_name"], amortize_steps=30)
    r_2k_ret["name"] = "4K->2K (return)"
    cases.append(r_2k_ret)
    caps["4K->2K (return)"] = c_2k_ret

    # 6) B4_2K -> B2_1K (profile _build_problem domain-change spike)
    r_b2, c_b2 = _run_case(urg, cfg, mesh, 1024, c_2k_ret["assign_by_name"], amortize_steps=30, batch_size=2)
    r_b2["name"] = "B4_2K->B2_1K"
    cases.append(r_b2)
    caps["B4_2K->B2_1K"] = c_b2

    comparisons = [
        _compare_cases("2K->4K", caps["2K->4K"], "4K->3072 (warm)", caps["4K->3072 (warm)"]),
        _compare_cases("2K->4K", caps["2K->4K"], "3072 (cold)", caps["3072 (cold)"]),
        _compare_cases("1K->2K", caps["1K->2K"], "4K->2K (return)", caps["4K->2K (return)"]),
        _compare_cases("1K->2K", caps["1K->2K"], "2K->4K", caps["2K->4K"]),
    ]

    out = {
        "cold_build_s": t_cold,
        "init_1024": {"s2": {k: v for k, v in s2_0.items() if k != "assign_by_name"}, "prof_plan": prof_init},
        "cases": cases,
        "equivalence_comparisons": comparisons,
    }
    out_path = ROOT / "experiment_results" / "diag_compiler_breakdown.json"
    out_path.write_text(json.dumps(out, indent=2))
    print("SAVED_COMPILER_BREAKDOWN:", out_path)

    for r in cases:
        pp = r["prof_plan"]["timings"]
        pa = r["prof_apply"]["timings"]
        ev = r["prof_apply"]["events"]
        print(f"\n=== [{r['name']}] obj={r['obj_us']:.0f} viol={r['s2']['even_solution_violations']} ===")
        print(
            f"  T_plan={r['s2']['T_plan_s']:.3f}s | s1_prob={pp.get('plan.s1._build_problem',{}).get('total_s',0):.3f}s "
            f"(topo={pp.get('plan.miss._topology_direct',{}).get('total_s',0):.3f}s, "
            f"mem={pp.get('plan.miss._build_memory_info',{}).get('total_s',0):.3f}s, "
            f"grp={pp.get('plan.miss._build_groups',{}).get('total_s',0):.3f}s) | "
            f"s1_fac={pp.get('plan.s1._build_factors',{}).get('total_s',0):.3f}s "
            f"[unary_vec={pp.get('plan._self_cost_vec_lazy',{}).get('total_s',0):.3f}s "
            f"(spec_sig={pp.get('plan._spec_geom_sig',{}).get('total_s',0):.3f}s, "
            f"fast_est={pp.get('plan.fast_estimate_runtime_cost',{}).get('total_s',0):.3f}s, "
            f"up_est={pp.get('plan.upstream_estimate_runtime_cost',{}).get('total_s',0):.3f}s, "
            f"flops={pp.get('plan._compute_flops',{}).get('total_s',0):.3f}s) | "
            f"edge_mat={pp.get('plan._edge_matrix_lazy',{}).get('total_s',0):.3f}s "
            f"(est_comm={pp.get('plan.estimate_strategy_comms_cost',{}).get('total_s',0):.3f}s, "
            f"coll={pp.get('plan.collective_comm_cost',{}).get('total_s',0):.3f}s)] | "
            f"bp={pp.get('plan.solver._belief_propagation',{}).get('total_s',0):.3f}s "
            f"cd={pp.get('plan.solver._coordinate_descent',{}).get('total_s',0):.3f}s "
            f"star={pp.get('plan.solver._star_block_search',{}).get('total_s',0):.3f}s"
        )
        print(
            f"  T_apply={r['s3']['T_apply_total_s']:.3f}s (common={r['s3']['T_apply_common_s']:.3f}s, aot={r['s3']['T_apply_aot_s']:.3f}s) | "
            f"part_fn={ev.get('aot_partition_fn_arg')} | "
            f"sig={pa.get('apply._compute_block_sig_fast',{}).get('total_s',0):.3f}s, "
            f"miss={pa.get('apply._lower_segment_miss',{}).get('total_s',0):.3f}s, "
            f"splice={pa.get('apply._splice_block',{}).get('total_s',0):.3f}s, "
            f"cse={pa.get('apply.fx_graph_cse',{}).get('total_s',0):.3f}s | "
            f"aot_s2={pa.get('aot.aot_stage2_compile',{}).get('total_s',0):.3f}s, "
            f"def_part={pa.get('aot.default_partition',{}).get('total_s',0):.3f}s, "
            f"min_cut={pa.get('aot.min_cut_rematerialization_partition',{}).get('total_s',0):.3f}s({pa.get('aot.min_cut_rematerialization_partition',{}).get('calls',0)}x), "
            f"extract={pa.get('aot._extract_graph_with_inputs_outputs',{}).get('total_s',0):.3f}s({pa.get('aot._extract_graph_with_inputs_outputs',{}).get('calls',0)}x), "
            f"recomp={pa.get('fx.GraphModule.recompile',{}).get('total_s',0):.3f}s({pa.get('fx.GraphModule.recompile',{}).get('calls',0)}x), "
            f"pycode={pa.get('fx.Graph.python_code',{}).get('total_s',0):.3f}s({pa.get('fx.Graph.python_code',{}).get('calls',0)}x), "
            f"fw_cb={pa.get('handoff.fw.compiler_total',{}).get('total_s',0):.3f}s(py={pa.get('handoff.fw.python_code',{}).get('total_s',0):.3f}s,gc={pa.get('handoff.fw.gm_code',{}).get('total_s',0):.3f}s), "
            f"bw_cb={pa.get('handoff.bw.compiler_total',{}).get('total_s',0):.3f}s(py={pa.get('handoff.bw.python_code',{}).get('total_s',0):.3f}s,gc={pa.get('handoff.bw.gm_code',{}).get('total_s',0):.3f}s)"
        )

    print("\n=== CANONICAL EQUIVALENCE ===")
    for c in comparisons:
        print(
            f"[{c['pair']}] assign_id={c['assign_all_nodes_identical']} (diff={c['diff_assign_node_count']}, param_diff={c['diff_param_count']}), "
            f"saved_id={c['saved_boundary_identical']}, "
            f"fw(topo={c['fw']['edge_topology_identical']}, coll={c['fw']['collective_order_identical']}, lit={c['fw']['literal_diff_counts_by_op']}), "
            f"bw(topo={c['bw']['edge_topology_identical']}, coll={c['bw']['collective_order_identical']}, lit={c['bw']['literal_diff_counts_by_op']})"
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
