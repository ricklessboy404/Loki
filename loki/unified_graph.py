"""Loki Unified 3-Stage Persistent Reconfigurable Graph (T_trace + T_plan + T_apply).

Maintains ONE persistent graph, ONE persistent ShardingOptimizer, ONE persistent
two-stage solver topology, and ONE persistent block/micro-template lowering engine
across runtime shape/strategy reconfigurations:
  - Stage 1 (T_trace): Block-folded FakeTensor propagation (runs only unique blocks
    + trunk; clones repeated block vals) + in-place TensorMeta rebinding on persistent
    root OpStrategies (no deepcopy, no re-clustering, no optimizer rebuild).
  - Stage 2 (T_plan): Reuses Stage-1 coarsened & Stage-2 uncoarsened solver topology
    (groups/choices/nbrs), deduplicates _edge_cost queries by physical tensor+placement
    content signature, and warm-starts TRW-S messages + Lagrangian multiplier.
  - Stage 3 (T_apply): Block-level slot instantiation (micro-template caches for
    collectives, decomposed ops, and static _VIEW_OPS; single-block patterns.apply;
    splices repeated blocks without FakeTensor dispatch; skips redundant recompile)
    + AOT joint partitioning with skip_redundant_gm_recompile.
"""
from __future__ import annotations

import contextlib
import copy
import math
import operator
import time
from collections import OrderedDict, defaultdict
from typing import Any

import numpy as np
import torch
import torch.fx.graph as fx_graph
from torch._inductor.fx_passes.post_grad import (
    remove_assert_ops,
    remove_noop_ops,
    view_to_reshape,
)
from torch._inductor.pattern_matcher import stable_topological_sort
from torch._prims_common import check_contiguous_sizes_strides
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, unset_fake_temporarily
from torch.distributed._tensor.placement_types import TensorMeta
from torch.distributed.tensor._collective_utils import spec_to_bytes
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._redistribute import use_min_cost_redistribution_plan
from torch.distributed.tensor.placement_types import Partial, Replicate, Shard
from torch.utils._pytree import tree_flatten, tree_map, tree_map_only
from torch.utils.flop_counter import flop_registry

from autoparallel.apply_sharding import (
    _VIEW_OPS,
    _build_physical_placements,
    _concretize_shape,
    _has_rank_varying_size,
    _has_symbolic_shapes,
    _localize_shape_arg,
    _make_local_args,
    _mark_rank_symbols_ignorable,
    _shard_params_and_buffers,
)
from autoparallel.cost_models.collective_runtime_estimation import estimate_strategy_comms_cost
from autoparallel.cost_models.compute_estimation import _has_zero_cost, _make_hashable
from autoparallel.graph_passes.graph_utils import (
    all_input_nodes,
    fix_scatter_on_aliased_inputs,
    update_joint_with_descriptors,
)
from autoparallel.input_validation import ForwardInputs
from autoparallel.optimize_sharding import ShardingOptimizer, _produces_tensor
from autoparallel.shardings.ordered_sharding import compute_optimal_placement_order_for_parameters
from autoparallel.shardings.propagation_rules import TENSOR_FACTORY_OPS

from .apply_utils import (
    _analyze_segment_io,
    _clone_fake_val,
    _op_spec_sig,
    _rewrite_module_stack,
    _segment_call_nodes,
    _spec_sig,
    _val_sig,
    skip_redundant_gm_recompile,
)
from .plan import BIG, INF, LokiSolver
from .reconfig_graph import (
    ReconfigurableGraphEngine,
    _clean_micro_gm,
    _lru_put,
    _resolve_edge_shard_orders,
    _splice_micro_gm,
    canonicalize_fallback_split_to_slice,
    finalize_deferred_local_maps,
)
from .small_batch_guard import apply_even_sharding_guard, compute_even_allowed_out, validate_solution_even
from .trace import (
    LokiCompilerCache,
    _extract_input_tensor_metas,
    _extract_tensor_metas_from_val,
    _rebind_spec_meta,
)


@contextlib.contextmanager
def fast_fx_namespace():
    """Patch FX _Namespace.create_name to look up `_base_count[base]` instead of `candidate` (fixes O(N^2) collision)."""
    orig = fx_graph._Namespace.create_name

    def _fast_create_name(self, candidate: str, obj: Any) -> str:
        if obj is not None and obj in self._obj_to_name:
            return self._obj_to_name[obj]

        match = fx_graph._name_regex.match(candidate)
        if match is None:
            candidate = fx_graph._illegal_char_regex.sub("_", candidate)
            if not candidate:
                candidate = "_unnamed"
            if candidate[0].isdigit():
                candidate = f"_{candidate}"
            match = fx_graph._name_regex.match(candidate)
            if match is None:
                raise AssertionError(f"Name regex failed to match candidate: {candidate}")

        base, num = match.group(1, 2)
        if num is None or candidate in self._used_names:
            num = self._base_count.get(base, 0)
            if fx_graph._illegal_names.get(candidate, obj) is not obj:
                num += 1
                candidate = f"{base}_{num}"
        else:
            num = int(num)

        while candidate in self._used_names:
            num += 1
            candidate = f"{base}_{num}"

        self._used_names.add(candidate)
        if num > self._base_count.get(base, -1):
            self._base_count[base] = num
        if obj is not None:
            self._obj_to_name[obj] = candidate
        return candidate

    fx_graph._Namespace.create_name = _fast_create_name
    try:
        yield
    finally:
        fx_graph._Namespace.create_name = orig


def _fast_copy_descriptors_and_rename_placeholders(source_gm, target_gm) -> None:
    """Copy descriptors and rename placeholders WITHOUT invoking expensive target_gm.recompile()."""
    src_nodes = [n for n in source_gm.graph.nodes if n.op in ("placeholder", "output")]
    tgt_nodes = [n for n in target_gm.graph.nodes if n.op in ("placeholder", "output")]
    for n1, n2 in zip(src_nodes, tgt_nodes):
        n2.meta["desc"] = n1.meta["desc"]
        if n2.op == "placeholder":
            n2.target = n1.target
            if n2.name != n1.name:
                with target_gm.graph.inserting_before(n2):
                    new_node = target_gm.graph.placeholder(n1.name)
                    new_node.meta.update(n2.meta)
                    n2.replace_all_uses_with(new_node)
                    target_gm.graph.erase_node(n2)


def _extract_tm_sig(spec):
    if isinstance(spec, DTensorSpec):
        tm = spec.tensor_meta
        if tm is None:
            return ("DT", None)
        return ("DT", (tuple(int(s) for s in tm.shape), tuple(int(s) for s in tm.stride), tm.dtype))
    if isinstance(spec, (tuple, list)):
        return tuple(_extract_tm_sig(x) for x in spec)
    return None


def _spec_geom_sig(spec):
    if isinstance(spec, DTensorSpec):
        tm = spec.tensor_meta
        tm_sig = (tuple(int(s) for s in tm.shape), tuple(int(s) for s in tm.stride), tm.dtype) if tm is not None else None
        return (spec.placements, tm_sig, tuple(int(s) for s in spec.mesh.shape))
    if isinstance(spec, (tuple, list)):
        return tuple(_spec_geom_sig(x) for x in spec)
    return None


class UnifiedLokiSolver(LokiSolver):
    """Persistent-topology + content-deduplicated + warm-started LokiSolver."""

    def __init__(self, optimizer, persistent_state: dict, migration_mode: str = "plan_gate", **kwargs):
        if migration_mode not in ("plan_gate", "none", "legacy_unary"):
            raise ValueError(f"Unsupported migration_mode: {migration_mode}")
        self._pstate = persistent_state
        self.migration_mode = migration_mode
        self._R_cache: dict[tuple, np.ndarray] = {}
        self._last_unary_build_s: float = 0.0
        self._last_edge_build_s: float = 0.0
        self._bp_active_updates: int = 0
        self._bp_possible_updates: int = 0
        self._bp_changed_groups: int = 0
        self._bp_cache_hit: str | None = None
        self._plan_gate_stats: dict[str, Any] = {"migration_mode": migration_mode, "keep_old_plan": False}
        super().__init__(optimizer, **kwargs)

    def _self_cost_vec_lazy(self, m, out_indices):
        if len(out_indices) == 0:
            return np.empty(0)
        node = self.opt.nodes[m]
        if self.enable_fast_cost and _has_zero_cost(node):
            return np.zeros(len(out_indices))
        strats = self.opt.strats[node].strategies
        uniq_o, inv = np.unique(out_indices, return_inverse=True)
        uniq_vals = np.empty(len(uniq_o))
        compute_dedup = self._pstate.setdefault("compute_dedup", {})
        num_args = max(len(strats[0].input_specs), 1)
        non_tensor_key = None
        non_tensor_computed = False
        is_flop_op = False
        if not non_tensor_computed:
            packet = getattr(node.target, "_overloadpacket", None)
            is_flop_op = packet in flop_registry or node.target in flop_registry

        for idx, uo in enumerate(uniq_o):
            o = int(uo)
            ck = (m, o)
            c = self._compute_cache.get(ck)
            if c is None:
                strat = strats[o]
                if not non_tensor_computed:
                    non_tensor_computed = True
                    if is_flop_op:
                        try:
                            non_tensor_key = tuple(
                                _make_hashable(a)
                                for a in tree_flatten((node.args, node.kwargs))[0]
                                if not isinstance(a, torch.fx.Node)
                            )
                        except TypeError:
                            non_tensor_key = False
                    else:
                        non_tensor_key = ()
                if non_tensor_key is not False:
                    csig = (
                        node.target,
                        _spec_geom_sig(strat.input_specs),
                        _spec_geom_sig(strat.output_specs),
                        non_tensor_key,
                        num_args,
                    )
                    try:
                        hash(csig)
                    except TypeError:
                        csig = None
                else:
                    csig = None
                if csig is not None:
                    c = compute_dedup.get(csig)
                    if c is None:
                        c = self._compute_cost(m, o)
                        compute_dedup[csig] = c
                    else:
                        self._compute_cache[ck] = c
                else:
                    c = self._compute_cost(m, o)
            uniq_vals[idx] = c * len(strats[o].redistribute_cost)
        return uniq_vals[inv]

    def _edge_cost(self, v, argi, ov, op, p):
        ck = (v, argi, ov, op)
        cached = self._edge_cache.get(ck)
        if cached is not None:
            return cached

        opt = self.opt
        node = opt.nodes[v]
        prod_node = opt.nodes[p]
        strat = opt.strats[node].strategies[ov]
        prod_strat = opt.strats[prod_node].strategies[op]
        in_spec = strat.input_specs[argi] if strat.input_specs and argi < len(strat.input_specs) else None
        out_spec = prod_strat.output_specs

        if not (isinstance(in_spec, DTensorSpec) and isinstance(out_spec, DTensorSpec)):
            return super()._edge_cost(v, argi, ov, op, p)

        out_p = out_spec.placements
        in_p = in_spec.placements
        if out_p == in_p and out_spec.shard_order == in_spec.shard_order:
            res = (0.0, 0)
            self._edge_cache[ck] = res
            return res

        is_pre = v in self._pre_cast_nodes
        tm_out = out_spec.tensor_meta
        mesh_shape = tuple(out_spec.mesh.shape)
        is_contig = check_contiguous_sizes_strides(tm_out.shape, tm_out.stride) if tm_out is not None else True

        if True:
            total_bytes = spec_to_bytes(out_spec) if tm_out is not None else 0
            comms_dedup = self._pstate.setdefault("comms_dedup", {})
            dkey = (out_p, in_p, total_bytes, is_contig, mesh_shape)
            comm_cost = comms_dedup.get(dkey)
            if comm_cost is None:
                comm_cost = estimate_strategy_comms_cost(out_spec, in_spec)
                comms_dedup[dkey] = comm_cost
            if is_pre and comm_cost > 0:
                res = (INF, 1 if out_p != in_p else 0)
            else:
                trans = 1 if out_p != in_p else 0
                res = (comm_cost, trans)
            self._edge_cache[ck] = res
            return res

        lowered_dedup = self._pstate.setdefault("lowered_dedup", {})
        lkey = (
            is_pre,
            mesh_shape,
            out_p,
            out_spec.shard_order,
            in_p,
            in_spec.shard_order,
            (tuple(tm_out.shape), tuple(tm_out.stride), tm_out.dtype) if tm_out else None,
        )
        res = lowered_dedup.get(lkey)
        if res is not None:
            self._edge_cache[ck] = res
            return res
        res = super()._edge_cost(v, argi, ov, op, p)
        lowered_dedup[lkey] = res
        return res

    def _edge_matrix_lazy(self, v, argi, p):
        opt = self.opt
        mesh_shape = tuple(opt.mesh.shape)
        ekey = (mesh_shape, len(opt.nodes), v, argi, p)

        cached_solve = self._R_cache.get(ekey)
        if cached_solve is not None:
            return cached_solve

        prod_node = opt.nodes[p]
        prod_strats = opt.strats[prod_node].strategies
        Kp = len(prod_strats)
        op_tms_info = []
        all_dtensor = True
        for op in range(Kp):
            ospec = prod_strats[op].output_specs
            if isinstance(ospec, DTensorSpec):
                tm = ospec.tensor_meta
                tm_sig = (tuple(tm.shape), tuple(tm.stride), tm.dtype) if tm is not None else None
                op_tms_info.append((tm_sig, ospec))
            else:
                all_dtensor = False
                op_tms_info.append((_extract_tm_sig(ospec), ospec))
        prod_tms_sig = tuple(x[0] for x in op_tms_info)

        edge_R_cache = self._pstate.setdefault("edge_R_cache", {})
        prev_R = edge_R_cache.get(ekey)
        if prev_R is not None and prev_R[0] == prod_tms_sig:
            R = prev_R[1]
            self._R_cache[ekey] = R
            return R

        edge_tmpl_cache = self._pstate.setdefault("edge_tmpl_cache", {})
        tmpl = edge_tmpl_cache.get(ekey)
        if tmpl is None:
            node = opt.nodes[v]
            strats = opt.strats[node].strategies
            Kv = len(strats)
            base_R = np.full((Kv, Kp), BIG)
            is_pre = v in self._pre_cast_nodes
            fallback_pairs = []
            per_dim_buckets = defaultdict(list)
            lowered_buckets = defaultdict(list)

            for ov in range(Kv):
                strat = strats[ov]
                in_spec = strat.input_specs[argi] if strat.input_specs and argi < len(strat.input_specs) else None
                in_is_dt = isinstance(in_spec, DTensorSpec)
                for op in range(Kp):
                    if (v, argi, ov, op) in self.forbidden:
                        continue
                    out_spec = op_tms_info[op][1]
                    if not (in_is_dt and isinstance(out_spec, DTensorSpec)):
                        fallback_pairs.append((ov, op))
                        continue
                    out_p = out_spec.placements
                    in_p = in_spec.placements
                    if out_p == in_p and out_spec.shard_order == in_spec.shard_order:
                        base_R[ov, op] = 0.0
                        continue
                    trans = 1 if out_p != in_p else 0
                    per_dim_buckets[(out_p, in_p, trans)].append((ov, op))

            per_dim_entries = []
            for (out_p, in_p, trans), pairs in per_dim_buckets.items():
                rows = np.array([t[0] for t in pairs], dtype=np.intp)
                cols = np.array([t[1] for t in pairs], dtype=np.intp)
                per_dim_entries.append((out_p, in_p, trans, rows, cols))

            lowered_entries = []
            for (out_p, out_so, in_p, in_so), pairs in lowered_buckets.items():
                rows = np.array([t[0] for t in pairs], dtype=np.intp)
                cols = np.array([t[1] for t in pairs], dtype=np.intp)
                lowered_entries.append((out_p, out_so, in_p, in_so, rows, cols))

            tmpl = (base_R, is_pre, tuple(fallback_pairs), tuple(per_dim_entries), tuple(lowered_entries))
            edge_tmpl_cache[ekey] = tmpl

        base_R, is_pre, fallback_pairs, per_dim_entries, lowered_entries = tmpl
        R = base_R.copy()
        if fallback_pairs:
            for ov, op in fallback_pairs:
                comm, trans = super()._edge_cost(v, argi, ov, op, p)
                if math.isfinite(comm):
                    R[ov, op] = comm + trans

        all_same_tm = all_dtensor and (len(set(prod_tms_sig)) <= 1)
        comms_dedup = self._pstate.setdefault("comms_dedup", {})
        lowered_dedup = self._pstate.setdefault("lowered_dedup", {})
        props_cache = self._pstate.setdefault("tm_props_cache", {})

        if all_same_tm and op_tms_info:
            tm_sig0, ospec0 = op_tms_info[0]
            if tm_sig0 is None:
                total_bytes0, is_contig0 = 0, True
            else:
                p0 = props_cache.get(tm_sig0)
                if p0 is None:
                    p0 = (spec_to_bytes(ospec0), check_contiguous_sizes_strides(tm_sig0[0], tm_sig0[1]))
                    props_cache[tm_sig0] = p0
                total_bytes0, is_contig0 = p0

            v_strats = opt.strats[opt.nodes[v]].strategies
            for out_p, in_p, trans, rows, cols in per_dim_entries:
                dkey = (out_p, in_p, total_bytes0, is_contig0, mesh_shape)
                comm_cost = comms_dedup.get(dkey)
                if comm_cost is None:
                    rep_ov = int(rows[0])
                    rep_op = int(cols[0])
                    in_spec = v_strats[rep_ov].input_specs[argi]
                    out_spec = op_tms_info[rep_op][1]
                    comm_cost = estimate_strategy_comms_cost(out_spec, in_spec)
                    comms_dedup[dkey] = comm_cost
                if not (is_pre and comm_cost > 0) and math.isfinite(comm_cost):
                    R[rows, cols] = comm_cost + trans

            for out_p, out_so, in_p, in_so, rows, cols in lowered_entries:
                lkey = (is_pre, mesh_shape, out_p, out_so, in_p, in_so, tm_sig0)
                res = lowered_dedup.get(lkey)
                if res is None:
                    res = super()._edge_cost(v, argi, int(rows[0]), int(cols[0]), p)
                    lowered_dedup[lkey] = res
                comm, trans = res
                if math.isfinite(comm):
                    R[rows, cols] = comm + trans
        else:
            v_strats = opt.strats[opt.nodes[v]].strategies
            for out_p, in_p, trans, rows, cols in per_dim_entries:
                for r, c in zip(rows.tolist(), cols.tolist()):
                    tm_sig, ospec = op_tms_info[c]
                    if tm_sig is None:
                        total_bytes, is_contig = 0, True
                    else:
                        pr = props_cache.get(tm_sig)
                        if pr is None:
                            pr = (spec_to_bytes(ospec), check_contiguous_sizes_strides(tm_sig[0], tm_sig[1]))
                            props_cache[tm_sig] = pr
                        total_bytes, is_contig = pr
                    dkey = (out_p, in_p, total_bytes, is_contig, mesh_shape)
                    comm_cost = comms_dedup.get(dkey)
                    if comm_cost is None:
                        in_spec = v_strats[r].input_specs[argi]
                        comm_cost = estimate_strategy_comms_cost(ospec, in_spec)
                        comms_dedup[dkey] = comm_cost
                    if not (is_pre and comm_cost > 0) and math.isfinite(comm_cost):
                        R[r, c] = comm_cost + trans

            for out_p, out_so, in_p, in_so, rows, cols in lowered_entries:
                for r, c in zip(rows.tolist(), cols.tolist()):
                    tm_sig, _ = op_tms_info[c]
                    lkey = (is_pre, mesh_shape, out_p, out_so, in_p, in_so, tm_sig)
                    res = lowered_dedup.get(lkey)
                    if res is None:
                        res = super()._edge_cost(v, argi, r, c, p)
                        lowered_dedup[lkey] = res
                    comm, trans = res
                    if math.isfinite(comm):
                        R[r, c] = comm + trans

        edge_R_cache[ekey] = (prod_tms_sig, R)
        self._R_cache[ekey] = R
        return R

    def _topology_direct(self):
        paired_edges, authoritative = super()._topology_direct()
        if getattr(self.opt, "_even_shard_guard", False):
            restrict = getattr(self, "_even_guard_restrict", None)
            if restrict is None:
                restrict = compute_even_allowed_out(self.opt)
                self._even_guard_restrict = restrict
            self.even_guard_stats = apply_even_sharding_guard(self, restrict)
        else:
            self.even_guard_stats = {"guarded_nodes": 0, "pruned_strategies": 0}
        return paired_edges, authoritative

    def _build_problem(self):
        opt = self.opt
        even_sig = None
        t_eg0 = time.perf_counter()
        if getattr(opt, "_even_shard_guard", False):
            shape_sig = self._pstate.get("current_shape_sig")
            eg_cache = self._pstate.setdefault("even_guard_cache", {})
            eg_key = (tuple(opt.mesh.shape), shape_sig) if shape_sig is not None else None
            cached_eg = eg_cache.get(eg_key) if eg_key is not None else None
            if cached_eg is not None:
                self._even_guard_restrict, even_sig = cached_eg
            else:
                self._even_guard_restrict = compute_even_allowed_out(opt, deduplicate=True)
                even_sig = tuple(sorted((k, tuple(sorted(v))) for k, v in self._even_guard_restrict.items()))
                if eg_key is not None:
                    eg_cache[eg_key] = (self._even_guard_restrict, even_sig)
        else:
            self._even_guard_restrict = {}
        self._pstate["last_even_guard_s"] = time.perf_counter() - t_eg0
        topo_key = (
            self.enable_coarsening,
            tuple(opt.mesh.shape),
            len(opt.nodes),
            tuple(len(opt.strats[n].strategies) for n in opt.nodes if n.op != "output"),
            getattr(opt, "_memory_constraint", None),
            even_sig,
        )
        topo_cache = self._pstate["topo_cache"]
        saved = topo_cache.get(topo_key)
        if saved is not None:
            self.cost_bearing = saved["cost_bearing"]
            self.node_mult = saved["node_mult"]
            self.allowed_out = saved["allowed_out"]
            self._arg_prod = saved["_arg_prod"]
            self.input_edges = saved["input_edges"]
            self.consumers = saved["consumers"]
            self.forbidden = set(saved["forbidden"])
            self._pre_cast_nodes = saved["_pre_cast_nodes"]
            self._memory = saved["_memory"]
            self.groups = saved["groups"]
            for g in self.groups:
                g.current = 0
            self.node_to_group = saved["node_to_group"]
            self._member_vals_cached = saved["_member_vals_cached"]
            self.coarsen_stats = dict(saved["coarsen_stats"])
            self._build_times = {"reused_persistent_topology": 1.0}
            return

        super()._build_problem()
        member_vals = []
        for group in self.groups:
            mv = {}
            for m in group.cost_bearing:
                mv[m] = np.array([c[m] for c in group.choices], dtype=np.int64)
            for m in group.members:
                if m not in mv:
                    mv[m] = np.array([c[m] for c in group.choices], dtype=np.int64)
            member_vals.append(mv)
        self._member_vals_cached = member_vals

        topo_cache[topo_key] = {
            "cost_bearing": self.cost_bearing,
            "node_mult": self.node_mult,
            "allowed_out": self.allowed_out,
            "_arg_prod": self._arg_prod,
            "input_edges": self.input_edges,
            "consumers": self.consumers,
            "forbidden": set(self.forbidden),
            "_pre_cast_nodes": self._pre_cast_nodes,
            "_memory": self._memory,
            "groups": self.groups,
            "node_to_group": self.node_to_group,
            "_member_vals_cached": member_vals,
            "coarsen_stats": dict(self.coarsen_stats),
        }

    def _build_factors(self):
        opt = self.opt
        shape_sig = self._pstate.get("current_shape_sig")
        factor_cache = self._pstate.setdefault("factor_cache", OrderedDict())
        fkey = (
            (
                self.enable_coarsening,
                tuple(opt.mesh.shape),
                shape_sig,
                getattr(opt, "_memory_constraint", None),
                bool(getattr(opt, "_even_shard_guard", False)),
            )
            if shape_sig is not None
            else None
        )
        cached_f = factor_cache.get(fkey) if fkey is not None else None
        if cached_f is not None:
            self.g_unary = [u.copy() for u in cached_f["g_unary_base"]]
            self.C = cached_f["C"]
            self.nbrs = cached_f["nbrs"]
            self._last_unary_build_s = 0.0
            self._last_edge_build_s = 0.0
        else:
            t_u0 = time.perf_counter()
            G = len(self.groups)
            member_vals = getattr(self, "_member_vals_cached", None)
            if member_vals is None:
                member_vals = []
                for group in self.groups:
                    mv = {}
                    for m in group.cost_bearing:
                        mv[m] = np.array([c[m] for c in group.choices], dtype=np.int64)
                    for m in group.members:
                        if m not in mv:
                            mv[m] = np.array([c[m] for c in group.choices], dtype=np.int64)
                    member_vals.append(mv)

            self.g_unary = [np.zeros(g.domain) for g in self.groups]
            for gid, group in enumerate(self.groups):
                for m in group.cost_bearing:
                    vals = member_vals[gid][m]
                    self.g_unary[gid] += self.node_mult[m] * self._self_cost_vec(m, vals)
            t_e0 = time.perf_counter()
            self._last_unary_build_s = t_e0 - t_u0

            C: dict[tuple, np.ndarray] = {}
            nbr_set: list[set] = [set() for _ in range(G)]
            for v in self.cost_bearing:
                gv = self.node_to_group[v]
                mult = self.node_mult[v]
                for argi, p in self.input_edges[v]:
                    gp = self.node_to_group[p]
                    R = self._edge_matrix(v, argi, p)
                    av = member_vals[gv][v]
                    bp = member_vals[gp][p]
                    contrib = mult * R[np.ix_(av, bp)]
                    if gv == gp:
                        self.g_unary[gv] += np.diagonal(contrib)
                    else:
                        a, b = (gv, gp) if gv < gp else (gp, gv)
                        mat = contrib if gv < gp else contrib.T
                        if (a, b) in C:
                            C[(a, b)] += mat
                        else:
                            C[(a, b)] = mat.copy()
                        nbr_set[a].add(b)
                        nbr_set[b].add(a)
            self.C = C
            self.nbrs = [sorted(s) for s in nbr_set]
            self._last_edge_build_s = time.perf_counter() - t_e0
            if fkey is not None:
                _lru_put(
                    factor_cache,
                    fkey,
                    {
                        "g_unary_base": [u.copy() for u in self.g_unary],
                        "C": self.C,
                        "nbrs": self.nbrs,
                    },
                    maxsize=16,
                )

        # Optional per-parameter unary migration cost (legacy_unary ablation only)
        if self.migration_mode == "legacy_unary" and self.old_assign is not None and self.amortize_steps > 0:
            from torch._functorch._aot_autograd.fx_utils import get_param_nodes
            from autoparallel.cost_models.collective_runtime_estimation import redistribute_cost

            opt = self.opt
            param_nodes = get_param_nodes(opt.graph)
            order_axes = list(range(opt.mesh.ndim))
            for pnode in param_nodes:
                if pnode not in opt.node_map:
                    continue
                v = opt.node_map[pnode]
                if v not in self.old_assign or v not in self.node_to_group:
                    continue
                old_o = self.old_assign[v]
                strats = opt.strats[pnode].strategies
                if old_o >= len(strats):
                    continue
                old_spec = strats[old_o].output_specs
                if not isinstance(old_spec, DTensorSpec):
                    continue
                gid = self.node_to_group[v]
                group = self.groups[gid]
                mig_vec = np.zeros(group.domain)
                for ci, choice in enumerate(group.choices):
                    new_o = choice[v]
                    if new_o == old_o:
                        continue
                    new_spec = strats[new_o].output_specs
                    if isinstance(new_spec, DTensorSpec) and new_spec.placements != old_spec.placements:
                        c_us = redistribute_cost(old_spec, new_spec, order_axes)
                        if math.isfinite(c_us):
                            mig_vec[ci] = (c_us * self.adam_state_byte_factor) / self.amortize_steps + 1.0
                        else:
                            mig_vec[ci] = BIG
                self.g_unary[gid] += mig_vec

    def _belief_propagation(self, deadline=None):
        """Delta-activated active-frontier TRW-S with per-shape dual LRU cache & early cutoff."""
        self._bp_last_iter = 0
        self._bp_active_updates = 0
        self._bp_possible_updates = 0
        self._bp_changed_groups = 0
        self._bp_cache_hit = "cold"
        G = len(self.groups)
        if G == 0:
            return
        unary = self.g_unary
        nbrs = self.nbrs

        order = sorted(range(G), key=lambda g: min(self.groups[g].members))
        pos = [0] * G
        for i, g in enumerate(order):
            pos[g] = i
        gamma = np.ones(G)
        for g in range(G):
            indeg = sum(1 for h in nbrs[g] if pos[h] < pos[g])
            outdeg = sum(1 for h in nbrs[g] if pos[h] > pos[g])
            gamma[g] = 1.0 / max(indeg, outdeg, 1)

        stage_tag = "s1" if self.enable_coarsening else "s2"
        legacy_key = "last_bp_msgs" if self.enable_coarsening else "last_bp_msgs_stage2"
        meta_key = "last_bp_meta" if self.enable_coarsening else "last_bp_meta_stage2"
        shape_sig = self._pstate.get("current_shape_sig")
        group_domains = tuple(len(u) for u in unary)

        bp_msg_cache = self._pstate.setdefault("bp_msg_cache", OrderedDict())
        bkey = (stage_tag, shape_sig, group_domains) if shape_sig is not None else None
        legacy_msgs = self._pstate.get(legacy_key)

        prev_entry = None
        if legacy_msgs is not None:
            if bkey is not None and bkey in bp_msg_cache:
                prev_entry = bp_msg_cache[bkey]
                bp_msg_cache.move_to_end(bkey)
                self._bp_cache_hit = "exact"
            else:
                legacy_meta = self._pstate.get(meta_key)
                if legacy_meta is not None and legacy_meta.get("domains") == group_domains:
                    prev_entry = {
                        "domains": group_domains,
                        "msg": legacy_msgs,
                        "unary": legacy_meta.get("unary"),
                        "C": legacy_meta.get("C"),
                    }
                    self._bp_cache_hit = "cross_shape"
                elif isinstance(legacy_msgs, dict) and legacy_msgs:
                    # Backwards-compatible fallback when caller restores legacy last_bp_msgs dict directly
                    prev_entry = {
                        "domains": group_domains,
                        "msg": legacy_msgs,
                        "unary": None,
                        "C": None,
                    }
                    self._bp_cache_hit = "cross_shape"

        warm_msgs = prev_entry["msg"] if prev_entry is not None else None
        msg: dict[tuple, np.ndarray] = {}
        msg_ok = warm_msgs is not None
        for g in range(G):
            for h in nbrs[g]:
                prev = warm_msgs.get((g, h)) if warm_msgs is not None else None
                if prev is not None and len(prev) == len(unary[h]):
                    msg[(g, h)] = prev.copy()
                else:
                    msg[(g, h)] = np.zeros(len(unary[h]))
                    if warm_msgs is not None:
                        msg_ok = False

        if self._bp_cache_hit != "cold" and not msg_ok:
            # Mismatched group structure/domains: reset cleanly rather than mixing incompatible duals
            self._bp_cache_hit = "cold"
            prev_entry = None
            for k in msg:
                msg[k].fill(0.0)

        prev_unary = prev_entry.get("unary") if prev_entry is not None else None
        prev_C = prev_entry.get("C") if prev_entry is not None else None
        if msg_ok and prev_unary is not None and prev_C is not None and len(prev_unary) == G:
            changed_set: set[int] = set()
            for g in range(G):
                if len(unary[g]) != len(prev_unary[g]) or float(np.max(np.abs(unary[g] - prev_unary[g]))) > 1e-6:
                    changed_set.add(g)
            for edge_k in set(self.C.keys()) | set(prev_C.keys()):
                cur_m = self.C.get(edge_k)
                old_m = prev_C.get(edge_k)
                if cur_m is None or old_m is None or cur_m.shape != old_m.shape or float(np.max(np.abs(cur_m - old_m))) > 1e-6:
                    changed_set.add(edge_k[0])
                    changed_set.add(edge_k[1])
        else:
            changed_set = set(range(G))
        self._bp_changed_groups = len(changed_set)

        best_e = INF
        best_snap = None
        if self.old_assign is not None:
            warm_snap = []
            warm_ok = True
            for g in self.groups:
                ci = next(
                    (i for i, c in enumerate(g.choices) if all(self.old_assign.get(m) == o for m, o in c.items())),
                    None,
                )
                if ci is None:
                    warm_ok = False
                    break
                warm_snap.append(ci)
            if warm_ok:
                for gid, ci in enumerate(warm_snap):
                    self._set_group(gid, ci)
                e0 = self._fast_total_energy()
                if e0 < BIG * 0.5:
                    best_e, best_snap = e0, list(warm_snap)

        if self._bp_changed_groups == 0 and msg_ok:
            # Red-Green exact early cutoff: factors match cached converged duals identically
            self._decode(msg)
            e_msg = self._fast_total_energy()
            if e_msg < best_e:
                best_e, best_snap = e_msg, [grp.current for grp in self.groups]
        else:
            active_fwd = [False] * G
            active_bwd = [False] * G
            if len(changed_set) >= G:
                for g in range(G):
                    if nbrs[g]:
                        active_fwd[g] = True
                        active_bwd[g] = True
            else:
                for g in changed_set:
                    if nbrs[g]:
                        active_fwd[g] = True
                        active_bwd[g] = True
                    for h in nbrs[g]:
                        active_fwd[h] = True
                        active_bwd[h] = True

            stale_sweeps = 0
            stable_assign_sweeps = 0
            prev_snap: list[int] | None = None
            active_updates = 0
            possible_updates = 0
            for sweep in range(self.bp_iters):
                max_delta = 0.0
                for forward in (True, False):
                    active_arr = active_fwd if forward else active_bwd
                    for g in order if forward else order[::-1]:
                        if not nbrs[g]:
                            continue
                        possible_updates += 1
                        if not active_arr[g]:
                            continue
                        active_updates += 1
                        active_arr[g] = False
                        wp = unary[g].copy()
                        for r in nbrs[g]:
                            wp += msg[(r, g)]
                        wp *= gamma[g]
                        for h in nbrs[g]:
                            if (pos[h] > pos[g]) != forward:
                                continue
                            P = self._pair_matrix(g, h)
                            m = ((wp - msg[(h, g)])[:, None] + P).min(axis=0)
                            m -= m.min()
                            d = float(np.abs(m - msg[(g, h)]).max())
                            if d > max_delta:
                                max_delta = d
                            if d > 1e-4:
                                active_fwd[h] = True
                                active_bwd[h] = True
                            msg[(g, h)] = m

                self._decode(msg)
                cur_snap = [grp.current for grp in self.groups]
                e = self._fast_total_energy()
                improved_sig = e < best_e - 1e-4 * max(abs(best_e), 1.0) if math.isfinite(best_e) else e < best_e
                if improved_sig:
                    best_e, best_snap = e, cur_snap
                    stale_sweeps = 0
                    stable_assign_sweeps = 0
                else:
                    if e < best_e:
                        best_e, best_snap = e, cur_snap
                    stale_sweeps += 1
                    if cur_snap == prev_snap:
                        stable_assign_sweeps += 1
                    else:
                        stable_assign_sweeps = 0
                prev_snap = cur_snap

                self._bp_last_iter = sweep + 1
                self._bp_last_delta = max_delta
                if not any(active_fwd) and not any(active_bwd):
                    break
                if max_delta <= 1e-4 or stale_sweeps >= self.bp_patience:
                    break
                if stable_assign_sweeps >= max(10, self.bp_patience // 2) and max_delta < 1e-3 * max(abs(best_e), 1.0):
                    break
                if deadline is not None and time.perf_counter() > deadline:
                    break
            self._bp_active_updates = active_updates
            self._bp_possible_updates = possible_updates

        if best_snap is not None:
            for gid, ci in enumerate(best_snap):
                self._set_group(gid, ci)

        # Persist converged dual messages & factor snapshot for incremental reuse
        self._pstate[legacy_key] = msg
        self._pstate[meta_key] = {
            "domains": group_domains,
            "unary": [u.copy() for u in unary],
            "C": {k: v.copy() for k, v in self.C.items()},
        }
        if bkey is not None:
            _lru_put(
                bp_msg_cache,
                bkey,
                {
                    "domains": group_domains,
                    "msg": {k: v.copy() for k, v in msg.items()},
                    "unary": [u.copy() for u in unary],
                    "C": {k: v.copy() for k, v in self.C.items()},
                },
                maxsize=8,
            )

    def _count_shard_to_shard_edges(self) -> int:
        """Count weighted Shard->Shard transitions in current uncoarsened assignment."""
        opt = self.opt
        nodes = opt.nodes
        strats = opt.strats
        total = 0
        for v in self.cost_bearing:
            ov = self.cur_out[v]
            s_v = strats[nodes[v]].strategies[ov]
            in_specs = s_v.input_specs
            if not in_specs:
                continue
            mult = self.node_mult[v]
            for argi, p in self.input_edges.get(v, ()):
                if argi >= len(in_specs):
                    continue
                in_spec = in_specs[argi]
                out_spec = strats[nodes[p]].strategies[self.cur_out[p]].output_specs
                if isinstance(in_spec, DTensorSpec) and isinstance(out_spec, DTensorSpec):
                    n_s2s = sum(
                        1
                        for po, pi in zip(out_spec.placements, in_spec.placements)
                        if po != pi and po.is_shard() and pi.is_shard()
                    )
                    if n_s2s:
                        total += n_s2s * mult
        return total

    def _post_solve_plan_gate(self):
        """Plan-level Switch-vs-Keep gate comparing clean P_opt vs P_old without distorting per-layer search."""
        stats: dict[str, Any] = {
            "migration_mode": self.migration_mode,
            "keep_old_plan": False,
            "obj_opt_us": None,
            "obj_old_us": None,
            "T_mig_us": 0.0,
            "changed_params_opt": 0,
            "alltoall_edges_opt": None,
            "alltoall_edges_old": None,
            "old_feasible": False,
        }
        self._plan_gate_stats = stats
        if self.migration_mode != "plan_gate" or self.old_assign is None or self.amortize_steps <= 0:
            return

        from torch._functorch._aot_autograd.fx_utils import get_param_nodes
        from autoparallel.cost_models.collective_runtime_estimation import redistribute_cost

        opt = self.opt
        opt_snap = [g.current for g in self.groups]
        obj_opt = float(self.total_objective())
        a2a_opt = self._count_shard_to_shard_edges()
        stats["obj_opt_us"] = obj_opt
        stats["alltoall_edges_opt"] = a2a_opt

        param_nodes = get_param_nodes(opt.graph)
        order_axes = list(range(opt.mesh.ndim))
        t_mig_us = 0.0
        changed_params = 0
        for pnode in param_nodes:
            if pnode not in opt.node_map:
                continue
            v = opt.node_map[pnode]
            if v not in self.old_assign or v not in self.cur_out:
                continue
            old_o = self.old_assign[v]
            new_o = self.cur_out[v]
            if old_o == new_o:
                continue
            strats = opt.strats[pnode].strategies
            if old_o >= len(strats) or new_o >= len(strats):
                continue
            old_spec = strats[old_o].output_specs
            new_spec = strats[new_o].output_specs
            if isinstance(old_spec, DTensorSpec) and isinstance(new_spec, DTensorSpec) and old_spec.placements != new_spec.placements:
                changed_params += 1
                c_us = redistribute_cost(old_spec, new_spec, order_axes)
                if math.isfinite(c_us):
                    t_mig_us += c_us * self.adam_state_byte_factor
                else:
                    t_mig_us = INF

        stats["changed_params_opt"] = changed_params
        stats["T_mig_us"] = t_mig_us
        if changed_params == 0:
            return

        old_snap = []
        old_ok = True
        for g in self.groups:
            ci = next(
                (i for i, c in enumerate(g.choices) if all(self.old_assign.get(m) == o for m, o in c.items())),
                None,
            )
            if ci is None:
                old_ok = False
                break
            old_snap.append(ci)

        if not old_ok:
            return

        for gid, ci in enumerate(old_snap):
            self._set_group(gid, ci)
        obj_old = float(self.total_objective())
        old_feasible = math.isfinite(obj_old) and obj_old < BIG * 0.5
        if old_feasible and self._memory is not None:
            mem_old = float(self._current_memory())
            old_feasible = (self._memory["budget_low"] - 1e-6 <= mem_old <= self._memory["budget_high"] + 1e-6)
        a2a_old = self._count_shard_to_shard_edges() if old_feasible else None

        stats["old_feasible"] = old_feasible
        stats["obj_old_us"] = obj_old if math.isfinite(obj_old) else None
        stats["alltoall_edges_old"] = a2a_old

        keep_old = bool(
            old_feasible
            and math.isfinite(t_mig_us)
            and (obj_old <= obj_opt + t_mig_us / self.amortize_steps)
            and (a2a_old is not None and a2a_old <= a2a_opt + 8)
        )
        if keep_old:
            stats["keep_old_plan"] = True
        else:
            for gid, ci in enumerate(opt_snap):
                self._set_group(gid, ci)


class UnifiedReconfigurableGraph:
    """Single persistent reconfigurable parallel graph unifying T_trace, T_plan, and T_apply."""

    def __init__(self, mesh, mp_policy, cost_model="measured"):
        self.mesh = mesh
        self.mp_policy = mp_policy
        self.cost_model = cost_model

        self.trace_cache = LokiCompilerCache()
        self.reconfig_engine = ReconfigurableGraphEngine()
        self.block_lower_cache: OrderedDict[Any, tuple[torch.fx.GraphModule, Any]] = OrderedDict()
        self.solver_state: dict[str, Any] = {
            "topo_cache": {},
            "edge_dedup": {},
            "edge_tmpl_cache": {},
            "edge_R_cache": {},
            "compute_dedup": {},
            "last_bp_msgs": None,
            "last_bp_msgs_stage2": None,
            "last_lam": None,
        }

        self.persistent_gm: torch.fx.GraphModule | None = None
        self.persistent_jwd_template: Any = None
        self.persistent_opt: ShardingOptimizer | None = None
        self.persistent_fake_mode: FakeTensorMode | None = None
        self.persistent_segments: list | None = None
        self.persistent_strat_nodes: list[torch.fx.Node] = []
        self.persistent_root_indices: list[int] = []
        self.persistent_root_in_tms_map: dict[int, tuple] = {}

        # Folded block metadata for fast Stage 1 shape propagation
        self._block_fold_map: dict[torch.fx.Node, dict[torch.fx.Node, torch.fx.Node]] = {}
        self._block_output_to_rep: dict[torch.fx.Node, torch.fx.Node] = {}
        self._block_skip_nodes: set[torch.fx.Node] = set()
        self._node_meta_val_tmpl: dict[torch.fx.Node, Any] = {}
        self._cached_param_buf_vals: list[Any] | None = None
        self._prev_root_tms: dict[int, tuple] = {}
        self._local_arg_cache: dict[tuple, Any] = {}
        self.persistent_seg_meta: list[tuple] = []

    def build_once(
        self,
        model_builder,
        init_input_fn,
        in_constraint,
        mem_high: float = 0.25,
        even_shard_guard: bool = True,
    ) -> float:
        """One-time cold build of the persistent symbolic graph, segments, and ShardingOptimizer."""
        from autoparallel.api import AutoParallel

        t0 = time.perf_counter()
        ap_sym = AutoParallel(
            model_builder(),
            init_input_fn,
            self.mesh,
            self.mp_policy,
            dynamic=True,
            cost_model=self.cost_model,
            solver="approx",
            repeated_subgraphs=True,
            strategy_radius=None,
        )
        with ap_sym:
            self.trace_cache.populate_from_symbolic_build(ap_sym)

        # Keep one persistent concrete graph + persistent FakeTensorMode
        self.persistent_fake_mode = FakeTensorMode()
        self.persistent_gm = copy.deepcopy(self.trace_cache.sym_gm_template)
        self.persistent_jwd_template = self.trace_cache.sym_joint_template

        # Initial concrete propagation at init_input_fn to establish persistent segments & optimizer
        self._materialize_persistent_shapes(model_builder(), init_input_fn, full_prop=True)

        # Pre-segment call nodes into repeating blocks and trunk ONCE
        self.persistent_segments = _segment_call_nodes(self.persistent_gm, min_block_len=20)
        self._build_block_fold_plan()
        self._precompute_segment_meta()

        # Build ONE persistent ShardingOptimizer
        with self.persistent_fake_mode, self.mesh:
            opt = ShardingOptimizer(
                self.persistent_gm,
                self.mesh,
                True,
                repeated_subgraphs=True,
                fast_build=True,
                build_pulp=False,
                build_costs=False,
            )
            self.trace_cache.record_optimizer_skeleton(opt)
            self.persistent_opt = opt

        self.persistent_strat_nodes = list(opt.nodes)
        cluster_set = set(opt.cluster_links.keys())
        self.persistent_root_indices = [
            i for i, n in enumerate(self.persistent_strat_nodes) if n.op != "output" and i not in cluster_set
        ]

        # Apply initial constraints once
        self._in_constraint = in_constraint
        self._mem_high = mem_high
        self._even_shard_guard = bool(even_shard_guard)
        self.persistent_opt._even_shard_guard = self._even_shard_guard
        self._apply_persistent_constraints(in_constraint, mem_high)
        return time.perf_counter() - t0

    def _collect_strat_nodes(self, gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
        strat_nodes = []
        for node in gm.graph.nodes:
            if node.op in ("placeholder", "get_attr"):
                val = node.meta.get("val")
                if isinstance(val, torch.Tensor) or node.op == "placeholder":
                    strat_nodes.append(node)
            elif node.op == "call_function":
                if _produces_tensor(node.meta.get("val")):
                    strat_nodes.append(node)
            elif node.op == "output":
                strat_nodes.append(node)
        return strat_nodes

    def _build_block_fold_plan(self):
        """Identify repeated identical blocks so Stage-1 shape prop evaluates only 1 representative per group."""
        self._block_skip_nodes.clear()
        self._block_output_to_rep.clear()
        self._block_copy_specs = []  # list of (seg_nodes, rep_nodes, ext_in_map_nodes, rep_ext_inputs)

        rep_by_sk: dict[tuple, tuple[list[torch.fx.Node], list[torch.fx.Node]]] = {}
        for kind, tag, seg_nodes in self.persistent_segments:
            if kind != "block":
                continue
            sk = (tag[0], tag[1], len(seg_nodes), tuple(n.target for n in seg_nodes))
            ext_inputs, _, ext_outputs, _, out_rel_idxs = _analyze_segment_io(seg_nodes)
            if sk not in rep_by_sk:
                rep_by_sk[sk] = (seg_nodes, ext_inputs)
            else:
                rep_nodes, _ = rep_by_sk[sk]
                for sn, rn in zip(seg_nodes, rep_nodes):
                    self._block_skip_nodes.add(sn)
                    self._block_output_to_rep[sn] = rn
                self._block_copy_specs.append((seg_nodes, rep_nodes))

    def _precompute_segment_meta(self):
        """Precompute IO & normalized structural args for all segments once at cold build."""
        self.persistent_seg_meta = []
        for seg_idx, (kind, tag, seg_nodes) in enumerate(self.persistent_segments):
            ext_inputs, ext_in_map, ext_outputs, node_to_rel, out_rel_idxs = _analyze_segment_io(seg_nodes)

            def _norm(x, _n2r=node_to_rel, _eim=ext_in_map):
                if isinstance(x, torch.fx.Node):
                    if x in _n2r:
                        return ("R", _n2r[x])
                    return ("E", _eim[x])
                return x

            norm_args_tuple = tuple((n.target, tree_map(_norm, (n.args, n.kwargs))) for n in seg_nodes)
            rel_nodes = [(n, i) for i, n in enumerate(seg_nodes)]
            self.persistent_seg_meta.append(
                (seg_idx, kind, tag, seg_nodes, ext_inputs, ext_outputs, node_to_rel, out_rel_idxs, norm_args_tuple, rel_nodes)
            )

    def _apply_persistent_constraints(self, in_constraint, mem_high: float):
        opt = self.persistent_opt
        opt._constraint_log = []
        opt._memory_constraint = None
        opt._node_constraint_names = {}
        opt._name_counters = {}
        opt.add_sharded_input_constraint(in_constraint)
        opt.add_parameter_memory_constraint(0.0, mem_high)

    def _materialize_persistent_shapes(self, model_meta, input_fn, full_prop: bool = False) -> dict:
        """Update persistent_gm node.meta['val'] in-place without deepcopy(sym_gm) or full FakeShapeProp."""
        t0 = time.perf_counter()
        fake_mode = self.persistent_fake_mode
        gm = self.persistent_gm
        jwd_tmpl = self.persistent_jwd_template

        with fake_mode:
            raw_inputs = input_fn()
        if isinstance(raw_inputs, ForwardInputs):
            traced_inputs = ForwardInputs(args=tuple(raw_inputs.args), kwargs=dict(raw_inputs.kwargs))
        elif isinstance(raw_inputs, tuple):
            traced_inputs = ForwardInputs(args=raw_inputs)
        else:
            traced_inputs = ForwardInputs(args=(raw_inputs,))
        self._traced_inputs = traced_inputs

        param_fqns = list(jwd_tmpl.params_spec)
        buffer_fqns = list(jwd_tmpl.buffers_spec)
        flat_plain_inputs = tree_flatten((traced_inputs.args, traced_inputs.kwargs))[0]
        flat_plain_tensors = [x for x in flat_plain_inputs if isinstance(x, torch.Tensor)]
        n_params = len(param_fqns)
        n_buffers = len(buffer_fqns)
        n_plain = len(flat_plain_tensors)

        if self._cached_param_buf_vals is None:
            from autoparallel.tracing import move_to_fake
            from autoparallel.api import apply_dtype_cast, canonicalize_mp, _get_device_from_mesh

            device = _get_device_from_mesh(self.mesh)
            mp = canonicalize_mp(self.mp_policy) if self.mp_policy is not None else None
            if mp is not None:
                apply_dtype_cast(model_meta, mp)
            fake_model = move_to_fake(model_meta, fake_mode, device)
            pb_vals = []
            with fake_mode:
                for p_fqn in param_fqns:
                    pb_vals.append(fake_model.get_parameter(p_fqn))
                for b_fqn in buffer_fqns:
                    pb_vals.append(fake_model.get_buffer(b_fqn))
            self._cached_param_buf_vals = pb_vals
            self.current_fake_model = fake_model

        phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        ph_vals = list(self._cached_param_buf_vals)
        with fake_mode:
            for i in range(n_params + n_buffers, len(phs)):
                ph = phs[i]
                if i < n_params + n_buffers + n_plain:
                    ph_vals.append(flat_plain_tensors[i - n_params - n_buffers])
                else:
                    old_v = ph.meta.get("val")
                    if isinstance(old_v, torch.Tensor):
                        concrete_shape = tuple(
                            int(s.node.hint) if isinstance(s, torch.SymInt) else int(s) for s in old_v.shape
                        )
                        ph_vals.append(torch.empty(concrete_shape, dtype=old_v.dtype, device=old_v.device))
                    else:
                        ph_vals.append(old_v)

        t_ph = time.perf_counter()

        # Propagate shapes on persistent graph
        # Note: persistent_gm keeps sym_size_int nodes (we do NOT replace them with literals!)
        env_val: dict[torch.fx.Node, Any] = {}
        ph_iter = iter(ph_vals)
        with fake_mode:
            for n in gm.graph.nodes:
                if n.op == "placeholder":
                    v = next(ph_iter)
                    n.meta["val"] = v
                    env_val[n] = v
                elif n.op == "get_attr":
                    v = getattr(gm, n.target)
                    n.meta["val"] = v
                    env_val[n] = v
                elif n.op == "call_function":
                    if not full_prop and n in self._block_skip_nodes:
                        rv = env_val[self._block_output_to_rep[n]]
                        n.meta["val"] = rv
                        env_val[n] = rv
                        continue
                    a = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, n.args)
                    kw = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, n.kwargs)
                    res = n.target(*a, **kw)
                    n.meta["val"] = res
                    env_val[n] = res

        t_prop = time.perf_counter()

        jwd = copy.copy(jwd_tmpl)
        jwd._aot_state = copy.copy(jwd_tmpl._aot_state)
        jwd._aot_state.fw_metadata = copy.copy(jwd_tmpl._aot_state.fw_metadata)
        jwd._aot_graph_capture = copy.copy(jwd_tmpl._aot_graph_capture)
        jwd.graph_module = gm
        jwd._aot_graph_capture.graph_module = gm
        n_primals = len(jwd_tmpl._aot_state.flat_args)
        jwd._aot_state.flat_args = list(ph_vals[:n_primals])
        jwd._aot_state.fw_metadata.traced_tangents = list(ph_vals[n_primals:])
        self.current_jwd = jwd

        return {
            "ph_prep_s": t_ph - t0,
            "shape_prop_s": t_prop - t_ph,
            "total_shape_update_s": time.perf_counter() - t0,
        }

    def stage1_update(self, model_meta, input_fn) -> dict:
        """Stage 1 (T_trace): Update persistent graph shapes & rebind persistent ShardingOptimizer in-place."""
        t0 = time.perf_counter()
        shape_stats = self._materialize_persistent_shapes(model_meta, input_fn, full_prop=False)
        t_rebind0 = time.perf_counter()

        opt = self.persistent_opt
        mesh = opt.mesh
        strat_nodes = self.persistent_strat_nodes
        rebound_roots = 0
        skipped_roots = 0
        copied_nodes = 0

        with self.persistent_fake_mode, mesh:
            for idx in self.persistent_root_indices:
                opt_node = strat_nodes[idx]
                orig_node = opt._concrete_to_orig.get(opt_node, opt_node) if opt._concrete_to_orig else opt_node
                orig_val = orig_node.meta.get("val")
                opt_node.meta["val"] = orig_val
                new_out_tm = _extract_tensor_metas_from_val(orig_val)
                new_in_tms = _extract_input_tensor_metas(orig_node) if orig_node.op == "call_function" else (new_out_tm,)
                tm_pair = (new_out_tm, new_in_tms)
                if self._prev_root_tms.get(idx) == tm_pair:
                    skipped_roots += 1
                    continue
                self._prev_root_tms[idx] = tm_pair

                strat = opt.strats[opt_node]
                rebind_ok = True
                for s in strat.strategies:
                    rb_out = _rebind_spec_meta(s.output_specs, new_out_tm, mesh)
                    if rb_out is False:
                        rebind_ok = False
                        break
                    s.output_specs = rb_out
                    if s.input_specs is not None:
                        if len(new_in_tms) == 0 and len(s.input_specs) == 1:
                            s.input_specs = (s.output_specs,)
                        else:
                            new_ins = []
                            for ispec, itm in zip(s.input_specs, new_in_tms):
                                if ispec is None:
                                    new_ins.append(None)
                                else:
                                    rbi = _rebind_spec_meta(ispec, itm, mesh)
                                    if rbi is False:
                                        rebind_ok = False
                                        break
                                    new_ins.append(rbi)
                            if not rebind_ok:
                                break
                            s.input_specs = tuple(new_ins)
                if not rebind_ok:
                    from autoparallel.shardings.placement_options import get_placement_options_for_node
                    from autoparallel.shardings.propagation_rules import _create_all_options
                    from torch.utils._pytree import tree_map_only

                    if opt_node.op in ("placeholder", "get_attr"):
                        v = opt_node.meta.get("val")
                        opt.strats[opt_node] = _create_all_options(mesh, v.shape, tensor=v) if isinstance(v, torch.Tensor) else _create_all_options(mesh, ())
                    elif opt_node.op == "call_function":
                        user_strats = tree_map_only(torch.fx.Node, lambda x: opt.strats.get(x, x.meta.get("val")), opt_node.args)
                        user_args = tree_map_only(torch.fx.Node, lambda x: x.meta.get("val"), opt_node.args)
                        user_kwargs = tree_map_only(torch.fx.Node, lambda x: x.meta.get("val"), opt_node.kwargs)
                        opt.strats[opt_node] = get_placement_options_for_node(mesh, opt_node, user_strats, user_args, user_kwargs)
                rebound_roots += 1

            # Copy strategy list references on cluster-linked nodes whose meta matches root
            for c_idx, r_idx in opt.cluster_links.items():
                c_node = strat_nodes[c_idx]
                r_node = strat_nodes[r_idx]
                orig_c = opt._concrete_to_orig.get(c_node, c_node) if opt._concrete_to_orig else c_node
                c_node.meta["val"] = orig_c.meta.get("val")
                opt.strats[c_node] = opt.strats[r_node]
                copied_nodes += 1

        t_rebind = time.perf_counter() - t_rebind0
        flat_in = tree_flatten((self._traced_inputs.args, self._traced_inputs.kwargs))[0]
        self.solver_state["current_shape_sig"] = tuple(
            (tuple(int(s) for s in t.shape), str(t.dtype)) for t in flat_in if isinstance(t, torch.Tensor)
        )
        return {
            **shape_stats,
            "rebind_roots_s": t_rebind,
            "rebound_roots": rebound_roots,
            "skipped_static_roots": skipped_roots,
            "copied_nodes": copied_nodes,
            "T_trace_s": time.perf_counter() - t0,
        }

    def update_constraints(self, in_constraint=None, mem_high: float | None = None):
        if in_constraint is not None:
            self._in_constraint = in_constraint
        if mem_high is not None:
            self._mem_high = mem_high
        self._apply_persistent_constraints(self._in_constraint, self._mem_high)

    def stage2_solve(
        self,
        old_assign_by_name: dict[str, int] | None,
        amortize_steps: int = 30,
        mem_high: float | None = None,
        even_shard_guard: bool | None = None,
        migration_mode: str = "plan_gate",
    ) -> tuple[dict, float, dict]:
        if mem_high is not None and mem_high != self._mem_high:
            self.update_constraints(mem_high=mem_high)
        if even_shard_guard is not None:
            self._even_shard_guard = bool(even_shard_guard)
            self.persistent_opt._even_shard_guard = self._even_shard_guard
        """Stage 2 (T_plan): Solve on persistent topology with dedup edge cache & dual warm-start."""
        t0 = time.perf_counter()
        opt = self.persistent_opt
        old_map = None
        if old_assign_by_name is not None:
            old_map = {
                opt.node_map[n]: old_assign_by_name[n.name]
                for n in opt.nodes
                if n.name in old_assign_by_name
                and n.op != "output"
                and old_assign_by_name[n.name] < len(opt.strats[n].strategies)
            }

        with self.persistent_fake_mode, self.mesh:
            eng = UnifiedLokiSolver(
                opt,
                persistent_state=self.solver_state,
                migration_mode=migration_mode,
                old_assign=old_map,
                enable_coarsening=True,
                enable_fast_cost=True,
                amortize_steps=amortize_steps,
                byte_freeze_threshold=0.0,
                bp_patience=35,
            )
            sp, obj_us = self._finalize_solver(eng)

        assign_by_name = {
            n.name: eng.cur_out[opt.node_map[n]]
            for n in opt.strats
            if n.op != "output" and opt.node_map[n] in eng.cur_out
        }
        even_violations = validate_solution_even(opt, sp) if self._even_shard_guard else []
        cs = dict(getattr(eng, "coarsen_stats", {}) or {})
        pg = dict(getattr(eng, "_plan_gate_stats", {}) or {})
        stats = {
            "T_plan_s": time.perf_counter() - t0,
            "T_plan_build_s": eng.result.build_s,
            "T_plan_solve_s": eng.result.solve_s,
            "stage1_build_s": cs.get("stage1_build_s"),
            "stage1_unary_build_s": cs.get("stage1_unary_build_s"),
            "stage1_edge_build_s": cs.get("stage1_edge_build_s"),
            "stage1_solve_s": cs.get("stage1_solve_s"),
            "stage2_build_s": cs.get("stage2_build_s"),
            "stage2_solve_s": cs.get("stage2_solve_s"),
            "tight_stage1": cs.get("tight_stage1"),
            "tight_stage2": cs.get("tight_stage2"),
            "bp_iters_stage1": cs.get("bp_iters_stage1"),
            "bp_iters_stage2": cs.get("bp_iters_stage2"),
            "bp_active_updates": cs.get("bp_active_updates"),
            "bp_possible_updates": cs.get("bp_possible_updates"),
            "bp_changed_groups": cs.get("bp_changed_groups"),
            "bp_cache_hit": cs.get("bp_cache_hit"),
            "stage1_lam": cs.get("stage1_lam"),
            "plan_gate": pg,
            "even_guard_s": self.solver_state.get("last_even_guard_s", 0.0),
            "even_solution_violations": len(even_violations),
            "even_solution_violation_samples": even_violations[:5],
            "edge_dedup_cache_size": len(self.solver_state.get("comms_dedup", {}))
            + len(self.solver_state.get("lowered_dedup", {})),
            "edge_tmpl_cache_size": len(self.solver_state.get("edge_tmpl_cache", {})),
            "compute_dedup_cache_size": len(self.solver_state.get("compute_dedup", {})),
            "objective_us": obj_us,
            "assign_by_name": assign_by_name,
        }
        return sp, obj_us, stats

    def _finalize_solver(self, eng):
        res, solution = eng._solve(verbose=False)
        eng.result = res
        return solution, res.objective

    def _lower_segment_slot_instantiated(
        self,
        seg_nodes: list[torch.fx.Node],
        ext_inputs: list[torch.fx.Node],
        ext_outputs: list[torch.fx.Node],
        sharding_placement: dict,
        param_placement_order: dict,
        is_block: bool,
        run_patterns: bool = True,
    ) -> torch.fx.GraphModule:
        """Lower a single block or trunk segment via slot instantiation (ZERO make_fx over the segment!)."""
        sub_graph = torch.fx.Graph()
        sub_graph._loki_root = self.persistent_gm
        sub_graph._loki_attrs = {}

        sub_env_node: dict[torch.fx.Node, Any] = {}
        sub_env_val: dict[torch.fx.Node, Any] = {}
        seg_set = set(seg_nodes)

        tensor_ext = [e for e in ext_inputs if isinstance(e.meta.get("val"), torch.Tensor)]
        scalar_ext = [e for e in ext_inputs if not isinstance(e.meta.get("val"), torch.Tensor)]

        for e in tensor_ext:
            ph = sub_graph.placeholder(f"in_{e.name}")
            ev = e.meta["val"]
            # Use local shape if e is a parameter/placeholder? Wait: inside the graph, ext_input's val is GLOBAL in sym_gm,
            # while during lowering we need the ALREADY-SHARDED local val!
            # We pass `env_val[e]` via ext_vals when calling; for block caching, we build with local_ext_vals passed!
            sub_env_node[e] = ph
            sub_env_val[e] = ev

        # Actually, we want this helper to take `ext_local_vals` directly!
        raise NotImplementedError("Use _lower_segment_with_local_vals")

    def _lower_segment_with_local_vals(
        self,
        seg_nodes: list[torch.fx.Node],
        ext_inputs: list[torch.fx.Node],
        ext_local_vals: list[Any],
        ext_outputs: list[torch.fx.Node],
        sharding_placement: dict,
        param_placement_order: dict,
        run_patterns: bool = True,
    ) -> torch.fx.GraphModule:
        fake_mode = self.persistent_fake_mode
        engine = self.reconfig_engine
        decomp_table = engine.decomp_table

        sub_graph = torch.fx.Graph()
        sub_root = torch.nn.Module()
        sub_graph._loki_root = sub_root
        sub_graph._loki_attrs = {}

        env_node: dict[torch.fx.Node, Any] = {}
        env_val: dict[torch.fx.Node, Any] = {}

        for e, lv in zip(ext_inputs, ext_local_vals):
            if isinstance(lv, torch.Tensor):
                ph = sub_graph.placeholder(f"in_{e.name}")
                ph.meta["val"] = lv
                env_node[e] = ph
                env_val[e] = lv
            else:
                # Scalar external inputs (e.g. int/SymInt evaluated from sym_size_int) are concrete ints!
                env_node[e] = lv
                env_val[e] = lv

        def _emit_redistribute(arg_node, arg_val, curr_spec, tgt_spec, consumer_node, producer_node):
            curr_so, tgt_so = _resolve_edge_shard_orders(
                consumer_node, producer_node, curr_spec, tgt_spec, param_placement_order
            )
            if curr_spec.placements == tgt_spec.placements and curr_so == tgt_so:
                return arg_node, arg_val
            micro_gm, _ = engine.get_collective_micro_gm(
                arg_val, curr_spec, curr_so, tgt_spec, tgt_so, fake_mode
            )
            out_node = _splice_micro_gm(micro_gm, [arg_node], sub_graph, consumer_node, fake_mode)
            return out_node, out_node.meta["val"]

        with fake_mode, use_min_cost_redistribution_plan():
            for node in seg_nodes:
                target = node.target
                if node not in sharding_placement:
                    mapped_args = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, node.args)
                    mapped_kwargs = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)
                    val_args = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, node.args)
                    val_kwargs = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)
                    out_v = target(*val_args, **val_kwargs)
                    if not isinstance(out_v, torch.Tensor):
                        # Concretize scalar shape node
                        env_node[node] = out_v
                        env_val[node] = out_v
                    else:
                        new_n = sub_graph.call_function(target, mapped_args, mapped_kwargs)
                        new_n.meta = node.meta.copy()
                        new_n.meta["val"] = out_v
                        env_node[node] = new_n
                        env_val[node] = out_v
                    continue

                if target == operator.getitem:
                    src_tuple_node = node.args[0]
                    idx = node.args[1]
                    mapped_tuple = env_node[src_tuple_node]
                    if isinstance(mapped_tuple, (tuple, list)):
                        raw_elem_node = mapped_tuple[idx]
                        raw_elem_val = env_val[src_tuple_node][idx]
                    else:
                        raw_elem_node = sub_graph.call_function(operator.getitem, (mapped_tuple, idx))
                        raw_elem_val = env_val[src_tuple_node][idx]
                        raw_elem_node.meta = node.meta.copy()
                        raw_elem_node.meta["val"] = raw_elem_val

                    if isinstance(raw_elem_val, torch.Tensor):
                        inp_nodes = [x for x in all_input_nodes(node) if x in sharding_placement]
                        curr_spec = sharding_placement[inp_nodes[0]].output_specs[idx]
                        tgt_spec = sharding_placement[node].input_specs[0]
                        if curr_spec is not None and tgt_spec is not None:
                            final_node, final_val = _emit_redistribute(
                                raw_elem_node, raw_elem_val, curr_spec, tgt_spec, node, inp_nodes[0]
                            )
                        else:
                            final_node, final_val = raw_elem_node, raw_elem_val
                    else:
                        final_node, final_val = raw_elem_node, raw_elem_val
                    env_node[node] = final_node
                    env_val[node] = final_val
                    continue

                inp_nodes_all = [x for x in all_input_nodes(node) if x in sharding_placement]
                curr_specs = [sharding_placement[n].output_specs for n in inp_nodes_all]
                tgt_specs = [sharding_placement[node].input_specs[c] for c in range(len(inp_nodes_all))]

                flat_raw, treespec = tree_flatten(node.args)
                flat_tensor_items = [
                    x for x in flat_raw if isinstance(x, torch.fx.Node) and isinstance(env_val[x], torch.Tensor)
                ]
                if len(flat_tensor_items) < len(curr_specs):
                    f_nodes, f_curr, f_tgt = [], [], []
                    for n, cs, ts in zip(inp_nodes_all, curr_specs, tgt_specs):
                        if ts is not None:
                            f_nodes.append(n)
                            f_curr.append(cs)
                            f_tgt.append(ts)
                    inp_nodes_all, curr_specs, tgt_specs = f_nodes, f_curr, f_tgt

                assert len(flat_tensor_items) == len(curr_specs) == len(tgt_specs)

                new_tensor_nodes = []
                new_tensor_vals = []
                last_tgt_spec = None
                for prod_n, arg_orig_n, cs, ts in zip(inp_nodes_all, flat_tensor_items, curr_specs, tgt_specs):
                    arg_fx_n = env_node[arg_orig_n]
                    arg_v = env_val[arg_orig_n]
                    if cs is not None and ts is not None:
                        rn, rv = _emit_redistribute(arg_fx_n, arg_v, cs, ts, node, prod_n)
                    else:
                        rn, rv = arg_fx_n, arg_v
                    new_tensor_nodes.append(rn)
                    new_tensor_vals.append(rv)
                    last_tgt_spec = ts

                rebuilt_fx_flat = []
                rebuilt_val_flat = []
                ti = 0
                for x in flat_raw:
                    if isinstance(x, torch.fx.Node) and isinstance(env_val[x], torch.Tensor):
                        rebuilt_fx_flat.append(new_tensor_nodes[ti])
                        rebuilt_val_flat.append(new_tensor_vals[ti])
                        ti += 1
                    elif isinstance(x, torch.fx.Node):
                        rebuilt_fx_flat.append(env_node[x])
                        rebuilt_val_flat.append(env_val[x])
                    else:
                        rebuilt_fx_flat.append(x)
                        rebuilt_val_flat.append(x)

                fx_args = list(treespec.unflatten(rebuilt_fx_flat))
                val_args = list(treespec.unflatten(rebuilt_val_flat))
                fx_kwargs = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)
                val_kwargs = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)

                if target in TENSOR_FACTORY_OPS and target != torch.ops.aten.scalar_tensor.default:
                    spec_out = sharding_placement[node].output_specs
                    loc_shape = tuple(_localize_shape_arg(node, val_args[0], spec_out))
                    fx_args[0] = loc_shape
                    val_args[0] = loc_shape

                if target in _VIEW_OPS:
                    spec_out = sharding_placement[node].output_specs
                    if isinstance(spec_out, DTensorSpec):
                        loc_shape = list(_localize_shape_arg(node, val_args[1], spec_out))
                        fx_args[1] = loc_shape
                        val_args[1] = loc_shape
                        out_v = target(*val_args, **val_kwargs)
                        new_n = sub_graph.call_function(target, tuple(fx_args), fx_kwargs)
                        new_n.meta = node.meta.copy()
                        new_n.meta["val"] = out_v
                        env_node[node] = new_n
                        env_val[node] = out_v
                        continue

                if target == torch.ops.autoparallel.dtype_cast.default:
                    dtype = val_args[1]
                    out_v = val_args[0].to(dtype)
                    new_n = sub_graph.call_function(torch.ops.aten._to_copy.default, (fx_args[0],), {"dtype": dtype})
                    new_n.meta = node.meta.copy()
                    new_n.meta["val"] = out_v
                    env_node[node] = new_n
                    env_val[node] = out_v
                    continue

                if target in decomp_table:
                    micro_gm, _, _ = engine.get_decomp_op_micro_gm(target, tuple(val_args), val_kwargs, fake_mode)
                    flat_fx_all = tree_flatten((tuple(fx_args), fx_kwargs))[0]
                    flat_val_all = tree_flatten((tuple(val_args), val_kwargs))[0]
                    t_fx_nodes = [fn for fn, fv in zip(flat_fx_all, flat_val_all) if isinstance(fv, torch.Tensor)]
                    out_res = _splice_micro_gm(micro_gm, t_fx_nodes, sub_graph, node, fake_mode)
                    env_node[node] = out_res
                    env_val[node] = (
                        out_res.meta["val"]
                        if isinstance(out_res, torch.fx.Node)
                        else tree_map(lambda z: z.meta["val"] if isinstance(z, torch.fx.Node) else z, out_res)
                    )
                    continue

                out_v = target(*val_args, **val_kwargs)
                new_n = sub_graph.call_function(target, tuple(fx_args), fx_kwargs)
                new_n.meta = node.meta.copy()
                new_n.meta["val"] = out_v
                env_node[node] = new_n
                env_val[node] = out_v

            out_tuple = tuple(env_node[o] for o in ext_outputs)
            sub_graph.output(out_tuple)

            sub_graph.eliminate_dead_code()
            remove_noop_ops(sub_graph)
            remove_assert_ops(sub_graph)
            sub_graph.eliminate_dead_code()
            with skip_redundant_gm_recompile():
                sub_gm = torch.fx.GraphModule(sub_root, sub_graph)
                if run_patterns:
                    from torch._inductor.fx_passes.joint_graph import patterns

                    if patterns.apply(sub_gm):
                        stable_topological_sort(sub_gm.graph)
                        sub_gm.graph.eliminate_dead_code()
            canonicalize_fallback_split_to_slice(sub_gm)
            view_to_reshape(sub_gm)
            for n in sub_gm.graph.nodes:
                if n.op == "call_function" and n.target == torch.ops.aten.index_put_.default:
                    base = n.args[0]
                    if isinstance(base, torch.fx.Node) and base.op != "placeholder" and len(base.users) == 1:
                        n.target = torch.ops.aten.index_put.default
            return sub_gm

    def _fast_make_local_args(self, gm: torch.fx.GraphModule, physical_placements: dict) -> list[Any]:
        from torch.distributed.tensor import DTensor

        local_args = []
        for node in gm.graph.find_nodes(op="placeholder"):
            val = node.meta.get("val")
            if not isinstance(val, torch.Tensor):
                local_args.append(val)
                continue
            spec = physical_placements[node]
            ckey = (
                node.name,
                tuple(int(s) for s in val.shape),
                tuple(int(s) for s in val.stride()),
                val.dtype,
                tuple(spec.mesh.shape),
                spec.placements,
                spec.shard_order,
                bool(val.requires_grad),
            )
            cached = self._local_arg_cache.get(ckey)
            if cached is not None:
                local_args.append(cached)
                continue

            mesh = spec.mesh
            curr_placement = (Replicate(),) * mesh.ndim
            sharded = DTensor.from_local(val, mesh, curr_placement).redistribute(mesh, spec.placements)
            local = sharded.to_local()
            self._local_arg_cache[ckey] = local
            local_args.append(local)
        return local_args

    def _compute_block_sig_fast(
        self,
        seg_nodes: list[torch.fx.Node],
        ext_inputs: list[torch.fx.Node],
        ext_local_vals: list[Any],
        out_rel_idxs: tuple[int, ...],
        norm_args_tuple: tuple,
        rel_nodes: list[tuple[torch.fx.Node, int]],
        sharding_placement: dict,
        param_placement_order: dict,
    ) -> tuple | None:
        ext_sigs = []
        for e, lv in zip(ext_inputs, ext_local_vals):
            if isinstance(lv, torch.Tensor):
                if e not in sharding_placement:
                    return None
                ospec = sharding_placement[e].output_specs
                if not isinstance(ospec, DTensorSpec):
                    return None
                ext_sigs.append((_spec_sig(ospec), _val_sig(lv)))
            else:
                ext_sigs.append(("SCALAR", lv))

        op_sigs = tuple(
            (target_and_args[0], _op_spec_sig(sharding_placement.get(n)), target_and_args[1])
            for (n, _), target_and_args in zip(rel_nodes, norm_args_tuple)
        )
        order_sigs = tuple(
            (rel_i, repr(param_placement_order[n])) for n, rel_i in rel_nodes if n in param_placement_order
        )
        return (len(seg_nodes), tuple(ext_sigs), op_sigs, order_sigs, out_rel_idxs)

    def _splice_block(
        self,
        sub_gm: torch.fx.GraphModule,
        ext_inputs: list[torch.fx.Node],
        ext_local_vals: list[Any],
        ext_outputs: list[torch.fx.Node],
        target_graph: torch.fx.Graph,
        env_node: dict[torch.fx.Node, Any],
        env_val: dict[torch.fx.Node, Any],
        clone_vals: bool,
        src_tag,
        dst_tag,
    ):
        phs = [n for n in sub_gm.graph.nodes if n.op == "placeholder"]
        tensor_ext = [e for e, lv in zip(ext_inputs, ext_local_vals) if isinstance(lv, torch.Tensor)]
        assert len(phs) == len(tensor_ext)
        tmpl_map = {ph: env_node[e] for ph, e in zip(phs, tensor_ext)}
        storage_memo = {}
        fake_mode = self.persistent_fake_mode

        for ln in sub_gm.graph.nodes:
            if ln.op == "placeholder":
                continue
            if ln.op == "output":
                for out_item, orig_out in zip(ln.args[0], ext_outputs):
                    mapped = tree_map(lambda x: tmpl_map[x] if isinstance(x, torch.fx.Node) else x, out_item)
                    env_node[orig_out] = mapped
                    env_val[orig_out] = (
                        mapped.meta["val"]
                        if isinstance(mapped, torch.fx.Node)
                        else tree_map(lambda x: x.meta["val"] if isinstance(x, torch.fx.Node) else x, mapped)
                    )
                continue

            new_n = target_graph.node_copy(ln, lambda x: tmpl_map[x])
            if ln.op == "get_attr":
                obj = sub_gm
                for part in ln.target.split("."):
                    obj = getattr(obj, part)
                names = target_graph._loki_attrs
                if id(obj) not in names:
                    attr = f"_loki_bound_{len(names)}"
                    setattr(target_graph._loki_root, attr, obj)
                    names[id(obj)] = attr
                new_n.target = names[id(obj)]

            meta = ln.meta.copy()
            if src_tag is not None and dst_tag is not None and src_tag != dst_tag and "nn_module_stack" in meta:
                meta["nn_module_stack"] = _rewrite_module_stack(
                    meta["nn_module_stack"], src_tag[1], src_tag[2], dst_tag[2]
                )
            if clone_vals and "val" in meta:
                meta["val"] = _clone_fake_val(meta["val"], fake_mode, storage_memo)
            new_n.meta = meta
            tmpl_map[ln] = new_n

    def stage3_apply_and_partition(self, sharding_placement: dict, fw_compiler_fn, bw_compiler_fn, reshard_after_forward: bool = True, skip_recompile: bool = True):
        """Stage 3 (T_apply): Block-level slot instantiation + zero-recompile + AOT partition."""
        from autoparallel.api import (
            _suppress_wait_tensor_side_effect,
            aot_compile_joint_with_descriptors,
            mark_fsdp_all_gather_recomputation,
        )

        t0 = time.perf_counter()
        gm = self.persistent_gm
        jwd = self.current_jwd
        fake_mode = self.persistent_fake_mode
        finalize_deferred_local_maps(gm, sharding_placement, self.mesh)

        with unset_fake_temporarily():
            if self.mesh.ndim != 1:
                self.mesh._flatten()

        t_prep0 = time.perf_counter()
        stats = {"block_hits": 0, "block_misses": 0, "trunk_hits": 0, "trunk_misses": 0}
        with fake_mode, fast_fx_namespace():
            param_placement_order = compute_optimal_placement_order_for_parameters(gm, sharding_placement)
            physical_placements = _build_physical_placements(sharding_placement, param_placement_order)
            with _mark_rank_symbols_ignorable():
                local_args = self._fast_make_local_args(gm, physical_placements)
                t_prep1 = time.perf_counter()

                parallel_graph = torch.fx.Graph()
                parallel_graph._loki_root = gm
                parallel_graph._loki_attrs = {}
                env_node: dict[torch.fx.Node, Any] = {}
                env_val: dict[torch.fx.Node, Any] = {}

                phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
                for orig_ph, larg in zip(phs, local_args):
                    new_ph = parallel_graph.placeholder(orig_ph.name)
                    new_ph.target = orig_ph.target
                    new_ph.meta = orig_ph.meta.copy()
                    new_ph.meta["val"] = larg
                    env_node[orig_ph] = new_ph
                    env_val[orig_ph] = larg

                t_seg0 = time.perf_counter()
                for (
                    seg_idx,
                    kind,
                    tag,
                    seg_nodes,
                    ext_inputs,
                    ext_outputs,
                    _,
                    out_rel_idxs,
                    norm_args_tuple,
                    rel_nodes,
                ) in self.persistent_seg_meta:
                    ext_local_vals = [env_val[e] for e in ext_inputs]

                    bsig = self._compute_block_sig_fast(
                        seg_nodes,
                        ext_inputs,
                        ext_local_vals,
                        out_rel_idxs,
                        norm_args_tuple,
                        rel_nodes,
                        sharding_placement,
                        param_placement_order,
                    )
                    if kind == "trunk" and bsig is not None:
                        bsig = ("TRUNK", seg_idx, bsig)

                    if bsig is not None and bsig in self.block_lower_cache:
                        if kind == "block":
                            stats["block_hits"] += 1
                        else:
                            stats["trunk_hits"] += 1
                        sub_gm, tmpl_tag = self.block_lower_cache[bsig]
                        self._splice_block(
                            sub_gm,
                            ext_inputs,
                            ext_local_vals,
                            ext_outputs,
                            parallel_graph,
                            env_node,
                            env_val,
                            clone_vals=False,
                            src_tag=tmpl_tag,
                            dst_tag=tag,
                        )
                    else:
                        if kind == "block":
                            stats["block_misses"] += 1
                        else:
                            stats["trunk_misses"] += 1
                        sub_gm = self._lower_segment_with_local_vals(
                            seg_nodes,
                            ext_inputs,
                            ext_local_vals,
                            ext_outputs,
                            sharding_placement,
                            param_placement_order,
                            run_patterns=(kind == "block" or len(seg_nodes) >= 20),
                        )
                        if bsig is not None:
                            _lru_put(self.block_lower_cache, bsig, (sub_gm, tag), maxsize=512)
                        self._splice_block(
                            sub_gm,
                            ext_inputs,
                            ext_local_vals,
                            ext_outputs,
                            parallel_graph,
                            env_node,
                            env_val,
                            clone_vals=False,
                            src_tag=tag,
                            dst_tag=tag,
                        )

                orig_out = next(n for n in gm.graph.nodes if n.op == "output")
                mapped_out = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, orig_out.args[0])
                out_n = parallel_graph.output(mapped_out)
                out_n.meta = orig_out.meta.copy()
                t_seg1 = time.perf_counter()

                parallel_graph.eliminate_dead_code()
                if torch._functorch.config.cse:
                    from torch._functorch.partitioners import fx_graph_cse

                    parallel_graph = fx_graph_cse(parallel_graph)
                t_cse = time.perf_counter()
                parallel_gm = torch.fx.GraphModule(gm, parallel_graph)
                _fast_copy_descriptors_and_rename_placeholders(gm, parallel_gm)
                t_desc = time.perf_counter()

                sharded_param_dict, sharded_buffer_dict = _shard_params_and_buffers(
                    gm, physical_placements, jwd.params_spec, jwd.buffers_spec
                )
                t_shard = time.perf_counter()

        update_joint_with_descriptors(jwd, parallel_gm)
        fix_scatter_on_aliased_inputs(parallel_gm.graph)
        mark_fsdp_all_gather_recomputation(parallel_gm.graph, reshard_after_forward)
        t_common_end = time.perf_counter()

        recomp_ctx = skip_redundant_gm_recompile() if skip_recompile else contextlib.nullcontext()
        with _suppress_wait_tensor_side_effect(), recomp_ctx, fast_fx_namespace():
            parallel_model_fn = aot_compile_joint_with_descriptors(
                jwd, fw_compiler=fw_compiler_fn, bw_compiler=bw_compiler_fn
            )
        t_aot_end = time.perf_counter()

        apply_stats = {
            "prep_s": t_prep1 - t_prep0,
            "block_lower_s": t_seg1 - t_seg0,
            "cse_s": t_cse - t_seg1,
            "desc_rename_no_recompile_s": t_desc - t_cse,
            "shard_params_s": t_shard - t_desc,
            "post_update_s": t_common_end - t_shard,
            "T_apply_common_s": t_common_end - t0,
            "T_apply_aot_s": t_aot_end - t_common_end,
            "T_apply_total_s": t_aot_end - t0,
            "block_cache_size": len(self.block_lower_cache),
            **stats,
        }
        return parallel_gm, sharded_param_dict, sharded_buffer_dict, parallel_model_fn, apply_stats
