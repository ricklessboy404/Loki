"""Loki Single Reconfigurable Graph MVP (Slot-Instantiated Lowering).

Replaces whole-graph two-pass `make_fx` tracing in `T_apply` with a single linear
slot-instantiation pass over the captured joint FX graph, backed by persistent
micro-template caches for:
  1. Edge collective redistributions (`ordered_redistribute_local_tensor`)
  2. Decomposed ops (`target in decomp_table`)
  3. Static DTensor view ops (`_VIEW_OPS`)
"""
from __future__ import annotations

import copy
import operator
import time
from typing import Any

import torch
import torch.fx.traceback as fx_traceback
from torch._inductor.fx_passes.post_grad import (
    remove_assert_ops,
    remove_noop_ops,
    view_to_reshape,
)
from torch._inductor.pattern_matcher import stable_topological_sort
from torch._subclasses.fake_tensor import FakeTensor, unset_fake_temporarily
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._redistribute import use_min_cost_redistribution_plan
from torch.distributed.tensor.placement_types import Replicate
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten, tree_map, tree_map_only

from autoparallel.apply_sharding import (
    _VIEW_OPS,
    _build_physical_placements,
    _copy_descriptors_and_rename_placeholders,
    _get_inductor_decomp_table,
    _has_symbolic_shapes,
    _localize_shape_arg,
    _make_local_args,
    _mark_rank_symbols_ignorable,
    _shard_params_and_buffers,
)
from collections import OrderedDict
import autoparallel.api as _ap_api
import autoparallel.graph_passes.graph_utils as _ap_graph_utils
from autoparallel.apply_sharding import _compute_shard_order
from autoparallel.graph_passes.graph_utils import (
    all_input_nodes,
    fix_scatter_on_aliased_inputs,
    update_joint_with_descriptors,
)
from autoparallel.shardings.ordered_sharding import (
    compute_optimal_placement_order_for_parameters,
    ordered_redistribute_local_tensor,
)
from .handoff import is_rank_generic_active

canonicalize_fallback_split_to_slice = getattr(
    _ap_graph_utils, "canonicalize_fallback_split_to_slice", lambda gm: None
)
finalize_deferred_local_maps = getattr(
    _ap_api, "finalize_deferred_local_maps", lambda *a, **kw: None
)


def _resolve_edge_shard_orders(consumer_node, producer_node, curr_spec, tgt_spec, param_placement_order):
    if consumer_node not in param_placement_order:
        return curr_spec.shard_order, tgt_spec.shard_order
    is_target_reversed_order, need_reorder = param_placement_order[consumer_node]
    curr_so = _compute_shard_order(
        curr_spec.shard_order,
        reverse=not (is_target_reversed_order and need_reorder),
    )
    tgt_so = _compute_shard_order(
        tgt_spec.shard_order,
        reverse=is_target_reversed_order,
    )
    return curr_so, tgt_so


def _lru_put(cache: OrderedDict, key, val, maxsize: int = 1024):
    if key in cache:
        cache.move_to_end(key)
        cache[key] = val
        return
    cache[key] = val
    if len(cache) > maxsize:
        cache.popitem(last=False)
from autoparallel.shardings.propagation_rules import TENSOR_FACTORY_OPS


def _tensor_sig(t: torch.Tensor) -> tuple:
    return (
        tuple(int(s) for s in t.shape),
        tuple(int(s) for s in t.stride()),
        t.dtype,
        t.device.type,
        t.device.index,
        bool(t.requires_grad),
    )


def _spec_key(spec: DTensorSpec, shard_order) -> tuple:
    return (
        tuple(spec.mesh.shape),
        tuple(repr(p) for p in spec.placements),
        shard_order,
    )


def _freeze_arg_key(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return ("T", _tensor_sig(x))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_freeze_arg_key(e) for e in x))
    if isinstance(x, dict):
        return ("dict", tuple(sorted((k, _freeze_arg_key(v)) for k, v in x.items())))
    if isinstance(x, (int, float, bool, str, type(None), torch.dtype, torch.device, torch.memory_format, torch.layout)):
        return x
    return (type(x).__name__, repr(x))


def _clone_fake_val(val: Any, fake_mode, storage_memo: dict) -> Any:
    if isinstance(val, FakeTensor):
        orig_storage = val._typed_storage()._cdata
        with fake_mode:
            req_elems = val.storage_offset()
            for sz, st in zip(val.shape, val.stride()):
                if sz > 0 and st > 0:
                    req_elems += (sz - 1) * st
            req_elems = max(req_elems + 1, val.numel(), 1)
            base = storage_memo.get(orig_storage)
            if base is None or base.numel() < req_elems:
                base = torch.empty((req_elems,), dtype=val.dtype, device=val.device)
                storage_memo[orig_storage] = base
            out = torch.as_strided(base, tuple(val.shape), tuple(val.stride()), val.storage_offset())
            if val.requires_grad:
                out.requires_grad_(True)
            return out
    if isinstance(val, tuple):
        return tuple(_clone_fake_val(x, fake_mode, storage_memo) for x in val)
    if isinstance(val, list):
        return [_clone_fake_val(x, fake_mode, storage_memo) for x in val]
    return val


def _clean_micro_gm(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    g = gm.graph
    g.eliminate_dead_code()
    remove_noop_ops(g)
    remove_assert_ops(g)
    g.eliminate_dead_code()
    return gm


def _splice_micro_gm(
    micro_gm: torch.fx.GraphModule,
    input_nodes: list[torch.fx.Node],
    target_graph: torch.fx.Graph,
    src_node: torch.fx.Node,
    fake_mode,
) -> Any:
    """Splice a micro FX GraphModule into `target_graph`, preserving `src_node` metadata."""
    phs = [n for n in micro_gm.graph.nodes if n.op == "placeholder"]
    assert len(phs) == len(input_nodes), f"Micro GM placeholder mismatch: {len(phs)} vs {len(input_nodes)}"
    local_map: dict[torch.fx.Node, Any] = {ph: inp for ph, inp in zip(phs, input_nodes)}
    storage_memo: dict[int, torch.Tensor] = {}

    trace_keys = ("nn_module_stack", "stack_trace", "seq_nr", "partitioner_tag", "source_fn_stack")
    src_trace_meta = {k: src_node.meta[k] for k in trace_keys if k in src_node.meta}

    for ln in micro_gm.graph.nodes:
        if ln.op == "placeholder":
            continue
        if ln.op == "output":
            out_arg = ln.args[0]
            return tree_map(lambda x: local_map[x] if isinstance(x, torch.fx.Node) else x, out_arg)

        new_n = target_graph.node_copy(ln, lambda x: local_map[x])
        if ln.op == "get_attr":
            obj = micro_gm
            for part in ln.target.split("."):
                obj = getattr(obj, part)
            names = target_graph._loki_attrs
            if id(obj) not in names:
                attr = f"_loki_bound_{len(names)}"
                setattr(target_graph._loki_root, attr, obj)
                names[id(obj)] = attr
            new_n.target = names[id(obj)]

        meta = ln.meta.copy()
        for k, v in src_trace_meta.items():
            meta.setdefault(k, v)
        if "val" in meta:
            meta["val"] = _clone_fake_val(meta["val"], fake_mode, storage_memo)
        new_n.meta = meta
        local_map[ln] = new_n

    raise RuntimeError("Micro GM ended without an output node")


class ReconfigurableGraphEngine:
    """Persistent micro-template cache for slot-instantiated parallel graph lowering."""

    def __init__(self):
        self.decomp_table = _get_inductor_decomp_table()
        self.collective_cache: OrderedDict[tuple, torch.fx.GraphModule] = OrderedDict()
        self.decomp_op_cache: OrderedDict[tuple, torch.fx.GraphModule] = OrderedDict()
        self.view_op_cache: OrderedDict[tuple, torch.fx.GraphModule] = OrderedDict()

    def get_collective_micro_gm(
        self,
        arg_val: torch.Tensor,
        curr_spec: DTensorSpec,
        curr_shard_order,
        tgt_spec: DTensorSpec,
        tgt_shard_order,
        fake_mode,
    ) -> tuple[torch.fx.GraphModule, bool]:
        tgt_placements = tuple(p if not p.is_partial() else Replicate() for p in tgt_spec.placements)
        key = (
            is_rank_generic_active(),
            _tensor_sig(arg_val),
            _spec_key(curr_spec, curr_shard_order),
            (tuple(tgt_spec.mesh.shape), tuple(repr(p) for p in tgt_placements), tgt_shard_order),
        )
        cached = self.collective_cache.get(key)
        if cached is not None:
            self.collective_cache.move_to_end(key)
            return cached, True

        curr_spec_c = DTensorSpec(
            curr_spec.mesh,
            curr_spec.placements,
            tensor_meta=curr_spec.tensor_meta,
            shard_order=curr_shard_order,
        )
        tgt_spec_c = DTensorSpec(
            tgt_spec.mesh,
            tgt_placements,
            tensor_meta=tgt_spec.tensor_meta,
            shard_order=tgt_shard_order,
        )

        with fake_mode:
            dummy = torch.empty_strided(
                tuple(int(s) for s in arg_val.shape),
                tuple(int(s) for s in arg_val.stride()),
                dtype=arg_val.dtype,
                device=arg_val.device,
            )
            if arg_val.requires_grad:
                dummy.requires_grad_(True)

            def _fn(x):
                return ordered_redistribute_local_tensor(x, curr_spec_c, tgt_spec_c)

            gm = make_fx(_fn, decomposition_table=self.decomp_table, tracing_mode="real")(dummy)
            _clean_micro_gm(gm)

        _lru_put(self.collective_cache, key, gm, 1024)
        return gm, False

    def get_decomp_op_micro_gm(
        self,
        target,
        raw_args: tuple,
        raw_kwargs: dict,
        fake_mode,
    ) -> tuple[torch.fx.GraphModule, list[torch.Tensor], bool]:
        flat_vals, treespec = tree_flatten((raw_args, raw_kwargs))
        tensor_vals = [v for v in flat_vals if isinstance(v, torch.Tensor)]
        key = (target, _freeze_arg_key((raw_args, raw_kwargs)))
        cached = self.decomp_op_cache.get(key)
        if cached is not None:
            return cached, tensor_vals, True

        with fake_mode:
            dummies = []
            for v in tensor_vals:
                d = torch.empty_strided(
                    tuple(int(s) for s in v.shape),
                    tuple(int(s) for s in v.stride()),
                    dtype=v.dtype,
                    device=v.device,
                )
                if v.requires_grad:
                    d.requires_grad_(True)
                dummies.append(d)

            def _fn(*xs):
                it = iter(xs)
                rebuilt = [next(it) if isinstance(v, torch.Tensor) else v for v in flat_vals]
                a, kw = treespec.unflatten(rebuilt)
                return target(*a, **kw)

            gm = make_fx(_fn, decomposition_table=self.decomp_table, tracing_mode="real")(*dummies)
            _clean_micro_gm(gm)

        _lru_put(self.decomp_op_cache, key, gm, 1024)
        return gm, tensor_vals, False

    def get_view_op_micro_gm(
        self,
        target,
        tensor_val: torch.Tensor,
        other_args: tuple,
        raw_kwargs: dict,
        tgt_spec: DTensorSpec,
        fake_mode,
    ) -> tuple[torch.fx.GraphModule, bool]:
        key = (
            target,
            _tensor_sig(tensor_val),
            _freeze_arg_key(other_args),
            _freeze_arg_key(raw_kwargs),
            _spec_key(tgt_spec, tgt_spec.shard_order),
        )
        cached = self.view_op_cache.get(key)
        if cached is not None:
            return cached, True

        mesh = tgt_spec.mesh
        placements = tgt_spec.placements
        shard_order = tgt_spec.shard_order
        with fake_mode:
            d = torch.empty_strided(
                tuple(int(s) for s in tensor_val.shape),
                tuple(int(s) for s in tensor_val.stride()),
                dtype=tensor_val.dtype,
                device=tensor_val.device,
            )
            if tensor_val.requires_grad:
                d.requires_grad_(True)

            def _fn(x):
                dt = DTensor.from_local(x.contiguous(), mesh, placements)
                dt._spec.shard_order = shard_order
                out = target(dt, *other_args, **raw_kwargs)
                return tree_map_only(DTensor, lambda z: z.to_local(), out)

            gm = make_fx(_fn, decomposition_table=self.decomp_table, tracing_mode="real")(d)
            _clean_micro_gm(gm)

        _lru_put(self.view_op_cache, key, gm, 1024)
        return gm, False


def reconfig_apply_placement_common(
    ap,
    sharding_placement: dict,
    engine: ReconfigurableGraphEngine,
    run_patterns: bool = True,
    run_cse: bool = True,
):
    """Drop-in replacement for `_apply_placement_common` using single-pass slot instantiation."""
    from autoparallel.api import _suppress_wait_tensor_side_effect

    t0 = time.perf_counter()
    ap._assert_entered()
    gm = ap.gm
    if _has_symbolic_shapes(gm):
        return ap._orig_apply_placement_common(sharding_placement)

    finalize_deferred_local_maps(gm, sharding_placement, ap.mesh)

    with unset_fake_temporarily():
        mesh = ap.mesh
        if mesh.ndim != 1:
            mesh._flatten()

    t_prep0 = time.perf_counter()
    stats = {
        "total_call_nodes": 0,
        "direct_copied_nodes": 0,
        "dtype_cast_nodes": 0,
        "decomp_hits": 0,
        "decomp_misses": 0,
        "view_hits": 0,
        "view_misses": 0,
        "edge_slots_total": 0,
        "edge_slots_noop": 0,
        "edge_slots_active": 0,
        "collective_hits": 0,
        "collective_misses": 0,
        "run_patterns": run_patterns,
        "run_cse": run_cse,
    }

    with ap.fake_mode:
        param_placement_order = compute_optimal_placement_order_for_parameters(gm, sharding_placement)
        physical_placements = _build_physical_placements(sharding_placement, param_placement_order)

        with _mark_rank_symbols_ignorable():
            local_args = _make_local_args(gm, physical_placements)
            t_prep1 = time.perf_counter()

            parallel_graph = torch.fx.Graph()
            parallel_graph._loki_root = gm
            parallel_graph._loki_attrs = {}
            env_node: dict[torch.fx.Node, Any] = {}
            env_val: dict[torch.fx.Node, Any] = {}

            phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
            assert len(phs) == len(local_args)
            for orig_ph, larg in zip(phs, local_args):
                new_ph = parallel_graph.placeholder(orig_ph.name)
                new_ph.target = orig_ph.target
                new_ph.meta = orig_ph.meta.copy()
                new_ph.meta["val"] = larg
                env_node[orig_ph] = new_ph
                env_val[orig_ph] = larg

            t_loop0 = time.perf_counter()
            decomp_table = engine.decomp_table

            def _emit_redistribute(arg_node, arg_val, curr_spec, tgt_spec, consumer_node, producer_node):
                stats["edge_slots_total"] += 1
                curr_so, tgt_so = _resolve_edge_shard_orders(
                    consumer_node, producer_node, curr_spec, tgt_spec, param_placement_order
                )
                if curr_spec.placements == tgt_spec.placements and curr_so == tgt_so:
                    stats["edge_slots_noop"] += 1
                    return arg_node, arg_val

                stats["edge_slots_active"] += 1
                micro_gm, hit = engine.get_collective_micro_gm(
                    arg_val, curr_spec, curr_so, tgt_spec, tgt_so, ap.fake_mode
                )
                if hit:
                    stats["collective_hits"] += 1
                else:
                    stats["collective_misses"] += 1
                out_node = _splice_micro_gm(micro_gm, [arg_node], parallel_graph, consumer_node, ap.fake_mode)
                return out_node, out_node.meta["val"]

            with use_min_cost_redistribution_plan():
                for node in gm.graph.nodes:
                    if node.op == "placeholder":
                        continue
                    if node.op == "output":
                        mapped_out = tree_map(
                            lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x,
                            node.args[0],
                        )
                        out_n = parallel_graph.output(mapped_out)
                        out_n.meta = node.meta.copy()
                        continue

                    if node.op == "get_attr":
                        new_n = parallel_graph.get_attr(node.target)
                        new_n.meta = node.meta.copy()
                        env_node[node] = new_n
                        env_val[node] = node.meta.get("val")
                        continue

                    assert node.op == "call_function", f"Unsupported op: {node.op}"
                    stats["total_call_nodes"] += 1
                    target = node.target

                    if node not in sharding_placement:
                        mapped_args = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, node.args)
                        mapped_kwargs = tree_map(lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)
                        val_args = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, node.args)
                        val_kwargs = tree_map(lambda x: env_val[x] if isinstance(x, torch.fx.Node) else x, node.kwargs)
                        out_v = target(*val_args, **val_kwargs)
                        new_n = parallel_graph.call_function(target, mapped_args, mapped_kwargs)
                        new_n.meta = node.meta.copy()
                        new_n.meta["val"] = out_v
                        env_node[node] = new_n
                        env_val[node] = out_v
                        stats["direct_copied_nodes"] += 1
                        continue

                    if target == operator.getitem:
                        src_tuple_node = node.args[0]
                        idx = node.args[1]
                        mapped_tuple = env_node[src_tuple_node]
                        if isinstance(mapped_tuple, (tuple, list)):
                            raw_elem_node = mapped_tuple[idx]
                            raw_elem_val = env_val[src_tuple_node][idx]
                        else:
                            raw_elem_node = parallel_graph.call_function(operator.getitem, (mapped_tuple, idx))
                            raw_elem_val = env_val[src_tuple_node][idx]
                            raw_elem_node.meta = node.meta.copy()
                            raw_elem_node.meta["val"] = raw_elem_val

                        if isinstance(raw_elem_val, torch.Tensor):
                            inp_nodes = [
                                x for x in all_input_nodes(node) if x in sharding_placement
                            ]
                            curr_spec = sharding_placement[inp_nodes[0]].output_specs[idx]
                            tgt_spec = sharding_placement[node].input_specs[0]
                            if curr_spec is not None and tgt_spec is not None:
                                final_node, final_val = _emit_redistribute(
                                    raw_elem_node,
                                    raw_elem_val,
                                    curr_spec,
                                    tgt_spec,
                                    node,
                                    inp_nodes[0],
                                )
                            else:
                                final_node, final_val = raw_elem_node, raw_elem_val
                        else:
                            final_node, final_val = raw_elem_node, raw_elem_val

                        env_node[node] = final_node
                        env_val[node] = final_val
                        stats["direct_copied_nodes"] += 1
                        continue

                    # General call_function in sharding_placement
                    inp_nodes_all = [x for x in all_input_nodes(node) if x in sharding_placement]
                    curr_specs = [sharding_placement[n].output_specs for n in inp_nodes_all]
                    tgt_specs = [sharding_placement[node].input_specs[c] for c in range(len(inp_nodes_all))]

                    flat_raw, treespec = tree_flatten(node.args)
                    flat_tensor_items = [x for x in flat_raw if isinstance(x, torch.fx.Node) and isinstance(env_val[x], torch.Tensor)]
                    if len(flat_tensor_items) < len(curr_specs):
                        f_nodes, f_curr, f_tgt = [], [], []
                        for n, cs, ts in zip(inp_nodes_all, curr_specs, tgt_specs):
                            if ts is not None:
                                f_nodes.append(n)
                                f_curr.append(cs)
                                f_tgt.append(ts)
                        inp_nodes_all, curr_specs, tgt_specs = f_nodes, f_curr, f_tgt

                    assert len(flat_tensor_items) == len(curr_specs) == len(tgt_specs), (
                        f"Spec mismatch on {node.name}: {len(flat_tensor_items)} vs {len(curr_specs)} vs {len(tgt_specs)}"
                    )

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

                    # Factory shape localization
                    if target in TENSOR_FACTORY_OPS and target != torch.ops.aten.scalar_tensor.default:
                        spec_out = sharding_placement[node].output_specs
                        loc_shape = tuple(_localize_shape_arg(node, val_args[0], spec_out))
                        fx_args[0] = loc_shape
                        val_args[0] = loc_shape

                    # Case 1: Static _VIEW_OPS via DTensor micro-template (mirrors ApplyShardingInterpreter)
                    if target in _VIEW_OPS and last_tgt_spec is not None:
                        micro_gm, hit = engine.get_view_op_micro_gm(
                            target, val_args[0], tuple(val_args[1:]), val_kwargs, last_tgt_spec, ap.fake_mode
                        )
                        if hit:
                            stats["view_hits"] += 1
                        else:
                            stats["view_misses"] += 1
                        out_node = _splice_micro_gm(micro_gm, [fx_args[0]], parallel_graph, node, ap.fake_mode)
                        env_node[node] = out_node
                        env_val[node] = out_node.meta["val"]
                        continue

                    # Case 2: autoparallel.dtype_cast -> aten._to_copy
                    if target == torch.ops.autoparallel.dtype_cast.default:
                        dtype = val_args[1]
                        out_v = val_args[0].to(dtype)
                        new_n = parallel_graph.call_function(
                            torch.ops.aten._to_copy.default,
                            (fx_args[0],),
                            {"dtype": dtype},
                        )
                        new_n.meta = node.meta.copy()
                        new_n.meta["val"] = out_v
                        env_node[node] = new_n
                        env_val[node] = out_v
                        stats["dtype_cast_nodes"] += 1
                        continue

                    # Case 3: Ops in decomp_table -> micro-template splice
                    if target in decomp_table:
                        micro_gm, t_vals, hit = engine.get_decomp_op_micro_gm(
                            target, tuple(val_args), val_kwargs, ap.fake_mode
                        )
                        if hit:
                            stats["decomp_hits"] += 1
                        else:
                            stats["decomp_misses"] += 1
                        flat_fx_all = tree_flatten((tuple(fx_args), fx_kwargs))[0]
                        flat_val_all = tree_flatten((tuple(val_args), val_kwargs))[0]
                        t_fx_nodes = [
                            fn for fn, fv in zip(flat_fx_all, flat_val_all) if isinstance(fv, torch.Tensor)
                        ]
                        out_res = _splice_micro_gm(micro_gm, t_fx_nodes, parallel_graph, node, ap.fake_mode)
                        env_node[node] = out_res
                        env_val[node] = (
                            out_res.meta["val"]
                            if isinstance(out_res, torch.fx.Node)
                            else tree_map(lambda z: z.meta["val"] if isinstance(z, torch.fx.Node) else z, out_res)
                        )
                        continue

                    # Case 4: Core aten op -> direct node copy + FakeTensor shape prop (0 make_fx!)
                    out_v = target(*val_args, **val_kwargs)
                    new_n = parallel_graph.call_function(target, tuple(fx_args), fx_kwargs)
                    new_n.meta = node.meta.copy()
                    new_n.meta["val"] = out_v
                    env_node[node] = new_n
                    env_val[node] = out_v
                    stats["direct_copied_nodes"] += 1

            t_loop1 = time.perf_counter()

            # Build GraphModule & run post-lowering passes matching api.py
            parallel_graph.eliminate_dead_code()
            parallel_gm = torch.fx.GraphModule(gm, parallel_graph)
            _copy_descriptors_and_rename_placeholders(gm, parallel_gm)
            t_post_copy = time.perf_counter()

            if run_cse and torch._functorch.config.cse:
                from torch._functorch.partitioners import fx_graph_cse

                parallel_gm.graph = fx_graph_cse(parallel_gm.graph)
            t_cse = time.perf_counter()

            g = parallel_gm.graph
            g.eliminate_dead_code()
            remove_noop_ops(g)
            remove_assert_ops(g)
            g.eliminate_dead_code()
            t_clean_basic = time.perf_counter()

            if run_patterns:
                from torch._inductor.fx_passes.joint_graph import patterns

                maybe_count = patterns.apply(g)
                if maybe_count:
                    stable_topological_sort(g)
                    g.eliminate_dead_code()
            t_patterns = time.perf_counter()

            canonicalize_fallback_split_to_slice(parallel_gm)
            view_to_reshape(parallel_gm)
            for n in g.nodes:
                if n.op == "call_function" and n.target == torch.ops.aten.index_put_.default:
                    base = n.args[0]
                    if isinstance(base, torch.fx.Node) and base.op != "placeholder" and len(base.users) == 1:
                        n.target = torch.ops.aten.index_put.default
            t_post_clean = time.perf_counter()

            sharded_param_dict, sharded_buffer_dict = _shard_params_and_buffers(
                gm,
                physical_placements,
                ap.joint_with_descriptors.params_spec,
                ap.joint_with_descriptors.buffers_spec,
            )
            t_shard = time.perf_counter()

    ap.parallel_gm = parallel_gm
    update_joint_with_descriptors(ap.joint_with_descriptors, parallel_gm)
    fix_scatter_on_aliased_inputs(parallel_gm.graph)
    ap.stack.enter_context(_suppress_wait_tensor_side_effect())
    t_end = time.perf_counter()

    ap._loki_reconfig_stats = {
        "prep_s": t_prep1 - t_prep0,
        "slot_instantiate_s": t_loop1 - t_loop0,
        "desc_rename_s": t_post_copy - t_loop1,
        "cse_s": t_cse - t_post_copy,
        "clean_basic_s": t_clean_basic - t_cse,
        "patterns_apply_s": t_patterns - t_clean_basic,
        "view_and_index_s": t_post_clean - t_patterns,
        "shard_params_s": t_shard - t_post_clean,
        "update_desc_s": t_end - t_shard,
        "apply_common_total_s": t_end - t0,
        "collective_cache_size": len(engine.collective_cache),
        "decomp_cache_size": len(engine.decomp_op_cache),
        "view_cache_size": len(engine.view_op_cache),
        **stats,
    }
    return sharded_param_dict, sharded_buffer_dict
