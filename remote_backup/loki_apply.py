"""Sepia Templated Block Lowering for AutoParallel T_apply."""
import operator
import re
import time
from collections import Counter
from typing import Any

import torch
import torch.fx.traceback as fx_traceback
from torch._inductor.fx_passes.joint_graph import patterns
from torch._inductor.fx_passes.post_grad import (
    remove_assert_ops,
    remove_noop_ops,
    view_to_reshape,
)
from torch._inductor.pattern_matcher import stable_topological_sort
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._op_schema import OpSpec
from torch.distributed.tensor._redistribute import use_min_cost_redistribution_plan
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_map

from autoparallel.apply_sharding import (
    ApplyShardingInterpreter,
    _build_physical_placements,
    _get_inductor_decomp_table,
    _has_symbolic_shapes,
    _make_local_args,
    _mark_rank_symbols_ignorable,
    _shard_params_and_buffers,
)
from autoparallel.export_json import _extract_module_path, _get_phase
from autoparallel.graph_passes.graph_utils import (
    fix_scatter_on_aliased_inputs,
    functionalize_fresh_index_put_mutations,
)
from autoparallel.shardings.ordered_sharding import (
    compute_optimal_placement_order_for_parameters,
)

_INDEXED_BLOCK_RE = re.compile(r"^(.*?\.[A-Za-z_]\w*)\.(\d+)(?:\.|$)")


def _block_tag(node: torch.fx.Node):
    path = _extract_module_path(node) or ""
    m = _INDEXED_BLOCK_RE.match(path)
    if not m:
        return None
    return (_get_phase(node), m.group(1), int(m.group(2)))


def _fast_cleanup_graph_no_recompile(gm: torch.fx.GraphModule, aggressive: bool = False) -> None:
    """Identical graph passes to cleanup_graph, avoiding hundreds of throwaway gm.recompile() calls."""
    g = gm.graph
    g.eliminate_dead_code()
    remove_noop_ops(g)
    remove_assert_ops(g)
    g.eliminate_dead_code()
    if aggressive:
        # Pass Graph (not GraphModule) to patterns.apply so Inductor does not call gm.recompile() per match!
        maybe_count = patterns.apply(g)
        if maybe_count:
            stable_topological_sort(g)
            g.eliminate_dead_code()


def _fast_lower_sub_gm(sub_gm, sub_sharding, sub_local_args, sub_order):
    """Two-pass make_fx + aggressive cleanup without intermediate Python codegen recompilations."""
    decomp_table = _get_inductor_decomp_table()
    interp = ApplyShardingInterpreter(
        sub_gm,
        sub_sharding,
        param_placement_order=sub_order,
        dynamic=False,
    )
    with fx_traceback.preserve_node_meta():
        gm0 = make_fx(interp.run, tracing_mode="real")(*sub_local_args)
    _fast_cleanup_graph_no_recompile(gm0, aggressive=False)

    interp2 = torch.fx.Interpreter(gm0)
    with fx_traceback.preserve_node_meta():
        gm1 = make_fx(
            interp2.run,
            decomposition_table=decomp_table,
            tracing_mode="real",
        )(*sub_local_args)
    _fast_cleanup_graph_no_recompile(gm1, aggressive=True)
    view_to_reshape(gm1)
    # Inline functionalize_fresh_index_put_mutations without recompile
    for node in gm1.graph.nodes:
        if node.op == "call_function" and node.target == torch.ops.aten.index_put_.default:
            base = node.args[0]
            if isinstance(base, torch.fx.Node) and base.op != "placeholder" and len(base.users) == 1:
                node.target = torch.ops.aten.index_put.default
    fix_scatter_on_aliased_inputs(gm1.graph)

    missing_val = any(
        n.op == "call_function" and "val" not in n.meta
        for n in gm1.graph.nodes
    )
    if missing_val:
        class _FillMeta(torch.fx.Interpreter):
            def run_node(self, n):
                res = super().run_node(n)
                if "val" not in n.meta:
                    n.meta["val"] = res
                return res
        _FillMeta(gm1).run(*sub_local_args)
    return gm1


def _spec_sig(spec):
    if spec is None:
        return None
    if isinstance(spec, DTensorSpec):
        tm = spec.tensor_meta
        tm_sig = (tuple(tm.shape), tuple(tm.stride), tm.dtype) if tm is not None else None
        return ("DT", tuple(repr(p) for p in spec.placements), spec.shard_order, tm_sig)
    if isinstance(spec, (tuple, list)):
        return ("SEQ", tuple(_spec_sig(x) for x in spec))
    return ("OTHER", str(spec))


def _op_spec_sig(op_spec: OpSpec | None):
    if op_spec is None:
        return None
    return (_spec_sig(op_spec.output_specs), _spec_sig(op_spec.input_specs))


def _val_sig(val):
    if isinstance(val, torch.Tensor):
        return ("T", tuple(int(s) for s in val.shape), tuple(int(s) for s in val.stride()), val.dtype, val.requires_grad)
    if isinstance(val, (tuple, list)):
        return (type(val).__name__, tuple(_val_sig(x) for x in val))
    return ("V", type(val).__name__, val)


def _clone_fake_val(val, fake_mode, storage_memo: dict):
    """Clone FakeTensor preserving intra-block storage aliasing while isolating inter-block storage."""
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


def _rewrite_module_stack(nn_stack: dict, prefix: str, src_idx: int, dst_idx: int) -> dict:
    if not isinstance(nn_stack, dict) or src_idx == dst_idx:
        return nn_stack
    old_tok = f"{prefix}.{src_idx}"
    new_tok = f"{prefix}.{dst_idx}"
    # Also handle L['self'].model.layers[src_idx] style keys in Dynamo nn_module_stack
    leaf_name = prefix.split(".")[-1]
    old_br = f"{leaf_name}[{src_idx}]"
    new_br = f"{leaf_name}[{dst_idx}]"
    new_stack = {}
    for k, v in nn_stack.items():
        nk = k.replace(old_tok, new_tok).replace(old_br, new_br) if isinstance(k, str) else k
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):
            nv = (v[0].replace(old_tok, new_tok).replace(old_br, new_br), v[1])
        else:
            nv = v
        new_stack[nk] = nv
    return new_stack


def _segment_call_nodes(gm: torch.fx.GraphModule, min_block_len: int = 20):
    call_nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
    raw_runs = []
    for n in call_nodes:
        tag = _block_tag(n)
        if not raw_runs or raw_runs[-1][0] != tag:
            raw_runs.append([tag, [n]])
        else:
            raw_runs[-1][1].append(n)

    shape_counts = Counter()
    run_structural_key = []
    for tag, nodes in raw_runs:
        if tag is not None and len(nodes) >= min_block_len:
            sk = (tag[0], tag[1], len(nodes), tuple(n.target for n in nodes))
            shape_counts[sk] += 1
            run_structural_key.append(sk)
        else:
            run_structural_key.append(None)

    segments = []
    for (tag, nodes), sk in zip(raw_runs, run_structural_key):
        is_repeatable = sk is not None and shape_counts[sk] >= 2
        if is_repeatable:
            segments.append(("block", tag, nodes))
        else:
            if segments and segments[-1][0] == "trunk":
                segments[-1][2].extend(nodes)
            else:
                segments.append(("trunk", None, list(nodes)))
    return segments


def _analyze_segment_io(seg_nodes: list[torch.fx.Node]):
    seg_set = set(seg_nodes)
    node_to_rel = {n: i for i, n in enumerate(seg_nodes)}
    ext_inputs = []
    ext_in_map = {}

    def visit_arg(x):
        if isinstance(x, torch.fx.Node) and x not in seg_set:
            if x not in ext_in_map:
                ext_in_map[x] = len(ext_inputs)
                ext_inputs.append(x)

    for n in seg_nodes:
        tree_map(visit_arg, (n.args, n.kwargs))

    ext_outputs = [n for n in seg_nodes if any(u not in seg_set for u in n.users)]
    out_rel_idxs = tuple(node_to_rel[n] for n in ext_outputs)
    return ext_inputs, ext_in_map, ext_outputs, node_to_rel, out_rel_idxs


def _compute_block_lowering_sig(
    seg_nodes,
    ext_inputs,
    ext_in_map,
    node_to_rel,
    out_rel_idxs,
    env_val,
    sharding_placement,
    param_placement_order,
):
    ext_sigs = []
    for e in ext_inputs:
        v = env_val[e]
        if not isinstance(v, FakeTensor):
            return None
        if e not in sharding_placement:
            return None
        ospec = sharding_placement[e].output_specs
        if not isinstance(ospec, DTensorSpec):
            return None
        ext_sigs.append((_spec_sig(ospec), _val_sig(v)))

    def norm_arg(x):
        if isinstance(x, torch.fx.Node):
            if x in node_to_rel:
                return ("INT", node_to_rel[x])
            return ("EXT", ext_in_map[x])
        if isinstance(x, tuple):
            return ("TUP", tuple(norm_arg(a) for a in x))
        if isinstance(x, list):
            return ("LST", tuple(norm_arg(a) for a in x))
        if isinstance(x, dict):
            return ("DCT", tuple((k, norm_arg(v)) for k, v in sorted(x.items())))
        return ("LIT", type(x).__name__, x)

    int_sigs = []
    for n in seg_nodes:
        int_sigs.append((
            n.target,
            norm_arg(n.args),
            norm_arg(n.kwargs),
            _op_spec_sig(sharding_placement.get(n)),
            param_placement_order.get(n),
        ))

    return (tuple(ext_sigs), tuple(int_sigs), out_rel_idxs)


def _lower_segment_to_template(
    seg_nodes,
    ext_inputs,
    ext_outputs,
    env_val,
    sharding_placement,
    param_placement_order,
):
    sub_graph = torch.fx.Graph()
    sub_sharding = {}
    sub_order = {}
    orig_to_sub = {}
    sub_local_args = []

    for idx, e in enumerate(ext_inputs):
        v = env_val[e]
        if isinstance(v, torch.Tensor):
            ph = sub_graph.placeholder(f"ext_in_{idx}")
            ph.meta = e.meta.copy()
            orig_to_sub[e] = ph
            sub_local_args.append(v)
            if e in sharding_placement:
                e_spec = sharding_placement[e]
                sub_sharding[ph] = OpSpec(
                    output_specs=e_spec.output_specs,
                    input_specs=e_spec.input_specs,
                    redistribute_cost=None,
                )
        else:
            orig_to_sub[e] = v

    for rel_i, n in enumerate(seg_nodes):
        cn = sub_graph.node_copy(n, lambda x: orig_to_sub[x])
        cn.meta = n.meta.copy()
        cust = dict(n.meta.get("custom", {}))
        cust["_sepia_rel_idx"] = rel_i
        cn.meta["custom"] = cust
        orig_to_sub[n] = cn
        if n in sharding_placement:
            sub_sharding[cn] = sharding_placement[n]
        if n in param_placement_order:
            sub_order[cn] = param_placement_order[n]

    raw_outs = [orig_to_sub[o] for o in ext_outputs]
    sub_graph.output(tuple(raw_outs))
    sub_gm = torch.fx.GraphModule(torch.nn.Module(), sub_graph)
    return _fast_lower_sub_gm(sub_gm, sub_sharding, sub_local_args, sub_order)


def _splice_template(
    lowered_gm: torch.fx.GraphModule,
    seg_nodes: list[torch.fx.Node],
    ext_inputs: list[torch.fx.Node],
    ext_outputs: list[torch.fx.Node],
    target_graph: torch.fx.Graph,
    env_node: dict[torch.fx.Node, Any],
    env_val: dict[torch.fx.Node, Any],
    fake_mode,
    clone_vals: bool,
    src_tag=None,
    dst_tag=None,
):
    tmpl_to_target = {}
    tensor_ext_inputs = [e for e in ext_inputs if isinstance(env_val[e], torch.Tensor)]
    phs = [n for n in lowered_gm.graph.nodes if n.op == "placeholder"]
    assert len(phs) == len(tensor_ext_inputs), f"Placeholder count {len(phs)} != {len(tensor_ext_inputs)}"
    for ph, ext_e in zip(phs, tensor_ext_inputs):
        tmpl_to_target[ph] = env_node[ext_e]

    storage_memo = {}
    for ln in lowered_gm.graph.nodes:
        if ln.op == "placeholder":
            continue
        if ln.op == "output":
            out_tuple = ln.args[0]
            assert len(out_tuple) == len(ext_outputs)
            for out_item, orig_out in zip(out_tuple, ext_outputs):
                mapped = tree_map(
                    lambda x: tmpl_to_target[x] if isinstance(x, torch.fx.Node) else x,
                    out_item,
                )
                env_node[orig_out] = mapped
                if isinstance(mapped, torch.fx.Node):
                    env_val[orig_out] = mapped.meta["val"]
                else:
                    env_val[orig_out] = tree_map(
                        lambda x: x.meta["val"] if isinstance(x, torch.fx.Node) else x,
                        mapped,
                    )
            continue

        new_n = target_graph.node_copy(ln, lambda x: tmpl_to_target[x])
        if ln.op == "get_attr":
            obj=lowered_gm
            for part in ln.target.split("."):
                obj=getattr(obj,part)
            names=target_graph._loki_attrs
            if id(obj) not in names:
                attr=f"_loki_bound_{len(names)}"
                setattr(target_graph._loki_root,attr,obj)
                names[id(obj)]=attr
            new_n.target=names[id(obj)]
        meta = ln.meta.copy()
        cust = dict(meta.get("custom", {})) if "custom" in meta else {}
        rel_idx = cust.pop("_sepia_rel_idx", None)
        if cust:
            meta["custom"] = cust
        else:
            meta.pop("custom", None)

        if rel_idx is not None and 0 <= rel_idx < len(seg_nodes):
            src_meta = seg_nodes[rel_idx].meta
            for k in ("nn_module_stack", "stack_trace", "seq_nr", "partitioner_tag", "source_fn_stack"):
                if k in src_meta:
                    meta[k] = src_meta[k]
        elif src_tag is not None and dst_tag is not None and src_tag != dst_tag and "nn_module_stack" in meta:
            meta["nn_module_stack"] = _rewrite_module_stack(
                meta["nn_module_stack"], src_tag[1], src_tag[2], dst_tag[2]
            )

        if clone_vals and "val" in meta:
            meta["val"] = _clone_fake_val(meta["val"], fake_mode, storage_memo)
        new_n.meta = meta
        tmpl_to_target[ln] = new_n


def templated_apply_placement_common(ap, sharding_placement):
    """Drop-in replacement for AutoParallel._apply_placement_common using Templated Block Lowering."""
    from autoparallel.api import _suppress_wait_tensor_side_effect
    from autoparallel.graph_passes.graph_utils import update_joint_with_descriptors
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    t0 = time.perf_counter()
    ap._assert_entered()
    gm = ap.gm
    dynamic = _has_symbolic_shapes(gm)
    if dynamic:
        return ap._orig_apply_placement_common(sharding_placement)

    with unset_fake_temporarily():
        mesh = ap.mesh
        if mesh.ndim != 1:
            mesh._flatten()

    t_prep0 = time.perf_counter()
    with ap.fake_mode:
        param_placement_order = compute_optimal_placement_order_for_parameters(
            gm, sharding_placement
        )
        physical_placements = _build_physical_placements(
            sharding_placement, param_placement_order
        )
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

            segments = _segment_call_nodes(gm, min_block_len=20)
            template_cache: dict[Any, tuple[torch.fx.GraphModule, Any]] = {}
            stats = {
                "total_segments": len(segments),
                "template_misses": 0,
                "template_hits": 0,
                "trunk_segments": 0,
                "templated_nodes": 0,
                "trunk_nodes": 0,
            }

            with use_min_cost_redistribution_plan():
                for kind, tag, seg_nodes in segments:
                    ext_inputs, ext_in_map, ext_outputs, node_to_rel, out_rel_idxs = _analyze_segment_io(seg_nodes)
                    sig = None
                    if kind == "block":
                        sig = _compute_block_lowering_sig(
                            seg_nodes,
                            ext_inputs,
                            ext_in_map,
                            node_to_rel,
                            out_rel_idxs,
                            env_val,
                            sharding_placement,
                            param_placement_order,
                        )

                    if sig is not None and sig in template_cache:
                        stats["template_hits"] += 1
                        stats["templated_nodes"] += len(seg_nodes)
                        tmpl_gm, tmpl_tag = template_cache[sig]
                        _splice_template(
                            tmpl_gm,
                            seg_nodes,
                            ext_inputs,
                            ext_outputs,
                            parallel_graph,
                            env_node,
                            env_val,
                            ap.fake_mode,
                            clone_vals=True,
                            src_tag=tmpl_tag,
                            dst_tag=tag,
                        )
                    elif sig is not None:
                        stats["template_misses"] += 1
                        stats["templated_nodes"] += len(seg_nodes)
                        lowered_tmpl = _lower_segment_to_template(
                            seg_nodes,
                            ext_inputs,
                            ext_outputs,
                            env_val,
                            sharding_placement,
                            param_placement_order,
                        )
                        template_cache[sig] = (lowered_tmpl, tag)
                        _splice_template(
                            lowered_tmpl,
                            seg_nodes,
                            ext_inputs,
                            ext_outputs,
                            parallel_graph,
                            env_node,
                            env_val,
                            ap.fake_mode,
                            clone_vals=False,
                            src_tag=tag,
                            dst_tag=tag,
                        )
                    else:
                        stats["trunk_segments"] += 1
                        stats["trunk_nodes"] += len(seg_nodes)
                        lowered_trunk = _lower_segment_to_template(
                            seg_nodes,
                            ext_inputs,
                            ext_outputs,
                            env_val,
                            sharding_placement,
                            param_placement_order,
                        )
                        _splice_template(
                            lowered_trunk,
                            seg_nodes,
                            ext_inputs,
                            ext_outputs,
                            parallel_graph,
                            env_node,
                            env_val,
                            ap.fake_mode,
                            clone_vals=False,
                        )

            orig_out = next(n for n in gm.graph.nodes if n.op == "output")
            mapped_out_args = tree_map(
                lambda x: env_node[x] if isinstance(x, torch.fx.Node) else x,
                orig_out.args[0],
            )
            out_node = parallel_graph.output(mapped_out_args)
            out_node.meta = orig_out.meta.copy()

            t_lower_done = time.perf_counter()

            parallel_graph.eliminate_dead_code()
            parallel_gm = torch.fx.GraphModule(gm, parallel_graph)

            sharded_param_dict, sharded_buffer_dict = _shard_params_and_buffers(
                gm,
                physical_placements,
                ap.joint_with_descriptors.params_spec,
                ap.joint_with_descriptors.buffers_spec,
            )
            t_post_shard = time.perf_counter()

    ap.parallel_gm = parallel_gm
    update_joint_with_descriptors(ap.joint_with_descriptors, parallel_gm)
    fix_scatter_on_aliased_inputs(parallel_gm.graph)
    ap.stack.enter_context(_suppress_wait_tensor_side_effect())
    t_end = time.perf_counter()

    ap._sepia_apply_stats = {
        "prep_s": t_prep1 - t_prep0,
        "templated_lower_and_cleanup_s": t_lower_done - t_prep1,
        "finalize_dce_shard_params_s": t_post_shard - t_lower_done,
        "update_descriptors_s": t_end - t_post_shard,
        "apply_common_total_s": t_end - t0,
        **stats,
    }
    return sharded_param_dict, sharded_buffer_dict


import contextlib
from torch.fx.graph import PythonCode


@contextlib.contextmanager
def skip_redundant_gm_recompile():
    """Skip GraphModule.recompile() Python codegen when execution uses torch.fx.Interpreter.

    AutoParallel's default compiler `_boxed_nop_preserve_node_meta` executes graphs via
    `torch.fx.Interpreter(fx_g).boxed_run(args)` directly over `fx_g.graph.nodes`, never
    calling the generated `fx_g.forward()` string. Avoiding ~9 redundant 20k-line Python
    codegens inside `aot_compile_joint_with_descriptors` cuts partitioning overhead cleanly
    with zero graph or numerical change.
    """
    orig_recompile = torch.fx.GraphModule.recompile
    dummy = PythonCode("", {}, {})

    def _fast_noop_recompile(self):
        return dummy

    torch.fx.GraphModule.recompile = _fast_noop_recompile
    try:
        yield
    finally:
        torch.fx.GraphModule.recompile = orig_recompile

