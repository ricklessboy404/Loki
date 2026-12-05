"""Sepia Trace & Strategy Skeleton Reuse (T_trace compression)."""
import copy
import time
from collections import defaultdict
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed._tensor.placement_types import TensorMeta
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor._op_schema import OpSpec, OpStrategy
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten

from autoparallel.api import JointGraphResult, _add_alias, _replace_view_mm_view_with_einsum
from autoparallel.graph_passes.graph_clustering import get_identical_regions
from autoparallel.graph_passes.graph_utils import cleanup_graph
from autoparallel.input_validation import ForwardInputs
from autoparallel.optimize_sharding import (
    ShardingOptimizer,
    _produces_tensor,
    _skip_enumeration_redistribute_cost,
    concretize_gm,
)
from autoparallel.shardings.placement_options import get_placement_options_for_node
from autoparallel.shardings.propagation_rules import _create_all_options


def _make_tensor_meta(t: torch.Tensor) -> TensorMeta:
    return TensorMeta(t.shape, t.stride(), t.dtype)


def _extract_tensor_metas_from_val(val):
    if isinstance(val, torch.Tensor):
        return _make_tensor_meta(val)
    if isinstance(val, (tuple, list)):
        return type(val)(_make_tensor_meta(x) if isinstance(x, torch.Tensor) else None for x in val)
    return None


def _extract_input_tensor_metas(node: torch.fx.Node) -> tuple[TensorMeta, ...]:
    flat_args = tree_flatten(node.args)[0]
    metas = []
    for x in flat_args:
        if isinstance(x, torch.fx.Node):
            v = x.meta.get("val")
            if isinstance(v, torch.Tensor):
                metas.append(_make_tensor_meta(v))
            elif isinstance(v, (tuple, list)):
                # e.g. operator.getitem(tuple_node, idx)
                if node.target.__name__ == "getitem" and isinstance(node.args[1], int):
                    elem = v[node.args[1]]
                    if isinstance(elem, torch.Tensor):
                        metas.append(_make_tensor_meta(elem))
        elif isinstance(x, torch.Tensor):
            metas.append(_make_tensor_meta(x))
    return tuple(metas)


def _is_placement_valid_for_meta(placements, tm: TensorMeta | None, mesh_shape: tuple[int, ...]) -> bool:
    if tm is None:
        return True
    ndim = len(tm.shape)
    for msize, p in zip(mesh_shape, placements):
        if p.is_shard():
            if p.dim < 0 or p.dim >= ndim:
                return False
    return True


def _rebind_spec_meta(spec, new_tm, mesh):
    if spec is None or new_tm is None:
        return None
    if isinstance(spec, DTensorSpec):
        if not _is_placement_valid_for_meta(spec.placements, new_tm, tuple(mesh.shape)):
            return False  # Sentinel for invalid
        ns = DTensorSpec(mesh, spec.placements, tensor_meta=new_tm)
        if spec.shard_order is not None:
            ns.shard_order = spec.shard_order
        return ns
    if isinstance(spec, (tuple, list)):
        out = []
        for s, tm in zip(spec, new_tm):
            if s is None or tm is None:
                out.append(None)
            else:
                rb = _rebind_spec_meta(s, tm, mesh)
                if rb is False:
                    return False
                out.append(rb)
        return tuple(out)
    return False


class FastShapeProp(torch.fx.Interpreter):
    """Propagate concrete FakeTensors through a cached FX GraphModule."""
    def run_node(self, n):
        res = super().run_node(n)
        n.meta["val"] = res
        return res


class SepiaCompilerCache:
    """Online cross-shape and cross-mesh compiler cache for T_trace.

    Captures a symbolic joint graph template ONCE at initial cold build (no target-shape
    foreknowledge required!), then materializes concrete joint graphs for arbitrary new
    (batch, seq_len, ...) shapes in ~1.5-2.3s and rebuilds ShardingOptimizer in ~0.2-0.8s
    by reusing root strategy skeletons and structural subgraph clusters.
    """

    def __init__(self):
        self.sym_gm_template: torch.fx.GraphModule | None = None
        self.sym_joint_template: Any = None
        self.structural_clusters: list[list[list[int]]] | None = None  # indices into call/strats nodes
        # Keyed by (mesh.shape, mesh.ndim, force_grad_reduce_in_higher_precision)
        self.mesh_strategy_skeletons: dict[tuple, dict[int, OpStrategy]] = {}
        self.static_graph_node_names: list[str] | None = None

    def populate_from_symbolic_build(self, ap_sym):
        """Record symbolic joint graph template from a one-time dynamic=True cold build."""
        self.sym_gm_template = copy.deepcopy(ap_sym.gm)
        self.sym_joint_template = ap_sym.joint_with_descriptors

    def record_optimizer_skeleton(self, opt: ShardingOptimizer):
        """Cache structural cluster indices and root-node placement skeletons from a built optimizer."""
        # Cache cluster groups as integer node indices in opt.nodes
        if self.structural_clusters is None and opt.cluster_links:
            root_to_copies = defaultdict(list)
            for c_idx, r_idx in opt.cluster_links.items():
                root_to_copies[r_idx].append(c_idx)
            self.structural_clusters = dict(opt.cluster_links)

        mesh_key = (tuple(opt.mesh.shape), opt.mesh.ndim, opt.force_grad_reduce_in_higher_precision)
        if mesh_key not in self.mesh_strategy_skeletons:
            cluster_linked = set(opt.cluster_links)
            root_skeletons = {}
            for idx, node in enumerate(opt.nodes):
                if node.op == "output" or idx in cluster_linked:
                    continue
                root_skeletons[idx] = opt.strats[node]
            self.mesh_strategy_skeletons[mesh_key] = root_skeletons

    def materialize_concrete_graph_from_symbolic(self, ap_target) -> float:
        """Materialize concrete gm & joint_with_descriptors on ap_target without Dynamo/AOT tracing."""
        assert self.sym_gm_template is not None, "Symbolic template not initialized"
        t0 = time.perf_counter()

        # 1. Build concrete traced_inputs in ap_target.fake_mode
        with ap_target.fake_mode:
            raw_inputs = ap_target.input_fn()
        if isinstance(raw_inputs, ForwardInputs):
            traced_inputs = ForwardInputs(args=tuple(raw_inputs.args), kwargs=dict(raw_inputs.kwargs))
        elif isinstance(raw_inputs, tuple):
            traced_inputs = ForwardInputs(args=raw_inputs)
        else:
            traced_inputs = ForwardInputs(args=(raw_inputs,))
        ap_target._traced_inputs = traced_inputs

        # 2. Clone sym_gm_template and construct concrete placeholder FakeTensors
        gm_work = copy.deepcopy(self.sym_gm_template)
        param_fqns = list(self.sym_joint_template.params_spec)
        buffer_fqns = list(self.sym_joint_template.buffers_spec)

        flat_plain_inputs = tree_flatten((traced_inputs.args, traced_inputs.kwargs))[0]
        flat_plain_tensors = [x for x in flat_plain_inputs if isinstance(x, torch.Tensor)]

        phs = [n for n in gm_work.graph.nodes if n.op == "placeholder"]
        n_params = len(param_fqns)
        n_buffers = len(buffer_fqns)
        n_plain = len(flat_plain_tensors)

        ph_vals = []
        with ap_target.fake_mode:
            for i, ph in enumerate(phs):
                if i < n_params:
                    p = ap_target.model.get_parameter(param_fqns[i])
                    ph_vals.append(p)
                elif i < n_params + n_buffers:
                    b = ap_target.model.get_buffer(buffer_fqns[i - n_params])
                    ph_vals.append(b)
                elif i < n_params + n_buffers + n_plain:
                    ph_vals.append(flat_plain_tensors[i - n_params - n_buffers])
                else:
                    # Tangent placeholder (for scalar CrossEntropy loss, shape is ())
                    old_v = ph.meta.get("val")
                    if isinstance(old_v, torch.Tensor):
                        concrete_shape = tuple(int(s.node.hint) if isinstance(s, torch.SymInt) else int(s) for s in old_v.shape)
                        ph_vals.append(torch.empty(concrete_shape, dtype=old_v.dtype, device=old_v.device))
                    else:
                        ph_vals.append(old_v)

            # 3. Propagate concrete FakeTensors + evaluate scalar sym_size expressions!
            FastShapeProp(gm_work).run(*ph_vals)

        # 4. Inline scalar shape-computation nodes (sym_size, mul, add, floordiv) into concrete int literals
        # and eliminate dead scalar nodes so the resulting graph is 100% pure static ATen!
        for n in list(gm_work.graph.nodes):
            if n.op == "call_function" and not _produces_tensor(n.meta.get("val")):
                val = n.meta.get("val")
                if isinstance(val, (int, float, bool)):
                    n.replace_all_uses_with(val)
        gm_work.graph.eliminate_dead_code()
        # No gm_work.recompile() needed: ShardingOptimizer and ApplyShardingInterpreter walk gm_work.graph directly.

        # 5. Update lightweight cloned joint_with_descriptors wrapper
        jwd = copy.copy(self.sym_joint_template)
        jwd._aot_state = copy.copy(self.sym_joint_template._aot_state)
        jwd._aot_state.fw_metadata = copy.copy(self.sym_joint_template._aot_state.fw_metadata)
        jwd._aot_graph_capture = copy.copy(self.sym_joint_template._aot_graph_capture)
        jwd.graph_module = gm_work
        jwd._aot_graph_capture.graph_module = gm_work
        n_primals = len(self.sym_joint_template._aot_state.flat_args)
        jwd._aot_state.flat_args = list(ph_vals[:n_primals])
        jwd._aot_state.fw_metadata.traced_tangents = list(ph_vals[n_primals:])

        ap_target.gm = gm_work
        ap_target.joint_with_descriptors = jwd
        return time.perf_counter() - t0

    def fast_build_sharding_optimizer(
        self,
        gm: torch.fx.GraphModule,
        mesh,
        force_grad_reduce_in_higher_precision: bool = True,
    ) -> tuple[ShardingOptimizer, dict]:
        """Construct ShardingOptimizer reusing structural clusters and (if same mesh) strategy skeletons."""
        t0 = time.perf_counter()
        opt = ShardingOptimizer.__new__(ShardingOptimizer)
        opt.orig_gm = gm
        opt.fast_build = True
        opt.build_costs = False
        opt.build_pulp = False
        opt.prob = None

        t_c0 = time.perf_counter()
        # Skip redundant concretize_gm copy when gm is already concrete (zero SymInts)
        has_sym = False
        for n in gm.graph.nodes:
            v = n.meta.get("val")
            if isinstance(v, torch.Tensor) and any(isinstance(s, torch.SymInt) for s in v.shape):
                has_sym = True
                break
        if has_sym:
            concrete_gm, opt._orig_to_concrete, opt._concrete_to_orig = concretize_gm(gm)
        else:
            concrete_gm = gm
            identity_map = {n: n for n in gm.graph.nodes}
            opt._orig_to_concrete = identity_map
            opt._concrete_to_orig = identity_map
        opt.gm = concrete_gm
        opt.graph = concrete_gm.graph
        opt.mesh = mesh
        opt.force_grad_reduce_in_higher_precision = force_grad_reduce_in_higher_precision
        opt.strategy_seed = None
        opt.strategy_radius = None
        opt._constraint_log = []
        opt._memory_constraint = None
        opt._node_constraint_names = {}
        opt._name_counters = {}
        opt._valid_keys = None
        opt.profile = {"timings": {}}
        t_concretize = time.perf_counter() - t_c0

        # Collect strategy-bearing nodes in exact order
        strat_nodes = []
        for node in opt.graph.nodes:
            if node.op in ("placeholder", "get_attr"):
                val = node.meta.get("val")
                if isinstance(val, torch.Tensor) or node.op == "placeholder":
                    strat_nodes.append(node)
            elif node.op == "call_function":
                if _produces_tensor(node.meta.get("val")):
                    strat_nodes.append(node)
            elif node.op == "output":
                strat_nodes.append(node)

        can_reuse_clusters = (
            self.structural_clusters is not None
            and max(self.structural_clusters.keys(), default=-1) < len(strat_nodes)
        )
        cluster_links = dict(self.structural_clusters) if can_reuse_clusters else {}
        cluster_linked_set = set(cluster_links.keys())
        root_to_copies = defaultdict(list)
        for c_idx, r_idx in cluster_links.items():
            root_to_copies[r_idx].append(c_idx)

        mesh_key = (tuple(mesh.shape), mesh.ndim, force_grad_reduce_in_higher_precision)
        cached_root_skeletons = self.mesh_strategy_skeletons.get(mesh_key) if can_reuse_clusters else None

        t_s0 = time.perf_counter()
        strats = {}
        rebound_roots = 0
        enumerated_roots = 0
        copied_nodes = 0

        # Map idx -> node
        idx_to_node = strat_nodes
        node_to_idx = {n: i for i, n in enumerate(strat_nodes)}

        with _skip_enumeration_redistribute_cost(True):
            for idx, node in enumerate(strat_nodes):
                if node.op == "output":
                    strats[node] = tree_map_only(torch.fx.Node, lambda x: strats[x], node.args)
                    continue

                # If this node is a structural copy of an already-processed root node AND shares identical tensor meta,
                # clone OpStrategy directly from root!
                if idx in cluster_linked_set:
                    r_idx = cluster_links[idx]
                    r_node = idx_to_node[r_idx]
                    if r_node in strats:
                        r_val_tm = _extract_tensor_metas_from_val(r_node.meta.get("val"))
                        c_val_tm = _extract_tensor_metas_from_val(node.meta.get("val"))
                        if r_val_tm == c_val_tm:
                            # Share immutable OpSpec objects directly (build_costs=False, never mutated by solver)
                            strats[node] = OpStrategy(list(strats[r_node].strategies))
                            copied_nodes += 1
                            continue

                # Root node (or copy before root): try rebinding cached skeleton if same mesh!
                if cached_root_skeletons is not None and idx in cached_root_skeletons:
                    skel = cached_root_skeletons[idx]
                    new_out_tm = _extract_tensor_metas_from_val(node.meta.get("val"))
                    new_in_tms = _extract_input_tensor_metas(node) if node.op == "call_function" else (new_out_tm,)
                    rebound_specs = []
                    ok = True
                    for s in skel.strategies:
                        rb_out = _rebind_spec_meta(s.output_specs, new_out_tm, mesh)
                        if rb_out is False:
                            ok = False
                            break
                        if s.input_specs is None:
                            rb_in = None
                        elif len(new_in_tms) == 0 and len(s.input_specs) == 1:
                            # Factory op (0 tensor inputs, dummy input_spec == output_spec)
                            rb_in = (rb_out,)
                        elif len(new_in_tms) == len(s.input_specs):
                            rb_in_list = []
                            for ispec, itm in zip(s.input_specs, new_in_tms):
                                if ispec is None:
                                    rb_in_list.append(None)
                                else:
                                    rbi = _rebind_spec_meta(ispec, itm, mesh)
                                    if rbi is False:
                                        ok = False
                                        break
                                    rb_in_list.append(rbi)
                            if not ok:
                                break
                            rb_in = tuple(rb_in_list)
                        else:
                            ok = False
                            break
                        rebound_specs.append(OpSpec(
                            output_specs=rb_out,
                            input_specs=rb_in,
                            redistribute_cost=[list(row) for row in s.redistribute_cost] if s.redistribute_cost is not None else None,
                        ))
                    if ok:
                        strats[node] = OpStrategy(rebound_specs)
                        rebound_roots += 1
                        continue

                # Fallback / cross-mesh root enumeration via standard DTensor rule
                enumerated_roots += 1
                if node.op in ("placeholder", "get_attr"):
                    val = node.meta.get("val")
                    if isinstance(val, torch.Tensor):
                        strats[node] = _create_all_options(mesh, val.shape, tensor=val)
                    else:
                        strats[node] = _create_all_options(mesh, ())
                elif node.op == "call_function":
                    user_strats = tree_map_only(torch.fx.Node, lambda x: strats.get(x, x.meta.get("val")), node.args)
                    user_args = tree_map_only(torch.fx.Node, lambda x: x.meta.get("val"), node.args)
                    user_kwargs = tree_map_only(torch.fx.Node, lambda x: x.meta.get("val"), node.kwargs)
                    strats[node] = get_placement_options_for_node(mesh, node, user_strats, user_args, user_kwargs)

        t_strat = time.perf_counter() - t_s0
        opt.strats = strats
        opt.nodes = list(opt.strats.keys())
        opt.node_map = {node: i for i, node in enumerate(opt.nodes)}

        t_cl0 = time.perf_counter()
        if can_reuse_clusters:
            # Validate every reused cluster link has matching strategy length
            valid_links = {}
            for c_idx, r_idx in cluster_links.items():
                nc, nr = opt.nodes[c_idx], opt.nodes[r_idx]
                if len(opt.strats[nc].strategies) == len(opt.strats[nr].strategies):
                    valid_links[c_idx] = r_idx
            opt.cluster_links = valid_links
        else:
            opt.cluster_links = {}
            clusters = get_identical_regions(opt.gm.graph, opt.strats)
            opt.create_cluster_links(clusters)
        t_cluster = time.perf_counter() - t_cl0

        opt.decision_vars = opt._build_decision_vars()
        t_v0 = time.perf_counter()
        opt.validate()
        t_val = time.perf_counter() - t_v0
        t_total = time.perf_counter() - t0

        opt.profile["timings"] = {
            "concretize_s": t_concretize,
            "strategy_s": t_strat,
            "cluster_s": t_cluster,
            "validate_s": t_val,
            "init_total_s": t_total,
        }
        stats = {
            "rebound_roots": rebound_roots,
            "enumerated_roots": enumerated_roots,
            "copied_cluster_nodes": copied_nodes,
            "reused_clusters": can_reuse_clusters,
            **opt.profile["timings"],
        }
        # Also record this mesh's skeleton if new!
        self.record_optimizer_skeleton(opt)
        return opt, stats
