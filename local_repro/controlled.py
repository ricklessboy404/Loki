"""Controlled layout experiments. No heuristic selection of model layers."""
import collections
import copy
import contextlib
import hashlib
import json
import math
import operator
import re
import time
from pathlib import Path

import torch
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch._functorch._aot_autograd.fx_utils import get_param_nodes
from autoparallel.approximate_sharding import ApproximateShardingSolver
from autoparallel.export_json import _extract_module_path, _get_phase

ROOT = Path(__file__).resolve().parent


def placement_order(opt, indices, pin_old=None):
    from autoparallel.apply_sharding import _build_physical_placements
    from autoparallel.shardings.ordered_sharding import compute_optimal_placement_order_for_parameters, build_param_grad_linear_chains
    from torch._functorch._aot_autograd.fx_utils import get_param_and_grad_nodes
    concrete={opt.nodes[v]:opt.strats[opt.nodes[v]].strategies[o] for v,o in indices.items()}
    order=compute_optimal_placement_order_for_parameters(opt.gm,concrete)
    physical=_build_physical_placements(concrete,order)
    blocked=[]
    if pin_old is not None:
        _,old_physical,_=placement_order(opt,pin_old)
        pairs=list(get_param_and_grad_nodes(opt.graph).values())
        _,chains=build_param_grad_linear_chains(pairs)
        for p,g in pairs:
            if physical[p].placements!=old_physical[p].placements:
                # The present P_old has ordinary storage order. Suppress only
                # the optional order optimization for this parameter/gradient
                # pair; ordinary redistribution remains available in the graph.
                if p in order and order[p].is_target_reversed_order and p not in placement_order(opt,pin_old)[0]:
                    for source in (p,g):
                        for node in chains.get(source,[]):order.pop(node,None)
                    blocked.append(p.name)
                else:
                    raise ValueError(f'Unsupported pinned physical-order case at {p.name}; cannot claim zero migration')
        physical=_build_physical_placements(concrete,order)
        assert all(physical[p].placements==old_physical[p].placements for p,_ in pairs)
    return order,physical,blocked


@contextlib.contextmanager
def apply_storage_constraint(opt,indices,old_indices,enabled):
    if not enabled:
        yield
        return
    from autoparallel import apply_sharding
    original=apply_sharding.compute_optimal_placement_order_for_parameters
    order,_,_=placement_order(opt,indices,pin_old=old_indices)
    # The optimizer uses a concretized structural copy; apply_placement lowers
    # the original graph. Preserve node identity when transferring order policy.
    order={opt._concrete_to_orig.get(n,n):info for n,info in order.items()}
    apply_sharding.compute_optimal_placement_order_for_parameters=lambda gm,solution:order
    try:yield
    finally:apply_sharding.compute_optimal_placement_order_for_parameters=original


def spec_key(spec):
    # repr preserves _StridedShard's split_factor, unlike _pretty_print_spec.
    if isinstance(spec, DTensorSpec):
        return ['tensor', [repr(p) for p in spec.placements]]
    if isinstance(spec, (list, tuple)):
        return ['sequence', [spec_key(x) for x in spec]]
    return None


def strategy_key(s):
    return {'output': spec_key(s.output_specs), 'inputs': spec_key(s.input_specs)}


def assignment(opt, path):
    data = json.loads(Path(path).read_text())['placements']
    expected = {n.name for n in opt.strats if n.op != 'output'}
    if expected != set(data):
        raise ValueError(f'Node coverage changed: missing={expected-set(data)}, extra={set(data)-expected}')
    indices = {}
    for n in opt.strats:
        if n.op == 'output':
            continue
        matches = [i for i, s in enumerate(opt.strats[n].strategies) if strategy_key(s) == data[n.name]]
        if len(matches) != 1:
            raise ValueError(f'Exact layout match count {len(matches)} for {n.name}')
        indices[opt.node_map[n]] = matches[0]
    return indices


def save_exact(opt, engine, path):
    data = {n.name: strategy_key(opt.strats[n].strategies[engine.cur_out[opt.node_map[n]]])
            for n in opt.strats if n.op != 'output'}
    identity = [(n.name, str(n.target), [p.name for p in n.all_input_nodes]) for n in opt.nodes]
    Path(path).write_text(json.dumps({'version': 2, 'placements': data,
        'graph_identity': hashlib.sha256(json.dumps(identity).encode()).hexdigest()}, indent=2))


def set_assignment(engine, values):
    for gid, g in enumerate(engine.groups):
        ci = next((i for i, c in enumerate(g.choices) if all(values[v] == o for v, o in c.items())), None)
        if ci is None:
            raise ValueError(f'Assignment violates joint decision group {gid}: {[engine.opt.nodes[v].name for v in g.members]}')
        engine._set_group(gid, ci)


def layer_of(n):
    m = re.search(r'(?:^|\.)layers\.(\d+)(?:\.|$)', _extract_module_path(n) or '')
    return int(m.group(1)) if m else None


class FixedSolver(ApproximateShardingSolver):
    """Hard constraints on exact output-strategy indices, retaining memory accounting."""
    def __init__(self, opt, fixed=None, **kwargs):
        super().__init__(opt, candidate_limit=None, **kwargs)
        self.fixed = fixed or {}

    def _out_fully_forbidden(self, v, node, o):
        if v in self.fixed and o != self.fixed[v]:
            return True
        return super()._out_fully_forbidden(v, node, o)

    def _build_groups(self, paired_edges, flow_couplings):
        for v,o in self.fixed.items():
            if o not in self.allowed_out[v]:
                raise ValueError(f'Fixed strategy unavailable at {self.opt.nodes[v].name}')
            self.allowed_out[v] = [o]
        return super()._build_groups(paired_edges, flow_couplings)

    def _build_problem(self):
        super()._build_problem()
        for gid, g in enumerate(self.groups):
            choices = [c for c in g.choices if all(v not in self.fixed or self.fixed[v] == o for v, o in c.items())]
            if not choices:
                raise ValueError(f'Hard constraints empty joint group {gid}')
            g.choices = choices
            self._set_group(gid, 0)


def compact_solve(engine):
    """Eliminate fixed groups exactly; optimize only predeclared interfaces."""
    engine._build_problem();engine._build_factors()
    active=[gid for gid,g in enumerate(engine.groups) if g.domain>1]
    position={g:i for i,g in enumerate(active)}
    small=copy.copy(engine)
    small.groups=[engine.groups[g] for g in active]
    small.g_unary=[engine.g_unary[g].copy() for g in active]
    small.C={};small.nbrs=[[] for _ in active]
    for (a,b),matrix in engine.C.items():
        if a in position and b in position:
            aa,bb=position[a],position[b];small.C[aa,bb]=matrix
            small.nbrs[aa].append(bb);small.nbrs[bb].append(aa)
        elif a in position:
            small.g_unary[position[a]]+=matrix[:,engine.groups[b].current]
        elif b in position:
            small.g_unary[position[b]]+=matrix[engine.groups[a].current,:]
    assert engine._memory is None or engine._memory['tight']
    small._memory=None
    deadline=time.perf_counter()+60
    small._belief_propagation(deadline);small._coordinate_descent(deadline);small._star_block_search(deadline)
    return len(active)


def finalize(engine):
    value = engine.total_objective()
    assert math.isfinite(value), f'Infeasible objective: {value}'
    assert engine._block_memory_ok(), 'Parameter memory constraint violated'
    written = engine._write_back()
    assert abs(written-value) < 1e-3
    solution = engine.opt._to_orig_solution(engine.opt._extract_and_validate_solution())
    return solution, value


def diagnostics(opt, engine, old, pinned=False):
    current = engine.cur_out
    changed = {v for v in current if strategy_key(opt.strats[opt.nodes[v]].strategies[current[v]]) !=
               strategy_key(opt.strats[opt.nodes[v]].strategies[old[v]])}
    params = {opt.node_map[n] for n in get_param_nodes(opt.graph)}
    graph_param_changes=changed & params
    logical_changed=set(changed)
    old_order,old_physical,_=placement_order(opt,old)
    new_order,new_physical,blocked=placement_order(opt,current,old if pinned else None)
    def ordered_key(spec,reverse):
        if isinstance(spec,DTensorSpec):
            if reverse:
                from autoparallel.apply_sharding import _compute_shard_order
                placements=DTensorSpec._convert_shard_order_to_StridedShard(
                    _compute_shard_order(spec.shard_order,reverse=True),spec.placements,spec.mesh)
                return ['tensor',[repr(p) for p in placements]]
            return spec_key(spec)
        if isinstance(spec,(tuple,list)):return ['sequence',[ordered_key(s,reverse) for s in spec]]
        return None
    def applied_key(v,indices,order):
        n=opt.nodes[v];s=opt.strats[n].strategies[indices[v]]
        reverse=n in order and order[n].is_target_reversed_order
        return [ordered_key(s.output_specs,reverse),ordered_key(s.input_specs,reverse)]
    storage_order_changed={v for v in current if applied_key(v,old,old_order)!=applied_key(v,current,new_order)}
    changed.update(storage_order_changed)
    physical_changed={v for v in params if old_physical[opt.nodes[v]].placements!=new_physical[opt.nodes[v]].placements}
    changed.update(physical_changed)
    group_changes = sum(bool(changed.intersection(g.members)) for g in engine.groups)
    boundary = []
    for n in opt.strats:
        if n.op=='output':continue
        v=opt.node_map[n];strategy=opt.strats[n].strategies[current[v]]
        for argi,producer in enumerate(opt._all_input_nodes(n)):
            if argi>=len(strategy.input_specs):continue
            p=opt.node_map[producer]
            a, b = layer_of(producer), layer_of(n)
            if a == b:
                continue
            src=opt.strats[producer].strategies[current[p]].output_specs
            if n.target==operator.getitem:src=src[n.args[1]]
            tgt=strategy.input_specs[argi]
            if not isinstance(src,DTensorSpec) or not isinstance(tgt,DTensorSpec):continue
            if src.placements != tgt.placements:
                calls,comm=boundary_collectives(src,tgt)
                boundary.append({'producer': opt.nodes[p].name, 'consumer': opt.nodes[v].name,
                    'from_layer': a, 'to_layer': b, 'communication_us': comm,
                    'collectives':calls,'logical_collective_bytes':sum(c['aggregate_ring_bytes'] for c in calls)})
    return dict(nodes=len(opt.nodes), strategy_nodes=len(current), groups=len(engine.groups),
        cluster_links=len(opt.cluster_links), changed_nodes=len(changed), changed_fraction=len(changed)/len(opt.nodes),
        changed_groups=group_changes, changed_parameter_nodes=len(physical_changed),
        graph_parameter_strategy_changes=len(graph_param_changes), storage_order_optimizations_blocked=blocked,
        logical_strategy_changed_nodes=len(logical_changed),applied_layout_changed_nodes=len(changed),
        logical_strategy_changed_groups=sum(bool(logical_changed.intersection(g.members)) for g in engine.groups),
        physical_parameter_layout_changes=[dict(node=opt.nodes[v].name,
            old=[repr(p) for p in old_physical[opt.nodes[v]].placements],
            new=[repr(p) for p in new_physical[opt.nodes[v]].placements]) for v in sorted(physical_changed)],
        parameter_elements=sum(opt.nodes[v].meta['val'].numel() for v in params),
        changed_parameter_elements=sum(opt.nodes[v].meta['val'].numel() for v in physical_changed),
        parameter_nodes=len(params), parameter_memory=engine._memory,
        boundary_edges=boundary, boundary_communication_us=sum(x['communication_us'] for x in boundary),
        boundary_logical_collective_bytes=sum(x['logical_collective_bytes'] for x in boundary),
        interblock_logical_collective_bytes=sum(x['logical_collective_bytes'] for x in boundary if x['from_layer'] is not None and x['to_layer'] is not None),
        changed_node_details=[{'node': opt.nodes[v].name, 'module': _extract_module_path(opt.nodes[v]),
            'layer': layer_of(opt.nodes[v]), 'phase': _get_phase(opt.nodes[v]),
            'parameter': v in params} for v in sorted(changed)])


def boundary_collectives(src,tgt):
    from autoparallel.cost_models import collective_runtime_estimation as communication
    from torch.distributed.tensor import Partial
    original=communication.collective_comm_cost
    calls=[]
    def record(kind,nbytes,shape,axis,topo=None):
        p=shape[axis];factor=2 if kind=='allreduce' else 1
        calls.append(dict(kind=kind,axis=axis,message_bytes=nbytes,
            aggregate_ring_bytes=int(math.prod(shape)*factor*(p-1)/p*nbytes)))
        return original(kind,nbytes,shape,axis,topo)
    communication.collective_comm_cost=record
    try:
        order=list(range(src.mesh.ndim))
        if src.placements==(Partial(),Partial()) and all(p.is_shard() for p in tgt.placements):order=[1,0]
        cost=communication.redistribute_cost(src,tgt,order)
    finally:communication.collective_comm_cost=original
    return calls,cost


def plan(ap, mode, old_path=None, full_path=None, k=None, template=None):
    opt = ap.sharding_optimizer
    start = time.perf_counter()
    old = assignment(opt, old_path) if old_path else None
    detail = {}
    excluded_validation_s=0.
    if mode == 'full':
        engine = ApproximateShardingSolver(opt, candidate_limit=None)
        engine.get_solution(verbose=True)
    elif mode == 'pinned':
        params = {opt.node_map[n] for n in get_param_nodes(opt.graph)}
        engine = FixedSolver(opt, {v: old[v] for v in params})
        engine.get_solution(verbose=True)
        assert all(engine.cur_out[v] == old[v] for v in params)
    elif mode == 'replay':
        check_start=time.perf_counter()
        engine = FixedSolver(opt, old)
        engine._build_problem()
        set_assignment(engine, old)
        excluded_validation_s+=time.perf_counter()-check_start
    elif mode == 'prefix':
        assert not opt.cluster_links, 'Prefix experiments must have repeated_subgraphs=False'
        full = assignment(opt, full_path)
        expected = {}
        for v in old:
            layer = layer_of(opt.nodes[v])
            use_full = (layer is None) if k == 0 else (layer is not None and layer < k)
            expected[v] = full[v] if use_full else old[v]
        check_start=time.perf_counter()
        engine = FixedSolver(opt, expected)
        # No repair unless exact assignment is infeasible. Repair is restricted to
        # direct graph neighbors of edges crossing the requested layer boundary.
        try:
            engine._build_problem()
            set_assignment(engine, expected)
            _, objective = finalize(engine)
            detail['repair_nodes'] = []
            excluded_validation_s+=time.perf_counter()-check_start
        except (ValueError, AssertionError) as exc:
            excluded_validation_s+=time.perf_counter()-check_start
            onehop = set()
            for n in opt.nodes:
                for p in n.all_input_nodes:
                    a, b = layer_of(n), layer_of(p)
                    at_cut = (a is None) != (b is None) if k in (0,28) else {a,b} == {k-1,k}
                    if at_cut:
                        onehop.update(x for x in (n,p) if x in opt.strats and x.op != 'output')
            active = {opt.node_map[n] for n in onehop}
            engine = FixedSolver(opt, {v:o for v,o in expected.items() if v not in active})
            compact_solve(engine)
            repaired = [v for v in expected if engine.cur_out[v] != expected[v]]
            assert set(repaired) <= active
            detail.update(repair_reason=str(exc), repair_nodes=[opt.nodes[v].name for v in repaired],
                          repair_allowed_1hop_nodes=[n.name for n in onehop])
        detail['prefix_k'] = k
    elif mode == 'template':
        engine, expansion = expand_template(opt, old, template)
        detail.update(expansion)
    else:
        raise ValueError(mode)
    check_start=time.perf_counter()
    solution, value = finalize(engine)
    excluded_validation_s+=time.perf_counter()-check_start
    elapsed = time.perf_counter()-start-excluded_validation_s
    validation_start = time.perf_counter()
    if old is not None:
        detail.update(diagnostics(opt, engine, old,mode=='pinned'))
    detail.update(objective_us=value, feasible=True, plan_s=elapsed,
        solver_groups=len(engine.groups), solver_cost_bearing_nodes=len(engine.cost_bearing),
        excluded_validation_s=excluded_validation_s,
        diagnostics_s=time.perf_counter()-validation_start,
        solver_build_s=getattr(getattr(engine, 'result', None), 'build_s', None),
        solver_s=getattr(getattr(engine, 'result', None), 'solve_s', None))
    return solution, engine, detail


def semantic_keys(opt):
    counters = collections.Counter()
    result = {}
    for n in opt.strats:
        if n.op == 'output':
            continue
        layer = layer_of(n)
        if layer is None:
            continue
        path = re.sub(r'layers\.\d+', 'layers.BLOCK', _extract_module_path(n) or '')
        # Placeholder targets contain ordinal names, so use descriptor/module path.
        target = 'placeholder' if n.op == 'placeholder' else str(n.target)
        def shape_of(value):
            if isinstance(value,torch.Tensor):return [list(value.shape),str(value.dtype)]
            if isinstance(value,(list,tuple)):return [shape_of(x) for x in value]
            return None
        shape=json.dumps(shape_of(n.meta.get('val')))
        base = (layer, path, _get_phase(n), target,shape)
        ordinal = counters[base]
        counters[base] += 1
        result[opt.node_map[n]] = json.dumps([path, _get_phase(n), target, shape,ordinal])
    return result


def export_template(opt, engine, path, trace_s, plan_s, layers):
    keys = semantic_keys(opt)
    # Two-layer fallback uses the first layer for homogeneous broadcasting;
    # terminal gradient effects are left to the small interface solve.
    chosen = {key: strategy_key(opt.strats[opt.nodes[v]].strategies[engine.cur_out[v]])
              for v,key in keys.items() if layer_of(opt.nodes[v]) == 0}
    Path(path).write_text(json.dumps(dict(template=chosen, trace_s=trace_s, plan_s=plan_s, proxy_layers=layers,
        search_groups=len(engine.groups),cost_bearing_nodes=len(engine.cost_bearing)), indent=2))


def expand_template(opt, old, template):
    data = json.loads(Path(template).read_text())
    keys = semantic_keys(opt)
    interface = set()
    for n in opt.nodes:
        if n not in opt.strats or n.op == 'output':continue
        for p in n.all_input_nodes:
            if p in opt.strats and layer_of(n) != layer_of(p):
                interface.update((opt.node_map[n], opt.node_map[p]))
    active = {v for v in interface if layer_of(opt.nodes[v]) is not None}
    expected = dict(old)
    missing = []
    for v,key in keys.items():
        if key not in data['template']:
            if v not in active:missing.append(opt.nodes[v].name)
            continue
        matches = [i for i,s in enumerate(opt.strats[opt.nodes[v]].strategies) if strategy_key(s) == data['template'][key]]
        if len(matches) != 1:
            if v in active:continue
            n=opt.nodes[v]
            failure=dict(node=n.name,key=key,module=_extract_module_path(n),
                inputs=[x.name for x in n.all_input_nodes],users=[x.name for x in n.users],
                requested=data['template'][key],candidates=[strategy_key(s) for s in opt.strats[n].strategies])
            (ROOT/'results'/'template-mapping-failure.json').write_text(json.dumps(failure,indent=2))
            raise ValueError(f'Template layout unavailable/ambiguous at {n.name}; key={key}; matches={matches}')
        expected[v] = matches[0]
    if missing:
        raise ValueError(f'Proxy/full graph isomorphism incomplete: {missing}')
    # Only cross-layer and outer-boundary edge endpoints may be aligned.
    # Fixed head/tail baseline is old; alignment may adjust layer-side endpoints.
    engine = FixedSolver(opt, {v:o for v,o in expected.items() if v not in active})
    active_groups=compact_solve(engine)
    repaired = [v for v in expected if engine.cur_out[v] != expected[v]]
    assert set(repaired) <= active
    return engine, dict(template_proxy_layers=data['proxy_layers'],
        template_proxy_search_groups=data.get('search_groups'),
        template_proxy_trace_s=data['trace_s'], template_proxy_plan_s=data['plan_s'],
        interface_active_nodes=len(active), interface_active_groups=active_groups, interface_changed_nodes=[opt.nodes[v].name for v in repaired],
        broadcast_nodes=len(keys), broadcast_layers=28)
