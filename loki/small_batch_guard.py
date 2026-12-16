"""Small-batch even-sharding guard for AutoParallel solvers (world_size > batch)."""
from __future__ import annotations

from typing import Any

from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor.placement_types import Shard, _StridedShard

from autoparallel.approximate_sharding import ApproximateShardingSolver


def is_dtensor_spec_even(spec: DTensorSpec) -> bool:
    """Return True if every sharded dimension is evenly divisible by its mesh sharding factor."""
    tm = getattr(spec, "tensor_meta", None)
    mesh = getattr(spec, "mesh", None)
    if tm is None or mesh is None:
        return True
    shape = getattr(tm, "shape", None)
    if shape is None:
        return True

    dim_factors: dict[int, int] = {}
    mesh_shape = mesh.shape
    for m_idx, p in enumerate(spec.placements):
        if isinstance(p, (Shard, _StridedShard)):
            d = int(p.dim)
            dim_factors[d] = dim_factors.get(d, 1) * int(mesh_shape[m_idx])

    for d, factor in dim_factors.items():
        if factor <= 1:
            continue
        if 0 <= d < len(shape):
            try:
                dim_sz = int(shape[d])
            except Exception:
                continue
            if dim_sz % factor != 0:
                return False
    return True


def _iter_specs(obj: Any):
    if isinstance(obj, DTensorSpec):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, DTensorSpec):
                yield item


def is_strategy_even(strategy: Any) -> bool:
    """Return True if all input and output DTensorSpecs of `strategy` shard evenly."""
    for sp in _iter_specs(getattr(strategy, "output_specs", None)):
        if not is_dtensor_spec_even(sp):
            return False
    for sp in _iter_specs(getattr(strategy, "input_specs", None)):
        if not is_dtensor_spec_even(sp):
            return False
    return True


def _node_io_shape_sig(node) -> Any:
    """Fast O(deg) signature of tensor shapes entering and leaving a node."""
    def _val_sig(v):
        if hasattr(v, "shape"):
            return tuple(int(x) for x in v.shape)
        if isinstance(v, (tuple, list)):
            return tuple(_val_sig(x) for x in v)
        return None

    in_sigs = []
    for a in getattr(node, "args", ()):
        if hasattr(a, "meta"):
            in_sigs.append(_val_sig(a.meta.get("val")))
        elif isinstance(a, (tuple, list)):
            in_sigs.append(tuple(_val_sig(x.meta.get("val")) if hasattr(x, "meta") else None for x in a))
    out_sig = _val_sig(node.meta.get("val")) if hasattr(node, "meta") else None
    return (getattr(node, "target", None), out_sig, tuple(in_sigs))


def _strategy_head_sig(s0) -> tuple:
    return (
        getattr(s0, "output_specs", None).placements if isinstance(getattr(s0, "output_specs", None), DTensorSpec) else None,
        tuple(
            sp.placements if isinstance(sp, DTensorSpec) else None
            for sp in (getattr(s0, "input_specs", None) or ())
        ),
    )


def compute_even_allowed_out(opt, deduplicate: bool = True) -> dict[int, set[int]]:
    """Compute per-root allowed strategy index sets eliminating uneven sharding splits."""
    cl = getattr(opt, "cluster_links", {}) or {}
    restrict: dict[int, set[int]] = {}
    strat_cache: dict[int, set[int] | None] = {}
    root_node_cache: dict[int, tuple[set[int] | None, int, Any, tuple]] = {}

    def _get_even_for_node(node) -> set[int] | None:
        if node.op == "output" or node not in opt.strats:
            return None
        strat_obj = opt.strats[node]
        strats = strat_obj.strategies
        if len(strats) <= 1:
            return None
        sid = id(strat_obj)
        if deduplicate and sid in strat_cache:
            return strat_cache[sid]

        n_idx = opt.node_map[node]
        r_idx = cl.get(n_idx, n_idx)
        if deduplicate and r_idx != n_idx:
            if r_idx not in root_node_cache:
                _get_even_for_node(opt.nodes[r_idx])
            cached_root = root_node_cache.get(r_idx)
            if cached_root is not None:
                r_even, r_len, r_io_sig, r_p0 = cached_root
                if len(strats) == r_len and _strategy_head_sig(strats[0]) == r_p0 and _node_io_shape_sig(node) == r_io_sig:
                    strat_cache[sid] = r_even
                    return r_even

        valid = {i for i, s in enumerate(strats) if is_strategy_even(s)}
        even_idxs = valid if 0 < len(valid) < len(strats) else None
        if deduplicate:
            strat_cache[sid] = even_idxs
            if r_idx == n_idx:
                root_node_cache[n_idx] = (even_idxs, len(strats), _node_io_shape_sig(node), _strategy_head_sig(strats[0]))
        return even_idxs

    for node in opt.nodes:
        even_idxs = _get_even_for_node(node)
        if even_idxs is not None:
            r = cl.get(opt.node_map[node], opt.node_map[node])
            if r in restrict:
                merged = restrict[r] & even_idxs
                if merged:
                    restrict[r] = merged
            else:
                restrict[r] = set(even_idxs)
    return restrict


def validate_solution_even(opt, solution_or_cur_out: dict, limit: int = 20) -> list[dict[str, Any]]:
    """Verify every selected node strategy shards all dimensions evenly."""
    violations: list[dict[str, Any]] = []
    nodes = opt.nodes
    for k, v in solution_or_cur_out.items():
        if isinstance(k, int):
            node = nodes[k]
            if node.op == "output" or node not in opt.strats:
                continue
            strat = opt.strats[node].strategies[int(v)]
        else:
            node = k
            strat = v
        if is_strategy_even(strat):
            continue
        bad_specs = []
        for sp in list(_iter_specs(getattr(strat, "output_specs", None))) + list(
            _iter_specs(getattr(strat, "input_specs", None))
        ):
            if not is_dtensor_spec_even(sp):
                tm = getattr(sp, "tensor_meta", None)
                bad_specs.append(
                    {
                        "shape": tuple(int(x) for x in tm.shape) if tm is not None else None,
                        "placements": [repr(p) for p in sp.placements],
                    }
                )
        violations.append({"node": node.name, "op": str(node.target), "bad_specs": bad_specs})
        if len(violations) >= limit:
            break
    return violations


def apply_even_sharding_guard(solver: ApproximateShardingSolver, restrict: dict[int, set[int]] | None = None) -> dict[str, int]:
    """Intersect solver.allowed_out with even-sharding allowed indices safely."""
    if restrict is None:
        restrict = compute_even_allowed_out(solver.opt)
    guarded_nodes = 0
    pruned_strategies = 0
    for n_idx, even_set in restrict.items():
        if n_idx not in solver.allowed_out:
            continue
        cur = solver.allowed_out[n_idx]
        filtered = [o for o in cur if o in even_set]
        if filtered and len(filtered) < len(cur):
            guarded_nodes += 1
            pruned_strategies += len(cur) - len(filtered)
            solver.allowed_out[n_idx] = filtered
    return {"guarded_nodes": guarded_nodes, "pruned_strategies": pruned_strategies}


class GuardedApproxShardingSolver(ApproximateShardingSolver):
    """ApproximateShardingSolver that prunes uneven sharding placements before grouping."""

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
