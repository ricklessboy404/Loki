"""Loki Migration-Aware, Memory-Bounded Coarsened Planner (T_plan + General P_old)."""
import copy
import math
import operator
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
from torch._functorch._aot_autograd.fx_utils import get_param_nodes
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.utils._pytree import tree_flatten
from torch.utils.flop_counter import flop_registry

import autoparallel.cost_models.compute_estimation as ce_mod
from autoparallel.approximate_sharding import (
    BIG,
    INF,
    ApproximateShardingSolver,
    ApproximateSolveResult,
    _Group,
    _UnionFind,
)
from autoparallel.cost_models import collective_runtime_estimation as comm_mod
from autoparallel.cost_models.compute_estimation import (
    _get_sharded_shape_stride,
    _has_zero_cost,
    compute_read_write_time,
    estimate_strategy_runtime_cost,
)

# Ops that serve as strong parallelization anchors (never contracted into upstream producer)
_STRONG_OP_NAMES = {
    "mm",
    "bmm",
    "addmm",
    "baddbmm",
    "einsum",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_flash_attention_backward",
    "_scaled_dot_product_efficient_attention_backward",
    "_scaled_dot_product_cudnn_attention_backward",
    "convolution",
    "convolution_backward",
    "embedding",
    "embedding_dense_backward",
    "nll_loss_forward",
    "nll_loss_backward",
    "_log_softmax",
    "_log_softmax_backward_data",
}


def _is_strong_anchor(node: torch.fx.Node) -> bool:
    if node.op != "call_function":
        return True
    if node.target == torch.ops.autoparallel.dtype_cast.default:
        return True
    tname = getattr(node.target, "_opname", getattr(node.target, "__name__", str(node.target)))
    return tname in _STRONG_OP_NAMES


def fast_estimate_strategy_runtime_cost(node: torch.fx.Node, strategy) -> float:
    """Exact fast path for estimate_strategy_runtime_cost skipping FlopCounterMode on 0-FLOP ops."""
    if _has_zero_cost(node):
        return 0.0
    if strategy is None:
        return estimate_strategy_runtime_cost(node, strategy)

    # Check if op can ever have non-zero FLOPs in PyTorch FlopCounterMode
    packet = getattr(node.target, "_overloadpacket", None)
    if packet in flop_registry or node.target in flop_registry:
        return estimate_strategy_runtime_cost(node, strategy)

    # Analytical read + write bytes directly from sharded DTensorSpecs (0-FLOP op)
    read_bytes = 0
    if strategy.input_specs:
        for ispec in strategy.input_specs:
            if isinstance(ispec, DTensorSpec) and ispec.tensor_meta is not None:
                sz, _ = _get_sharded_shape_stride(ispec)
                read_bytes += math.prod(sz) * ispec.tensor_meta.dtype.itemsize

    write_bytes = 0
    ospecs = strategy.output_specs
    if isinstance(ospecs, DTensorSpec) and ospecs.tensor_meta is not None:
        sz, _ = _get_sharded_shape_stride(ospecs)
        write_bytes += math.prod(sz) * ospecs.tensor_meta.dtype.itemsize
    elif isinstance(ospecs, (tuple, list)):
        for ospec in ospecs:
            if isinstance(ospec, DTensorSpec) and ospec.tensor_meta is not None:
                sz, _ = _get_sharded_shape_stride(ospec)
                write_bytes += math.prod(sz) * ospec.tensor_meta.dtype.itemsize

    return compute_read_write_time(read_bytes + write_bytes)


def _node_global_bytes(node: torch.fx.Node) -> int:
    val = node.meta.get("val")
    total = 0
    for x in tree_flatten(val)[0]:
        if isinstance(x, torch.Tensor):
            total += x.numel() * x.element_size()
    for x in tree_flatten(node.args)[0]:
        if isinstance(x, torch.fx.Node):
            xv = x.meta.get("val")
            if isinstance(xv, torch.Tensor):
                total += xv.numel() * xv.element_size()
    return total


def estimate_adaptive_param_budget_high(
    opt,
    device_mem_limit_bytes: int = int(21.5 * (1024**3)),
    adam_state_multiplier: float = 3.0,
    activation_safety_factor: float = 1.15,
) -> dict[str, Any]:
    """Estimate peak activation footprint under new shapes and tighten parameter memory budget
    automatically when needed to prevent CUDA OOM!

    Returns dict with estimated activation bytes, total param bytes, and recommended `high` ratio.
    """
    param_nodes = get_param_nodes(opt.graph)
    total_param_bytes = sum(
        n.meta["val"].numel() * n.meta["val"].element_size()
        for n in param_nodes
        if isinstance(n.meta.get("val"), torch.Tensor)
    )
    # Sum forward saved-activation candidate bytes across layers (inputs to backward ops from forward)
    fwd_nodes = set()
    bwd_saved_inputs = set()
    for n in opt.graph.nodes:
        if n.op != "call_function":
            continue
        tag = n.meta.get("partitioner_tag", "")
        if tag == "is_backward":
            for inp in n.all_input_nodes:
                if inp in fwd_nodes and isinstance(inp.meta.get("val"), torch.Tensor):
                    bwd_saved_inputs.add(inp)
        else:
            fwd_nodes.add(n)

    global_saved_act_bytes = sum(
        n.meta["val"].numel() * n.meta["val"].element_size() for n in bwd_saved_inputs
    )
    mesh_size = opt.mesh.size()
    # Under data/sequence/tensor sharding across mesh_size GPUs, local saved activations scale ~ 1/mesh_size
    est_local_act_bytes = int((global_saved_act_bytes / max(mesh_size, 1)) * activation_safety_factor)
    # Reserve ~2.0 GB for CUDA context, NCCL buffers, and temporary workspace
    runtime_overhead_bytes = int(2.0 * (1024**3))
    avail_for_persistent = device_mem_limit_bytes - est_local_act_bytes - runtime_overhead_bytes

    min_sharded_ratio = 1.0 / max(mesh_size, 1)
    if total_param_bytes <= 0:
        rec_high = min_sharded_ratio
    else:
        max_param_ratio = avail_for_persistent / (total_param_bytes * adam_state_multiplier)
        rec_high = max(min_sharded_ratio, min(1.0, max_param_ratio))

    return {
        "total_param_bytes": total_param_bytes,
        "global_saved_act_bytes": global_saved_act_bytes,
        "est_local_act_bytes": est_local_act_bytes,
        "avail_for_persistent_bytes": avail_for_persistent,
        "recommended_high": rec_high,
        "min_sharded_ratio": min_sharded_ratio,
    }


class LokiSolver(ApproximateShardingSolver):
    """Weak-operator coarsened solver with migration-aware continuity."""

    def __init__(
        self,
        optimizer,
        old_assign: Optional[dict[int, int]] = None,
        unchanged_nodes: Optional[set[int]] = None,
        enable_coarsening: bool = True,
        enable_fast_cost: bool = True,
        amortize_steps: int = 30,
        adam_state_byte_factor: float = 3.0,
        byte_freeze_threshold: float = 0.02,
        bp_patience: int = 35,
        enable_uncoarsened_refine: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("candidate_limit", None)
        kwargs.setdefault("bp_iters", 200)
        super().__init__(optimizer, **kwargs)
        self.old_assign = old_assign
        self.unchanged_nodes = unchanged_nodes or set()
        self.enable_coarsening = enable_coarsening
        self.enable_fast_cost = enable_fast_cost
        self.amortize_steps = max(amortize_steps, 0)
        self.adam_state_byte_factor = adam_state_byte_factor
        self.byte_freeze_threshold = byte_freeze_threshold
        self.bp_patience = bp_patience
        self.enable_uncoarsened_refine = enable_uncoarsened_refine
        self.coarsen_stats: dict[str, Any] = {}

    def _compute_cost(self, m, o):
        if not self.enable_fast_cost:
            return super()._compute_cost(m, o)
        ck = (m, o)
        c = self._compute_cache.get(ck)
        if c is not None:
            return c
        node = self.opt.nodes[m]
        strats = self.opt.strats[node].strategies
        num_args = max(len(strats[0].input_specs), 1)
        c = fast_estimate_strategy_runtime_cost(node, strats[o]) / num_args
        self._compute_cache[ck] = c
        return c

    def _build_groups(self, paired_edges, flow_couplings):
        opt = self.opt
        n = len(opt.nodes)
        uf = _UnionFind(n)
        cluster_pairs = set(opt.cluster_links.items())
        for li, ri in cluster_pairs:
            uf.union(li, ri)
        for a, b, _ in paired_edges:
            uf.union(a, b)

        allow: dict[tuple, dict[int, set]] = defaultdict(lambda: defaultdict(set))
        adj: dict[int, set] = defaultdict(set)
        for li, ri in cluster_pairs:
            for o in self.allowed_out.get(ri, []):
                allow[(ri, li)][o].add(o)
            for o in self.allowed_out.get(li, []):
                allow[(li, ri)][o].add(o)
            adj[li].add(ri)
            adj[ri].add(li)
        for a, b, pairs in paired_edges:
            for oa, ob in pairs:
                allow[(a, b)][oa].add(ob)
                allow[(b, a)][ob].add(oa)
            adj[a].add(b)
            adj[b].add(a)
        for producers in flow_couplings:
            ps = sorted(producers)
            rep = ps[0]
            for q in ps[1:]:
                uf.union(rep, q)
                for o in self.allowed_out.get(rep, []):
                    allow[(rep, q)][o].add(o)
                for o in self.allowed_out.get(q, []):
                    allow[(q, rep)][o].add(o)
                adj[rep].add(q)
                adj[q].add(rep)

        raw_comps = len({uf.find(opt.node_map[nd]) for nd in opt.strats if nd.op != "output"})
        contracted_weak = 0

        if self.enable_coarsening:
            # Identify nodes already coupled by paired_edges or flow_couplings so we never create cycles
            coupled = set()
            for a, b, _ in paired_edges:
                coupled.add(a)
                coupled.add(b)
            for producers in flow_couplings:
                coupled.update(producers)
            param_set = {opt.node_map[nd] for nd in get_param_nodes(opt.graph) if nd in opt.node_map}

            # Track number of root (non-cluster-copy) nodes per union-find component to keep groups compact
            root_comp_size: dict[int, int] = defaultdict(int)
            for nd in opt.strats:
                if nd.op == "output":
                    continue
                idx = opt.node_map[nd]
                if idx not in opt.cluster_links:
                    root_comp_size[uf.find(idx)] += 1

            max_roots_per_group = 48

            # Traverse cost-bearing root nodes in topological order (v > p guarantees strict DAG forest!)
            for v in sorted(self.cost_bearing):
                if v in coupled or v in self._pre_cast_nodes or v in param_set:
                    continue
                node = opt.nodes[v]
                if _is_strong_anchor(node):
                    continue
                edges = self.input_edges.get(v, [])
                if not edges:
                    continue

                # Pick primary non-parameter producer p (prefer tensor with largest byte volume)
                best_bind = None
                rv = uf.find(v)
                for argi, p in edges:
                    if p >= v or p in param_set:
                        continue
                    if opt.nodes[p].op == "placeholder" and len(self.allowed_out.get(p, [])) > 1:
                        continue
                    rp = uf.find(p)
                    if rp == rv:
                        continue
                    if root_comp_size[rp] + root_comp_size[rv] > max_roots_per_group:
                        continue

                    # Check if every allowed_out[p] maps to a zero-comm, zero-transition allowed_out[v]
                    # without pruning any valid output placement of v (e.g. Shard(0) on large activations).
                    p_outs = self.allowed_out.get(p, [])
                    v_outs = self.allowed_out.get(v, [])
                    if not p_outs or not v_outs:
                        continue

                    mapping = {}
                    all_zero_comm = True
                    for op in p_outs:
                        chosen_ov = None
                        for ov in v_outs:
                            if (v, argi, ov, op) in self.forbidden:
                                continue
                            comm, trans = self._edge_cost(v, argi, ov, op, p)
                            if comm == 0.0 and trans == 0:
                                chosen_ov = ov
                                break
                        if chosen_ov is None:
                            all_zero_comm = False
                            break
                        mapping[op] = chosen_ov

                    if all_zero_comm and set(mapping.values()) == set(v_outs):
                        p_bytes = _node_global_bytes(opt.nodes[p])
                        if best_bind is None or p_bytes > best_bind[0]:
                            best_bind = (p_bytes, p, mapping)

                if best_bind is not None:
                    _, p, mapping = best_bind
                    rp, rv = uf.find(p), uf.find(v)
                    new_sz = root_comp_size[rp] + root_comp_size[rv]
                    uf.union(p, v)
                    root_comp_size[uf.find(p)] = new_sz
                    valid_v_outs = sorted(set(mapping.values()))
                    self.allowed_out[v] = valid_v_outs
                    # Also update allowed_out on cluster copies of v
                    for c_idx in opt._root_to_copies.get(v, []):
                        self.allowed_out[c_idx] = valid_v_outs
                        allow[(v, c_idx)] = defaultdict(set, {ov: {ov} for ov in valid_v_outs})
                        allow[(c_idx, v)] = defaultdict(set, {ov: {ov} for ov in valid_v_outs})
                    for op, ov in mapping.items():
                        allow[(p, v)][op].add(ov)
                        allow[(v, p)][ov].add(op)
                    adj[p].add(v)
                    adj[v].add(p)
                    contracted_weak += 1

        comps: dict[int, list[int]] = defaultdict(list)
        for node in opt.strats:
            if node.op == "output":
                continue
            v = opt.node_map[node]
            comps[uf.find(v)].append(v)

        cost_bearing_set = set(self.cost_bearing)
        self.groups = []
        self.node_to_group = {}
        for members in comps.values():
            members.sort()
            group = _Group(members=members)
            group.cost_bearing = [m for m in members if m in cost_bearing_set]
            # Fast root-only choice enumeration: cluster copies always mirror their root!
            root_members = [m for m in members if m not in opt.cluster_links]
            copy_members = [m for m in members if m in opt.cluster_links]
            if copy_members and root_members:
                root_set = set(root_members)
                root_adj = {m: (adj[m] & root_set) for m in root_members}
                root_choices = self._enumerate_choices(root_members, allow, root_adj)
                choices = []
                for rc in root_choices:
                    full_c = dict(rc)
                    ok = True
                    for cm in copy_members:
                        rm = opt.cluster_links[cm]
                        if rm not in full_c:
                            ok = False
                            break
                        full_c[cm] = full_c[rm]
                    if ok:
                        choices.append(full_c)
                group.choices = choices
            else:
                group.choices = self._enumerate_choices(members, allow, adj)
            if not group.choices:
                raise RuntimeError(f"No feasible joint choice for group {members}")
            gid = len(self.groups)
            self.groups.append(group)
            for m in members:
                self.node_to_group[m] = gid

        # General P_old scoping: freeze groups with 100% unchanged shapes OR negligible physical byte share (< theta)
        frozen_by_unchanged = 0
        frozen_by_bytes = 0
        if self.old_assign is not None:
            param_set = {opt.node_map[nd] for nd in get_param_nodes(opt.graph) if nd in opt.node_map}
            group_bytes = []
            for g in self.groups:
                b = sum(_node_global_bytes(opt.nodes[m]) * self.node_mult.get(m, 1) for m in g.cost_bearing)
                group_bytes.append(b)
            total_bytes = max(sum(group_bytes), 1)

            for gid, g in enumerate(self.groups):
                if g.domain <= 1:
                    continue
                # Never blindly freeze parameter groups here so memory constraints / migration costs govern params!
                if any(m in param_set for m in g.members):
                    continue
                is_unchanged = bool(self.unchanged_nodes) and all(m in self.unchanged_nodes for m in g.members)
                is_tiny_bytes = (self.byte_freeze_threshold > 0.0) and (group_bytes[gid] / total_bytes < self.byte_freeze_threshold)
                if is_unchanged or is_tiny_bytes:
                    matched = [
                        c for c in g.choices
                        if all(m in self.old_assign and self.old_assign[m] == o for m, o in c.items())
                    ]
                    if matched:
                        g.choices = [matched[0]]
                        self._set_group(gid, 0)
                        if is_unchanged:
                            frozen_by_unchanged += 1
                        else:
                            frozen_by_bytes += 1

        self.coarsen_stats = {
            "raw_groups_before_coarsening": raw_comps,
            "coarsened_groups_total": len(self.groups),
            "contracted_weak_root_nodes": contracted_weak,
            "frozen_unchanged_groups": frozen_by_unchanged,
            "frozen_tiny_byte_groups": frozen_by_bytes,
            "active_groups_domain_gt_1": sum(1 for g in self.groups if g.domain > 1),
        }

    def _build_factors(self):
        super()._build_factors()
        # Add amortized persistent parameter + optimizer state migration cost into g_unary!
        if self.old_assign is None or self.amortize_steps <= 0:
            return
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
                    # One-time redistribute cost (us) for param + Adam states amortized over K steps
                    c_us = comm_mod.redistribute_cost(old_spec, new_spec, order_axes)
                    if math.isfinite(c_us):
                        # Include tiny tie-break (1.0 us) so equal-cost placements keep 0-byte migration
                        mig_vec[ci] = (c_us * self.adam_state_byte_factor) / self.amortize_steps + 1.0
                    else:
                        mig_vec[ci] = BIG
            self.g_unary[gid] += mig_vec

    def _belief_propagation(self, deadline=None):
        """Warm-started & early-converged TRW-S over active coarsened subgraph."""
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

        msg: dict[tuple, np.ndarray] = {}
        for g in range(G):
            for h in nbrs[g]:
                msg[(g, h)] = np.zeros(len(unary[h]))

        best_e = INF
        best_snap = None

        # Warm-start initial incumbent from P_old if feasible!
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

        stale_sweeps = 0
        for sweep in range(self.bp_iters):
            max_delta = 0.0
            for forward in (True, False):
                for g in order if forward else order[::-1]:
                    if not nbrs[g]:
                        continue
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
                        msg[(g, h)] = m
            self._decode(msg)
            e = self._fast_total_energy()
            if e < best_e - 1e-4 * max(abs(best_e), 1.0) if math.isfinite(best_e) else e < best_e:
                best_e, best_snap = e, [grp.current for grp in self.groups]
                stale_sweeps = 0
            else:
                if e < best_e:
                    best_e, best_snap = e, [grp.current for grp in self.groups]
                stale_sweeps += 1

            self._bp_last_iter = sweep + 1
            self._bp_last_delta = max_delta
            if max_delta == 0.0 or stale_sweeps >= self.bp_patience:
                break
            if deadline is not None and time.perf_counter() > deadline:
                break

        if best_snap is not None:
            for gid, ci in enumerate(best_snap):
                self._set_group(gid, ci)

    def _polish_from_cur_out(self, seed_out: dict[int, int], deadline: float) -> tuple[list[int], float, float]:
        """Map a node-level assignment onto current groups and polish with local search."""
        for gid, grp in enumerate(self.groups):
            ci = next(
                (i for i, ch in enumerate(grp.choices) if all(seed_out.get(m) == o for m, o in ch.items())),
                0,
            )
            self._set_group(gid, ci)
        self._memory_repair()
        self._coordinate_descent(deadline)
        self._star_block_search(deadline)
        return [g.current for g in self.groups], float(self.total_objective()), float(self._current_memory())

    def _post_solve_plan_gate(self):
        """Optional post-solve plan-level switch-vs-keep gate hook."""
        return None

    def _solve(self, verbose: bool = False):
        if not (self.enable_coarsening and self.enable_uncoarsened_refine):
            return super()._solve(verbose=verbose)

        opt = self.opt
        if getattr(opt, "solver_backend", "ilp") != "ilp":
            raise RuntimeError(
                "ApproximateShardingSolver requires an ILP-built optimizer "
                "(decision_vars / pulp_variables / constraints)."
            )

        t_all0 = time.perf_counter()
        deadline = t_all0 + self.max_time_s
        orig_bp_iters = self.bp_iters
        orig_bp_patience = self.bp_patience

        # --- Stage 1: Fast Coarsened Search (finds Lagrangian multiplier and initial skeleton) ---
        t_b1 = time.perf_counter()
        self._build_problem()
        self._build_factors()
        build1_s = time.perf_counter() - t_b1
        stage1_stats = dict(self.coarsen_stats)
        stage1_stats["stage1_unary_build_s"] = getattr(self, "_last_unary_build_s", None)
        stage1_stats["stage1_edge_build_s"] = getattr(self, "_last_edge_build_s", None)

        t_s1 = time.perf_counter()
        stage1_lam = None
        tight_stage1 = bool(self._memory is not None and self._memory.get("tight"))
        try:
            mem1 = self._memory
            if mem1 is not None and not mem1.get("tight"):
                # Fast fidelity during Lagrangian bisection to bracket lambda* quickly
                self.bp_iters = min(orig_bp_iters, 50)
                self.bp_patience = min(orig_bp_patience, 12)
                res1 = self.solve_lagrangian(
                    mem1["budget_low"],
                    mem1["budget_high"],
                    deadline=deadline,
                    max_iter=12,
                    lam_tol=1e-3,
                    verbose=verbose,
                )
                stage1_lam = res1["lam"]
            else:
                # Single-pass tight/unconstrained path: bounded patience avoids idle sweeps
                self.bp_iters = max(orig_bp_iters, 200)
                if self.old_assign is not None:
                    self.bp_patience = min(orig_bp_patience, 25)
                else:
                    self.bp_patience = min(max(orig_bp_patience, 25), 35)
                self._belief_propagation(deadline)
                self._memory_repair()
                self._coordinate_descent(deadline)
                self._star_block_search(deadline)
            bp_iters_stage1 = int(getattr(self, "_bp_last_iter", 0))
            stage1_stats["bp_active_updates"] = int(getattr(self, "_bp_active_updates", 0))
            stage1_stats["bp_possible_updates"] = int(getattr(self, "_bp_possible_updates", 0))
            stage1_stats["bp_changed_groups"] = int(getattr(self, "_bp_changed_groups", 0))
            stage1_stats["bp_cache_hit"] = getattr(self, "_bp_cache_hit", None)
            stage1_out = dict(self.cur_out)
        finally:
            self.bp_iters = orig_bp_iters
            self.bp_patience = orig_bp_patience
        solve1_s = time.perf_counter() - t_s1

        # --- Stage 2: Single-Pass Uncoarsened Refinement (reuses _compute_cache and _edge_cache) ---
        t_b2 = time.perf_counter()
        self.enable_coarsening = False
        tight_stage2 = False
        bp_iters_stage2 = 0
        try:
            self._build_problem()
            self._build_factors()
            build2_s = time.perf_counter() - t_b2

            t_s2 = time.perf_counter()
            mem2 = self._memory
            tight_stage2 = bool(mem2 is not None and mem2.get("tight"))
            has_nontight_mem = mem2 is not None and not mem2.get("tight")

            if stage1_lam is not None and has_nontight_mem:
                self._build_mem_unary()
                base_unary = [u.copy() for u in self.g_unary]
                if stage1_lam > 0.0:
                    for gid in range(len(self.groups)):
                        self.g_unary[gid] = base_unary[gid] + stage1_lam * self._mem_unary[gid]
                self.bp_iters = max(orig_bp_iters, 200)
                self.bp_patience = max(orig_bp_patience, 35)
                self._belief_propagation(deadline)
                bp_iters_stage2 = int(getattr(self, "_bp_last_iter", 0))
                for gid in range(len(self.groups)):
                    self.g_unary[gid] = base_unary[gid]

                self._memory_repair()
                self._coordinate_descent(deadline)
                self._star_block_search(deadline)
                snap2 = [g.current for g in self.groups]
                obj2 = float(self.total_objective())
                mem_val2 = float(self._current_memory())

                # Also try polishing directly from Stage 1's coarsened solution and pick the better feasible one
                snap1, obj1, mem_val1 = self._polish_from_cur_out(stage1_out, deadline)

                b_low, b_high = mem2["budget_low"], mem2["budget_high"]
                feas2 = (b_low - 1e-6 <= mem_val2 <= b_high + 1e-6)
                feas1 = (b_low - 1e-6 <= mem_val1 <= b_high + 1e-6)
                use_snap2 = (feas2 and not feas1) or (feas2 == feas1 and obj2 <= obj1)
                if use_snap2:
                    for gid, ci in enumerate(snap2):
                        self._set_group(gid, ci)
            else:
                # Tight/unconstrained path already ran thorough BP on coarsened graph; uncoarsen local polish
                self._polish_from_cur_out(stage1_out, deadline)
            solve2_s = time.perf_counter() - t_s2
        finally:
            self.enable_coarsening = True
            self.bp_iters = orig_bp_iters
            self.bp_patience = orig_bp_patience

        stage1_stats["two_stage_refined"] = True
        stage1_stats["stage1_build_s"] = build1_s
        stage1_stats["stage1_solve_s"] = solve1_s
        stage1_stats["stage2_build_s"] = build2_s
        stage1_stats["stage2_solve_s"] = solve2_s
        stage1_stats["stage1_lam"] = stage1_lam
        stage1_stats["tight_stage1"] = tight_stage1
        stage1_stats["tight_stage2"] = tight_stage2
        stage1_stats["bp_iters_stage1"] = bp_iters_stage1
        stage1_stats["bp_iters_stage2"] = bp_iters_stage2
        self.coarsen_stats = stage1_stats

        self._post_solve_plan_gate()
        objective = self._write_back()
        total_s = time.perf_counter() - t_all0
        build_s = build1_s + build2_s
        solve_s = solve1_s + solve2_s
        infeasible = not math.isfinite(objective)
        status = "Infeasible" if infeasible else "Heuristic"
        result = ApproximateSolveResult(
            objective=objective,
            status=status,
            build_s=build_s,
            solve_s=solve_s,
            total_s=total_s,
            num_groups=len(self.groups),
            num_nodes=len(self.cost_bearing),
        )
        opt.profile["approximate"] = {
            "objective": result.objective,
            "status": result.status,
            "build_s": result.build_s,
            "solve_s": result.solve_s,
            "total_s": result.total_s,
            "num_groups": result.num_groups,
            "num_nodes": result.num_nodes,
        }
        if infeasible:
            violations = getattr(self, "_violated_constraints", [])
            detail = f" Violated constraints: {violations[:20]}" if violations else ""
            raise RuntimeError(
                "LokiSolver could not find a feasible assignment. "
                f"User constraints may be contradictory or the mesh too small.{detail}"
            )
        solution = opt._to_orig_solution(opt._extract_and_validate_solution())
        return result, solution
