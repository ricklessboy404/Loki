"""Experiment P2-A: Diagnose (1) B0-Replay vs B1-Full T_apply gap and (2) 763->191 coarsening breakdown."""
import functools
import json
import os
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import p2_compat

p2_compat.setup_env()

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import AutoConfig

from autoparallel.api import (
    AutoParallel,
    aot_compile_joint_with_descriptors,
    mark_fsdp_all_gather_recomputation,
)
from autoparallel.approximate_sharding import ApproximateShardingSolver, _UnionFind
from autoparallel.export_json import _extract_module_path, _get_phase
from controlled import finalize, strategy_key
from loki_apply import skip_redundant_gm_recompile, templated_apply_placement_common
from plan_3090 import TrainingLoss, calibrated_model
from loki_plan import LokiSolver, _is_strong_anchor, _node_global_bytes

OUT_PATH = WORK.parent / "experiment_results" / "p2a_diagnostics.json"

_VIEW_OPS = {
    "view",
    "_unsafe_view",
    "reshape",
    "permute",
    "transpose",
    "expand",
    "slice",
    "select",
    "split",
    "split_with_sizes",
    "squeeze",
    "unsqueeze",
    "contiguous",
    "alias",
    "t",
    "getitem",
    "clone",
    "as_strided",
}
_NORM_RED_OPS = {
    "native_layer_norm",
    "native_layer_norm_backward",
    "rms_norm",
    "_softmax",
    "_softmax_backward_data",
    "_log_softmax",
    "_log_softmax_backward_data",
    "mean",
    "sum",
    "var_mean",
}
_POINTWISE_OPS = {
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "silu",
    "silu_backward",
    "sigmoid",
    "sigmoid_backward",
    "tanh",
    "tanh_backward",
    "cos",
    "sin",
    "rsqrt",
    "sqrt",
    "pow",
    "exp",
    "log",
    "where",
    "eq",
    "ne",
    "lt",
    "gt",
    "le",
    "ge",
    "bitwise_or",
    "bitwise_and",
    "_to_copy",
    "to",
    "type_as",
    "dtype_cast",
    "cat",
    "zeros",
    "ones",
    "full",
    "arange",
    "scalar_tensor",
    "detach",
}


def _op_short_name(node: torch.fx.Node) -> str:
    if node.op != "call_function":
        return node.op
    t = node.target
    name = getattr(t, "_opname", getattr(t, "__name__", str(t)))
    if "." in name:
        name = name.split(".")[0]
    return name


def _op_category(node: torch.fx.Node) -> str:
    if _is_strong_anchor(node):
        return "strong_anchor"
    short = _op_short_name(node)
    if short in _VIEW_OPS:
        return "view_shape_slice"
    if short in _NORM_RED_OPS:
        return "norm_reduction"
    if short in _POINTWISE_OPS:
        return "elementwise_pointwise"
    return "other"


def _layer_id(node: torch.fx.Node):
    path = _extract_module_path(node) or ""
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", path)
    return int(m.group(1)) if m else None


def _inspect_lowered_graph(gm: torch.fx.GraphModule) -> dict:
    """Count ops, collectives, redistribution-related ops, and collective bytes in a lowered GraphModule."""
    collective_counts = Counter()
    collective_bytes = Counter()
    redist_helper_counts = Counter()
    op_counts = Counter()

    total_nodes = len(gm.graph.nodes)
    for n in gm.graph.nodes:
        if n.op != "call_function":
            op_counts[n.op] += 1
            continue
        op_counts["call_function"] += 1
        t_str = str(n.target)
        short = _op_short_name(n)

        if "c10d_functional" in t_str or "_dtensor" in t_str:
            collective_counts[t_str] += 1
            val = n.meta.get("val")
            if isinstance(val, torch.Tensor):
                collective_bytes[t_str] += int(val.numel() * val.element_size())
            elif isinstance(val, (tuple, list)):
                for x in val:
                    if isinstance(x, torch.Tensor):
                        collective_bytes[t_str] += int(x.numel() * x.element_size())
        elif short in {"split", "split_with_sizes", "chunk", "slice", "clone", "copy", "cat", "permute", "reshape", "view", "_unsafe_view", "contiguous"}:
            redist_helper_counts[short] += 1

    return {
        "total_nodes": total_nodes,
        "op_kind_counts": dict(op_counts),
        "collective_op_counts": dict(collective_counts),
        "total_collective_ops": sum(collective_counts.values()),
        "total_wait_tensor_ops": sum(v for k, v in collective_counts.items() if "wait_tensor" in k),
        "total_comm_primitives_excl_wait": sum(v for k, v in collective_counts.items() if "wait_tensor" not in k),
        "collective_bytes_by_op": dict(collective_bytes),
        "total_collective_bytes_excl_wait": sum(v for k, v in collective_bytes.items() if "wait_tensor" not in k),
        "redist_helper_op_counts": dict(redist_helper_counts),
        "total_redist_helper_ops": sum(redist_helper_counts.values()),
    }


def _run_native_apply(ap, sharding_placement):
    t0 = time.perf_counter()
    ap._apply_placement_common(sharding_placement)
    t1 = time.perf_counter()
    mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
    t2 = time.perf_counter()

    captured = {}
    orig_compiler = ap.compiler_fn

    def cap_compiler(fx_g, example_inputs, tag_forward=False):
        role = "fw" if tag_forward else "bw"
        captured[role] = _inspect_lowered_graph(fx_g)
        return orig_compiler(fx_g, example_inputs, tag_forward=tag_forward)

    fw_fn = functools.partial(cap_compiler, tag_forward=True)
    aot_compile_joint_with_descriptors(
        ap.joint_with_descriptors, fw_compiler=fw_fn, bw_compiler=cap_compiler
    )
    t3 = time.perf_counter()
    return {
        "apply_common_s": t1 - t0,
        "mark_fsdp_s": t2 - t1,
        "aot_compile_s": t3 - t2,
        "apply_total_s": t3 - t0,
        "parallel_gm": _inspect_lowered_graph(ap.parallel_gm),
        "fw_partition": captured.get("fw", {}),
        "bw_partition": captured.get("bw", {}),
    }


def _run_loki_apply(ap, sharding_placement):
    t0 = time.perf_counter()
    templated_apply_placement_common(ap, sharding_placement)
    t1 = time.perf_counter()
    mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
    t2 = time.perf_counter()
    fw_fn = functools.partial(ap.compiler_fn, tag_forward=True)
    with skip_redundant_gm_recompile():
        aot_compile_joint_with_descriptors(
            ap.joint_with_descriptors, fw_compiler=fw_fn, bw_compiler=ap.compiler_fn
        )
    t3 = time.perf_counter()
    return {
        "apply_common_s": t1 - t0,
        "mark_fsdp_s": t2 - t1,
        "aot_compile_s": t3 - t2,
        "apply_total_s": t3 - t0,
        "template_stats": getattr(ap, "_loki_apply_stats", {}),
        "parallel_gm": _inspect_lowered_graph(ap.parallel_gm),
    }


class InstrumentedLokiSolver(LokiSolver):
    """Instrument weak-operator contraction decisions and group composition."""

    def __init__(self, *args, **kwargs):
        self.contraction_records = []
        self.group_records = []
        super().__init__(*args, **kwargs)

    def _build_groups(self, paired_edges, flow_couplings):
        opt = self.opt
        n = len(opt.nodes)
        uf = _UnionFind(n)
        cluster_pairs = set(opt.cluster_links.items())
        for li, ri in cluster_pairs:
            uf.union(li, ri)
        for a, b, _ in paired_edges:
            uf.union(a, b)

        allow = defaultdict(lambda: defaultdict(set))
        adj = defaultdict(set)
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

        from torch._functorch._aot_autograd.fx_utils import get_param_nodes

        coupled = set()
        for a, b, _ in paired_edges:
            coupled.add(a)
            coupled.add(b)
        for producers in flow_couplings:
            coupled.update(producers)
        param_set = {opt.node_map[nd] for nd in get_param_nodes(opt.graph) if nd in opt.node_map}

        root_comp_size = defaultdict(int)
        for nd in opt.strats:
            if nd.op == "output":
                continue
            idx = opt.node_map[nd]
            if idx not in opt.cluster_links:
                root_comp_size[uf.find(idx)] += 1

        max_roots_per_group = 48
        if self.enable_coarsening:
            for v in sorted(self.cost_bearing):
                if v in coupled or v in self._pre_cast_nodes or v in param_set:
                    continue
                node = opt.nodes[v]
                if _is_strong_anchor(node):
                    continue
                edges = self.input_edges.get(v, [])
                if not edges:
                    continue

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
                    if all_zero_comm:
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

                    pnode = opt.nodes[p]
                    lp, lv = _layer_id(pnode), _layer_id(node)
                    if lp is not None and lv is not None:
                        locality = "same_layer" if lp == lv else "cross_layer"
                    elif lp is None and lv is None:
                        locality = "trunk_to_trunk"
                    else:
                        locality = "layer_to_trunk_boundary"
                    self.contraction_records.append({
                        "v_op": _op_short_name(node),
                        "v_cat": _op_category(node),
                        "v_phase": _get_phase(node),
                        "p_op": _op_short_name(pnode),
                        "p_cat": _op_category(pnode),
                        "locality": locality,
                        "zero_comm_verified": True,
                    })

        # Now call parent's grouping from scratch? Wait: parent's _build_groups would re-run if we didn't finish it.
        # Finish building groups identically to LokiSolver._build_groups:
        from autoparallel.approximate_sharding import _Group

        comps = defaultdict(list)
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

            # Classify retained group anchor
            root_nodes = [opt.nodes[m] for m in root_members]
            if any(m in param_set or opt.nodes[m].op in ("placeholder", "get_attr") for m in root_members):
                anchor = "parameter_or_placeholder"
            elif any(_is_strong_anchor(nd) for nd in root_nodes):
                anchor = "strong_compute_anchor"
            elif any(m in coupled or m in self._pre_cast_nodes for m in root_members):
                anchor = "coupled_or_dtype_cast"
            else:
                anchor = "uncontracted_weak_or_boundary"

            self.group_records.append({
                "gid": gid,
                "anchor_type": anchor,
                "root_count": len(root_members),
                "total_member_count": len(members),
                "domain": group.domain,
                "rep_op": _op_short_name(root_nodes[0]) if root_nodes else "none",
            })

        self.coarsen_stats = {
            "raw_groups_before_coarsening": raw_comps,
            "coarsened_groups_total": len(self.groups),
            "contracted_weak_root_nodes": contracted_weak,
            "frozen_unchanged_groups": 0,
            "frozen_tiny_byte_groups": 0,
            "active_groups_domain_gt_1": sum(1 for g in self.groups if g.domain > 1),
        }


def main():
    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)
    calibrated_model(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    def make_in(seq_len):
        return lambda: torch.randint(config.vocab_size, (4, seq_len), device="cuda")

    print("=== [P2-A] Step 1: Solve S=1024 and S=2048 ===", flush=True)
    with torch.device("meta"):
        m1k = TrainingLoss(config)
    with AutoParallel(
        m1k, make_in(1024), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap1k:
        ap1k.add_input_constraints([(Shard(0), Replicate())])
        ap1k.add_parameter_memory_constraint(high=0.25)
        opt1k = ap1k.sharding_optimizer
        eng1k = ApproximateShardingSolver(opt1k, candidate_limit=None)
        eng1k.get_solution(verbose=False)
        old_skey = {
            n.name: strategy_key(opt1k.strats[n].strategies[eng1k.cur_out[opt1k.node_map[n]]])
            for n in opt1k.strats
            if n.op != "output"
        }

    # Build S=2048 B1-Full placement
    with torch.device("meta"):
        m2k = TrainingLoss(config)
    with AutoParallel(
        m2k, make_in(2048), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap2k:
        ap2k.add_input_constraints([(Shard(0), Replicate())])
        ap2k.add_parameter_memory_constraint(high=0.25)
        opt2k = ap2k.sharding_optimizer
        eng_full = ApproximateShardingSolver(opt2k, candidate_limit=None)
        eng_full.get_solution(verbose=False)
        sp_full, val_full = finalize(eng_full)
        full_skey = {
            n.name: strategy_key(opt2k.strats[n].strategies[eng_full.cur_out[opt2k.node_map[n]]])
            for n in opt2k.strats
            if n.op != "output"
        }
        full_indices = {
            opt2k.node_map[n]: eng_full.cur_out[opt2k.node_map[n]]
            for n in opt2k.strats
            if n.op != "output"
        }

        # Match old_skey onto S=2048 optimizer
        replay_indices = {}
        unmatched = []
        for n in opt2k.strats:
            if n.op == "output":
                continue
            target_sk = old_skey.get(n.name)
            matches = [i for i, s in enumerate(opt2k.strats[n].strategies) if strategy_key(s) == target_sk]
            if len(matches) == 1:
                replay_indices[opt2k.node_map[n]] = matches[0]
            else:
                unmatched.append((n.name, len(matches)))
        if unmatched:
            raise RuntimeError(f"Unmatched replay nodes on S=2048: {unmatched[:5]}")

        diff_nodes = sum(1 for k in full_skey if full_skey[k] != old_skey[k])

        # Compute objective of replay assignment on S=2048
        from controlled import FixedSolver

        eng_rep = FixedSolver(opt2k, fixed=replay_indices)
        eng_rep.get_solution(verbose=False)
        _, val_replay = finalize(eng_rep)

        # Instrument coarsening (Mystery 2)
        print("=== [P2-A] Step 2: Instrument 763 -> 191 Coarsening ===", flush=True)
        t_c0 = time.perf_counter()
        eng_c = InstrumentedLokiSolver(
            opt2k, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35
        )
        eng_c.get_solution(verbose=False)
        t_coarsen_s = time.perf_counter() - t_c0
        _, val_coarsen = finalize(eng_c)

    # Lowering diagnostics in clean isolated AutoParallel contexts
    print("=== [P2-A] Step 3: Measure Native & Loki Lowering for B0-Replay vs B1-Full on S=2048 ===", flush=True)

    def build_sp_from_skey(ap_ctx, skey_map):
        opt = ap_ctx.sharding_optimizer
        concrete = {}
        for n in opt.strats:
            if n.op == "output":
                continue
            matches = [s for s in opt.strats[n].strategies if strategy_key(s) == skey_map[n.name]]
            concrete[n] = matches[0]
        return opt._to_orig_solution(concrete)

    with torch.device("meta"):
        mr_nat = TrainingLoss(config)
    with AutoParallel(
        mr_nat, make_in(2048), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap_rn:
        sp_rn = build_sp_from_skey(ap_rn, old_skey)
        native_replay = _run_native_apply(ap_rn, sp_rn)

    with torch.device("meta"):
        mf_nat = TrainingLoss(config)
    with AutoParallel(
        mf_nat, make_in(2048), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap_fn:
        sp_fn = build_sp_from_skey(ap_fn, full_skey)
        native_full = _run_native_apply(ap_fn, sp_fn)

    with torch.device("meta"):
        mr_loki = TrainingLoss(config)
    with AutoParallel(
        mr_loki, make_in(2048), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap_rl:
        sp_rl = build_sp_from_skey(ap_rl, old_skey)
        loki_replay = _run_loki_apply(ap_rl, sp_rl)

    with torch.device("meta"):
        mf_loki = TrainingLoss(config)
    with AutoParallel(
        mf_loki, make_in(2048), mesh, mp, cost_model="measured", solver="approx", repeated_subgraphs=True
    ) as ap_fl:
        sp_fl = build_sp_from_skey(ap_fl, full_skey)
        loki_full = _run_loki_apply(ap_fl, sp_fl)

    # Summarize Mystery 2
    cat_counts = Counter(r["v_cat"] for r in eng_c.contraction_records)
    phase_counts = Counter(r["v_phase"] for r in eng_c.contraction_records)
    loc_counts = Counter(r["locality"] for r in eng_c.contraction_records)
    top_ops = Counter(r["v_op"] for r in eng_c.contraction_records).most_common(15)
    anchor_counts = Counter(g["anchor_type"] for g in eng_c.group_records)
    root_sizes = sorted(g["root_count"] for g in eng_c.group_records)
    size_buckets = Counter(
        "1" if s == 1 else ("2-5" if s <= 5 else ("6-15" if s <= 15 else "16-48"))
        for s in root_sizes
    )

    result = {
        "meta": {
            "model": "Qwen3-0.6B (28 layers)",
            "mesh": "(2, 2) = 4 GPUs",
            "batch_size": 4,
            "transition": "S=1024 -> S=2048",
            "autoparallel_commit": "099ba29 (origin/kaijian/paper-submission)",
            "torch_version": torch.__version__,
        },
        "mystery1_replay_vs_full": {
            "node_placement_diffs_between_1k_and_2k": diff_nodes,
            "total_strategy_nodes": len(full_skey),
            "solver_objective_us": {
                "B0_replay_1k_on_2k": val_replay,
                "B1_full_2k": val_full,
                "replay_penalty_pct": 100.0 * (val_replay - val_full) / val_full,
            },
            "native_apply": {
                "B0_replay": native_replay,
                "B1_full": native_full,
                "delta_replay_minus_full": {
                    "apply_total_s": native_replay["apply_total_s"] - native_full["apply_total_s"],
                    "apply_common_s": native_replay["apply_common_s"] - native_full["apply_common_s"],
                    "aot_compile_s": native_replay["aot_compile_s"] - native_full["aot_compile_s"],
                    "parallel_gm_nodes": native_replay["parallel_gm"]["total_nodes"] - native_full["parallel_gm"]["total_nodes"],
                    "comm_primitives_excl_wait": (
                        native_replay["parallel_gm"]["total_comm_primitives_excl_wait"]
                        - native_full["parallel_gm"]["total_comm_primitives_excl_wait"]
                    ),
                    "collective_bytes_excl_wait": (
                        native_replay["parallel_gm"]["total_collective_bytes_excl_wait"]
                        - native_full["parallel_gm"]["total_collective_bytes_excl_wait"]
                    ),
                    "redist_helper_ops": (
                        native_replay["parallel_gm"]["total_redist_helper_ops"]
                        - native_full["parallel_gm"]["total_redist_helper_ops"]
                    ),
                },
            },
            "loki_apply": {
                "B0_replay": loki_replay,
                "B1_full": loki_full,
            },
        },
        "mystery2_coarsening_763_to_191": {
            "total_graph_nodes": len(opt2k.nodes),
            "coarsen_stats": eng_c.coarsen_stats,
            "coarsen_solve_s": t_coarsen_s,
            "objective_full_us": val_full,
            "objective_coarsen_us": val_coarsen,
            "objective_gap_pct": 100.0 * (val_coarsen - val_full) / val_full,
            "all_contractions_zero_comm_verified": all(r["zero_comm_verified"] for r in eng_c.contraction_records),
            "contracted_by_category": dict(cat_counts),
            "contracted_by_phase": dict(phase_counts),
            "contracted_by_locality": dict(loc_counts),
            "contracted_top_ops": [{"op": op, "count": cnt} for op, cnt in top_ops],
            "retained_groups_by_anchor_type": dict(anchor_counts),
            "retained_group_root_size_stats": {
                "min": root_sizes[0],
                "median": statistics.median(root_sizes),
                "mean": statistics.mean(root_sizes),
                "p90": root_sizes[int(0.9 * (len(root_sizes) - 1))],
                "max": root_sizes[-1],
                "buckets": dict(size_buckets),
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved P2-A diagnostics to {OUT_PATH}", flush=True)
    print(json.dumps({
        "replay_penalty_pct": result["mystery1_replay_vs_full"]["solver_objective_us"]["replay_penalty_pct"],
        "native_apply_delta": result["mystery1_replay_vs_full"]["native_apply"]["delta_replay_minus_full"],
        "coarsen_stats": result["mystery2_coarsening_763_to_191"]["coarsen_stats"],
        "contracted_by_category": result["mystery2_coarsening_763_to_191"]["contracted_by_category"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
