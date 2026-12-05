"""Experiment E3: Templated Sharding Lowering Speedup + L1/L2/L3/L4 Strict Consistency Suite."""
import argparse
import collections
import cProfile
import functools
import io
import json
import os
import pstats
import sys
import time
from datetime import timedelta
from pathlib import Path

WORK = Path(__file__).resolve().parent
sys.path[:0] = [str(WORK / "upstream"), str(WORK)]

import torch
import torch.distributed as dist
from torch._functorch._aot_autograd.fx_utils import get_named_param_nodes, get_plain_input_and_grad_nodes
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.export._tree_utils import reorder_kwargs
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import AutoConfig

import autoparallel.api as ap_api
from autoparallel.api import (
    AutoParallel,
    _check_forward_args,
    aot_compile_joint_with_descriptors,
    flatten_and_convert_inputs_to_local_shapes,
    make_parallel_module,
    mark_fsdp_all_gather_recomputation,
)
from autoparallel.approximate_sharding import ApproximateShardingSolver
from autoparallel.graph_passes.graph_utils import is_collective
from controlled import assignment
from plan_3090 import TrainingLoss, calibrated_model
from runtime_helpers import initialize, local_tokens
from sepia_apply import templated_apply_placement_common


def cuda_sync():
    if torch.cuda.is_available() and dist.get_backend() == "nccl":
        with unset_fake_temporarily():
            torch.cuda.synchronize()


def apply_no_fwd(ap, sharding_placement, use_sepia_template: bool, profile_aot: bool = False):
    timings = {}
    cuda_sync()
    t0 = time.perf_counter()
    if use_sepia_template:
        sharded_param_dict, sharded_buffer_dict = templated_apply_placement_common(ap, sharding_placement)
        timings["sepia_detail"] = getattr(ap, "_sepia_apply_stats", {})
    else:
        sharded_param_dict, sharded_buffer_dict = ap._apply_placement_common(sharding_placement)
    cuda_sync()
    t1 = time.perf_counter()
    timings["apply_common_s"] = t1 - t0

    mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
    cuda_sync()
    t2 = time.perf_counter()
    timings["mark_fsdp_s"] = t2 - t1

    fw_G = bw_G = None
    orig_compiler = ap.compiler_fn
    def capture_compiler(fx_g, example_inputs, tag_forward=False):
        nonlocal fw_G, bw_G
        if tag_forward:
            fw_G = fx_g
        else:
            bw_G = fx_g
        return orig_compiler(fx_g, example_inputs, tag_forward=tag_forward)

    fw_compiler_fn = functools.partial(capture_compiler, tag_forward=True)
    if profile_aot:
        pr = cProfile.Profile()
        pr.enable()
    ap.parallel_model_fn = parallel_model_fn = aot_compile_joint_with_descriptors(
        ap.joint_with_descriptors, fw_compiler=fw_compiler_fn, bw_compiler=capture_compiler
    )
    if profile_aot:
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumtime").print_stats(15)
        timings["aot_profile_top"] = s.getvalue().splitlines()[4:21]
    cuda_sync()
    t3 = time.perf_counter()
    timings["aot_compile_joint_s"] = t3 - t2
    timings["apply_total_no_alloc_s"] = t3 - t0
    ap._captured_fw_gm = fw_G
    ap._captured_bw_gm = bw_G

    graph_param_fqns = list(ap.joint_with_descriptors.params_spec)
    graph_buffer_fqns = list(ap.joint_with_descriptors.buffers_spec)
    input_nodes = get_plain_input_and_grad_nodes(ap.gm.graph)
    solved_input_placements = []
    for desc in sorted(input_nodes, key=lambda d: d.idx):
        node, _ = input_nodes[desc]
        solved_input_placements.append(tuple(sharding_placement[node].output_specs.placements))
    expected_inputs, dynamic_dims = flatten_and_convert_inputs_to_local_shapes(
        ap._traced_inputs, solved_input_placements, ap.mesh
    )
    trace_in_spec = torch.utils._pytree.tree_flatten(
        (tuple(ap._traced_inputs.args), ap._traced_inputs.kwargs)
    )[1]
    has_traced_kwargs = bool(ap._traced_inputs.kwargs)

    def forward(self, *args, **kwargs):
        if has_traced_kwargs or kwargs:
            if kwargs:
                kwargs = reorder_kwargs(kwargs, trace_in_spec)
            flat_args, _ = torch.utils._pytree.tree_flatten((args, kwargs))
        else:
            flat_args, _ = torch.utils._pytree.tree_flatten(args)
            if len(flat_args) != len(expected_inputs):
                flat_args, _ = torch.utils._pytree.tree_flatten((args, kwargs))
        _check_forward_args(flat_args, expected_inputs, dynamic_dims)
        params = [self.get_parameter(fqn).to_local() for fqn in graph_param_fqns] + [
            self.get_buffer(fqn).to_local() for fqn in graph_buffer_fqns
        ]
        if has_traced_kwargs:
            out = parallel_model_fn(*params, *args, **kwargs)
        else:
            out = parallel_model_fn([*params, *flat_args])
        del params
        return out

    ap.parallel_model = make_parallel_module(
        ap.model, sharded_param_dict, sharded_buffer_dict, forward_fn=forward
    )
    return ap.parallel_model, timings


def extract_graph_audit_sig(gm: torch.fx.GraphModule, check_params: bool = False):
    phs = []
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            v = n.meta.get("val")
            vs = (tuple(int(x) for x in v.shape), tuple(int(x) for x in v.stride()), str(v.dtype)) if isinstance(v, torch.Tensor) else str(type(v))
            phs.append((n.name, str(n.target), vs))

    out_n = next(n for n in gm.graph.nodes if n.op == "output")
    outs = []
    for x in torch.utils._pytree.tree_flatten(out_n.args[0])[0]:
        if isinstance(x, torch.fx.Node):
            v = x.meta.get("val")
            vs = (tuple(int(s) for s in v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else str(type(v))
            outs.append(vs)
        else:
            outs.append(str(x))

    op_hist = collections.Counter()
    collectives = []
    call_seq = []
    for n in gm.graph.nodes:
        if n.op == "call_function":
            tname = str(n.target)
            op_hist[tname] += 1
            v = n.meta.get("val")
            vs = (tuple(int(s) for s in v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else None
            call_seq.append((tname, vs))
            if is_collective(n):
                non_node_args = [a for a in n.args if not isinstance(a, torch.fx.Node)]
                collectives.append((tname, vs, str(non_node_args)))

    param_consumer_layers = {}
    if check_params:
        fqn_to_ph = get_named_param_nodes(gm.graph)
        ph_to_fqn = {v: k for k, v in fqn_to_ph.items()}
        for ph, fqn in ph_to_fqn.items():
            # BFS through single-input cast/collective chains to first multi-input compute ops
            q = [ph]
            seen = {ph}
            layers_touched = set()
            while q:
                cur = q.pop(0)
                for u in cur.users:
                    if u in seen:
                        continue
                    seen.add(u)
                    if len(u.all_input_nodes) == 1:
                        q.append(u)
                    else:
                        stk = str(u.meta.get("nn_module_stack", ""))
                        import re
                        m = re.search(r"layers\.(\d+)", stk)
                        if m:
                            layers_touched.add(int(m.group(1)))
            param_consumer_layers[fqn] = sorted(layers_touched)

    return {
        "placeholders": phs,
        "outputs": outs,
        "num_call_nodes": len(call_seq),
        "op_hist": dict(sorted(op_hist.items())),
        "call_seq": call_seq,
        "collectives": collectives,
        "param_consumer_layers": param_consumer_layers,
    }


def run_l1_audit_single_proc(cards: int, seq_len: int):
    os.chdir(WORK)
    torch.set_num_threads(8)
    torch.manual_seed(20261126)
    calibrated_model(cards)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=cards)
    try:
        shape, names = ((2,), ("outer",)) if cards == 2 else ((2, 2), ("outer", "inner"))
        mesh = init_device_mesh("cuda", shape, mesh_dim_names=names)
        config = AutoConfig.from_pretrained("qwen", local_files_only=True)

        results = {}
        raw_sigs = {}
        for variant, use_sepia in [("B1-Native", False), ("E3-Sepia", True)]:
            torch.manual_seed(20261126)
            with torch.device("meta"):
                model = TrainingLoss(config)
            def inputs():
                return torch.randint(config.vocab_size, (4, seq_len), device="cuda")

            with AutoParallel(
                model, inputs, mesh,
                MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                cost_model="measured", solver="approx", repeated_subgraphs=True,
            ) as ap:
                ap.add_input_constraints([(Shard(0),) + (Replicate(),) * (len(shape) - 1)])
                ap.add_parameter_memory_constraint(high=1.0 / cards)
                opt = ap.sharding_optimizer
                if cards == 4 and seq_len == 2048 and (WORK / "results" / "full.exact.json").exists():
                    vals = assignment(opt, WORK / "results" / "full.exact.json")
                    concrete = {opt.nodes[v]: opt.strats[opt.nodes[v]].strategies[o] for v, o in vals.items()}
                    sol = opt._to_orig_solution(concrete)
                else:
                    # Cache 2-card plan across both variants so they lower the EXACT same sharding_placement
                    cache_plan_path = WORK / "results" / f"_tmp_l1_{cards}_{seq_len}.exact.json"
                    if not cache_plan_path.exists():
                        from controlled import save_exact
                        eng = ApproximateShardingSolver(opt, candidate_limit=None)
                        eng.get_solution(verbose=False)
                        save_exact(opt, eng, cache_plan_path)
                    vals = assignment(opt, cache_plan_path)
                    concrete = {opt.nodes[v]: opt.strats[opt.nodes[v]].strategies[o] for v, o in vals.items()}
                    sol = opt._to_orig_solution(concrete)

                _, timings = apply_no_fwd(ap, sol, use_sepia_template=use_sepia, profile_aot=False)
                sig_joint = extract_graph_audit_sig(ap.parallel_gm, check_params=True)
                sig_fw = extract_graph_audit_sig(ap._captured_fw_gm, check_params=False)
                sig_bw = extract_graph_audit_sig(ap._captured_bw_gm, check_params=False)
                raw_sigs[variant] = (sig_joint, sig_fw, sig_bw)
                results[variant] = {
                    "timings": timings,
                    "joint_call_nodes": sig_joint["num_call_nodes"],
                    "joint_collectives": len(sig_joint["collectives"]),
                    "fw_call_nodes": sig_fw["num_call_nodes"],
                    "bw_call_nodes": sig_bw["num_call_nodes"],
                }

        sj_b, sf_b, sb_b = raw_sigs["B1-Native"]
        sj_e, sf_e, sb_e = raw_sigs["E3-Sepia"]

        # Verify zero cross-layer parameter binding errors: every layers.X.* param only touches layer X
        cross_layer_bugs = []
        for fqn, touched in sj_e["param_consumer_layers"].items():
            import re
            m = re.search(r"layers\.(\d+)\.", fqn)
            if m:
                expected_l = int(m.group(1))
                if touched != [expected_l]:
                    cross_layer_bugs.append((fqn, expected_l, touched))

        l1_report = {
            "cards": cards,
            "seq_len": seq_len,
            "placeholders_exact_match": sj_b["placeholders"] == sj_e["placeholders"],
            "outputs_exact_match": sj_b["outputs"] == sj_e["outputs"],
            "op_hist_exact_match": sj_b["op_hist"] == sj_e["op_hist"],
            "op_hist_diff": {
                k: (sj_b["op_hist"].get(k, 0), sj_e["op_hist"].get(k, 0))
                for k in set(sj_b["op_hist"]) | set(sj_e["op_hist"])
                if sj_b["op_hist"].get(k, 0) != sj_e["op_hist"].get(k, 0)
            },
            "call_seq_exact_match": sj_b["call_seq"] == sj_e["call_seq"],
            "joint_collectives_exact_match": sj_b["collectives"] == sj_e["collectives"],
            "fw_collectives_exact_match": sf_b["collectives"] == sf_e["collectives"],
            "bw_collectives_exact_match": sb_b["collectives"] == sb_e["collectives"],
            "param_consumer_layers_exact_match": sj_b["param_consumer_layers"] == sj_e["param_consumer_layers"],
            "cross_layer_binding_bugs": cross_layer_bugs,
            "variants": results,
            "speedup_apply_common_x": results["B1-Native"]["timings"]["apply_common_s"] / results["E3-Sepia"]["timings"]["apply_common_s"],
            "speedup_apply_total_x": results["B1-Native"]["timings"]["apply_total_no_alloc_s"] / results["E3-Sepia"]["timings"]["apply_total_no_alloc_s"],
        }
        return l1_report
    finally:
        dist.destroy_process_group()


def _cmp_grads(ga, gb, device):
    """Max abs / max rel (vs tensor max-abs) gradient difference, plus count of bitwise-identical tensors."""
    max_abs, max_rel, eq = 0.0, 0.0, 0
    for k in ga:
        diff = (ga[k] - gb[k]).abs()
        ma = float(diff.max().item()) if diff.numel() else 0.0
        denom = float(ga[k].abs().max().item()) if ga[k].numel() else 1.0
        max_abs = max(max_abs, ma)
        max_rel = max(max_rel, ma / max(denom, 1e-12))
        eq += int(ma == 0.0)
    t = torch.tensor([max_abs, max_rel], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    e = torch.tensor([float(eq)], device=device, dtype=torch.float64)
    dist.all_reduce(e, op=dist.ReduceOp.MIN)
    return {"max_abs": float(t[0]), "max_rel": float(t[1]), "bitwise_equal_tensors_min_over_ranks": int(e[0]), "n_tensors": len(ga)}


def _cmp_params(pa, pb, device):
    """Relative L2 distance and max abs difference of all local parameter shards after the 20 training steps."""
    num, den, mx = 0.0, 0.0, 0.0
    for k in pa:
        d = pa[k] - pb[k]
        num += float(d.pow(2).sum(dtype=torch.float64))
        den += float(pa[k].pow(2).sum(dtype=torch.float64))
        mx = max(mx, float(d.abs().max()) if d.numel() else 0.0)
    t = torch.tensor([num, den], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    m = torch.tensor([mx], device=device, dtype=torch.float64)
    dist.all_reduce(m, op=dist.ReduceOp.MAX)
    return {"rel_l2": (float(t[0]) / max(float(t[1]), 1e-30)) ** 0.5, "max_abs": float(m[0])}


def run_nccl_l2_l3(cards: int, seq_len: int, steps: int = 20):
    os.chdir(WORK)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world_size == cards
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15), device_id=device)
    shape, names = ((2,), ("outer",)) if cards == 2 else ((2, 2), ("outer", "inner"))
    mesh = init_device_mesh("cuda", shape, mesh_dim_names=names)
    calibrated_model(cards)
    config = AutoConfig.from_pretrained("qwen", local_files_only=True)

    cache_plan_path = WORK / "results" / ("full.exact.json" if (cards == 4 and seq_len == 2048) else f"_tmp_l1_{cards}_{seq_len}.exact.json")

    runs_out = {}
    grad_snapshots = {}
    param_snapshots = {}

    # B1-Native-B is an independent second native run: it measures the run-to-run noise floor
    # (NCCL reduction order / bf16 non-associativity) that any Sepia-vs-native difference must be compared to.
    for variant, use_sepia in [("B1-Native", False), ("B1-Native-B", False), ("E3-Sepia", True)]:
        torch.manual_seed(20261126)
        torch.cuda.manual_seed_all(20261126)
        with torch.device("meta"):
            model = TrainingLoss(config)
        def inputs():
            return torch.randint(config.vocab_size, (4, seq_len), device="cuda")

        with AutoParallel(
            model, inputs, mesh,
            MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            cost_model="measured", solver="approx", repeated_subgraphs=True,
        ) as ap:
            ap.add_input_constraints([(Shard(0),) + (Replicate(),) * (len(shape) - 1)])
            ap.add_parameter_memory_constraint(high=1.0 / cards)
            opt = ap.sharding_optimizer
            vals = assignment(opt, cache_plan_path)
            concrete = {opt.nodes[v]: opt.strats[opt.nodes[v]].strategies[o] for v, o in vals.items()}
            sol = opt._to_orig_solution(concrete)

            with unset_fake_temporarily():
                torch.cuda.synchronize()
                dist.barrier()
            t_s = time.perf_counter()
            mod, timings = apply_no_fwd(ap, sol, use_sepia_template=use_sepia, profile_aot=False)
            with unset_fake_temporarily():
                torch.cuda.synchronize()
                dist.barrier()
            t_graph_wall = time.perf_counter() - t_s

        torch.cuda.synchronize()
        t_a0 = time.perf_counter()
        mod.to_empty(device="cuda")
        torch.cuda.synchronize()
        t_alloc = time.perf_counter() - t_a0

        # Deterministic weight initialization
        torch.manual_seed(20261126)
        reference = TrainingLoss(config)
        initialize(mod, reference, mesh, device)
        del reference
        torch.cuda.empty_cache()

        # L2: Single-step forward + backward gradient capture BEFORE optimizer.step()
        toks0 = local_tokens(config, 4, seq_len, 0, mesh, device)
        loss0 = mod(toks0)
        loss0.backward()
        torch.cuda.synchronize()
        loss0_val = float((loss0.detach().full_tensor() if isinstance(loss0, DTensor) else loss0.detach()).item())

        grads = {}
        for name, p in mod.named_parameters():
            g_loc = (p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).detach().float().cpu().clone()
            grads[name] = g_loc
        grad_snapshots[variant] = grads

        # L3: Run 20 full Adam steps from clean init
        mod.zero_grad(set_to_none=True)
        torch.manual_seed(20261126)
        reference = TrainingLoss(config)
        initialize(mod, reference, mesh, device)
        del reference
        optimizer = torch.optim.Adam(mod.parameters(), lr=1e-4, foreach=False)
        losses = []
        step_times = []
        for s_idx in range(steps):
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            toks = local_tokens(config, 4, seq_len, s_idx, mesh, device)
            loss = mod(toks)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - ts0)
            lv = float((loss.detach().full_tensor() if isinstance(loss, DTensor) else loss.detach()).item())
            losses.append(lv)

        param_snapshots[variant] = {
            n: (p.to_local() if isinstance(p, DTensor) else p).detach().float().cpu().clone()
            for n, p in mod.named_parameters()
        }
        runs_out[variant] = {
            "apply_wall_s": t_graph_wall + t_alloc,
            "apply_graph_wall_s": t_graph_wall,
            "alloc_s": t_alloc,
            "timings": timings,
            "step0_loss": loss0_val,
            "losses_20": losses,
            "mean_step_s_last15": sum(step_times[5:]) / max(1, len(step_times[5:])),
        }
        del mod, optimizer
        torch.cuda.empty_cache()

    # Compare L2 gradients on every rank, then reduce max across ranks
    g_b = grad_snapshots["B1-Native"]
    g_e = grad_snapshots["E3-Sepia"]
    assert set(g_b.keys()) == set(g_e.keys())
    max_abs = 0.0
    max_rel = 0.0
    exact_equal = 0
    for k in g_b:
        diff = (g_b[k] - g_e[k]).abs()
        ma = float(diff.max().item()) if diff.numel() > 0 else 0.0
        denom = float(g_b[k].abs().max().item()) if g_b[k].numel() > 0 else 1.0
        mr = ma / max(denom, 1e-12)
        if ma == 0.0:
            exact_equal += 1
        max_abs = max(max_abs, ma)
        max_rel = max(max_rel, mr)

    stat_t = torch.tensor([max_abs, max_rel, float(exact_equal)], device=device, dtype=torch.float64)
    dist.all_reduce(stat_t, op=dist.ReduceOp.MAX)
    min_eq = torch.tensor([float(exact_equal)], device=device, dtype=torch.float64)
    dist.all_reduce(min_eq, op=dist.ReduceOp.MIN)

    control = {}
    for a, b in [("B1-Native", "B1-Native-B"), ("B1-Native", "E3-Sepia"), ("B1-Native-B", "E3-Sepia")]:
        control[f"grad_{a}_vs_{b}"] = _cmp_grads(grad_snapshots[a], grad_snapshots[b], device)
        control[f"param20_{a}_vs_{b}"] = _cmp_params(param_snapshots[a], param_snapshots[b], device)

    if rank == 0:
        losses_b = runs_out["B1-Native"]["losses_20"]
        losses_e = runs_out["E3-Sepia"]["losses_20"]
        loss_diffs = [abs(a - b) for a, b in zip(losses_b, losses_e)]
        out = {
            "cards": cards,
            "seq_len": seq_len,
            "steps": steps,
            "l2_single_step_loss_diff": abs(runs_out["B1-Native"]["step0_loss"] - runs_out["E3-Sepia"]["step0_loss"]),
            "l2_grad_max_abs_diff_across_ranks": float(stat_t[0].item()),
            "l2_grad_max_rel_diff_across_ranks": float(stat_t[1].item()),
            "l2_exact_bitwise_equal_param_grads": int(min_eq[0].item()),
            "l2_total_param_tensors": len(g_b),
            "l3_max_loss_diff_20_steps": max(loss_diffs),
            "l3_loss_diffs_per_step": loss_diffs,
            "control": control,
            "variants": runs_out,
            "wall_speedup_apply_x": runs_out["B1-Native"]["apply_wall_s"] / runs_out["E3-Sepia"]["apply_wall_s"],
        }
        out_file = WORK / "results" / f"e3_nccl_{cards}gpu_{seq_len}.json"
        out_file.write_text(json.dumps(out, indent=2))
        print(f"=== E3 NCCL {cards}GPU L={seq_len} RESULT ===", flush=True)
        print(json.dumps(out, indent=2), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["l1", "nccl"], required=True)
    p.add_argument("--cards", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()
    if args.mode == "l1":
        rep = run_l1_audit_single_proc(args.cards, args.seq_len)
        out_f = WORK / "results" / f"e3_l1_audit_{args.cards}gpu_{args.seq_len}.json"
        out_f.write_text(json.dumps(rep, indent=2))
        print(f"=== E3 L1 AUDIT {args.cards}GPU L={args.seq_len} ===", flush=True)
        print(json.dumps(rep, indent=2), flush=True)
    else:
        run_nccl_l2_l3(args.cards, args.seq_len, args.steps)
