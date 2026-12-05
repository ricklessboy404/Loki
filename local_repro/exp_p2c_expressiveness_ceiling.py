"""Experiment P2-C: Expressiveness Ceiling — Oracle Best Named (DP, TP+SP) vs Free Per-Op AutoParallel & Loki."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

import p2_compat

p2_compat.setup_env()

OUT_PATH = WORK.parent / "experiment_results" / "p2c_expressiveness_ceiling.json"

MESHES = {
    "dp8_tp1": {"shape": (8,), "names": ("dp",), "label": "DP=8, TP=1"},
    "dp4_tp2": {"shape": (4, 2), "names": ("dp", "tp"), "label": "DP=4, TP=2"},
    "dp2_tp4": {"shape": (2, 4), "names": ("dp", "tp"), "label": "DP=2, TP=4"},
    "dp1_tp8": {"shape": (1, 8), "names": ("dp", "tp"), "label": "DP=1, TP=8"},
}
SEQ_LENS = [2048, 8192, 16384, 32768]
GLOBAL_BATCH = 8
PARAM_MEM_HIGH = 0.25


def _build_llama8b_ac(max_seq_len: int):
    import torch
    from autoparallel._testing.models.llama3 import Transformer, TransformerModelArgs, apply_ac

    args = TransformerModelArgs(
        dim=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        ffn_dim_multiplier=1.3,
        multiple_of=1024,
        rope_theta=500000,
        vocab_size=128256,
        max_seq_len=max_seq_len,
    )

    class LlamaLoss(torch.nn.Module):
        def __init__(self, margs):
            super().__init__()
            self.model = Transformer(margs)

        def forward(self, tokens):
            logits = self.model(tokens)
            return torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                tokens[:, 1:].reshape(-1),
            )

    with torch.device("meta"):
        m = LlamaLoss(args)
        apply_ac(m.model, mode="selective", selective_ac_option="op")
    return m, args.vocab_size


def _group_mm_nodes_with_grads(nodes):
    fwd_nodes = [n for n in nodes if "nn_module_stack" in n.meta]
    bwd_nodes = [n for n in nodes if "fwd_nn_module_stack" in n.meta]
    if len(fwd_nodes) * 2 != len(bwd_nodes):
        raise RuntimeError(f"Expected 2x bwd nodes: fwd={len(fwd_nodes)}, bwd={len(bwd_nodes)}")
    res = {}
    for fwd_node in fwd_nodes:
        o = [b for b in bwd_nodes if fwd_node.meta["nn_module_stack"] == b.meta["fwd_nn_module_stack"]]
        if len(o) != 2:
            raise RuntimeError(f"Expected 2 grad nodes for {fwd_node.name}, got {len(o)}")
        res[fwd_node] = o
    return res


def _add_tp_sp_constraints(autop):
    """Apply canonical Megatron-style TP+SP constraints from AutoParallel's example_llama3.py."""
    import torch
    from torch.distributed.tensor import Partial, Replicate, Shard

    mm_nodes = autop.gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mm.default)
    einsum_nodes = autop.gm.graph.find_nodes(op="call_function", target=torch.ops.aten.einsum.default)
    if not ((len(mm_nodes) > 0) ^ (len(einsum_nodes) > 0)):
        raise RuntimeError(f"Unexpected mm/einsum counts: {len(mm_nodes)} / {len(einsum_nodes)}")
    feat_dim = 1 if len(mm_nodes) > 0 else 2
    tgt_nodes = mm_nodes + einsum_nodes
    fwd_bwd_groups = _group_mm_nodes_with_grads(tgt_nodes)
    fwd_nodes = list(fwd_bwd_groups.keys())
    if (len(fwd_nodes) - 1) % 7 != 0:
        raise RuntimeError(f"Expected 7n+1 fwd linear nodes, got {len(fwd_nodes)}")

    dim1 = 0 if feat_dim == 1 else 1
    dim2 = 1 if feat_dim == 1 else 0
    add_c = autop.sharding_optimizer.add_node_constraint
    for block in range(0, len(fwd_nodes) - 1, 7):
        blk = fwd_nodes[block : block + 7]
        for n in blk[:3] + blk[4:6]:
            add_c(n, (Shard(0), Shard(feat_dim)))
            add_c(n.all_input_nodes[0], (Shard(0), Replicate()))
            add_c(n.all_input_nodes[1], (Replicate(), Shard(1)))
            bw = fwd_bwd_groups[n]
            add_c(bw[0], (Partial(), Shard(dim1)))
            add_c(bw[1], (Shard(0), Partial()))
        for n in blk[3:4] + blk[6:7]:
            add_c(n, (Shard(0), Partial()))
            add_c(n.all_input_nodes[0], (Shard(0), Shard(feat_dim)))
            add_c(n.all_input_nodes[1], (Replicate(), Shard(0)))
            bw = fwd_bwd_groups[n]
            add_c(bw[0], (Partial(), Shard(dim2)))
            add_c(bw[1], (Shard(0), Shard(feat_dim)))

    if einsum_nodes:
        # Enforce Sequence Parallelism across non-TP residual/norm ops
        u0 = list(tgt_nodes[3].users)[0]
        add_c(u0, (Shard(0), Shard(1)))
        u1 = list(u0.users)[0]
        add_c(u1, (Shard(0), Shard(1)))


def _extract_skey(opt, eng):
    from controlled import strategy_key

    return {
        n.name: strategy_key(opt.strats[n].strategies[eng.cur_out[opt.node_map[n]]])
        for n in opt.strats
        if n.op != "output"
    }


def run_worker(mesh_id: str, seq_len: int, worker_mode: str):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from autoparallel.api import AutoParallel
    from autoparallel.approximate_sharding import ApproximateShardingSolver
    from autoparallel.cost_models.collective_runtime_estimation import set_nccl_topo_config
    from autoparallel.cost_models.nccl_cost_model import h100_topo_config
    from controlled import finalize
    from loki_plan import LokiSolver

    os.chdir(WORK)
    torch.set_num_threads(4)
    torch.manual_seed(20261126)
    p2_compat.set_simulated_device("NVIDIA H100 80GB HBM3", capability=(9, 0))
    set_nccl_topo_config(h100_topo_config(num_nodes=1, gpus_per_node=8))

    mcfg = MESHES[mesh_id]
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
    mesh = init_device_mesh("cuda", mcfg["shape"], mesh_dim_names=mcfg["names"])
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    in_constraint = [(Shard(0),) + (Replicate(),) * (mesh.ndim - 1)]

    m_model, vocab_size = _build_llama8b_ac(seq_len)
    in_fn = lambda: torch.randint(vocab_size, (GLOBAL_BATCH, seq_len), device="cuda")

    if worker_mode == "free_loki":
        with AutoParallel(
            m_model, in_fn, mesh, mp, cost_model="nccl", solver="approx", repeated_subgraphs=True
        ) as ap:
            ap.add_input_constraints(in_constraint)
            ap.add_parameter_memory_constraint(high=PARAM_MEM_HIGH)
            opt = ap.sharding_optimizer

            t0 = time.perf_counter()
            eng_free = ApproximateShardingSolver(opt)
            eng_free.get_solution(verbose=False)
            t_free = time.perf_counter() - t0
            _, val_free = finalize(eng_free)
            free_skey = _extract_skey(opt, eng_free)
            free_res = {
                "status": "OK",
                "objective_us": float(val_free),
                "objective_ms": float(val_free) / 1000.0,
                "solve_s": t_free,
                "groups": len(eng_free.groups),
                "total_nodes": len(free_skey),
            }

            t1 = time.perf_counter()
            eng_loki = LokiSolver(
                opt, old_assign=None, enable_coarsening=True, enable_fast_cost=True, bp_patience=35
            )
            eng_loki.get_solution(verbose=False)
            t_loki = time.perf_counter() - t1
            _, val_loki = finalize(eng_loki)
            loki_res = {
                "status": "OK",
                "objective_us": float(val_loki),
                "objective_ms": float(val_loki) / 1000.0,
                "solve_s": t_loki,
                "coarsen_stats": eng_loki.coarsen_stats,
                "gap_vs_free_pct": 100.0 * (val_loki - val_free) / val_free,
            }

        out = {
            "mesh_id": mesh_id,
            "mesh_label": mcfg["label"],
            "seq_len": seq_len,
            "free_per_op": free_res,
            "loki_coarsened": loki_res,
        }
        if mesh.ndim == 1:
            out["named_tp_sp"] = {
                "status": "OK",
                "note": "1D pure FSDP mesh: Named (DP=8, TP=1) matches Free 1D search space",
                "objective_us": free_res["objective_us"],
                "objective_ms": free_res["objective_ms"],
                "solve_s": free_res["solve_s"],
            }
        print("RESULT_JSON:" + json.dumps(out), flush=True)
        return

    if worker_mode == "named":
        try:
            with AutoParallel(
                m_model, in_fn, mesh, mp, cost_model="nccl", solver="approx", repeated_subgraphs=True
            ) as ap_n:
                ap_n.add_input_constraints(in_constraint)
                ap_n.add_parameter_memory_constraint(high=PARAM_MEM_HIGH)
                _add_tp_sp_constraints(ap_n)
                opt_n = ap_n.sharding_optimizer
                t2 = time.perf_counter()
                eng_n = ApproximateShardingSolver(opt_n)
                eng_n.get_solution(verbose=False)
                t_named = time.perf_counter() - t2
                _, val_named = finalize(eng_n)
                named_res = {
                    "status": "OK",
                    "objective_us": float(val_named),
                    "objective_ms": float(val_named) / 1000.0,
                    "solve_s": t_named,
                    "groups": len(eng_n.groups),
                }
        except Exception as e:
            named_res = {"status": "INFEASIBLE_OR_ERROR", "error": repr(e)}
        print("RESULT_JSON:" + json.dumps({"named_tp_sp": named_res}), flush=True)
        return

    raise ValueError(f"Unknown worker_mode: {worker_mode}")


def run_child_single(mesh_id: str, seq_len: int, worker_mode: str, timeout_s: int = 600) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", mesh_id, str(seq_len), worker_mode]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall_s": time.perf_counter() - t0}
    if proc.returncode != 0:
        return {"status": "ERROR", "stderr_tail": proc.stderr[-1500:]}
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            data = json.loads(line[len("RESULT_JSON:") :])
            data["status"] = "OK"
            return data
    return {"status": "ERROR", "stderr_tail": proc.stderr[-1500:]}


def run_mesh_for_seq(mesh_id: str, seq_len: int) -> dict:
    fl = run_child_single(mesh_id, seq_len, "free_loki", timeout_s=600)
    if fl.get("status") != "OK":
        return {"mesh_id": mesh_id, "mesh_label": MESHES[mesh_id]["label"], "seq_len": seq_len, **fl}
    if MESHES[mesh_id]["shape"] == (8,):
        return fl
    nm = run_child_single(mesh_id, seq_len, "named", timeout_s=600)
    if nm.get("status") == "OK":
        fl["named_tp_sp"] = nm["named_tp_sp"]
    else:
        fl["named_tp_sp"] = nm
    return fl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("MESH_ID", "SEQ_LEN", "MODE"))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker[0], int(args.worker[1]), args.worker[2])
        return

    existing_by_s = {}
    if args.skip_existing and OUT_PATH.exists():
        old_data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        for entry in old_data.get("by_seq_len", []):
            if all(m.get("status") == "OK" for m in entry["meshes"].values()):
                existing_by_s[entry["seq_len"]] = entry

    report = {
        "meta": {
            "model": "LLaMA-3-8B (32 layers, selective op AC)",
            "hardware": "8 x H100 NVSwitch (AutoParallel built-in NCCL cost model)",
            "global_batch": GLOBAL_BATCH,
            "param_memory_high": PARAM_MEM_HIGH,
            "seq_lens": SEQ_LENS,
        },
        "by_seq_len": [],
    }

    for seq_len in SEQ_LENS:
        if seq_len in existing_by_s:
            print(f"=== [P2-C] Reusing completed S={seq_len} ===", flush=True)
            report["by_seq_len"].append(existing_by_s[seq_len])
            OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
            continue

        print(f"=== [P2-C] Running S={seq_len} across 4 meshes in parallel ===", flush=True)
        mesh_results = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {pool.submit(run_mesh_for_seq, mid, seq_len): mid for mid in MESHES}
            for fut in as_completed(futs):
                mid = futs[fut]
                res = fut.result()
                mesh_results[mid] = res
                print(
                    f"  [{mid}] status={res.get('status')} "
                    f"free={res.get('free_per_op', {}).get('objective_ms')}ms "
                    f"loki={res.get('loki_coarsened', {}).get('objective_ms')}ms "
                    f"named={res.get('named_tp_sp', {}).get('objective_ms')}ms",
                    flush=True,
                )

        # Aggregate oracle best per family
        named_cands = [
            (mid, r["named_tp_sp"]["objective_ms"])
            for mid, r in mesh_results.items()
            if r.get("status") == "OK" and r.get("named_tp_sp", {}).get("status") == "OK"
        ]
        free_cands = [
            (mid, r["free_per_op"]["objective_ms"])
            for mid, r in mesh_results.items()
            if r.get("status") == "OK" and r.get("free_per_op", {}).get("status") == "OK"
        ]
        loki_cands = [
            (mid, r["loki_coarsened"]["objective_ms"])
            for mid, r in mesh_results.items()
            if r.get("status") == "OK" and r.get("loki_coarsened", {}).get("status") == "OK"
        ]

        oracle_named = min(named_cands, key=lambda x: x[1]) if named_cands else (None, None)
        best_free = min(free_cands, key=lambda x: x[1]) if free_cands else (None, None)
        best_loki = min(loki_cands, key=lambda x: x[1]) if loki_cands else (None, None)

        summary = {
            "oracle_best_named_mesh": oracle_named[0],
            "oracle_best_named_ms": oracle_named[1],
            "best_free_per_op_mesh": best_free[0],
            "best_free_per_op_ms": best_free[1],
            "best_loki_coarsened_mesh": best_loki[0],
            "best_loki_coarsened_ms": best_loki[1],
            "free_speedup_vs_oracle_named_pct": (
                100.0 * (oracle_named[1] - best_free[1]) / best_free[1]
                if oracle_named[1] and best_free[1]
                else None
            ),
            "loki_speedup_vs_oracle_named_pct": (
                100.0 * (oracle_named[1] - best_loki[1]) / best_loki[1]
                if oracle_named[1] and best_loki[1]
                else None
            ),
            "loki_step_time_diff_vs_free_pct": (
                100.0 * (best_loki[1] - best_free[1]) / best_free[1]
                if best_free[1] and best_loki[1]
                else None
            ),
        }
        print(f"  Summary S={seq_len}:", json.dumps(summary), flush=True)

        report["by_seq_len"].append({
            "seq_len": seq_len,
            "meshes": mesh_results,
            "summary": summary,
        })
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved P2-C results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
