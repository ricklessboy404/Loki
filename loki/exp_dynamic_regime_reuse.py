"""Step-2 Feasibility Verification: Dynamic-Shape Intra-Regime Reuse (0 cloud cost).

Part A (Real local RTX 3060 6 GiB GPU, Mesh=(1,), 2-layer Qwen3 + TrainingLossMemorySafe):
  1. Compile ONE parallel model with AutoParallel(..., dynamic=True) at (B=4, S=512).
  2. Feed unseen shapes (B=4, S=384), (B=4, S=768), (B=4, S=1024), (B=2, S=512) WITHOUT
     re-tracing, re-solving, or re-lowering.
  3. Compare Loss & gradient norm against fresh static AutoParallel(dynamic=False) per shape.
  4. Wrap the dynamic parallel model in torch.compile(dynamic=True) and measure Dynamo
     recompilation count across all unseen shapes (via torch._dynamo.utils.counters).

Part B (FakeStore 4-GPU 2x2 Mesh, full 28-layer Qwen3-0.6B + TrainingLossMemorySafe):
  1. Check whether AutoParallel(..., dynamic=True) successfully lowers the 28-layer 2x2 model
     and preserves symbolic (B, S) in fw_code/bw_code without concretizing sequence length.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOCAL_REPRO = ROOT / "local_repro"
UPSTREAM = ROOT / "third_party" / "autoparallel"

for p in (str(UPSTREAM), str(ROOT), str(LOCAL_REPRO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(LOCAL_REPRO)


def _apply_local_torch211_shims():
    import inspect
    import torch
    import torch.distributed.tensor._dtensor_spec as dts
    import torch.distributed.tensor._ops.utils as dtu
    import torch.distributed.tensor._redistribute as red
    from torch.distributed.tensor._sharding_prop import _SingleDimStrategyInfo

    if not hasattr(dts, "_StridedShardNotDecodableError"):
        class _StridedShardNotDecodableError(Exception):
            pass

        dts._StridedShardNotDecodableError = _StridedShardNotDecodableError
    if not hasattr(red, "_redistribute_cost_sort_key"):
        red._redistribute_cost_sort_key = lambda cost: float(cost)
    if not hasattr(_SingleDimStrategyInfo, "allow_uneven_sharding"):
        _SingleDimStrategyInfo.allow_uneven_sharding = False
    if "allow_uneven_sharding" not in inspect.signature(dtu.expand_to_full_mesh_op_strategy).parameters:
        _orig_exp = dtu.expand_to_full_mesh_op_strategy

        def _wrapped_exp(*args, allow_uneven_sharding=None, **kwargs):
            return _orig_exp(*args, **kwargs)

        dtu.expand_to_full_mesh_op_strategy = _wrapped_exp

    import attention_mode
    from transformers.integrations import sdpa_attention

    attention_mode.repeat_kv_explicitly = lambda *a, **k: False
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    torch.cuda.get_device_name = lambda device=None: "A10G"
    torch.cuda.get_device_capability = lambda device=None: (8, 6)
    torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
    if not hasattr(torch.compiler.config, "compile_on_one_rank"):
        from torch.utils._config_module import Config, _ConfigEntry
        torch.compiler.config._config["compile_on_one_rank"] = _ConfigEntry(Config(default=False))


def _apply_autoparallel_dynamic_shims():
    import autoparallel.api as ap_api
    import autoparallel.apply_sharding as ap_as
    from torch.export import Dim

    if getattr(ap_api, "_loki_dyn_shim_applied", False):
        return
    ap_api._loki_dyn_shim_applied = True
    ap_api._APPLY_VIEW_MM_VIEW_PATTERN = False
    _orig_dyn_cap = ap_api._dynamo_graph_capture_for_export
    ap_api._dynamo_graph_capture_for_export = lambda mod, *a, **kw: _orig_dyn_cap(
        mod, *a, dynamic_shapes={"tokens": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC}}, **kw
    )
    _orig_loc = ap_as._localize_shape_arg

    def _safe_loc(node, shape_arg, output_spec):
        import torch
        res = _orig_loc(node, shape_arg, output_spec)
        from autoparallel.optimize_sharding import concretize_symint
        for i, s in enumerate(shape_arg):
            if isinstance(s, int) and s == -1:
                res[i] = -1
            elif isinstance(s, torch.SymInt) and i < len(res) and isinstance(res[i], torch.SymInt):
                # _orig_loc computed concrete local target in global_shape/mesh_size, then overwrote res[i] = s!
                # Compute expected local hint from node.meta["val"].shape divided by sharded mesh sizes:
                g_shape = [concretize_symint(x) for x in node.meta["val"].shape]
                loc_hint = g_shape[i]
                for msz, plc in zip(output_spec.mesh.shape, output_spec.placements):
                    if plc.is_shard() and plc.dim == i:
                        loc_hint = (loc_hint + msz - 1) // msz
                s_hint = concretize_symint(s)
                if isinstance(s_hint, int) and isinstance(loc_hint, int) and loc_hint > 0 and s_hint > loc_hint and s_hint % loc_hint == 0:
                    res[i] = s // (s_hint // loc_hint)
        return res

    ap_as._localize_shape_arg = _safe_loc


def _run_part_a_gpu() -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    _apply_autoparallel_dynamic_shims()
    from loki.models import TrainingLossMemorySafe

    print("\n=== Part A: Real RTX 3060 GPU (Mesh=(1,), 2-layer Qwen3, TrainingLossMemorySafe) ===", flush=True)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp",))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    cfg.num_hidden_layers = 2  # fit comfortably in 6 GiB RTX 3060

    torch.manual_seed(20261216)
    real_init_model = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective").to(dtype=torch.bfloat16, device="cuda")
    real_state = {k.replace("._checkpoint_wrapped_module", ""): v.detach().clone() for k, v in real_init_model.state_dict().items()}
    del real_init_model
    torch.cuda.empty_cache()

    def _copy_state(parallel_mod, state):
        parallel_mod.to_empty(device="cuda")
        with torch.no_grad():
            for name, p in parallel_mod.named_parameters():
                t = state[name.replace("._checkpoint_wrapped_module", "")]
                p.to_local().copy_(t.to(p.dtype))
            for name, b in parallel_mod.named_buffers():
                k = name.replace("._checkpoint_wrapped_module", "")
                if k in state:
                    t = state[k]
                    (b.to_local() if hasattr(b, "to_local") else b).copy_(t.to(b.dtype))

    with torch.device("meta"):
        meta_model = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    # 1. Build ONE dynamic=True parallel model at (B=4, S=512)
    t0 = time.perf_counter()
    with AutoParallel(
        meta_model,
        lambda: torch.randint(cfg.vocab_size, (4, 512), device="cuda"),
        mesh,
        mp_policy=mp,
        dynamic=True,
        solver="approx",
        cost_model="nccl",
    ) as autop:
        autop.add_input_constraints([(Shard(0),)])
        autop.add_output_constraints([(Replicate(),)])
        sp_dyn = autop.optimize_placement(verbose=False)
        dyn_model = autop.apply_placement(sp_dyn)
    dyn_compile_s = time.perf_counter() - t0
    _copy_state(dyn_model, real_state)
    dyn_init_state = {k: v.detach().clone() for k, v in dyn_model.state_dict().items()}
    print(f"Dynamic AutoParallel build at (B=4, S=512) took {dyn_compile_s:.2f}s", flush=True)

    test_shapes = [(4, 384), (4, 512), (4, 768), (4, 1024), (2, 512)]
    eager_results = []

    for b, s in test_shapes:
        torch.manual_seed(53000 + b * 10000 + s)
        inp = torch.randint(cfg.vocab_size, (b, s), device="cuda")

        # Run dynamic model (ZERO recompile!)
        dyn_model.load_state_dict(dyn_init_state, strict=True)
        dyn_model.zero_grad(set_to_none=True)
        t_d0 = time.perf_counter()
        loss_dyn = dyn_model(inp)
        loss_dyn.backward()
        torch.cuda.synchronize()
        dyn_step_s = time.perf_counter() - t_d0
        dyn_grad_norm = float(
            sum(p.grad.detach().float().pow(2).sum().item() for p in dyn_model.parameters() if p.grad is not None) ** 0.5
        )

        # Compare against fresh static AutoParallel(dynamic=False) for exact same (b, s)
        with torch.device("meta"):
            meta_ref = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")
        with AutoParallel(
            meta_ref,
            lambda b=b, s=s: torch.randint(cfg.vocab_size, (b, s), device="cuda"),
            mesh,
            mp_policy=mp,
            dynamic=False,
            solver="approx",
            cost_model="nccl",
        ) as autop_ref:
            autop_ref.add_input_constraints([(Shard(0),)])
            autop_ref.add_output_constraints([(Replicate(),)])
            sp_ref = autop_ref.optimize_placement(verbose=False)
            ref_model = autop_ref.apply_placement(sp_ref)
        ref_model.to_empty(device="cuda")
        ref_model.load_state_dict(dyn_init_state, strict=True)
        ref_model.zero_grad(set_to_none=True)
        loss_ref = ref_model(inp)
        loss_ref.backward()
        torch.cuda.synchronize()
        ref_grad_norm = float(
            sum(p.grad.detach().float().pow(2).sum().item() for p in ref_model.parameters() if p.grad is not None) ** 0.5
        )

        loss_diff = abs(float(loss_dyn.item()) - float(loss_ref.item()))
        grad_rel_diff = abs(dyn_grad_norm - ref_grad_norm) / max(ref_grad_norm, 1e-8)
        rec = {
            "batch": b,
            "seq_len": s,
            "dyn_step_s": round(dyn_step_s, 4),
            "loss_dyn": float(loss_dyn.item()),
            "loss_ref": float(loss_ref.item()),
            "loss_abs_diff": loss_diff,
            "dyn_grad_norm": dyn_grad_norm,
            "ref_grad_norm": ref_grad_norm,
            "grad_norm_rel_diff": grad_rel_diff,
        }
        eager_results.append(rec)
        print(
            f"  [Eager Reuse B={b} S={s:4d}] loss_dyn={rec['loss_dyn']:.6f} vs ref={rec['loss_ref']:.6f} "
            f"(diff={loss_diff:.2e}, grad_rel_diff={grad_rel_diff:.2e}, step={dyn_step_s:.3f}s)",
            flush=True,
        )
        del ref_model
        torch.cuda.empty_cache()

    # 2. Test torch.compile(dynamic=True, backend="eager") on top of dyn_model
    print("\n--- Testing torch.compile(dynamic=True, backend='eager') across unseen shapes ---", flush=True)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    # Use backend="eager" on Windows (no Triton) to measure Dynamo recompile frames across shapes
    compiled_model = torch.compile(dyn_model, backend="eager", dynamic=True)
    compile_results = []
    for step_idx, (b, s) in enumerate(test_shapes):
        torch.manual_seed(53000 + b * 10000 + s)
        inp = torch.randint(cfg.vocab_size, (b, s), device="cuda")
        dyn_model.load_state_dict(dyn_init_state, strict=True)
        dyn_model.zero_grad(set_to_none=True)

        recomp_before = dict(torch._dynamo.utils.counters.get("frames", {}))
        t_c0 = time.perf_counter()
        try:
            loss_c = compiled_model(inp)
            loss_c.backward()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_c0
            recomp_after = dict(torch._dynamo.utils.counters.get("frames", {}))
            ok = True
            err = None
            lval = float(loss_c.item())
        except Exception as exc:
            dt = time.perf_counter() - t_c0
            recomp_after = dict(torch._dynamo.utils.counters.get("frames", {}))
            ok = False
            err = f"{type(exc).__name__}: {exc}"
            lval = None

        calls_delta = recomp_after.get("calls", 0) - recomp_before.get("calls", 0)
        ok_delta = recomp_after.get("ok", 0) - recomp_before.get("ok", 0)
        rec = {
            "step": step_idx,
            "batch": b,
            "seq_len": s,
            "ok": ok,
            "error": err,
            "step_s": round(dt, 4),
            "loss": lval,
            "new_compiled_frames": ok_delta,
            "total_frames_ok": recomp_after.get("ok", 0),
        }
        compile_results.append(rec)
        print(
            f"  [Compiled B={b} S={s:4d}] ok={ok} step={dt:.3f}s new_frames={ok_delta} total_ok={rec['total_frames_ok']} err={err}",
            flush=True,
        )

    dist.destroy_process_group()
    return {
        "dyn_compile_s": dyn_compile_s,
        "eager_results": eager_results,
        "compile_results": compile_results,
    }


def _run_part_b_2x2_symbolic() -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    _apply_autoparallel_dynamic_shims()
    from loki.models import TrainingLossMemorySafe
    import plan_3090

    print("\n=== Part B: FakeStore 2x2 Mesh, 28-layer Qwen3-0.6B dynamic=True lowering ===", flush=True)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    plan_3090.calibrated_model(4)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    with torch.device("meta"):
        meta_model = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    t0 = time.perf_counter()
    with AutoParallel(
        meta_model,
        lambda: torch.randint(cfg.vocab_size, (4, 4096), device="cuda"),
        mesh,
        mp_policy=mp,
        dynamic=True,
        solver="approx",
        cost_model="measured",
    ) as autop:
        autop.add_input_constraints([(Shard(0), Replicate())])
        autop.add_output_constraints([(Replicate(), Replicate())])
        autop.add_parameter_memory_constraint(low=0.0, high=0.25)
        sp = autop.optimize_placement(verbose=False)
        t_opt = time.perf_counter() - t0
        t1 = time.perf_counter()
        autop.apply_placement(sp)
        t_apply = time.perf_counter() - t1

        pgm = autop.parallel_gm
        # Inspect whether input/activation shapes in parallel_gm are still symbolic
        ph_shapes = [
            (n.name, [str(x) for x in n.meta["val"].shape])
            for n in pgm.graph.nodes
            if n.op == "placeholder" and hasattr(n.meta.get("val"), "shape")
        ]
        sym_phs = [p for p in ph_shapes if any("s" in dim for dim in p[1])]
        code_sample_has_4096 = "4096" in pgm.code
        code_has_sym_size = "sym_size" in pgm.code

    dist.destroy_process_group()
    res = {
        "optimize_s": round(t_opt, 3),
        "apply_s": round(t_apply, 3),
        "total_placeholders": len(ph_shapes),
        "symbolic_placeholders": sym_phs[:10],
        "symbolic_placeholder_count": len(sym_phs),
        "parallel_gm_has_literal_4096": code_sample_has_4096,
        "parallel_gm_has_sym_size": code_has_sym_size,
    }
    print(f"  2x2 28L Qwen3-0.6B dynamic=True: opt={t_opt:.2f}s, apply={t_apply:.2f}s, sym_phs={len(sym_phs)}, has_4096={code_sample_has_4096}, has_sym_size={code_has_sym_size}", flush=True)
    return res


def main():
    _apply_local_torch211_shims()
    import torch

    torch.set_num_threads(8)
    part_b_only = "--part-b-only" in sys.argv
    out_path = ROOT / "experiment_results" / "exp_dynamic_regime_reuse.json"
    if part_b_only:
        part_b = _run_part_b_2x2_symbolic()
        print("PART_B_RESULT:", json.dumps(part_b, indent=2), flush=True)
        return
    part_a = _run_part_a_gpu()
    part_b = _run_part_b_2x2_symbolic()

    out = {"part_a_gpu": part_a, "part_b_2x2_symbolic": part_b}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
