"""Step-1 Local Check: Verify loki/handoff.py pack_code & bind_code on a 2x2 symbolic dynamic=True graph (0 cloud cost).

Checks:
1. Whether rank_generic_sharding(mesh) + pack_code_from_compilers() succeeds on the 28-layer
   Qwen3-0.6B (2x2 mesh, S=4096, dynamic=True) graph without hardcoded '4096' in fw_code/bw_code.
2. Whether bind_code() succeeds on Rank 0 (FakeStore) and what forward/backward signatures
   and non-tensor globals are generated.
3. Also tests Mesh=(1,) on real local RTX 3060 GPU with pack_code + bind_code across unseen
   shapes (B=4, S=384/512/768/1024) and (B=2, S=512) to verify end-to-end execution through
   _LokiCodeFn!
"""
from __future__ import annotations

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


def _check_gpu_1rank_handoff() -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    from loki.exp_dynamic_regime_reuse import _apply_autoparallel_dynamic_shims
    from loki.handoff import bind_code, pack_code_from_compilers, rank_generic_sharding
    from loki.models import TrainingLossMemorySafe

    _apply_autoparallel_dynamic_shims()
    print("\n=== Check 1: Real GPU (Mesh=(1,), 2L Qwen3) dynamic pack_code + bind_code ===", flush=True)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp",))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    cfg.num_hidden_layers = 2

    torch.manual_seed(20261216)
    real_m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective").to(dtype=torch.bfloat16, device="cuda")
    real_state = {k.replace("._checkpoint_wrapped_module", ""): v.detach().clone() for k, v in real_m.state_dict().items()}
    del real_m
    torch.cuda.empty_cache()

    def meta_fn():
        return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    with torch.device("meta"):
        mm = meta_fn()
    with AutoParallel(
        mm,
        lambda: torch.randint(cfg.vocab_size, (4, 512), device="cuda"),
        mesh,
        mp_policy=mp,
        dynamic=True,
        solver="approx",
        cost_model="nccl",
    ) as autop:
        autop.add_input_constraints([(Shard(0),)])
        autop.add_output_constraints([(Replicate(),)])
        sp = autop.optimize_placement(verbose=False)
        with rank_generic_sharding(mesh):
            sharded_params, sharded_bufs = autop._apply_placement_common(sp)
            pkg = pack_code_from_compilers(autop.joint_with_descriptors, sharded_params, sharded_bufs, mesh)

    bound_mod = bind_code(pkg, meta_fn, mesh)
    bound_mod.to_empty(device="cuda")
    with torch.no_grad():
        for name, p in bound_mod.named_parameters():
            p.to_local().copy_(real_state[name.replace("._checkpoint_wrapped_module", "")].to(p.dtype))
        for name, b in bound_mod.named_buffers():
            k = name.replace("._checkpoint_wrapped_module", "")
            if k in real_state:
                (b.to_local() if hasattr(b, "to_local") else b).copy_(real_state[k].to(b.dtype))

    init_state = {k: v.detach().clone() for k, v in bound_mod.state_dict().items()}
    runs = []
    for b, s in [(4, 384), (4, 512), (4, 768), (4, 1024), (2, 512)]:
        torch.manual_seed(53000 + b * 10000 + s)
        inp = torch.randint(cfg.vocab_size, (b, s), device="cuda")
        bound_mod.load_state_dict(init_state, strict=True)
        bound_mod.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss = bound_mod(inp)
        loss.backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gn = float(sum(p.grad.detach().float().pow(2).sum().item() for p in bound_mod.parameters() if p.grad is not None) ** 0.5)
        runs.append({"batch": b, "seq_len": s, "loss": float(loss.item()), "grad_norm": gn, "step_s": round(dt, 4)})
        print(f"  [bind_code GPU B={b} S={s:4d}] loss={loss.item():.6f} grad_norm={gn:.4f} step={dt:.3f}s", flush=True)

    dist.destroy_process_group()
    return {
        "fw_code_lines": len(pkg["fw_code"].splitlines()),
        "bw_code_lines": len(pkg["bw_code"].splitlines()),
        "fw_globals": pkg["fw_globals"],
        "bw_globals": pkg["bw_globals"],
        "fw_has_512": "512" in pkg["fw_code"],
        "bw_has_512": "512" in pkg["bw_code"],
        "runs": runs,
    }


def _check_2x2_pack_and_bind() -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from autoparallel.api import AutoParallel
    import plan_3090
    from loki.exp_dynamic_regime_reuse import _apply_autoparallel_dynamic_shims
    from loki.handoff import bind_code, pack_code_from_compilers, rank_generic_sharding
    from loki.models import TrainingLossMemorySafe

    _apply_autoparallel_dynamic_shims()
    print("\n=== Check 2: FakeStore 2x2 (28L Qwen3-0.6B, S=4096) dynamic pack_code + bind_code ===", flush=True)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    plan_3090.calibrated_model(4)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)

    def meta_fn():
        return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")

    with torch.device("meta"):
        mm = meta_fn()
    t0 = time.perf_counter()
    with AutoParallel(
        mm,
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
        with rank_generic_sharding(mesh):
            sharded_params, sharded_bufs = autop._apply_placement_common(sp)
            pkg = pack_code_from_compilers(autop.joint_with_descriptors, sharded_params, sharded_bufs, mesh)
    pack_total_s = time.perf_counter() - t0

    # Test bind_code on rank 0 (on meta device/cuda) — note FakeStore cuda allocation only allocates if device="cuda"
    t_b0 = time.perf_counter()
    bound_mod = bind_code(pkg, meta_fn, mesh)
    bind_s = time.perf_counter() - t_b0

    res = {
        "pack_total_s": round(pack_total_s, 3),
        "bind_s": round(bind_s, 3),
        "fw_code_lines": len(pkg["fw_code"].splitlines()),
        "bw_code_lines": len(pkg["bw_code"].splitlines()),
        "fw_globals": pkg["fw_globals"],
        "bw_globals": pkg["bw_globals"],
        "fw_has_4096": "4096" in pkg["fw_code"],
        "bw_has_4096": "4096" in pkg["bw_code"],
        "fw_has_select_shard": "select_shard" in pkg["fw_code"],
        "bw_has_select_shard": "select_shard" in pkg["bw_code"],
        "num_bound_params": len(list(bound_mod.parameters())),
    }
    print("  2x2 pack_code + bind_code:", json.dumps(res, indent=2), flush=True)
    dist.destroy_process_group()
    return res


def main():
    from loki.exp_dynamic_regime_reuse import _apply_local_torch211_shims
    import torch

    _apply_local_torch211_shims()
    torch.set_num_threads(8)
    c1 = _check_gpu_1rank_handoff()
    c2 = _check_2x2_pack_and_bind()
    out_path = ROOT / "experiment_results" / "exp_dynamic_handoff_check.json"
    out_path.write_text(json.dumps({"gpu_1rank": c1, "mesh_2x2": c2}, indent=2))
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
