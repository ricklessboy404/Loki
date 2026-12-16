"""End-to-end local verification of MultiRegimeRuntime + SidecarManager(mode='dynamic_regime') + delta_migrate.

Runs a real spawned Sidecar subprocess on Windows + real RTX 3060 GPU training steps
with AdamW across a continuous variable-length trajectory:
  (4, 512) -> (4, 384) -> (4, 1024) [triggers STAY_AND_BG_COMPILE] -> (4, 768) -> (2, 512)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_REPRO = ROOT / "local_repro"
UPSTREAM = ROOT / "third_party" / "autoparallel"

for p in (str(UPSTREAM), str(ROOT), str(LOCAL_REPRO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(LOCAL_REPRO)


def _sidecar_init_shims():
    from loki.exp_dynamic_regime_reuse import _apply_local_torch211_shims

    _apply_local_torch211_shims()


def _build_2layer_qwen():
    from transformers import AutoConfig
    from loki.models import TrainingLossMemorySafe

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    cfg.num_hidden_layers = 2
    return TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective")


def main():
    _sidecar_init_shims()
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig

    from loki.models import TrainingLossMemorySafe
    from loki.regime import RegimeManager
    from loki.runtime import MultiRegimeRuntime
    from loki.sidecar import SidecarManager

    torch.set_num_threads(4)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=1)
    mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp",))

    cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    cfg.num_hidden_layers = 2

    torch.manual_seed(20261216)
    ref_init = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode="selective").to(dtype=torch.bfloat16, device="cuda")
    ref_state = {k.replace("._checkpoint_wrapped_module", ""): v.detach().clone() for k, v in ref_init.state_dict().items()}
    del ref_init
    torch.cuda.empty_cache()

    def init_weights_fn(mod):
        with torch.no_grad():
            for name, p in mod.named_parameters():
                p.to_local().copy_(ref_state[name.replace("._checkpoint_wrapped_module", "")].to(p.dtype))
            for name, b in mod.named_buffers():
                k = name.replace("._checkpoint_wrapped_module", "")
                if k in ref_state:
                    (b.to_local() if hasattr(b, "to_local") else b).copy_(ref_state[k].to(b.dtype))

    sidecar = SidecarManager(
        mode="dynamic_regime",
        mesh_shape=(1,),
        mesh_dim_names=("dp",),
        init_batch=4,
        init_len=512,
        in_constraint=[(Shard(0),)],
        mem_high=0.25,
        vocab_size=cfg.vocab_size,
        model_factory=_build_2layer_qwen,
        calibrate_fn=None,
        cores=[],
        upstream_path=str(UPSTREAM),
        work_dir=str(LOCAL_REPRO),
        even_shard_guard=True,
        init_shim_fn=_sidecar_init_shims,
    )

    mgr = RegimeManager(switch_tol_pct=2.0, probe_ratio=2.0)
    rt = MultiRegimeRuntime(
        grid=mesh,
        model_builder=_build_2layer_qwen,
        optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=True),
        sidecar=sidecar,
        regime_manager=mgr,
        batch_divisor=1,
    )

    t0 = time.perf_counter()
    init_info = rt.init_from_sidecar(4, 512, init_state_fn=init_weights_fn)
    print(f"Init ready in {time.perf_counter()-t0:.2f}s: {init_info['regime_id']}, bind={init_info['bind_s']}s", flush=True)

    # Trajectory: triggers STAY, STAY_AND_BG_COMPILE (at S=1024), background overlap, then more STAY steps
    phases = [
        (4, 512, 2),
        (4, 384, 2),
        (4, 1024, 10),  # triggers STAY_AND_BG_COMPILE; runs 10 steps while Sidecar compiles in BG
        (4, 768, 2),
        (2, 512, 2),
    ]

    step_logs = []
    global_step = 0
    for b, s, n_steps in phases:
        for local_i in range(n_steps):
            ev = rt.before_step(b, s, expected_steps=30)
            torch.manual_seed(53000 + global_step)
            inp = torch.randint(cfg.vocab_size, (b, s), device="cuda")

            t_s0 = time.perf_counter()
            rt.active_optimizer.zero_grad(set_to_none=True)
            loss = rt.active_model(inp)
            loss.backward()
            rt.active_optimizer.step()
            torch.cuda.synchronize()
            step_s = time.perf_counter() - t_s0
            rt.observe_step_time(b, s, step_s)

            lval = float(loss.item())
            assert torch.isfinite(loss), f"Non-finite loss at step {global_step}"
            rec = {
                "step": global_step,
                "batch": b,
                "seq_len": s,
                "action": ev["action"],
                "eval_ms": ev["eval_ms"],
                "bg_event": ev["bg_event"],
                "step_s": round(step_s, 4),
                "loss": lval,
                "regime": ev["active_regime_id"],
            }
            step_logs.append(rec)
            print(
                f"  step={global_step:2d} (B={b}, S={s:4d}) | action={ev['action']:19s} ({ev['eval_ms']:.3f}ms) "
                f"| step={step_s:.3f}s | loss={lval:.4f} | bg={ev['bg_event']['status'] if ev['bg_event'] else None}",
                flush=True,
            )
            global_step += 1

    sidecar.close()
    dist.destroy_process_group()

    out = {
        "init_info": init_info,
        "num_regimes_final": len(mgr.regimes),
        "step_logs": step_logs,
    }
    out_path = ROOT / "experiment_results" / "exp_runtime_e2e_local.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSAVED: {out_path} (final regimes={len(mgr.regimes)})", flush=True)


if __name__ == "__main__":
    main()
