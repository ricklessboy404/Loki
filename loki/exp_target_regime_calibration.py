"""Step-3 Local Calibration (0 cloud cost): Find realistic strong-motivation regimes for 4x RTX 3090 (24 GiB).

Compares 1D FSDP-style (Mesh=(4,), Shard(0)) vs 2D Auto (Mesh=(2,2), free per-op)
across:
- Model sizes: Qwen3-0.6B (ac=none & ac=selective), Qwen3-1.7B (ac=selective)
- SeqLens: 1024, 2048, 4096, 8192 (Batch=4)
- Elastic 4 -> 2 GPU resize

Outputs estimated step time (ms) and peak memory (bytes / GiB) from AutoParallel's
calibrated RTX 3090 cost + memory estimator.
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


def _eval_config(cfg, mesh, ac_mode: str, batch: int, seq_len: int, mem_high: float, force_fsdp_1d: bool) -> dict[str, Any]:
    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import Replicate, Shard
    from torch._functorch._aot_autograd.fx_utils import get_param_nodes
    from autoparallel.api import AutoParallel
    from loki.models import TrainingLossMemorySafe
    from loki.plan import LokiSolver

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    with torch.device("meta"):
        m = TrainingLossMemorySafe(cfg, num_loss_chunks=8, ac_mode=ac_mode)

    with AutoParallel(
        m,
        lambda: torch.randint(cfg.vocab_size, (batch, seq_len), device="cuda"),
        mesh,
        mp_policy=mp,
        dynamic=False,
        solver="approx",
        cost_model="measured",
    ) as autop:
        if mesh.ndim == 1:
            autop.add_input_constraints([(Shard(0),)])
            autop.add_output_constraints([(Replicate(),)])
            if force_fsdp_1d:
                for pnode in get_param_nodes(autop.sharding_optimizer.graph):
                    autop.sharding_optimizer.add_node_constraint(pnode, placement=(Shard(0),))
        else:
            autop.add_input_constraints([(Shard(0), Replicate())])
            autop.add_output_constraints([(Replicate(), Replicate())])

        autop.add_parameter_memory_constraint(low=0.0, high=mem_high)
        eng = LokiSolver(
            autop.sharding_optimizer,
            enable_coarsening=True,
            enable_fast_cost=True,
            amortize_steps=0,
            byte_freeze_threshold=0.0,
        )
        res, _ = eng._solve(verbose=False)
        mem_frac = float(eng._current_memory()) if eng._memory is not None else None
        # Estimate peak activation + param memory bytes via optimizer's memory_info if available
        peak_act_gb = None
        if getattr(eng, "_memory", None) is not None:
            peak_act_gb = round(float(eng._memory.get("peak_mem_bytes", 0.0)) / (1024**3), 3) if "peak_mem_bytes" in eng._memory else None

        return {
            "obj_us": round(float(res.objective), 1),
            "param_mem_frac": round(mem_frac, 4) if mem_frac is not None else None,
            "peak_act_gb": peak_act_gb,
        }


def main():
    from loki.exp_dynamic_regime_reuse import _apply_local_torch211_shims
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    import plan_3090

    _apply_local_torch211_shims()
    torch.set_num_threads(8)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=4)
    mesh_1d = init_device_mesh("cuda", (4,), mesh_dim_names=("dp",))
    mesh_2d = init_device_mesh("cuda", (2, 2), mesh_dim_names=("outer", "inner"))
    plan_3090.calibrated_model(4)

    base_cfg = AutoConfig.from_pretrained(str(LOCAL_REPRO / "qwen"), local_files_only=True)
    cfg_06b = copy.deepcopy(base_cfg)

    cfg_17b = copy.deepcopy(base_cfg)
    cfg_17b.hidden_size = 2048
    cfg_17b.intermediate_size = 6144
    cfg_17b.num_hidden_layers = 28
    cfg_17b.num_attention_heads = 16
    cfg_17b.num_key_value_heads = 8

    scenarios = [
        ("Qwen3-0.6B_ac_none", cfg_06b, "none", 0.25),
        ("Qwen3-0.6B_ac_sel", cfg_06b, "selective", 0.25),
        ("Qwen3-1.7B_ac_sel", cfg_17b, "selective", 0.25),
    ]
    seq_lens = [1024, 2048, 4096, 8192]

    results = []
    for name, cfg, ac_mode, mem_high in scenarios:
        print(f"\n=== Scenario: {name} (mem_high={mem_high}) ===", flush=True)
        for s in seq_lens:
            t0 = time.perf_counter()
            r_1d = _eval_config(cfg, mesh_1d, ac_mode, batch=4, seq_len=s, mem_high=mem_high, force_fsdp_1d=True)
            r_2d = _eval_config(cfg, mesh_2d, ac_mode, batch=4, seq_len=s, mem_high=mem_high, force_fsdp_1d=False)
            ratio = (r_1d["obj_us"] - r_2d["obj_us"]) / r_1d["obj_us"] * 100.0
            rec = {
                "scenario": name,
                "seq_len": s,
                "fsdp1d_us": r_1d["obj_us"],
                "auto2d_us": r_2d["obj_us"],
                "auto2d_vs_1d_pct": round(ratio, 2),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            results.append(rec)
            print(
                f"  S={s:4d} | 1D-FSDP={r_1d['obj_us']/1000:8.1f} ms | 2D-Auto={r_2d['obj_us']/1000:8.1f} ms "
                f"| 2D gain={ratio:+6.2f}% ({rec['elapsed_s']}s)",
                flush=True,
            )

    out_path = ROOT / "experiment_results" / "exp_target_regime_calibration.json"
    out_path.write_text(json.dumps({"results": results}, indent=2))
    print(f"\nSAVED: {out_path}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
