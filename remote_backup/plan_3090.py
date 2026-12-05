import attention_mode
"""Plan one Qwen3 training graph using measurements from calibrate_3090.py."""
import argparse
import bisect
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import Replicate, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.utils import import_utils

from autoparallel.api import AutoParallel
from autoparallel.cost_models import collective_runtime_estimation as communication
from autoparallel.cost_models import compute_estimation as compute


def calibrated_model(cards):
    profiles = [json.loads(Path(f"profile-{rank}.json").read_text()) for rank in range(4)]
    active = profiles[:cards]
    # This revision multiplies both table rates by 0.70 when pricing an op.
    # Supply rates that recover our measured throughput after that operation.
    efficiency = 0.70
    limits = compute.DeviceLimit(
        "RTX 3090", "local calibration", (8, 6),
        median(p["compute"]["bytes_per_second"] for p in active) / efficiency,
        {dtype: median(p["compute"][str(dtype)] for p in active) / efficiency
         for dtype in (torch.float32, torch.float16, torch.bfloat16)},
    )
    compute.DEVICE_LIMITS += (limits,)
    timings = {k: v for p in profiles for k, v in p["communication_us"].items()}

    def estimate(collective, comm_bytes, mesh_shape, mesh_dim, mesh_topo=None):
        if mesh_shape[mesh_dim] == 1 or comm_bytes == 0:
            return 0.0
        if mesh_shape[mesh_dim] == 4:
            groups = ["0,1,2,3"]
        elif cards == 2:
            groups = ["0,1"]
        else:
            names = mesh_topo.mesh.mesh_dim_names if mesh_topo is not None else None
            axis = names[mesh_dim] if names else None
            if axis is None and len(mesh_shape) == 1:
                raise RuntimeError("A submesh axis is required to select its calibrated GPU pairs")
            rows = axis == "inner" if axis else mesh_dim == 1
            groups = ["0,1", "2,3"] if rows else ["0,2", "1,3"]
        points = sorted(int(x) for x in timings[groups[0]][collective])
        values = [max(timings[g][collective][str(x)] for g in groups) for x in points]
        if comm_bytes <= points[0]:
            return values[0]
        hi = min(bisect.bisect_left(points, comm_bytes), len(points) - 1)
        slope = (values[hi] - values[hi - 1]) / (points[hi] - points[hi - 1])
        return max(0., values[hi] + (comm_bytes - points[hi]) * slope)

    communication.collective_comm_cost = estimate


class TrainingLoss(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")

    def forward(self, tokens):
        logits = self.model(tokens, use_cache=False, return_dict=False)[0]
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cards", type=int, choices=(2, 4))
    parser.add_argument("length", type=int)
    args = parser.parse_args()
    # This text model does not consume the base image's optional vision extension.
    import_utils._torchvision_available = False
    calibrated_model(args.cards)
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=args.cards)
    try:
        shape, names = ((2,), ("outer",)) if args.cards == 2 else ((2, 2), ("outer", "inner"))
        mesh = init_device_mesh("cuda", shape, mesh_dim_names=names)
        config = AutoConfig.from_pretrained("qwen", local_files_only=True)
        with torch.device("meta"):
            model = TrainingLoss(config)
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        def inputs():
            return torch.randint(config.vocab_size, (4, args.length), device="cuda")
        with AutoParallel(model, inputs, mesh, policy, cost_model="measured") as planner:
            planner.add_input_constraints([(Shard(0),) + (Replicate(),) * (len(shape) - 1)])
            planner.add_parameter_memory_constraint(low=None, high=None)
            planner.optimize_placement()
            optimizer = planner.sharding_optimizer
            plan = optimizer.get_json()
            assert plan["nodes"], "Empty plan"
            baseline = Path(f"placements-{args.cards}-1024.json")
            if args.length == 1024:
                optimizer.save_placements(baseline)
            elif baseline.exists():
                try:
                    old_graph = json.loads(Path(f"plan-{args.cards}-1024.json").read_text())
                    def identity(graph):
                        return [(n["name"], n["op"], n.get("module_path"), n.get("phase"),
                                 tuple(i["name"] for i in n.get("inputs", []))) for n in graph["nodes"]]
                    if identity(old_graph) != identity(plan):
                        raise ValueError("Graph identity or dependencies differ")
                    previous = optimizer._to_concrete_solution(optimizer.load_placements(baseline))
                    current = optimizer._extract_and_validate_solution()
                    if set(previous) != set(current):
                        raise ValueError("Coverage of restored placements differs")
                    indices = {node: next(i for i, candidate in enumerate(optimizer.strats[node].strategies)
                                          if candidate is strategy) for node, strategy in previous.items()}
                    previous_keys = []
                    for node, strategy in previous.items():
                        inputs = optimizer._all_input_nodes(node)
                        for slot in range(len(strategy.input_specs)):
                            parent_idx = indices[inputs[slot]] if inputs else 0
                            key = (optimizer.node_map[node], slot, indices[node], parent_idx)
                            dv = optimizer._resolve_decision_var(key)
                            if not math.isfinite(dv.comm_cost) or not math.isfinite(strategy.redistribute_cost[slot][parent_idx]):
                                raise ValueError(f"Infeasible baseline edge at {node.name}")
                            previous_keys.append(key)
                    fresh_keys = optimizer.selected_keys
                    try:
                        optimizer.selected_keys = previous_keys
                        repriced = optimizer.get_json()
                        repriced["summary"].pop("search_objective", None)
                    finally:
                        optimizer.selected_keys = fresh_keys
                    baseline_target = Path(f"baseline-at-{args.cards}-{args.length}.json")
                    baseline_target.write_text(json.dumps(repriced))
                    plan["same_target_cost_us"] = {
                        "baseline": repriced["summary"],
                        "fresh": plan["summary"],
                    }
                except (ValueError, RuntimeError, KeyError, StopIteration, IndexError) as exc:
                    plan["baseline_pricing_issue"] = str(exc)
            target = Path(f"plan-{args.cards}-{args.length}.json")
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(plan))
            temporary.replace(target)
            print(f"Saved {target} with {len(plan['nodes'])} nodes", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
