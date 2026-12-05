import inspect
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(WORK / "upstream"), str(WORK)]

results = {
    "python": sys.version,
    "torch_checks": {},
    "autoparallel_checks": {},
    "loki_imports": {},
}

import torch
results["torch_version"] = torch.__version__

def check(bucket, name, fn):
    try:
        val = fn()
        results[bucket][name] = {"ok": True, "detail": val}
    except Exception as e:
        results[bucket][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

# PyTorch 2.11 API checks
check("torch_checks", "BundledAOTAutogradSerializableCallable", lambda: str(
    __import__("torch._dynamo.aot_compile_types", fromlist=["BundledAOTAutogradSerializableCallable"]).BundledAOTAutogradSerializableCallable
))
check("torch_checks", "aot_compile_joint_with_descriptors_serializable", lambda: (
    "serializable" in inspect.signature(
        __import__("torch._functorch.aot_autograd", fromlist=["aot_compile_joint_with_descriptors"]).aot_compile_joint_with_descriptors
    ).parameters
))
check("torch_checks", "GraphPickler", lambda: str(
    __import__("torch.fx._graph_pickler", fromlist=["GraphPickler"]).GraphPickler
))
check("torch_checks", "compile_on_one_rank", lambda: hasattr(
    __import__("torch.compiler.config", fromlist=["config"]), "compile_on_one_rank"
))
check("torch_checks", "RegionalOutputCode", lambda: str(
    __import__("torch._inductor.output_code", fromlist=["RegionalOutputCode"]).RegionalOutputCode
))
check("torch_checks", "FakeStore", lambda: str(
    __import__("torch.testing._internal.distributed.fake_pg", fromlist=["FakeStore"]).FakeStore
))

# AutoParallel checks
check("autoparallel_checks", "AutoParallel_init_params", lambda: list(
    inspect.signature(__import__("autoparallel.api", fromlist=["AutoParallel"]).AutoParallel.__init__).parameters.keys()
))
check("autoparallel_checks", "ShardingOptimizer_init_params", lambda: list(
    inspect.signature(__import__("autoparallel.optimize_sharding", fromlist=["ShardingOptimizer"]).ShardingOptimizer.__init__).parameters.keys()
))
check("autoparallel_checks", "ApproximateShardingSolver", lambda: str(
    __import__("autoparallel.approximate_sharding", fromlist=["ApproximateShardingSolver"]).ApproximateShardingSolver
))
check("autoparallel_checks", "get_identical_regions", lambda: str(
    __import__("autoparallel.graph_passes.graph_clustering", fromlist=["get_identical_regions"]).get_identical_regions
))
for sym in [
    "JointGraphResult", "_add_alias", "_replace_view_mm_view_with_einsum",
    "_suppress_wait_tensor_side_effect", "mark_fsdp_all_gather_recomputation",
    "flatten_and_convert_inputs_to_local_shapes", "make_parallel_module",
]:
    check("autoparallel_checks", f"api.{sym}", lambda s=sym: hasattr(
        __import__("autoparallel.api", fromlist=[s]), s
    ) and getattr(__import__("autoparallel.api", fromlist=[s]), s) is not None)

# Loki / Sepia module imports
for mod in ["loki_common", "loki_handoff", "sepia_trace", "sepia_plan", "sepia_apply", "controlled", "plan_3090"]:
    check("loki_imports", mod, lambda m=mod: str(__import__(m)))

out_path = WORK / "repro_results" / "gate_a_api_check.json"
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(json.dumps(results, indent=2))
