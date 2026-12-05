"""PyTorch 2.11 compatibility shims for running paper-submission AutoParallel + Loki locally."""
import inspect
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
UPSTREAM_PAPER = WORK / "upstream_paper"


def setup_env():
    """Insert upstream_paper + local_repro on sys.path and apply minimal PyTorch 2.11 shims."""
    for p in (str(WORK), str(UPSTREAM_PAPER)):
        if p in sys.path:
            sys.path.remove(p)
    sys.path[:0] = [str(UPSTREAM_PAPER), str(WORK)]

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

    def _no_gqa(*args, **kwargs):
        return False

    attention_mode.repeat_kv_explicitly = _no_gqa
    sdpa_attention.use_gqa_in_sdpa = _no_gqa

    set_simulated_device("NVIDIA GeForce RTX 3090")

    # Patch LokiCompilerCache.fast_build_sharding_optimizer to initialize new paper-submission attributes
    from collections import defaultdict
    import loki_trace

    _orig_fast_build = loki_trace.LokiCompilerCache.fast_build_sharding_optimizer

    def _patched_fast_build(self, gm, mesh, force_grad_reduce_in_higher_precision=True):
        opt, stats = _orig_fast_build(self, gm, mesh, force_grad_reduce_in_higher_precision)
        if not hasattr(opt, "_parameter_axis_constraints"):
            opt._parameter_axis_constraints = []
        if not hasattr(opt, "_parameter_axis_constraint_names"):
            opt._parameter_axis_constraint_names = []
        if not hasattr(opt, "_ordered_storage"):
            opt._ordered_storage = None
        if not hasattr(opt, "_lowered_costs"):
            opt._lowered_costs = {}
        if not hasattr(opt, "_planners"):
            opt._planners = {}
        if not hasattr(opt, "_planner_next_states"):
            opt._planner_next_states = defaultdict(dict)
        return opt, stats

    loki_trace.LokiCompilerCache.fast_build_sharding_optimizer = _patched_fast_build



def set_simulated_device(device_name: str = "NVIDIA GeForce RTX 3090", capability: tuple[int, int] | None = None):
    """Override CUDA device name/capability queries for pure-CPU simulation on non-matching host GPUs."""
    import torch

    torch.cuda.get_device_name = lambda device=None: device_name
    if capability is not None:
        torch.cuda.get_device_capability = lambda device=None: capability


