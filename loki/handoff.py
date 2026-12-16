"""Rank-generic source-level cross-process handoff for Loki Unified."""
from __future__ import annotations

import contextlib
import threading
import torch
import torch.distributed as dist
from functorch.compile import make_boxed_func
from torch._functorch.aot_autograd import aot_compile_joint_with_descriptors
from torch.distributed.tensor import empty as dt_empty
from torch.distributed.tensor.placement_types import Shard, _StridedShard

from autoparallel.api import make_parallel_module

PG_PREFIX = "__LOKI_PG_AXIS_"
PG_WORLD = "__LOKI_PG_WORLD__"

_ACTIVE_RANK_GENERIC = threading.local()


def is_rank_generic_active() -> bool:
    return bool(getattr(_ACTIVE_RANK_GENERIC, "active", False))


@torch.library.custom_op("loki::select_shard", mutates_args=())
def _select_shard_op(
    x: torch.Tensor,
    num_chunks: int,
    dim: int,
    axis_id: int,
    split_factor: int,
) -> torch.Tensor:
    placement = Shard(dim) if split_factor == 1 else _StridedShard(dim, split_factor=split_factor)
    return placement._select_split_tensor(x, num_chunks, 0, with_padding=False, clone=True)


@_select_shard_op.register_fake
def _(
    x: torch.Tensor,
    num_chunks: int,
    dim: int,
    axis_id: int,
    split_factor: int,
) -> torch.Tensor:
    placement = Shard(dim) if split_factor == 1 else _StridedShard(dim, split_factor=split_factor)
    return placement._select_split_tensor(x, num_chunks, 0, with_padding=False, clone=True)


@contextlib.contextmanager
def rank_generic_sharding(grid):
    """Replace rank-specific shard indexing with symbolic axis-based loki::select_shard during lowering."""
    group_to_axis = {
        grid.get_group(axis).group_name: axis for axis in range(grid.ndim)
    }
    group_to_axis[dist.group.WORLD.group_name] = grid.ndim

    orig_rep_to_shard = Shard._replicate_to_shard
    orig_rep_to_strided = _StridedShard._replicate_to_strided_shard
    has_to_partial = hasattr(Shard, "_to_partial_tensor")
    orig_to_partial = getattr(Shard, "_to_partial_tensor", None)

    def _generic_rep_to_shard(self, local_tensor, mesh, mesh_dim, shard_index):
        if hasattr(local_tensor, "wait"):
            local_tensor = local_tensor.wait()
        gname = mesh.get_group(mesh_dim).group_name
        if gname not in group_to_axis:
            raise RuntimeError(f"Unknown mesh group during rank_generic_sharding: {gname}")
        return torch.ops.loki.select_shard(
            local_tensor,
            int(mesh.size(mesh_dim=mesh_dim)),
            int(self.dim),
            int(group_to_axis[gname]),
            1,
        )

    def _generic_rep_to_strided(self, local_tensor, mesh, mesh_dim, shard_index):
        if hasattr(local_tensor, "wait"):
            local_tensor = local_tensor.wait()
        gname = mesh.get_group(mesh_dim).group_name
        if gname not in group_to_axis:
            raise RuntimeError(f"Unknown mesh group during rank_generic_sharding: {gname}")
        return torch.ops.loki.select_shard(
            local_tensor,
            int(mesh.size(mesh_dim=mesh_dim)),
            int(self.dim),
            int(group_to_axis[gname]),
            int(self._split_factor_int()),
        )

    def _forbid_to_partial(self, local_tensor, mesh, mesh_dim, current_logical_shape):
        raise RuntimeError("Shard._to_partial_tensor hit during rank-generic lowering")

    Shard._replicate_to_shard = _generic_rep_to_shard
    _StridedShard._replicate_to_strided_shard = _generic_rep_to_strided
    if has_to_partial:
        Shard._to_partial_tensor = _forbid_to_partial
    prev = getattr(_ACTIVE_RANK_GENERIC, "active", False)
    _ACTIVE_RANK_GENERIC.active = True
    try:
        yield
    finally:
        _ACTIVE_RANK_GENERIC.active = prev
        Shard._replicate_to_shard = orig_rep_to_shard
        _StridedShard._replicate_to_strided_shard = orig_rep_to_strided
        if has_to_partial:
            Shard._to_partial_tensor = orig_to_partial


def _build_pg_map(grid) -> dict[str, str]:
    pg_map = {
        grid.get_group(axis).group_name: f"{PG_PREFIX}{axis}__"
        for axis in range(grid.ndim)
    }
    pg_map[dist.group.WORLD.group_name] = PG_WORLD
    return pg_map


def _normalize_c10d_groups(gm: torch.fx.GraphModule, pg_map: dict[str, str]):
    unknown = set()
    for n in gm.graph.nodes:
        t_str = str(n.target)
        if "c10d_functional" in t_str or "_dtensor" in t_str:
            new_args = []
            changed = False
            for a in n.args:
                if isinstance(a, str) and a in pg_map:
                    new_args.append(pg_map[a])
                    changed = True
                else:
                    if isinstance(a, str) and a.isdigit():
                        unknown.add(a)
                    new_args.append(a)
            if changed:
                n.args = tuple(new_args)
    if unknown:
        raise RuntimeError(f"Unrecognized numeric c10d group_name(s) in FX graph: {sorted(unknown)}")
    gm.recompile()


def _extract_consts(gm: torch.fx.GraphModule) -> dict:
    consts = {}
    for n in gm.graph.nodes:
        if n.op == "get_attr":
            name = str(n.target)
            if name not in consts:
                val = getattr(gm, name)
                consts[name] = val.detach().cpu().clone() if isinstance(val, torch.Tensor) else val
    return consts


def make_pack_compilers(grid):
    """Return (fw_compiler, bw_compiler, finalize_pkg_fn) to capture pack_code inside stage3."""
    pg_map = _build_pg_map(grid)
    captured = {}

    def make_compiler(role):
        def compiler(gm, example_inputs):
            _normalize_c10d_groups(gm, pg_map)
            py_code = gm.graph.python_code("self")
            captured[role] = dict(
                code=gm.code,
                consts=_extract_consts(gm),
                global_keys=[k for k in py_code.globals.keys() if k not in ("torch", "device", "inf", "nan")],
            )
            return make_boxed_func(gm.forward)
        return compiler

    def finalize_pkg(jwd, sharded_params, sharded_buffers):
        fw_meta = jwd._aot_state.fw_metadata

        def specs(pairs):
            return [(n, tuple(p.shape), p.dtype, tuple(p.placements), p.requires_grad) for n, p in pairs]

        return dict(
            fw_code=captured["fw"]["code"],
            bw_code=captured["bw"]["code"],
            fw_consts=captured["fw"]["consts"],
            bw_consts=captured["bw"]["consts"],
            fw_globals=captured["fw"]["global_keys"],
            bw_globals=captured["bw"]["global_keys"],
            num_fwd_ret=fw_meta.num_forward_returns,
            params=specs(sharded_params.items()),
            buffers=specs(sharded_buffers.items()),
            param_order=jwd.params_spec,
            buffer_order=jwd.buffers_spec,
            out_spec=jwd.out_spec,
            mesh_ndim=grid.ndim,
        )

    return make_compiler("fw"), make_compiler("bw"), finalize_pkg


def pack_code_from_compilers(jd, sharded_params, sharded_buffers, grid):
    """Run aot_compile_joint_with_descriptors and emit rank-generic code package."""
    fw_c, bw_c, finalize_pkg = make_pack_compilers(grid)
    aot_compile_joint_with_descriptors(jd, fw_compiler=fw_c, bw_compiler=bw_c)
    return finalize_pkg(jd, sharded_params, sharded_buffers)


class _ConstHolder:
    def __init__(self, consts, dev):
        for k, v in consts.items():
            setattr(self, k, v.to(dev) if isinstance(v, torch.Tensor) else v)


def _compile_code(code_str, global_keys, grid, dev):
    for axis in range(grid.ndim):
        ph = f"{PG_PREFIX}{axis}__"
        code_str = code_str.replace(repr(ph), repr(grid.get_group(axis).group_name))
    code_str = code_str.replace(repr(PG_WORLD), repr(dist.group.WORLD.group_name))
    if PG_PREFIX in code_str or PG_WORLD in code_str:
        raise RuntimeError("Unresolved LOKI_PG placeholder in compiled code")

    coords = tuple(dist.get_rank(grid.get_group(axis)) for axis in range(grid.ndim)) + (
        dist.get_rank(dist.group.WORLD),
    )

    def _loki_select_shard(x, num_chunks, dim, axis_id, split_factor):
        idx = coords[axis_id]
        placement = Shard(dim) if split_factor == 1 else _StridedShard(dim, split_factor=split_factor)
        return placement._select_split_tensor(x, num_chunks, idx, with_padding=False, clone=True)

    code_str = code_str.replace("torch.ops.loki.select_shard.default", "_loki_select_shard")

    local_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    def _rank_device(type, index=None):
        if type == "cuda":
            return torch.device("cuda", local_idx)
        return torch.device(type) if index is None else torch.device(type, index)

    ns = {
        "torch": torch,
        "inf": float("inf"),
        "nan": float("nan"),
        "device": _rank_device,
        "_loki_select_shard": _loki_select_shard,
    }
    for k in global_keys:
        if k not in ns and hasattr(torch, k):
            ns[k] = getattr(torch, k)
    exec(compile(code_str, "<loki_handoff_code>", "exec"), ns)
    return ns["forward"]


def bind_code(package, model_builder, grid):
    """Instantiate a local rank-bound ParallelModule from a rank-generic code package."""
    dev = torch.device("cuda", torch.cuda.current_device())
    fw_fn = _compile_code(package["fw_code"], package["fw_globals"], grid, dev)
    bw_fn = _compile_code(package["bw_code"], package["bw_globals"], grid, dev)
    fw_holder = _ConstHolder(package["fw_consts"], dev)
    bw_holder = _ConstHolder(package["bw_consts"], dev)
    num_fwd_ret = package["num_fwd_ret"]

    class _LokiCodeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            outs = fw_fn(fw_holder, *args)
            if not isinstance(outs, (tuple, list)):
                outs = (outs,)
            real_outs = outs[:num_fwd_ret]
            saved = outs[num_fwd_ret:]
            tensors = []
            symints = []
            for v in saved:
                if isinstance(v, torch.Tensor):
                    tensors.append(v)
                else:
                    symints.append(v)
            ctx.save_for_backward(*tensors)
            ctx._symints = symints
            return real_outs[0] if num_fwd_ret == 1 else tuple(real_outs)

        @staticmethod
        def backward(ctx, *grad_outputs):
            grads = bw_fn(bw_holder, *ctx._symints, *ctx.saved_tensors, *grad_outputs)
            if not isinstance(grads, (tuple, list)):
                return (grads,)
            return tuple(grads)

    def allocate(entries):
        return {
            n: dt_empty(shape, device_mesh=grid, placements=placements, dtype=dtype, requires_grad=grad)
            for n, shape, dtype, placements, grad in entries
        }

    params = {n: torch.nn.Parameter(p, requires_grad=p.requires_grad) for n, p in allocate(package["params"]).items()}
    buffers = allocate(package["buffers"])

    def forward(self, x):
        args = [self.get_parameter(n).to_local() for n in package["param_order"]]
        args.extend(self.get_buffer(n).to_local() for n in package["buffer_order"])
        args.append(x)
        res = _LokiCodeFn.apply(*args)
        if num_fwd_ret == 1:
            res = (res,)
        return torch.utils._pytree.tree_unflatten(res, package["out_spec"])

    with torch.device("meta"):
        ref = model_builder()
    return make_parallel_module(ref, params, buffers, forward_fn=forward)
