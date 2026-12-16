"""Delta-only in-GPU state migration (parameters, AdamW states, and buffers)."""
from __future__ import annotations

import math
import torch
from torch.distributed.tensor import DTensor, Shard


def _interval(tensor, rank: int, mesh_shape: tuple[int, ...]):
    coords = []
    rem = rank
    for s in reversed(mesh_shape):
        coords.append(rem % s)
        rem //= s
    coords = list(reversed(coords))

    starts = [0] * tensor.ndim
    sizes = list(tensor.shape)
    for axis, placement in enumerate(tensor.placements):
        if isinstance(placement, Shard):
            d = placement.dim
            chunk = (sizes[d] + mesh_shape[axis] - 1) // mesh_shape[axis]
            offset = min(coords[axis] * chunk, sizes[d])
            starts[d] += offset
            sizes[d] = min(chunk, sizes[d] - offset)
    return [(s, s + n) for s, n in zip(starts, sizes)]


def _crossing_bytes(old, new) -> int | None:
    if not isinstance(old, DTensor) or not isinstance(new, DTensor):
        return 0
    if old.placements == new.placements and old.device_mesh.shape == new.device_mesh.shape:
        return 0
    if not all(type(p) is Shard for p in old.placements + new.placements):
        return None
    if old.device_mesh.shape != new.device_mesh.shape:
        return None
    mesh_shape = tuple(old.device_mesh.shape)
    ws = math.prod(mesh_shape)
    total = 0
    for r in range(ws):
        a = _interval(old, r, mesh_shape)
        for q in range(ws):
            if r == q:
                continue
            b = _interval(new, q, mesh_shape)
            total += math.prod(max(0, min(x[1], y[1]) - max(x[0], y[0])) for x, y in zip(a, b)) * old.element_size()
    return total


@torch.no_grad()
def delta_migrate(old, old_optimizer, new, new_optimizer) -> dict:
    """Copy unchanged local shards directly and redistribute only changed placements."""
    moved = 0
    changed = 0
    unchanged = 0
    unknown = 0

    for name, q in new.named_parameters():
        p = old.get_parameter(name)
        same_layout = (
            isinstance(p, DTensor)
            and isinstance(q, DTensor)
            and p.placements == q.placements
            and p.device_mesh.shape == q.device_mesh.shape
        )
        if same_layout:
            unchanged += 1
            q.to_local().copy_(p.to_local())
            state = {}
            for key, v in old_optimizer.state[p].items():
                if isinstance(v, DTensor):
                    loc_copy = v.to_local().detach().clone()
                    state[key] = DTensor.from_local(
                        loc_copy,
                        device_mesh=q.device_mesh,
                        placements=q.placements,
                        run_check=False,
                        shape=v.shape,
                        stride=v.stride(),
                    )
                elif isinstance(v, torch.Tensor):
                    state[key] = v.detach().clone()
                else:
                    state[key] = v
            new_optimizer.state[q] = state
        else:
            if isinstance(p, DTensor):
                changed += 1
            nbytes = _crossing_bytes(p, q)
            if nbytes is None:
                unknown += 1
            else:
                moved += nbytes
            value = p.detach().redistribute(placements=q.placements) if isinstance(p, DTensor) else p.detach()
            q.copy_(value)
            state = {}
            for key, v in old_optimizer.state[p].items():
                if isinstance(v, DTensor):
                    state[key] = v.detach().redistribute(placements=q.placements).clone()
                    if nbytes is not None:
                        moved += nbytes * v.element_size() // p.element_size()
                elif isinstance(v, torch.Tensor):
                    state[key] = v.detach().clone()
                else:
                    state[key] = v
            new_optimizer.state[q] = state

    for name, b in new.named_buffers():
        p = old.get_buffer(name)
        if (
            isinstance(p, DTensor)
            and isinstance(b, DTensor)
            and p.placements == b.placements
            and p.device_mesh.shape == b.device_mesh.shape
        ):
            b.to_local().copy_(p.to_local())
        else:
            b.copy_(p.redistribute(placements=b.placements) if isinstance(p, DTensor) else p)

    return dict(
        changed_parameter_tensors=changed,
        unchanged_parameter_tensors=unchanged,
        logical_cross_rank_payload_bytes=moved,
        unknown_payload_tensors=unknown,
    )
