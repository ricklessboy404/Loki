"""CPU-isolated single Sidecar process supporting both Loki Unified and Async Full Recompile."""
from __future__ import annotations

import contextlib
import math
import multiprocessing
import os
try:
    import resource
except ImportError:
    resource = None
import time
import traceback
from typing import Any, Callable

import torch
import torch.distributed as dist

from .handoff import make_pack_compilers, pack_code_from_compilers, rank_generic_sharding
from .plan import estimate_adaptive_param_budget_high
from .small_batch_guard import GuardedApproxShardingSolver
from .unified_graph import UnifiedReconfigurableGraph


@contextlib.contextmanager
def _fix_upstream_view_contiguous():
    """Ensure local tensors passed to aten.view are physically contiguous in upstream static apply."""
    from autoparallel.apply_sharding import ApplyShardingInterpreter
    from torch.distributed.tensor import DTensor

    orig = ApplyShardingInterpreter._redistribute_and_adjust_args

    def _wrapped(self, target, args):
        new_args, last_tgt = orig(self, target, args)
        if target in (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default) and new_args:
            x = new_args[0]
            if isinstance(x, DTensor):
                loc = x._local_tensor
                if not loc.is_contiguous():
                    old_spec = x._spec
                    fixed = DTensor.from_local(
                        loc.contiguous(),
                        x.device_mesh,
                        x.placements,
                        shape=x.shape,
                        stride=torch._prims_common.make_contiguous_strides_for(x.shape),
                        run_check=False,
                    )
                    fixed._spec.shard_order = old_spec.shard_order
                    new_args[0] = fixed
            elif isinstance(x, torch.Tensor) and not x.is_contiguous():
                new_args[0] = x.contiguous()
        return new_args, last_tgt

    ApplyShardingInterpreter._redistribute_and_adjust_args = _wrapped
    try:
        yield
    finally:
        ApplyShardingInterpreter._redistribute_and_adjust_args = orig


def _sidecar_worker(
    pipe,
    cores: list[int],
    mode: str,
    mesh_shape: tuple[int, ...],
    mesh_dim_names: tuple[str, ...],
    init_batch: int,
    init_len: int,
    in_constraint,
    mem_high: float,
    vocab_size: int,
    model_factory: Callable[[], torch.nn.Module],
    calibrate_fn: Callable[[int], None] | None,
    upstream_path: str | None,
    work_dir: str | None,
    even_shard_guard: bool = True,
    init_shim_fn: Callable[[], None] | None = None,
):
    import sys

    try:
        if upstream_path and upstream_path not in sys.path:
            sys.path.insert(0, upstream_path)
        if work_dir and work_dir not in sys.path:
            sys.path.insert(1, work_dir)
        if work_dir:
            os.chdir(work_dir)
        if init_shim_fn is not None:
            init_shim_fn()

        if cores and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cores)
        if hasattr(os, "nice"):
            os.nice(10)
        torch.set_num_threads(min(4, max(1, len(cores))))

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy
        from torch.testing._internal.distributed.fake_pg import FakeStore
        from autoparallel.api import AutoParallel
        from autoparallel.approximate_sharding import ApproximateShardingSolver

        world_size = math.prod(mesh_shape)
        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world_size)
        grid = init_device_mesh("cuda", mesh_shape, mesh_dim_names=mesh_dim_names)
        if calibrate_fn is not None:
            calibrate_fn(world_size)

        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

        def make_in(b: int, s: int):
            return lambda: torch.randint(vocab_size, (b, s), device="cuda")

        def meta_model():
            with torch.device("meta"):
                return model_factory()

        urg = None
        if mode == "unified":
            urg = UnifiedReconfigurableGraph(grid, mp, cost_model="measured")
            t_cold = urg.build_once(
                meta_model,
                make_in(init_batch, init_len),
                in_constraint,
                mem_high=mem_high,
                even_shard_guard=even_shard_guard,
            )
            sp0, obj0, s2_0 = urg.stage2_solve(None, mem_high=mem_high)
            fw_c, bw_c, finalize_pkg = make_pack_compilers(grid)
            with rank_generic_sharding(grid):
                _, sp_params, sp_bufs, _, s3_0 = urg.stage3_apply_and_partition(
                    sp0, fw_c, bw_c, reshard_after_forward=True, skip_recompile=False
                )
            init_pkg = finalize_pkg(urg.current_jwd, sp_params, sp_bufs)
            init_choices = s2_0["assign_by_name"]
            cold_info = {
                "cold_build_s": t_cold,
                "init_solve_s": s2_0["T_plan_s"],
                "init_apply_s": s3_0["T_apply_total_s"],
                "init_obj_us": float(obj0),
            }
        elif mode == "async_full_recompile":
            t0 = time.perf_counter()
            ap0 = AutoParallel(
                meta_model(),
                make_in(init_batch, init_len),
                grid,
                mp,
                cost_model="measured",
                solver="approx",
                repeated_subgraphs=True,
            )
            with ap0:
                t_tr0 = time.perf_counter()
                ap0.add_input_constraints(in_constraint)
                ap0.add_parameter_memory_constraint(high=mem_high)
                ap0.sharding_optimizer._even_shard_guard = even_shard_guard
                solver_cls0 = GuardedApproxShardingSolver if even_shard_guard else ApproximateShardingSolver
                tp0 = time.perf_counter()
                eng0 = solver_cls0(ap0.sharding_optimizer, candidate_limit=None)
                sol0 = eng0.get_solution(verbose=False)
                opt0 = ap0.sharding_optimizer
                init_choices = {
                    n.name: eng0.cur_out[opt0.node_map[n]]
                    for n in opt0.strats
                    if n.op != "output" and opt0.node_map[n] in eng0.cur_out
                }
                init_obj0 = float(eng0.result.objective)
                t_solve0 = time.perf_counter() - tp0
                ta0 = time.perf_counter()
                with rank_generic_sharding(grid), _fix_upstream_view_contiguous():
                    sp_params, sp_bufs = ap0._apply_placement_common(sol0)
                    from autoparallel.api import mark_fsdp_all_gather_recomputation

                    mark_fsdp_all_gather_recomputation(ap0.parallel_gm.graph, ap0.reshard_after_forward)
                    init_pkg = pack_code_from_compilers(ap0.joint_with_descriptors, sp_params, sp_bufs, grid)
                t_apply0 = time.perf_counter() - ta0
            cold_info = {
                "cold_build_s": time.perf_counter() - t0,
                "init_solve_s": t_solve0,
                "init_apply_s": t_apply0,
                "init_obj_us": init_obj0,
            }
        elif mode == "dynamic_regime":
            import autoparallel.api as ap_api
            import autoparallel.apply_sharding as ap_as
            from autoparallel.optimize_sharding import concretize_symint
            from torch.export import Dim

            if not getattr(ap_api, "_loki_dyn_shim_applied", False):
                ap_api._loki_dyn_shim_applied = True
                ap_api._APPLY_VIEW_MM_VIEW_PATTERN = False
                _orig_dyn_cap = ap_api._dynamo_graph_capture_for_export
                ap_api._dynamo_graph_capture_for_export = lambda mod, *a, **kw: _orig_dyn_cap(
                    mod, *a, dynamic_shapes={"tokens": {0: Dim.DYNAMIC, 1: Dim.DYNAMIC}}, **kw
                )
                _orig_loc = ap_as._localize_shape_arg

                def _safe_loc(node, shape_arg, output_spec):
                    res = _orig_loc(node, shape_arg, output_spec)
                    for i, s in enumerate(shape_arg):
                        if isinstance(s, int) and s == -1:
                            res[i] = -1
                        elif isinstance(s, torch.SymInt) and i < len(res) and isinstance(res[i], torch.SymInt):
                            g_shape = [concretize_symint(x) for x in node.meta["val"].shape]
                            loc_hint = g_shape[i]
                            for msz, plc in zip(output_spec.mesh.shape, output_spec.placements):
                                if plc.is_shard() and plc.dim == i:
                                    loc_hint = (loc_hint + msz - 1) // msz
                            s_hint = concretize_symint(s)
                            if (
                                isinstance(s_hint, int)
                                and isinstance(loc_hint, int)
                                and loc_hint > 0
                                and s_hint > loc_hint
                                and s_hint % loc_hint == 0
                            ):
                                res[i] = s // (s_hint // loc_hint)
                    return res

                ap_as._localize_shape_arg = _safe_loc

            def _compile_dynamic_pkg(b: int, s: int, use_high: float):
                t_start = time.perf_counter()
                ap = AutoParallel(
                    meta_model(),
                    make_in(b, s),
                    grid,
                    mp,
                    dynamic=True,
                    cost_model="measured" if calibrate_fn is not None else "nccl",
                    solver="approx",
                    repeated_subgraphs=True,
                )
                with ap:
                    t_trace = time.perf_counter() - t_start
                    tp0 = time.perf_counter()
                    ap.add_input_constraints(in_constraint)
                    ap.add_parameter_memory_constraint(high=use_high)
                    ap.sharding_optimizer._even_shard_guard = even_shard_guard
                    solver_cls = GuardedApproxShardingSolver if even_shard_guard else ApproximateShardingSolver
                    eng = solver_cls(ap.sharding_optimizer, candidate_limit=None)
                    sol = eng.get_solution(verbose=False)
                    opt = ap.sharding_optimizer
                    obj_us = float(eng.result.objective)
                    choices = {
                        n.name: eng.cur_out[opt.node_map[n]]
                        for n in opt.strats
                        if n.op != "output" and opt.node_map[n] in eng.cur_out
                    }
                    t_plan = time.perf_counter() - tp0
                    ta0 = time.perf_counter()
                    with rank_generic_sharding(grid):
                        sp_params, sp_bufs = ap._apply_placement_common(sol)
                        pkg = pack_code_from_compilers(ap.joint_with_descriptors, sp_params, sp_bufs, grid)
                    t_apply = time.perf_counter() - ta0
                return pkg, choices, obj_us, (t_trace, t_plan, t_apply)

            init_pkg, init_choices, init_obj0, (t_tr0, t_pl0, t_ap0) = _compile_dynamic_pkg(init_batch, init_len, mem_high)
            cold_info = {
                "cold_build_s": t_tr0,
                "init_solve_s": t_pl0,
                "init_apply_s": t_ap0,
                "init_obj_us": init_obj0,
            }
        else:
            raise ValueError(f"Unknown sidecar mode: {mode}")

        pipe.send(("ready", {"pid": os.getpid(), "init_pkg": init_pkg, "init_choices": init_choices, "cold_info": cold_info}))

        while True:
            req = pipe.recv()
            if req is None:
                break
            req_b = int(req["batch"])
            req_l = int(req["seq_len"])
            old_assign = req.get("old_assign")
            req_high = req.get("mem_high")
            t_beg = time.monotonic()

            try:
                if mode == "dynamic_regime":
                    use_high = req_high if req_high is not None else mem_high
                    pkg, choices, obj_us, parts = _compile_dynamic_pkg(req_b, req_l, use_high)
                    extra = {"mem_high": use_high, "batch": req_b, "seq_len": req_l}
                elif mode == "unified":
                    s1 = urg.stage1_update(meta_model(), make_in(req_b, req_l))
                    use_high = req_high
                    if use_high is None:
                        binfo = estimate_adaptive_param_budget_high(urg.persistent_opt)
                        use_high = min(mem_high, binfo["recommended_high"]) if req_l >= 2048 else binfo["recommended_high"]
                    sp, obj_us, s2 = urg.stage2_solve(old_assign, mem_high=use_high)
                    fw_c, bw_c, finalize_pkg = make_pack_compilers(grid)
                    with rank_generic_sharding(grid):
                        _, sp_params, sp_bufs, _, s3 = urg.stage3_apply_and_partition(
                            sp, fw_c, bw_c, reshard_after_forward=True, skip_recompile=False
                        )
                    pkg = finalize_pkg(urg.current_jwd, sp_params, sp_bufs)
                    choices = s2["assign_by_name"]
                    parts = (float(s1["T_trace_s"]), float(s2["T_plan_s"]), float(s3["T_apply_total_s"]))
                    extra = {"s1": s1, "s2": {k: v for k, v in s2.items() if k != "assign_by_name"}, "s3": s3, "mem_high": use_high}
                else:
                    ts0 = time.perf_counter()
                    ap = AutoParallel(
                        meta_model(),
                        make_in(req_b, req_l),
                        grid,
                        mp,
                        cost_model="measured",
                        solver="approx",
                        repeated_subgraphs=True,
                    )
                    with ap:
                        t_trace = time.perf_counter() - ts0
                        tp0 = time.perf_counter()
                        ap.add_input_constraints(in_constraint)
                        if req_high is not None:
                            use_high = req_high
                        else:
                            binfo = estimate_adaptive_param_budget_high(ap.sharding_optimizer)
                            use_high = min(mem_high, binfo["recommended_high"]) if req_l >= 2048 else binfo["recommended_high"]
                        ap.add_parameter_memory_constraint(high=use_high)
                        ap.sharding_optimizer._even_shard_guard = even_shard_guard
                        solver_cls = GuardedApproxShardingSolver if even_shard_guard else ApproximateShardingSolver
                        eng = solver_cls(ap.sharding_optimizer, candidate_limit=None)
                        sol = eng.get_solution(verbose=False)
                        opt = ap.sharding_optimizer
                        obj_us = float(eng.result.objective)
                        choices = {
                            n.name: eng.cur_out[opt.node_map[n]]
                            for n in opt.strats
                            if n.op != "output" and opt.node_map[n] in eng.cur_out
                        }
                        t_plan = time.perf_counter() - tp0
                        ta0 = time.perf_counter()
                        with rank_generic_sharding(grid), _fix_upstream_view_contiguous():
                            sp_params, sp_bufs = ap._apply_placement_common(sol)
                            from autoparallel.api import mark_fsdp_all_gather_recomputation

                            mark_fsdp_all_gather_recomputation(ap.parallel_gm.graph, ap.reshard_after_forward)
                            pkg = pack_code_from_compilers(ap.joint_with_descriptors, sp_params, sp_bufs, grid)
                        t_apply = time.perf_counter() - ta0
                    parts = (float(t_trace), float(t_plan), float(t_apply))
                    extra = {"mem_high": use_high}

                t_end = time.monotonic()
                pipe.send(
                    (
                        "ok",
                        {
                            "choices": choices,
                            "pkg": pkg,
                            "parts": parts,
                            "obj_us": float(obj_us),
                            "bg_start": t_beg,
                            "bg_end": t_end,
                            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0,
                            "extra": extra,
                            "error": None,
                        },
                    )
                )
            except Exception:
                t_end = time.monotonic()
                pipe.send(
                    (
                        "err",
                        {
                            "error": traceback.format_exc(),
                            "bg_start": t_beg,
                            "bg_end": t_end,
                            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0,
                        },
                    )
                )
    except BaseException:
        pipe.send(("fatal", traceback.format_exc()))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        pipe.close()


class SidecarManager:
    """Rank-0 manager for CPU-isolated Sidecar compilation."""

    def __init__(
        self,
        mode: str,
        mesh_shape: tuple[int, ...],
        mesh_dim_names: tuple[str, ...],
        init_batch: int,
        init_len: int,
        in_constraint,
        mem_high: float,
        vocab_size: int,
        model_factory: Callable[[], torch.nn.Module],
        calibrate_fn: Callable[[int], None] | None,
        cores: list[int],
        upstream_path: str | None = None,
        work_dir: str | None = None,
        even_shard_guard: bool = True,
        init_shim_fn: Callable[[], None] | None = None,
    ):
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(
            target=_sidecar_worker,
            args=(
                child,
                cores,
                mode,
                mesh_shape,
                mesh_dim_names,
                init_batch,
                init_len,
                in_constraint,
                mem_high,
                vocab_size,
                model_factory,
                calibrate_fn,
                upstream_path,
                work_dir,
                even_shard_guard,
                init_shim_fn,
            ),
        )
        self.proc.daemon = True
        self.proc.start()
        child.close()

    def wait_ready(self):
        tag, payload = self.pipe.recv()
        if tag != "ready":
            raise RuntimeError(f"Sidecar init failed ({tag}): {payload}")
        return payload

    def submit(self, batch: int, seq_len: int, old_assign: dict | None = None, mem_high: float | None = None):
        self.pipe.send({"batch": batch, "seq_len": seq_len, "old_assign": old_assign, "mem_high": mem_high})

    def poll(self) -> bool:
        return self.pipe.poll()

    def recv(self):
        tag, payload = self.pipe.recv()
        if tag == "fatal":
            raise RuntimeError(f"Sidecar fatal error: {payload}")
        return tag, payload

    def close(self):
        try:
            self.pipe.send(None)
        except Exception:
            pass
        self.proc.join(timeout=15)
        if self.proc.is_alive():
            self.proc.terminate()
