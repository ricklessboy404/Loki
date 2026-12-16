"""End-to-end Multi-Regime Runtime integrating RegimeManager, SidecarManager, bind_code, and delta_migrate."""
from __future__ import annotations

import gc
import time
from typing import Any, Callable

import torch

from .handoff import bind_code
from .migrate import delta_migrate
from .regime import CompiledRegime, RegimeManager, SymbolicCostModel, compute_param_layout_sig
from .sidecar import SidecarManager


class MultiRegimeRuntime:
    """Coordinates online regime selection, background Sidecar compilation, and live delta state migration."""

    def __init__(
        self,
        grid,
        model_builder: Callable[[], torch.nn.Module],
        optimizer_factory: Callable[[torch.nn.Module], torch.optim.Optimizer],
        sidecar: SidecarManager | None = None,
        regime_manager: RegimeManager | None = None,
        batch_divisor: int = 1,
    ):
        self.grid = grid
        self.mesh_shape = tuple(grid.shape)
        self.model_builder = model_builder
        self.optimizer_factory = optimizer_factory
        self.sidecar = sidecar
        self.regime_manager = regime_manager or RegimeManager()
        self.batch_divisor = int(batch_divisor)

        self.active_model: torch.nn.Module | None = None
        self.active_optimizer: torch.optim.Optimizer | None = None
        self.bg_inflight: dict[str, Any] | None = None
        self.regime_counter: int = 0
        self.history: list[dict[str, Any]] = []

    def _pkg_to_regime(self, pkg: dict, batch: int, seq_len: int, obj_us: float) -> CompiledRegime:
        param_layouts = {
            name: tuple(repr(p) for p in placements)
            for name, _shape, _dtype, placements, _grad in pkg["params"]
        }
        sig = compute_param_layout_sig(param_layouts)
        self.regime_counter += 1
        rid = f"regime_{self.regime_counter}_B{batch}_S{seq_len}_{sig[:6]}"
        cost_model = SymbolicCostModel.fit_from_samples([(batch, seq_len, obj_us)])
        return CompiledRegime(
            regime_id=rid,
            mesh_shape=self.mesh_shape,
            anchor_batch=batch,
            anchor_seq=seq_len,
            param_layout_sig=sig,
            param_layouts=param_layouts,
            cost_model=cost_model,
            batch_divisor=self.batch_divisor,
            artifact=pkg,
        )

    def _activate_package(self, pkg: dict) -> tuple[torch.nn.Module, torch.optim.Optimizer, float, dict | None]:
        t0 = time.perf_counter()
        new_mod = bind_code(pkg, self.model_builder, self.grid)
        new_mod.to_empty(device="cuda")
        new_opt = self.optimizer_factory(new_mod)
        bind_s = time.perf_counter() - t0

        mig_stats = None
        if self.active_model is not None and self.active_optimizer is not None:
            t_m0 = time.perf_counter()
            mig_stats = delta_migrate(self.active_model, self.active_optimizer, new_mod, new_opt)
            mig_stats["migrate_s"] = round(time.perf_counter() - t_m0, 4)
            old_m, old_o = self.active_model, self.active_optimizer
            self.active_model = None
            self.active_optimizer = None
            del old_m, old_o
            gc.collect()

        self.active_model = new_mod
        self.active_optimizer = new_opt
        return new_mod, new_opt, bind_s, mig_stats

    def init_from_sidecar(
        self,
        init_batch: int,
        init_len: int,
        init_state_fn: Callable[[torch.nn.Module], None] | None = None,
    ) -> dict[str, Any]:
        """Wait for Sidecar initial dynamic package, bind it, and register the first regime."""
        assert self.sidecar is not None
        ready = self.sidecar.wait_ready()
        pkg = ready["init_pkg"]
        obj_us = float(ready["cold_info"]["init_obj_us"])

        new_mod, _new_opt, bind_s, _ = self._activate_package(pkg)
        if init_state_fn is not None:
            init_state_fn(new_mod)

        regime = self._pkg_to_regime(pkg, init_batch, init_len, obj_us)
        self.regime_manager.register_regime(regime, set_active=True)
        return {
            "regime_id": regime.regime_id,
            "bind_s": round(bind_s, 4),
            "cold_info": ready["cold_info"],
        }

    def _poll_and_install_bg(self) -> dict[str, Any] | None:
        if self.sidecar is None or self.bg_inflight is None:
            return None
        if not self.sidecar.poll():
            return None
        tag, payload = self.sidecar.recv()
        req = self.bg_inflight
        self.bg_inflight = None
        if tag != "ok":
            return {"status": "err", "error": payload.get("error")}

        pkg = payload["pkg"]
        obj_us = float(payload["obj_us"])
        cand = self._pkg_to_regime(pkg, req["batch"], req["seq_len"], obj_us)
        cur_id = self.regime_manager.active_regime_id

        # Register & coalesce into RegimeManager
        registered = self.regime_manager.register_regime(cand, set_active=False)
        if registered.regime_id == cur_id:
            # Coalesced into already active regime: zero switch needed!
            return {
                "status": "coalesced_into_active",
                "regime_id": cur_id,
                "bg_parts": payload["parts"],
            }

        # Switch to newly compiled regime via bind_code + delta_migrate
        _, _, bind_s, mig_stats = self._activate_package(registered.artifact)
        self.regime_manager.active_regime_id = registered.regime_id
        return {
            "status": "switched_to_new",
            "regime_id": registered.regime_id,
            "bind_s": round(bind_s, 4),
            "mig_stats": mig_stats,
            "bg_parts": payload["parts"],
        }

    def before_step(
        self,
        batch: int,
        seq_len: int,
        expected_steps: int = 30,
        mem_high: float | None = None,
    ) -> dict[str, Any]:
        """Run before each training step: installs any completed BG regime, then evaluates 3-way transition."""
        bg_event = self._poll_and_install_bg()
        dec = self.regime_manager.decide(batch, seq_len, self.mesh_shape, expected_steps=expected_steps)

        ev: dict[str, Any] = {
            "batch": batch,
            "seq_len": seq_len,
            "action": dec.action,
            "reason": dec.reason,
            "eval_ms": round(dec.eval_ms, 4),
            "bg_event": bg_event,
            "switch_bind_s": 0.0,
            "mig_stats": None,
        }

        if dec.action == "STAY":
            ev["active_regime_id"] = self.regime_manager.active_regime_id
        elif dec.action == "SWITCH_CACHED" and dec.target_regime_id is not None:
            target = self.regime_manager.regimes[dec.target_regime_id]
            _, _, bind_s, mig_stats = self._activate_package(target.artifact)
            self.regime_manager.active_regime_id = target.regime_id
            ev["switch_bind_s"] = round(bind_s, 4)
            ev["mig_stats"] = mig_stats
            ev["active_regime_id"] = target.regime_id
        elif dec.action == "STAY_AND_BG_COMPILE":
            if self.sidecar is not None and self.bg_inflight is None:
                self.bg_inflight = {"batch": batch, "seq_len": seq_len}
                self.sidecar.submit(batch, seq_len, mem_high=mem_high)
                ev["bg_submitted"] = True
            ev["active_regime_id"] = self.regime_manager.active_regime_id
        elif dec.action == "COMPILE_NEW":
            if self.sidecar is not None:
                # Wait for any inflight first, then submit & block-wait for mandatory compile
                if self.bg_inflight is not None:
                    while not self.sidecar.poll():
                        time.sleep(0.05)
                    self._poll_and_install_bg()
                self.bg_inflight = {"batch": batch, "seq_len": seq_len}
                self.sidecar.submit(batch, seq_len, mem_high=mem_high)
                while not self.sidecar.poll():
                    time.sleep(0.05)
                ev["sync_compile_event"] = self._poll_and_install_bg()
            ev["active_regime_id"] = self.regime_manager.active_regime_id

        self.history.append(ev)
        return ev

    def observe_step_time(self, batch: int, seq_len: int, actual_step_s: float) -> None:
        """Online refinement hook: records observed step latency on active regime."""
        if self.regime_manager.active_regime_id is None:
            return
        r = self.regime_manager.regimes[self.regime_manager.active_regime_id]
        r.min_seq_seen = min(r.min_seq_seen, seq_len)
        r.max_seq_seen = max(r.max_seq_seen, seq_len)
        samples = r.metadata.setdefault("observed_samples", [(r.anchor_batch, r.anchor_seq, r.cost_model.predict_us(r.anchor_batch, r.anchor_seq))])
        samples.append((batch, seq_len, actual_step_s * 1e6))
        if len(samples) >= 3:
            r.cost_model = SymbolicCostModel.fit_from_samples(samples)
