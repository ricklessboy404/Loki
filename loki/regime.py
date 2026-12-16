"""Loki Regime Manager: Millisecond Symbolic Cost/Feasibility Evaluation & 3-Way Transition Control.

Unifies:
1. Symbolic Regime Envelope: compact analytical cost & memory model over (Batch, SeqLen)
   for each compiled dynamic-shape regime, enabling sub-millisecond feasibility & step-time
   queries without re-tracing or re-building factor tables.
2. Regime Coalescing & Pool Management: stores compiled (shape-polymorphic, rank-polymorphic)
   regimes keyed by (mesh_shape, param_layout_sig) so redundant solver jitter is absorbed.
3. Migration-Aware 3-Way Runtime Decision:
   - STAY: current regime is feasible and within tolerance/amortization threshold (0 ms).
   - SWITCH_CACHED: another cached regime is feasible and beats current even after
     accounting for incremental parameter/optimizer migration (0 ms compilation).
   - COMPILE_NEW: no cached regime covers the incoming boundary (e.g. OOM, divisibility,
     mesh resize, or far-outside calibration range); triggers background Sidecar compilation.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SymbolicCostModel:
    """Analytical step-time (us) and peak-activation-memory model over (B, S).

    StepCost(B, S) = max(min_us, c0 + c_b * B + c_s * S + c_bs * (B * S) + c_bs2 * (B * S * S))
    PeakActMem(B, S) = m0 + m_bs * (B * S)
    """

    c0: float
    c_b: float
    c_s: float
    c_bs: float
    c_bs2: float
    min_us: float = 1000.0
    m0_bytes: float = 0.0
    m_bs_bytes: float = 0.0

    @classmethod
    def fit_from_samples(cls, samples: list[tuple[int, int, float]], mem_samples: list[tuple[int, int, float]] | None = None) -> "SymbolicCostModel":
        """Fit 5-parameter linear basis [1, B, S, B*S, B*S^2] via least squares (ridge-stabilized)."""
        import numpy as np

        if len(samples) == 0:
            raise ValueError("Cannot fit SymbolicCostModel from 0 samples")
        if len(samples) == 1:
            b, s, y = samples[0]
            return cls(c0=0.0, c_b=0.0, c_s=0.0, c_bs=y / max(1, b * s), c_bs2=0.0, min_us=y * 0.2)

        X = []
        Y = []
        for b, s, y in samples:
            X.append([1.0, float(b), float(s), float(b * s), float(b * s * s)])
            Y.append(float(y))
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)

        # Normalize columns for numerical conditioning before ridge least-squares
        scales = np.maximum(np.linalg.norm(X_arr, axis=0), 1.0)
        Xn = X_arr / scales
        reg = 1e-8 * np.eye(Xn.shape[1])
        wn = np.linalg.solve(Xn.T @ Xn + reg, Xn.T @ Y_arr)
        w = wn / scales

        m0, m_bs = 0.0, 0.0
        if mem_samples and len(mem_samples) >= 2:
            Xm = np.asarray([[1.0, float(b * s)] for b, s, _ in mem_samples], dtype=np.float64)
            Ym = np.asarray([float(m) for _, _, m in mem_samples], dtype=np.float64)
            wm, _, _, _ = np.linalg.lstsq(Xm, Ym, rcond=None)
            m0, m_bs = max(0.0, float(wm[0])), max(0.0, float(wm[1]))
        elif mem_samples and len(mem_samples) == 1:
            b, s, m = mem_samples[0]
            m_bs = max(0.0, float(m) / max(1, b * s))

        return cls(
            c0=float(w[0]),
            c_b=float(w[1]),
            c_s=float(w[2]),
            c_bs=float(w[3]),
            c_bs2=float(w[4]),
            min_us=float(min(Y_arr)) * 0.25,
            m0_bytes=m0,
            m_bs_bytes=m_bs,
        )

    def predict_us(self, batch: int, seq_len: int) -> float:
        val = (
            self.c0
            + self.c_b * batch
            + self.c_s * seq_len
            + self.c_bs * (batch * seq_len)
            + self.c_bs2 * (batch * seq_len * seq_len)
        )
        return max(self.min_us, float(val))

    def predict_act_bytes(self, batch: int, seq_len: int) -> float:
        return self.m0_bytes + self.m_bs_bytes * (batch * seq_len)


@dataclass
class CompiledRegime:
    """One compiled (shape-polymorphic, rank-polymorphic) parallel execution regime."""

    regime_id: str
    mesh_shape: tuple[int, ...]
    anchor_batch: int
    anchor_seq: int
    param_layout_sig: str
    param_layouts: dict[str, tuple[str, ...]]
    cost_model: SymbolicCostModel
    batch_divisor: int = 1
    seq_divisor: int = 1
    static_mem_bytes: float = 0.0
    max_seq_seen: int = 0
    min_seq_seen: int = 1 << 30
    artifact: Any = None  # Bound module / package / handle
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.max_seq_seen == 0:
            self.max_seq_seen = self.anchor_seq
        self.min_seq_seen = min(self.min_seq_seen, self.anchor_seq)

    def check_feasible(
        self,
        batch: int,
        seq_len: int,
        mesh_shape: tuple[int, ...],
        device_mem_limit_bytes: float | None = None,
    ) -> tuple[bool, str]:
        if tuple(mesh_shape) != tuple(self.mesh_shape):
            return False, f"mesh_mismatch:{mesh_shape}!={self.mesh_shape}"
        if self.batch_divisor > 1 and (batch % self.batch_divisor) != 0:
            return False, f"batch_indivisible:{batch}%{self.batch_divisor}"
        if self.seq_divisor > 1 and (seq_len % self.seq_divisor) != 0:
            return False, f"seq_indivisible:{seq_len}%{self.seq_divisor}"
        if device_mem_limit_bytes is not None:
            est_mem = self.static_mem_bytes + self.cost_model.predict_act_bytes(batch, seq_len)
            if est_mem > device_mem_limit_bytes:
                return False, f"oom_est:{est_mem/1024**3:.2f}GiB>{device_mem_limit_bytes/1024**3:.2f}GiB"
        return True, "ok"


@dataclass
class TransitionDecision:
    action: str  # "STAY" | "SWITCH_CACHED" | "COMPILE_NEW" | "STAY_AND_BG_COMPILE"
    target_regime_id: str | None
    reason: str
    eval_ms: float
    current_feasible: bool
    current_est_us: float | None
    target_est_us: float | None
    est_mig_us: float
    details: dict[str, Any] = field(default_factory=dict)


def compute_param_layout_sig(param_layouts: dict[str, tuple[str, ...]]) -> str:
    payload = json.dumps(sorted(param_layouts.items()), separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def estimate_migration_us(
    src_layouts: dict[str, tuple[str, ...]],
    dst_layouts: dict[str, tuple[str, ...]],
    param_bytes_map: dict[str, int] | None = None,
    eff_bw_gbps: float = 8.0,
    adam_state_factor: float = 3.0,
    fixed_bind_us: float = 600_000.0,  # ~0.6s bind_code + barrier overhead
) -> tuple[int, float]:
    """Fast analytical estimate of state migration + bind time in microseconds."""
    changed = 0
    moved_bytes = 0.0
    for name, src_plc in src_layouts.items():
        dst_plc = dst_layouts.get(name)
        if dst_plc is not None and dst_plc != src_plc:
            changed += 1
            if param_bytes_map is not None and name in param_bytes_map:
                moved_bytes += float(param_bytes_map[name]) * adam_state_factor
            else:
                # Default conservative per-param average (~3.5 MB BF16 * 3 = ~10.5 MB)
                moved_bytes += 3.5 * 1024 * 1024 * adam_state_factor
    if changed == 0:
        return 0, 0.0
    bw_bytes_per_us = eff_bw_gbps * 1e9 / 1e6
    return changed, fixed_bind_us + (moved_bytes / max(1.0, bw_bytes_per_us))


class RegimeManager:
    """Manages compiled symbolic regimes and makes sub-millisecond 3-way transition decisions."""

    def __init__(
        self,
        switch_tol_pct: float = 2.0,
        probe_ratio: float = 2.0,
        device_mem_limit_bytes: float | None = None,
        eff_bw_gbps: float = 8.0,
        param_bytes_map: dict[str, int] | None = None,
    ):
        self.switch_tol_pct = float(switch_tol_pct)
        self.probe_ratio = float(probe_ratio)
        self.device_mem_limit_bytes = device_mem_limit_bytes
        self.eff_bw_gbps = float(eff_bw_gbps)
        self.param_bytes_map = param_bytes_map

        self.regimes: dict[str, CompiledRegime] = {}
        self.active_regime_id: str | None = None
        self.pending_compile_keys: set[tuple[tuple[int, ...], int, int]] = set()

    def register_regime(self, regime: CompiledRegime, set_active: bool = True) -> CompiledRegime:
        # Coalesce if an identical (mesh_shape, param_layout_sig) regime already exists
        for existing in self.regimes.values():
            if existing.mesh_shape == regime.mesh_shape and existing.param_layout_sig == regime.param_layout_sig:
                existing.min_seq_seen = min(existing.min_seq_seen, regime.anchor_seq)
                existing.max_seq_seen = max(existing.max_seq_seen, regime.anchor_seq)
                if set_active:
                    self.active_regime_id = existing.regime_id
                return existing

        self.regimes[regime.regime_id] = regime
        if set_active:
            self.active_regime_id = regime.regime_id
        return regime

    def decide(
        self,
        batch: int,
        seq_len: int,
        mesh_shape: tuple[int, ...],
        expected_steps: int = 30,
    ) -> TransitionDecision:
        t0 = time.perf_counter()
        mesh_shape = tuple(mesh_shape)

        if not self.regimes or self.active_regime_id is None:
            return TransitionDecision(
                action="COMPILE_NEW",
                target_regime_id=None,
                reason="cold_start_empty_pool",
                eval_ms=(time.perf_counter() - t0) * 1000.0,
                current_feasible=False,
                current_est_us=None,
                target_est_us=None,
                est_mig_us=0.0,
            )

        cur = self.regimes[self.active_regime_id]
        cur_ok, cur_reason = cur.check_feasible(batch, seq_len, mesh_shape, self.device_mem_limit_bytes)
        cur_us = cur.cost_model.predict_us(batch, seq_len) if cur_ok else None

        # Evaluate all feasible cached regimes for this mesh
        best_cached: CompiledRegime | None = None
        best_cached_eff_us = float("inf")
        best_cached_raw_us = float("inf")
        best_cached_mig_us = 0.0

        same_mesh_regimes = [r for r in self.regimes.values() if r.mesh_shape == mesh_shape]
        for r in same_mesh_regimes:
            ok, _ = r.check_feasible(batch, seq_len, mesh_shape, self.device_mem_limit_bytes)
            if not ok:
                continue
            raw_us = r.cost_model.predict_us(batch, seq_len)
            if r.regime_id == cur.regime_id:
                mig_us = 0.0
            else:
                _, mig_us = estimate_migration_us(
                    cur.param_layouts,
                    r.param_layouts,
                    param_bytes_map=self.param_bytes_map,
                    eff_bw_gbps=self.eff_bw_gbps,
                )
            eff_us = raw_us + mig_us / max(1, expected_steps)
            if eff_us < best_cached_eff_us:
                best_cached = r
                best_cached_eff_us = eff_us
                best_cached_raw_us = raw_us
                best_cached_mig_us = mig_us

        # Case 1: Current regime is NOT feasible -> must switch to best feasible cached or compile new
        if not cur_ok:
            if best_cached is not None:
                return TransitionDecision(
                    action="SWITCH_CACHED",
                    target_regime_id=best_cached.regime_id,
                    reason=f"current_infeasible({cur_reason})->cached",
                    eval_ms=(time.perf_counter() - t0) * 1000.0,
                    current_feasible=False,
                    current_est_us=None,
                    target_est_us=best_cached_raw_us,
                    est_mig_us=best_cached_mig_us,
                )
            return TransitionDecision(
                action="COMPILE_NEW",
                target_regime_id=None,
                reason=f"no_feasible_cached({cur_reason})",
                eval_ms=(time.perf_counter() - t0) * 1000.0,
                current_feasible=False,
                current_est_us=None,
                target_est_us=None,
                est_mig_us=0.0,
            )

        # Case 2: Current regime IS feasible, check if another cached regime beats it beyond tolerance
        assert cur_us is not None
        if best_cached is not None and best_cached.regime_id != cur.regime_id:
            gain_pct = (cur_us - best_cached_eff_us) / cur_us * 100.0
            if gain_pct > self.switch_tol_pct:
                return TransitionDecision(
                    action="SWITCH_CACHED",
                    target_regime_id=best_cached.regime_id,
                    reason=f"cached_faster_by_{gain_pct:.2f}%",
                    eval_ms=(time.perf_counter() - t0) * 1000.0,
                    current_feasible=True,
                    current_est_us=cur_us,
                    target_est_us=best_cached_raw_us,
                    est_mig_us=best_cached_mig_us,
                )

        # Case 3: Current regime is feasible & best among cached, check if workload drifted far outside
        # all calibrated ranges on this mesh (e.g. >= probe_ratio * max_seq_seen or <= min_seq_seen / probe_ratio)
        all_min_s = min(r.min_seq_seen for r in same_mesh_regimes)
        all_max_s = max(r.max_seq_seen for r in same_mesh_regimes)
        far_above = seq_len >= all_max_s * self.probe_ratio
        far_below = seq_len <= all_min_s / self.probe_ratio
        probe_key = (mesh_shape, batch, seq_len)

        if (far_above or far_below) and probe_key not in self.pending_compile_keys:
            self.pending_compile_keys.add(probe_key)
            return TransitionDecision(
                action="STAY_AND_BG_COMPILE",
                target_regime_id=cur.regime_id,
                reason="outside_calibrated_range_bg_probe",
                eval_ms=(time.perf_counter() - t0) * 1000.0,
                current_feasible=True,
                current_est_us=cur_us,
                target_est_us=cur_us,
                est_mig_us=0.0,
            )

        return TransitionDecision(
            action="STAY",
            target_regime_id=cur.regime_id,
            reason="within_active_regime",
            eval_ms=(time.perf_counter() - t0) * 1000.0,
            current_feasible=True,
            current_est_us=cur_us,
            target_est_us=cur_us,
            est_mig_us=0.0,
        )
