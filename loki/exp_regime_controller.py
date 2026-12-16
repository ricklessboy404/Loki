"""Validate loki/regime.py against fine-grained sweep data (exp_regime_sweep.json).

1. Analytical Cost Accuracy:
   Fits SymbolicCostModel from sparse anchor samples (e.g., 5 points) for B4_S1024,
   B4_S2304, and B2_S1280, then evaluates MAPE and Max Error across all 31 points.
2. Dynamic Trajectory Simulation:
   Simulates a 14-phase continuous + cross-boundary trajectory under:
   - Long-horizon steady phases (expected_steps=50)
   - Short-burst phases (expected_steps=5)
   Measures decision latency (eval_ms), STAY/SWITCH_CACHED/COMPILE_NEW counts,
   and step-cost optimality gap vs per-point oracle.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT / "third_party" / "autoparallel"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from loki.regime import CompiledRegime, RegimeManager, SymbolicCostModel


def main():
    data = json.loads((ROOT / "experiment_results" / "exp_regime_sweep.json").read_text())
    labels = data["cross_matrix_labels"]
    points = data["points"]
    mat = data["cross_matrix"]

    # Part 1: Fit SymbolicCostModel on sparse anchors and evaluate on ALL feasible points
    fit_specs = {
        "B4_S1024": [(4, 512), (4, 1024), (4, 2048), (4, 4096), (4, 8192)],
        "B4_S2304": [(4, 512), (4, 1024), (4, 2304), (4, 4096), (4, 8192)],
        "B2_S1280": [(2, 512), (2, 1280), (2, 4096), (4, 1024), (4, 4096)],
    }

    fitted_models: dict[str, SymbolicCostModel] = {}
    fit_report = {}

    print("=== Part 1: SymbolicCostModel Fit Accuracy (5 anchors -> all feasible points) ===")
    for rep_label, anchors in fit_specs.items():
        i = labels.index(rep_label)
        anchor_samples = []
        for b, s in anchors:
            j = labels.index(f"B{b}_S{s}")
            anchor_samples.append((b, s, mat[i][j]["obj_us"]))
        model = SymbolicCostModel.fit_from_samples(anchor_samples)
        fitted_models[rep_label] = model

        errs = []
        unseen_errs = []
        for j, pt in enumerate(points):
            cell = mat[i][j]
            if not cell["feasible"] or cell["obj_us"] is None:
                continue
            pred = model.predict_us(pt["batch"], pt["seq_len"])
            true_v = cell["obj_us"]
            pct_err = abs(pred - true_v) / true_v * 100.0
            errs.append(pct_err)
            if (pt["batch"], pt["seq_len"]) not in anchors:
                unseen_errs.append(pct_err)

        fit_report[rep_label] = {
            "num_feasible_eval": len(errs),
            "all_mape_pct": round(sum(errs) / len(errs), 4),
            "all_max_err_pct": round(max(errs), 4),
            "unseen_mape_pct": round(sum(unseen_errs) / len(unseen_errs), 4),
            "unseen_max_err_pct": round(max(unseen_errs), 4),
        }
        print(
            f"  [{rep_label}] eval_pts={len(errs)} | unseen_MAPE={fit_report[rep_label]['unseen_mape_pct']:.3f}% "
            f"| unseen_MaxErr={fit_report[rep_label]['unseen_max_err_pct']:.3f}%"
        )

    # Part 2: Simulate 14-phase trajectory under RegimeManager
    trajectory = [
        (4, 1024),
        (4, 1280),
        (4, 1536),
        (4, 1792),
        (4, 2048),
        (4, 4096),
        (4, 3072),
        (4, 6144),
        (4, 8192),
        (4, 2048),
        (4, 1280),
        (4, 4608),
        (4, 512),
        (4, 3584),
    ]

    # Build synthetic param layouts matching sweep counts for realistic migration cost
    def _make_dummy_layouts(rep_label: str) -> dict[str, tuple[str, ...]]:
        idx = labels.index(rep_label)
        # Use distinct layout tags per cluster so migration sees realistic ~138 changed params
        if rep_label == "B4_S1024":
            return {f"p{k}": ("S0", "S0") if k < 253 else ("S0", "S1") for k in range(310)}
        if rep_label == "B4_S2304":
            return {f"p{k}": ("S0", "S0") for k in range(310)}
        return {f"p{k}": ("S0", "S0") for k in range(310)}

    traj_reports = {}
    for horizon_name, exp_steps in (("steady_horizon_50", 50), ("short_burst_5", 5)):
        mgr = RegimeManager(switch_tol_pct=2.0, probe_ratio=2.0, eff_bw_gbps=8.0)
        # Cold start at first point (4, 1024) -> registers B4_S1024
        r_short = CompiledRegime(
            regime_id="regime_short",
            mesh_shape=(2, 2),
            anchor_batch=4,
            anchor_seq=1024,
            param_layout_sig="short_sig",
            param_layouts=_make_dummy_layouts("B4_S1024"),
            cost_model=fitted_models["B4_S1024"],
            batch_divisor=4,
        )
        r_long = CompiledRegime(
            regime_id="regime_long",
            mesh_shape=(2, 2),
            anchor_batch=4,
            anchor_seq=4096,
            param_layout_sig="long_sig",
            param_layouts=_make_dummy_layouts("B4_S2304"),
            cost_model=fitted_models["B4_S2304"],
            batch_divisor=4,
        )
        mgr.register_regime(r_short, set_active=True)

        events = []
        action_counts = {"STAY": 0, "SWITCH_CACHED": 0, "COMPILE_NEW": 0, "STAY_AND_BG_COMPILE": 0}
        eval_times_ms = []
        regrets = []

        for step_idx, (b, s) in enumerate(trajectory):
            if step_idx == 0:
                events.append({"step": 0, "shape": f"B{b}_S{s}", "action": "INIT", "regime": "regime_short", "eval_ms": 0.0, "regret_pct": 0.0})
                continue

            dec = mgr.decide(b, s, (2, 2), expected_steps=exp_steps)
            action_counts[dec.action] = action_counts.get(dec.action, 0) + 1
            eval_times_ms.append(dec.eval_ms)

            # Simulate background compilation completing when STAY_AND_BG_COMPILE triggers at S=4096
            if dec.action == "STAY_AND_BG_COMPILE" and s >= 4096 and "regime_long" not in mgr.regimes:
                mgr.register_regime(r_long, set_active=True)
                active_rep = "B4_S2304"
            elif dec.action == "SWITCH_CACHED" and dec.target_regime_id is not None:
                mgr.active_regime_id = dec.target_regime_id
                active_rep = "B4_S1024" if mgr.active_regime_id == "regime_short" else "B4_S2304"
            else:
                active_rep = "B4_S1024" if mgr.active_regime_id == "regime_short" else "B4_S2304"

            # Look up exact sweep regret of the chosen regime at (b, s)
            i_rep = labels.index(active_rep)
            j_tgt = labels.index(f"B{b}_S{s}")
            regret_pct = float(mat[i_rep][j_tgt]["regret_pct"])
            regrets.append(regret_pct)
            events.append({
                "step": step_idx,
                "shape": f"B{b}_S{s}",
                "action": dec.action,
                "reason": dec.reason,
                "regime": mgr.active_regime_id,
                "eval_ms": round(dec.eval_ms, 4),
                "regret_pct": round(regret_pct, 3),
            })

        traj_reports[horizon_name] = {
            "action_counts": action_counts,
            "mean_eval_ms": round(sum(eval_times_ms) / len(eval_times_ms), 4),
            "max_eval_ms": round(max(eval_times_ms), 4),
            "mean_regret_pct": round(sum(regrets) / len(regrets), 3),
            "max_regret_pct": round(max(regrets), 3),
            "events": events,
        }
        print(f"\n=== Part 2: Trajectory Simulation [{horizon_name}] ===")
        print(
            f"  actions={action_counts} | mean_eval={traj_reports[horizon_name]['mean_eval_ms']:.4f} ms "
            f"| mean_regret={traj_reports[horizon_name]['mean_regret_pct']:.3f}% "
            f"| max_regret={traj_reports[horizon_name]['max_regret_pct']:.3f}%"
        )
        for ev in events:
            print(f"    [{ev['step']:2d}] {ev['shape']:8s} -> {ev['action']:19s} ({ev['regime']}) | eval={ev['eval_ms']:.3f}ms | regret={ev['regret_pct']:.2f}% | {ev.get('reason','')}")

    out_path = ROOT / "experiment_results" / "exp_regime_controller.json"
    out_path.write_text(json.dumps({"fit_report": fit_report, "trajectories": traj_reports}, indent=2))
    print(f"\nSAVED: {out_path}")


if __name__ == "__main__":
    main()
