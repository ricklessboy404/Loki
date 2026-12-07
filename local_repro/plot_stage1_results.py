"""Generate publication-grade figures (fig13-fig14) from Stage 1 E7/E8 JSON results."""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "experiment_results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 220,
})

C_NAVY = "#1f4e78"
C_BLUE = "#3b82f6"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_CORAL = "#dc2626"
C_SLATE = "#64748b"
C_PURPLE = "#7c3aed"


def _dedup_pass(candidates):
    return [
        c for c in candidates
        if c.get("duplicate_of") is None and c.get("status") == "PASS"
    ]


def plot_fig13():
    """Draw Predicted vs. Measured Step Time scatter + High-Pressure Strategy Ranking."""
    d7 = json.loads((RES_DIR / "e7_estimator_audit.json").read_text(encoding="utf-8"))
    s1 = d7["scenarios"]["S1"]
    s2 = d7["scenarios"]["S2"]
    s3 = d7["scenarios"]["S3"]

    s1_dedup = _dedup_pass(s1["candidates"])
    s2_dedup = _dedup_pass(s2["candidates"])
    s3_dedup = _dedup_pass(s3["candidates"])
    s2_comp = [c for c in s2_dedup if c.get("compile_status") == "PASS"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.18]}
    )

    # --- Panel A: Predicted vs. Measured Step Time ---
    max_x = 2950.0
    max_y = 3350.0
    xs = np.linspace(0.0, max_x, 200)
    ax1.fill_between(
        xs, xs * 0.85, xs * 1.15,
        color=C_TEAL, alpha=0.10, label="±15% Band around Ideal"
    )
    ax1.plot(xs, xs, linestyle="--", color="#475569", linewidth=1.3, label="Ideal (y = x)")

    ax1.scatter(
        [c["pred_total_ms"] for c in s1_dedup],
        [c["real_eager_median_ms"] for c in s1_dedup],
        s=62, color=C_BLUE, marker="o", edgecolor="white", linewidth=0.7,
        zorder=4, label=f"B=4, Seq=1024 (Eager, n={len(s1_dedup)})",
    )
    ax1.scatter(
        [c["pred_total_ms"] for c in s2_dedup],
        [c["real_eager_median_ms"] for c in s2_dedup],
        s=64, color=C_AMBER, marker="s", edgecolor="white", linewidth=0.7,
        zorder=4, label=f"B=4, Seq=2048 (Eager, n={len(s2_dedup)})",
    )
    ax1.scatter(
        [c["pred_total_ms"] for c in s2_comp],
        [c["real_compile_median_ms"] for c in s2_comp],
        s=92, color=C_TEAL, marker="^", edgecolor="#0f172a", linewidth=0.9,
        zorder=5, label=f"B=4, Seq=2048 (torch.compile, n={len(s2_comp)})",
    )
    ax1.scatter(
        [c["pred_total_ms"] for c in s3_dedup],
        [c["real_eager_median_ms"] for c in s3_dedup],
        s=75, color=C_PURPLE, marker="D", edgecolor="white", linewidth=0.7,
        zorder=4, label=f"B=2, Seq=2048 (Eager, n={len(s3_dedup)})",
    )

    # Callout for Stale Plan Replay outlier in B=4, Seq=2048 (Eager)
    stale_s2 = next(c for c in s2_dedup if "Stale" in c.get("name", ""))
    ax1.annotate(
        f"Stale Plan Replay (Eager)\nPred {stale_s2['pred_total_ms']:.0f} ms vs. Real {stale_s2['real_eager_median_ms']:.0f} ms",
        xy=(stale_s2["pred_total_ms"] + 25, stale_s2["real_eager_median_ms"]),
        xytext=(1420, 2500),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.3),
        fontsize=8.5, fontweight="bold", color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#fecaca"),
        zorder=6,
    )

    # Balanced summary box showing BOTH backends honestly (placed in open upper band y > 2750)
    m_s1_e = s1["metrics"]["eager"]["dedup"]
    m_s2_e = s2["metrics"]["eager"]["dedup"]
    m_s2_c = s2["metrics"]["compile"]["dedup"]
    summary_text = (
        "Main Workload (B=4, Seq=2048, Dedup)\n"
        f"• torch.compile (n={m_s2_c['n']}): ρ = {m_s2_c['spearman_rho']:.3f}, "
        f"MAPE = {m_s2_c['mape_pct']:.1f}%, Regret = {m_s2_c['regret_top1_pct']:.0f}%\n"
        f"• Eager (n={m_s2_e['n']}): ρ = {m_s2_e['spearman_rho']:.3f}, "
        f"MAPE = {m_s2_e['mape_pct']:.1f}%, Regret = {m_s2_e['regret_top1_pct']:.0f}%\n"
        f"• Short Seq Eager (n={m_s1_e['n']}): ρ = {m_s1_e['spearman_rho']:.3f}, "
        f"Regret = {m_s1_e['regret_top1_pct']:.0f}%"
    )
    ax1.text(
        0.03, 0.98, summary_text,
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        zorder=6,
    )

    ax1.set_xlim(0, max_x)
    ax1.set_ylim(0, max_y)
    ax1.set_xlabel("Analytical Predicted Step Time (ms)")
    ax1.set_ylabel("Measured Step Time (ms)")
    ax1.set_title("Predicted vs. Measured Step Time (Unique Feasible Plans)")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: Strategy Ranking on Main Workload (B=4, Seq=2048) ---
    # Order top-to-bottom by compiled time (with failed compile placed at bottom)
    ordered = sorted(
        s2_dedup,
        key=lambda c: (
            0 if c.get("compile_status") == "PASS" else 1,
            c.get("real_compile_median_ms") or c["real_eager_median_ms"],
        ),
    )

    label_map = {
        "1D FSDP (Unconstrained)": "1D FSDP\n(Unconstrained)",
        "2D Auto (Unconstrained)": "2D Auto\n(Unconstrained)",
        "2D Auto (Mem <= 30%)": "2D Auto\n(Mem ≤ 30%)",
        "Stale Plan Replay": "Stale Plan Replay\n(1K Plan on 2K)",
    }
    ylabels = [label_map.get(c["name"], c["name"]) for c in ordered]
    y = np.arange(len(ordered))[::-1]
    h = 0.25

    pred_vals = [c["pred_total_ms"] for c in ordered]
    eager_vals = [c["real_eager_median_ms"] for c in ordered]
    comp_vals = [c.get("real_compile_median_ms") for c in ordered]

    ax2.barh(y + h, pred_vals, height=h, color=C_BLUE, label="Analytical Prediction")
    ax2.barh(y, eager_vals, height=h, color=C_AMBER, label="Measured (Eager)")
    comp_plot = [v if v is not None else 0.0 for v in comp_vals]
    ax2.barh(y - h, comp_plot, height=h, color=C_TEAL, label="Measured (torch.compile)")

    for idx, c in enumerate(ordered):
        yi = y[idx]
        pv = pred_vals[idx]
        ev = eager_vals[idx]
        cv = comp_vals[idx]
        ax2.text(pv + 35, yi + h, f"{pv:.0f} ms", va="center", ha="left", fontsize=8.5, color="#1e3a8a", fontweight="bold")
        ax2.text(ev + 35, yi, f"{ev:.0f} ms", va="center", ha="left", fontsize=8.5, color="#92400e", fontweight="bold")
        if cv is not None:
            ax2.text(cv + 35, yi - h, f"{cv:.0f} ms", va="center", ha="left", fontsize=8.5, color="#115e59", fontweight="bold")
        else:
            ax2.text(
                35, yi - h,
                "Compile Failed (Cyclic Overlap Dep)",
                va="center", ha="left", fontsize=8.8, color=C_CORAL, fontweight="bold",
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels)
    ax2.set_xlim(0, 3450)
    ax2.set_xlabel("Step Time (ms)")
    ax2.set_title("Strategy Ranking on Main Workload (B=4, Seq=2048)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig13_estimator_rank_audit.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig14():
    """Draw Steady-State Throughput & Peak Memory + Reconfig/Compile Stall Breakdown."""
    d8 = json.loads((RES_DIR / "e8_compile_probe.json").read_text(encoding="utf-8"))
    e81 = d8["groups"]["E8-1"]
    e83 = d8["groups"]["E8-3"]
    e84 = d8["groups"]["E8-4"]

    def get_e81(length, mode):
        return next(x for x in e81 if x["length"] == length and x["mode"] == mode)

    b_eager = get_e81(2048, "eager")
    b_comp_off = get_e81(2048, "off")
    b_comp_on = get_e81(2048, "on")
    b_4096_oom = get_e81(4096, "on")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.5), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # --- Panel A: Steady-State Throughput & Peak Memory (Seq=2048) ---
    labels_a = [
        "Official\nEager",
        "Official\ntorch.compile",
        "Official\ncompile + AC",
        "Loki Async +\ntorch.compile",
    ]
    tps_vals = [
        b_eager["throughput_tps"],
        b_comp_off["throughput_tps"],
        b_comp_on["throughput_tps"],
        e83["throughput_tps"],
    ]
    mem_vals = [
        b_eager["peak_mem_gib"],
        b_comp_off["peak_mem_gib"],
        b_comp_on["peak_mem_gib"],
        e83["peak_mem_gib"],
    ]
    bar_colors = [C_SLATE, C_BLUE, C_BLUE, C_TEAL]
    bar_hatches = ["", "", "//", ""]

    x = np.arange(len(labels_a))
    w = 0.50
    bars = ax1.bar(x, tps_vals, width=w, color=bar_colors, edgecolor="#1e293b", linewidth=0.7, zorder=3)
    for bar, h in zip(bars, bar_hatches):
        if h:
            bar.set_hatch(h)

    base_tps = tps_vals[0]
    for i, val in enumerate(tps_vals):
        if i == 0:
            lbl = f"{val:,.0f}\n(Baseline)"
        else:
            gain = (val - base_tps) / base_tps * 100.0
            lbl = f"{val:,.0f}\n(+{gain:.1f}%)"
        ax1.text(x[i], val + 130, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("Steady-State Throughput (tokens/s)")
    ax1.set_ylim(0, 9800)
    ax1.set_title("Steady-State Throughput & Peak Memory (Seq=2048)")
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(
        x, mem_vals, color=C_CORAL, linestyle="--", linewidth=2.0,
        marker="o", markersize=8.0, markerfacecolor="white", markeredgewidth=2.0,
        zorder=6,
    )
    ax1_r.set_ylabel("Peak GPU Memory (GiB)", color=C_CORAL)
    ax1_r.tick_params(axis="y", colors=C_CORAL)
    ax1_r.set_ylim(9.8, 15.6)
    ax1_r.spines["top"].set_visible(False)

    # Position memory labels cleanly inside the bars, well below bar tops and above bottom note
    mem_offsets = [(0, -17), (0, -17), (0, -17), (0, 12)]
    for i, mv in enumerate(mem_vals):
        dx, dy = mem_offsets[i]
        va = "top" if dy < 0 else "bottom"
        ax1_r.annotate(
            f"{mv:.2f} GiB",
            xy=(x[i], mv), xytext=(dx, dy), textcoords="offset points",
            ha="center", va=va, fontsize=8.5, fontweight="bold", color=C_CORAL,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#fecaca", alpha=0.95),
            zorder=7,
        )

    legend_handles_a = [
        Patch(facecolor=C_SLATE, edgecolor="#1e293b", label="Throughput: Official Eager"),
        Patch(facecolor=C_BLUE, edgecolor="#1e293b", label="Throughput: Official compile / +AC (hatched)"),
        Patch(facecolor=C_TEAL, edgecolor="#1e293b", label="Throughput: Loki Async + compile"),
        Line2D([0], [0], color=C_CORAL, linestyle="--", lw=2.0, marker="o",
               markersize=7, markerfacecolor="white", markeredgewidth=2.0, label="Peak GPU Memory (GiB)"),
    ]
    ax1.legend(handles=legend_handles_a, loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    ax1.text(
        0.50, 0.03,
        f"Seq=4096 (2×2 Mesh) + Auto AC: {b_4096_oom['status']} (4.64 GiB logits alloc; 2.53 GiB free)",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=8.2, color=C_CORAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff5f5", edgecolor="#fecaca"),
        zorder=7,
    )

    # --- Panel B: Reconfiguration & Compile Stall Breakdown (Seq=2048) ---
    # Compute exact components from JSON
    off_ap = b_comp_off["T_autoparallel_compile_s"]
    off_fw = b_comp_off["T_inductor_fw_stall_s"]
    off_bw = b_comp_off["T_inductor_bw_stall_s"]
    off_other = max(0.0, b_comp_off["T_inductor_cold_s"] - off_fw - off_bw)

    e83_commit = e83["T_commit_pause_s"]
    e83_fw = e83["T_inductor_fw_stall_s"]
    e83_bw = e83["T_inductor_bw_stall_s"]
    e83_other = max(0.0, e83["T_inductor_stall_s"] - e83_fw - e83_bw)

    e84_fw = e84["T_inductor_fw_stall_s"]
    e84_bw = e84["T_inductor_bw_stall_s"]
    e84_other = max(0.0, e84["T_inductor_stall_s"] - e84_fw - e84_bw)

    src_med = e83["source_steady"]["median_step_ms"]
    dur_med = statistics.median(s["seconds"] * 1000.0 for s in e83["steps_during"])
    slowdown_pct = (dur_med - src_med) / src_med * 100.0
    cache_red_pct = (1.0 - e84["T_inductor_stall_s"] / e83["T_inductor_stall_s"]) * 100.0

    labels_b = [
        "Official\ntorch.compile\n(Cold Start)",
        "Loki Async +\ntorch.compile\n(Cold Cache)",
        "Loki Async +\ntorch.compile\n(Cache Hit)",
        "Loki Async\n(Eager Baseline,\nNo Compile)",
    ]
    reconfig_plan = np.array([off_ap, 0.0, 0.0, 0.0])
    commit_pause = np.array([0.0, e83_commit, 0.0, e83_commit])
    fw_compile = np.array([off_fw, e83_fw, e84_fw, 0.0])
    bw_compile = np.array([off_bw, e83_bw, e84_bw, 0.0])
    other_init = np.array([off_other, e83_other, e84_other, 0.0])

    xb = np.arange(len(labels_b))
    wb = 0.50

    b_bot = np.zeros(len(labels_b))
    ax2.bar(xb, reconfig_plan, width=wb, bottom=b_bot, color=C_NAVY, label="Graph Reconfig & Plan (Foreground)")
    b_bot += reconfig_plan
    ax2.bar(xb, commit_pause, width=wb, bottom=b_bot, color=C_TEAL, label="Commit Pause (Bind & Migrate)")
    b_bot += commit_pause
    ax2.bar(xb, fw_compile, width=wb, bottom=b_bot, color=C_AMBER, label="Inductor Forward Compile")
    b_bot += fw_compile
    ax2.bar(xb, bw_compile, width=wb, bottom=b_bot, color=C_PURPLE, label="Inductor Backward Compile")
    b_bot += bw_compile
    ax2.bar(xb, other_init, width=wb, bottom=b_bot, color=C_SLATE, label="Other First-Step / Init Overhead")
    b_bot += other_init

    ax2.axhline(5.0, color=C_CORAL, linestyle="--", linewidth=1.2, zorder=5)
    ax2.annotate(
        "Online Switch Target (5 s)",
        xy=(3.32, 5.0), xytext=(2.95, 76.0),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.1),
        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_CORAL,
    )

    top_notes = [
        f"{b_bot[0]:.1f} s\n(121.2 s Plan +\n203.8 s Compile)",
        f"{b_bot[1]:.1f} s\n({e83['sidecar_bg_s']:.1f} s bg reconfig,\n+{slowdown_pct:.1f}% fg slowdown)",
        f"{b_bot[2]:.1f} s\n(-{cache_red_pct:.1f}% vs. Cold;\n4/4 Cache Hits)",
        f"{b_bot[3]:.2f} s\n(Commit Pause Only)",
    ]
    for i, note in enumerate(top_notes):
        color = C_TEAL if i == 3 else "#0f172a"
        y_pos = b_bot[i] + (10.0 if i == 3 else 6.0)
        ax2.text(xb[i], y_pos, note, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=color)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Foreground Stall Latency (s)")
    ax2.set_ylim(0, 415)
    ax2.set_title("Reconfiguration & Compile Stall Breakdown (Seq=2048)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    ax2.text(
        0.98, 0.57,
        "Note: Official Seq=1024 & dynamic\nreturn (1024→2048→1024) halted by\nInductor overlap cyclic-dep error.",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.0, color="#475569",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "fig14_torch_compile_overhead_and_cache.png", bbox_inches="tight")
    plt.close(fig)


def main():
    plot_fig13()
    plot_fig14()
    print("Generated fig13 and fig14 successfully.")


if __name__ == "__main__":
    main()
