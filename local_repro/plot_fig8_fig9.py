"""Regenerate fig8 and fig9 without 'Sidecar' or 'GraphPickler' labels."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(r"e:\Auto Parallel Gemini")
RESULTS_DIR = ROOT / "experiment_results"
FIGURES_DIR = RESULTS_DIR / "figures"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.0,
})


def plot_fig8():
    with open(RESULTS_DIR / "e6_async_overlap.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    base = data["E6-Base"]
    multi = data["E6-Async-Multi"]["phases"][0]
    rank0 = data["E6-Async-Rank0"]["phases"][0]
    bg_iso = data["E6-Async-Sidecar"]["phases"][0]

    labels = [
        "Sync Baseline\n(Stop-the-World)",
        "Async\n(4-Proc)",
        "Async\n(Rank-0 Thread)",
        "Async\n(Background Compiler\n+ CPU Isolation)",
    ]

    pauses = np.array([
        base["pause_s"],
        multi["pause_s"],
        rank0["pause_s"],
        bg_iso["pause_s"],
    ])
    migrates = np.array([
        base["migrate_s"],
        multi["migrate_s"],
        rank0["migrate_s"],
        bg_iso["migrate_s"],
    ])
    handoffs = np.array([
        0.0,
        multi["bcast_s"],
        rank0["bcast_s"],
        bg_iso["bcast_s"],
    ])
    residuals = np.maximum(0.0, pauses - migrates - handoffs)
    totals = pauses
    slowdowns = np.array([
        0.0,
        multi["slowdown_pct"],
        rank0["slowdown_pct"],
        bg_iso["slowdown_pct"],
    ])

    x = np.arange(len(labels))
    width = 0.42

    fig, ax1 = plt.subplots(figsize=(10.6, 5.6))

    b1 = ax1.bar(x, residuals, width, label="Compile / Graph Residual", color="#3b8ee6", zorder=3)
    b2 = ax1.bar(x, migrates, width, bottom=residuals, label="State Migration", color="#f28c28", zorder=3)
    b3 = ax1.bar(
        x,
        handoffs,
        width,
        bottom=residuals + migrates,
        label="Handoff / Barrier",
        color="#8fa3b8",
        zorder=3,
    )

    ax1.set_ylabel("Foreground Commit Pause (s)", fontsize=12)
    ax1.set_ylim(0, 62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)

    # Bar value labels
    for xi, tot in zip(x, totals):
        y_pos = tot + 1.0 if tot > 2.0 else tot + 0.8
        ax1.text(
            xi,
            y_pos,
            f"{tot:.2f} s",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111111",
        )

    ax2 = ax1.twinx()
    line = ax2.plot(
        x,
        slowdowns,
        color="#c62828",
        marker="D",
        markersize=8.5,
        linewidth=2.3,
        label="Foreground Step Slowdown (%)",
        zorder=5,
    )
    ax2.set_ylabel("Foreground Step Slowdown (%)", fontsize=12, color="#c62828")
    ax2.tick_params(axis="y", colors="#c62828")
    ax2.set_ylim(-150, 2550)
    ax2.spines["top"].set_visible(False)

    # Slowdown labels above markers
    for xi, sd in zip(x, slowdowns):
        offset = 105 if xi in (1, 2) else 95
        ax2.text(
            xi,
            sd + offset,
            f"+{sd:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#c62828",
        )

    ax1.set_title(
        "Foreground Pause Breakdown vs. Background CPU Contention Slowdown",
        fontsize=13.5,
        fontweight="bold",
        pad=12,
    )

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.8,
    )

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig8_async_pause_and_slowdown.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig9():
    with open(RESULTS_DIR / "e6_handoff_routes_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "e6_sidecar_dyn_route2_rank0.json", "r", encoding="utf-8") as f:
        dyn = json.load(f)

    sync_base = summary["sync_baseline_base"]
    fallback = summary["sidecar_fallback_no_handoff"]["static_1024_to_2048"]
    r2_static = summary["route2_pure_code_handoff"]["static_1024_to_2048"]["rank0"]
    r2_dyn_p1 = summary["route2_pure_code_handoff"]["dynamic_1024_to_2048_to_1024"]["rank0_phases"][0]
    r2_dyn_p2 = summary["route2_pure_code_handoff"]["dynamic_1024_to_2048_to_1024"]["rank0_phases"][1]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # ---------------- Panel (a) ----------------
    groups = [
        "Sync\nStop-the-World\n(1024→2048)",
        "Bg. Compiler Fallback\n(Local Apply)\n(1024→2048)",
        "Bg. Compiler +\nSource Handoff\n(1024→2048)",
        "Bg. Compiler +\nSource Handoff\n(2048→1024)",
    ]

    trace_vals = np.array([sync_base["trace_s"], 0.0, 0.0, 0.0])
    plan_vals = np.array([sync_base["plan_s"], 0.0, 0.0, 0.0])
    apply_vals = np.array([sync_base["apply_s"], fallback["residual_s"], 0.0, 0.0])
    local_bind_vals = np.array([0.0, 0.0, r2_static["residual_s"], r2_dyn_p2["residual_s"]])
    # Remainder to exact pause_s so bar heights equal total pause_s
    total_pauses = np.array([
        sync_base["pause_s"],
        fallback["pause_s"],
        r2_static["pause_s"],
        r2_dyn_p2["pause_s"],
    ])
    migrate_sync_vals = total_pauses - (trace_vals + plan_vals + apply_vals + local_bind_vals)

    x = np.arange(len(groups))
    w = 0.48

    bottom = np.zeros(len(groups))
    ax_a.bar(x, trace_vals, w, bottom=bottom, color="#648fff", edgecolor="white", linewidth=0.6, label="Graph Tracing", zorder=3)
    bottom += trace_vals
    ax_a.bar(x, plan_vals, w, bottom=bottom, color="#56d39a", edgecolor="white", linewidth=0.6, label="Placement Solver", zorder=3)
    bottom += plan_vals
    ax_a.bar(x, apply_vals, w, bottom=bottom, color="#f3b61f", edgecolor="white", linewidth=0.6, label="Graph Lowering / Re-Compile", zorder=3)
    bottom += apply_vals
    ax_a.bar(x, local_bind_vals, w, bottom=bottom, color="#2bb673", edgecolor="white", linewidth=0.6, label="Pure-Code Local Bind (No Lowering)", zorder=3)
    bottom += local_bind_vals
    ax_a.bar(x, migrate_sync_vals, w, bottom=bottom, color="#785ef0", edgecolor="white", linewidth=0.6, label="State Migration & Sync", zorder=3)

    target_line = ax_a.axhline(5.0, color="#c62828", linestyle="--", linewidth=1.6, label="Target Pause Limit (5.0 s)", zorder=4)

    for xi, tot in zip(x, total_pauses):
        dy = 0.25 if xi == 3 else 0.7
        ax_a.text(
            xi,
            tot + dy,
            f"{tot:.2f} s",
            ha="center",
            va="bottom",
            fontsize=10.5 if xi == 3 else 11,
            fontweight="bold",
            color="#111111",
        )

    speedup_vs_sync = sync_base["pause_s"] / r2_static["pause_s"]
    speedup_vs_fb = fallback["pause_s"] / r2_static["pause_s"]
    ax_a.text(
        2,
        6.2,
        f"{speedup_vs_sync:.1f}× vs Sync\n{speedup_vs_fb:.1f}× vs Fallback\n(0.0 Loss Diff)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#0f6b4b",
    )

    p2_speedup_vs_sync = sync_base["pause_s"] / r2_dyn_p2["pause_s"]
    ax_a.text(
        3,
        6.2,
        f"{p2_speedup_vs_sync:.1f}× vs Sync\n({r2_dyn_p2['migrate_s']:.2f}s State\nRedistribution)",
        ha="center",
        va="bottom",
        fontsize=9.3,
        color="#555555",
    )

    ax_a.set_title("(a) Commit Pause Breakdown Across Handoff Strategies", fontsize=12.5, fontweight="bold", pad=10)
    ax_a.set_ylabel("Foreground Commit Pause (s)", fontsize=11)
    ax_a.set_ylim(0, 42)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(groups, fontsize=9.6)
    ax_a.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    # Put Target Pause Limit first
    order = [5, 0, 1, 2, 3, 4]
    ax_a.legend(
        [handles_a[i] for i in order],
        [labels_a[i] for i in order],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.0,
    )

    # ---------------- Panel (b) ----------------
    steps = dyn["steps"]
    phases = dyn["phases"]
    t0 = steps[0]["start"]

    # Partition steps into initial 1024, middle 2048, and returned 1024
    c1_start = phases[0]["commit_start"] - t0
    c1_end = phases[0]["commit_end"] - t0
    c2_start = phases[1]["commit_start"] - t0
    c2_end = phases[1]["commit_end"] - t0

    t_1024_a, y_1024_a = [], []
    t_2048, y_2048 = [], []
    t_1024_b, y_1024_b = [], []

    for st in steps:
        tm = 0.5 * (st["start"] + st["end"]) - t0
        sec = st["seconds"]
        if st["length"] == 1024:
            if tm < c1_start:
                t_1024_a.append(tm)
                y_1024_a.append(sec)
            else:
                t_1024_b.append(tm)
                y_1024_b.append(sec)
        else:
            t_2048.append(tm)
            y_2048.append(sec)

    # Background build shading and bottom Gantt bars
    for idx, ph in enumerate(phases):
        bs = ph["bg_start"] - t0
        be = ph["bg_end"] - t0
        cs = ph["commit_start"] - t0
        ce = ph["commit_end"] - t0

        ax_b.axvspan(bs, be, color="#e8f2ff", alpha=0.85, zorder=1)
        ax_b.axvspan(cs, ce, color="#f27474", alpha=0.85, zorder=2, label="Foreground Commit Pause" if idx == 0 else None)

        rect = mpatches.Rectangle(
            (bs, 0.08),
            be - bs,
            0.30,
            facecolor="#4f8ef7",
            edgecolor="#1e5bc6",
            linewidth=1.0,
            alpha=0.85,
            zorder=4,
        )
        ax_b.add_patch(rect)
        p_trace, p_plan, p_lower = ph["bg_parts"]
        label_txt = (
            f"Bg. Build #{idx + 1} ({ph['source']}→{ph['target']}) | Fg. Slowdown +{ph['slowdown_pct']:.2f}%\n"
            f"{ph['bg_s']:.1f}s: Trace {p_trace:.1f}s | Plan {p_plan:.1f}s | Lower {p_lower:.1f}s"
        )
        ax_b.text(
            0.5 * (bs + be),
            0.44,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1e40af",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93c5fd", alpha=0.92),
            zorder=6,
        )

    ax_b.plot(
        t_1024_a,
        y_1024_a,
        color="#1d56d8",
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        label="Seq Len 1024 (Initial & Return)",
        zorder=5,
    )
    ax_b.plot(
        t_2048,
        y_2048,
        color="#058c42",
        marker="s",
        markersize=3.8,
        linewidth=1.5,
        label="Seq Len 2048 (High-Seq Phase)",
        zorder=5,
    )
    ax_b.plot(
        t_1024_b,
        y_1024_b,
        color="#1d56d8",
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        zorder=5,
    )

    # Commit callout boxes
    ax_b.text(
        c1_end + 2.0,
        2.65,
        f"Commit #1\nPause {r2_dyn_p1['pause_s']:.2f} s\nLoss Diff {r2_dyn_p1['max_loss_error']:.1f}",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#ef4444", alpha=0.95),
        zorder=6,
    )
    ax_b.text(
        c2_end + 2.5,
        2.45,
        f"Commit #2\nPause {r2_dyn_p2['pause_s']:.2f} s\nLoss Diff {r2_dyn_p2['max_loss_error']:.1f}",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#ef4444", alpha=0.95),
        zorder=6,
    )

    # First-step warmup spike after Commit #2
    spike_t = t_1024_b[0]
    spike_y = y_1024_b[0]
    steady_ret = float(np.median(y_1024_b[1:]))
    ax_b.annotate(
        f"1st-step warmup\n({spike_y:.2f} s) → steady {steady_ret:.2f} s",
        xy=(spike_t, spike_y),
        xytext=(spike_t - 34.0, 4.25),
        fontsize=8.3,
        color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0f9ff", edgecolor="#60a5fa", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2),
        zorder=6,
    )

    ax_b.set_title("(b) Bidirectional Reconfiguration Timeline (1024 → 2048 → 1024)", fontsize=12.5, fontweight="bold", pad=10)
    ax_b.set_xlabel("Elapsed Wall-Clock Time (s)", fontsize=11)
    ax_b.set_ylabel("Foreground Step Latency (s)", fontsize=11)
    ax_b.set_ylim(0, 5.15)
    ax_b.set_xlim(-2, max(t_1024_b) + 12)
    ax_b.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_b.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=8.6,
    )

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig9_handoff_routes_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_fig8()
    plot_fig9()
