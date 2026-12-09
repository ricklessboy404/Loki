"""Redraw P40 English figures (fig1 & fig3) with Loki naming and semantic x-axis labels."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "experiment_results" / "figures_en"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "font.size": 10.5,
})


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#B0B0B0", zorder=0)
    ax.set_axisbelow(True)


def plot_fig1():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.suptitle(
        "Loki End-to-End Synchronous Reconfiguration Pause (4×RTX 3090, Qwen3-0.6B)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    colors = {
        "trace": "#4C78A8",
        "plan": "#F58518",
        "apply": "#E45756",
        "migrate": "#72B7B2",
    }
    labels_legend = {
        "trace": r"Graph Capture ($T_{trace}$)",
        "plan": r"Sharding Search ($T_{plan}$)",
        "apply": r"Lowering & Partition ($T_{apply}$)",
        "migrate": r"State Migration ($T_{migrate}$)",
    }

    # --- Subplot (a): 4-GPU Sequence Length Shift ---
    cats_a = [
        "Keep Old Plan\n(No Re-Search)",
        "Freeze Head/Tail\n(Partial Search)",
        "Native AutoParallel\n(Full Reconfig)",
        "Loki\n(All 3 Stages)",
    ]
    trace_a = np.array([33.000, 33.232, 32.812, 7.788])
    plan_a = np.array([4.500, 34.627, 41.597, 9.847])
    apply_a = np.array([58.963, 50.828, 50.069, 16.191])
    mig_a = np.array([0.161, 0.157, 0.165, 0.165])
    totals_a = trace_a + plan_a + apply_a + mig_a

    x_a = np.arange(len(cats_a))
    w_a = 0.52

    ax1.bar(x_a, trace_a, width=w_a, color=colors["trace"], label=labels_legend["trace"], zorder=3)
    ax1.bar(x_a, plan_a, width=w_a, bottom=trace_a, color=colors["plan"], label=labels_legend["plan"], zorder=3)
    ax1.bar(
        x_a,
        apply_a,
        width=w_a,
        bottom=trace_a + plan_a,
        color=colors["apply"],
        label=labels_legend["apply"],
        zorder=3,
    )
    ax1.bar(
        x_a,
        mig_a,
        width=w_a,
        bottom=trace_a + plan_a + apply_a,
        color=colors["migrate"],
        label=labels_legend["migrate"],
        zorder=3,
    )

    ann_a = ["96.62 s", "118.84 s", "124.64 s", "33.99 s (3.67×)"]
    for i, (tot, txt) in enumerate(zip(totals_a, ann_a)):
        is_loki = i == len(cats_a) - 1
        ax1.text(
            x_a[i],
            tot + 2.4,
            txt,
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold" if is_loki else "semibold",
            color="#1A1A1A",
        )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(cats_a, fontsize=9.8)
    ax1.set_ylabel("Total Reconfiguration Pause (s, lower is better)", fontsize=10.5)
    ax1.set_title("(a) 4-GPU Sequence Length Shift (S: 1024 → 2048)", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, 148)
    style_axes(ax1)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=9.2)

    # --- Subplot (b): Elastic Scale-Down (4 -> 2 GPUs) ---
    cats_b = [
        "Native AutoParallel\n(2-GPU Cold Start)",
        "Loki Elastic\n(4 → 2 Scale-Down)",
    ]
    trace_b = np.array([27.294, 3.736])
    plan_b = np.array([15.957, 1.040])
    apply_b = np.array([51.792, 15.108])
    mig_b = np.array([0.0, 0.0])
    totals_b = trace_b + plan_b + apply_b + mig_b

    x_b = np.arange(len(cats_b))
    w_b = 0.42

    ax2.bar(x_b, trace_b, width=w_b, color=colors["trace"], zorder=3)
    ax2.bar(x_b, plan_b, width=w_b, bottom=trace_b, color=colors["plan"], zorder=3)
    ax2.bar(x_b, apply_b, width=w_b, bottom=trace_b + plan_b, color=colors["apply"], zorder=3)
    ax2.bar(x_b, mig_b, width=w_b, bottom=trace_b + plan_b + apply_b, color=colors["migrate"], zorder=3)

    ax2.axhline(
        30.0,
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label="30 s Spot Preemption Notice (Azure / GCP)",
        zorder=4,
    )

    ann_b = ["95.04 s", "19.88 s (4.78×)"]
    for i, (tot, txt) in enumerate(zip(totals_b, ann_b)):
        is_loki = i == len(cats_b) - 1
        ax2.text(
            x_b[i],
            tot + 2.0,
            txt,
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold" if is_loki else "semibold",
            color="#1A1A1A",
        )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(cats_b, fontsize=9.8)
    ax2.set_title("(b) Elastic Scale-Down (4 → 2 GPUs, S = 1024)", fontsize=11.2, fontweight="bold", pad=10)
    ax2.set_ylim(0, 115)
    ax2.set_xlim(-0.55, 1.55)
    style_axes(ax2)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=9.2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = OUT_DIR / "fig1_end_to_end_pause_breakdown.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved", out_path)


def plot_fig3():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]}
    )
    fig.suptitle(
        "Steady-State Training Throughput & Numerical Consistency (4×RTX 3090, S = 2048)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # --- Subplot (a): 50-Step Steady-State Throughput ---
    cats_a = [
        "Keep Old Plan\n(No Reconfig)",
        "Native\n(Full Reconfig)",
        "Native +\nFast Lowering",
        "+ Graph\nCoarsening",
        "+ Migration-Aware\nPlan Reuse",
        "Full Loki\n(All 3 Stages)",
    ]
    vals_a = [3056.15, 4519.28, 4647.76, 4821.71, 4818.90, 4834.28]
    colors_a = ["#8E9AAF", "#6BAED6", "#4C78A8", "#54A24B", "#54A24B", "#1F77B4"]
    labels_a = [
        "3,056",
        "4,519",
        "4,648\n(+2.8%)",
        "4,822\n(+6.7%)",
        "4,819\n(+6.6%)",
        "4,834\n(+7.0%)",
    ]

    x_a = np.arange(len(cats_a))
    w_a = 0.58
    ax1.bar(x_a, vals_a, width=w_a, color=colors_a, zorder=3)

    for i, (v, txt) in enumerate(zip(vals_a, labels_a)):
        is_loki = i == len(cats_a) - 1
        ax1.text(
            x_a[i],
            v + 75,
            txt,
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold" if is_loki else "semibold",
            color="#1A1A1A",
        )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(cats_a, fontsize=9.1)
    ax1.set_ylabel("Steady-State Throughput (tokens/s, higher is better)", fontsize=10.5)
    ax1.set_title("(a) 50-Step Training Throughput After Reconfiguration", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_ylim(0, 5700)
    style_axes(ax1)

    # --- Subplot (b): Numerical Equivalence ---
    cats_b = [
        "1-Step Grad\nMax Diff (×1e-4)",
        "20-Step Weight\nRel L2 (×1e-3)",
        "20-Step Weight\nMax Diff (×1e-3)",
    ]
    noise_floor = np.array([3.662, 1.351, 2.441])
    loki_vs_a = np.array([3.662, 1.351, 2.441])
    loki_vs_b = np.array([3.967, 1.353, 2.441])

    x_b = np.arange(len(cats_b))
    w_b = 0.25

    b1 = ax2.bar(x_b - w_b, noise_floor, width=w_b, color="#9AA0A6", label="Native Run A vs Run B (Noise Floor)", zorder=3)
    b2 = ax2.bar(x_b, loki_vs_a, width=w_b, color="#4C78A8", label="Loki vs Native Run A", zorder=3)
    b3 = ax2.bar(x_b + w_b, loki_vs_b, width=w_b, color="#2CA02C", label="Loki vs Native Run B", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.08,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                color="#1A1A1A",
            )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(cats_b, fontsize=9.5)
    ax2.set_ylabel("Numerical Deviation Magnitude", fontsize=10.5)
    ax2.set_title("(b) Numerical Equivalence vs. Native Floating-Point Noise", fontsize=11.2, fontweight="bold", pad=10)
    ax2.set_ylim(0, 4.8)
    style_axes(ax2)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CCCCCC", fontsize=9.0)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = OUT_DIR / "fig3_throughput_and_consistency.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    plot_fig1()
    plot_fig3()
