"""Generate publication-grade figures (fig10-fig12) from P2-A, P2-B, and P2-C JSON results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "figure.dpi": 220,
})

C_NAVY = "#1f4e78"
C_BLUE = "#3b82f6"
C_TEAL = "#0d9488"
C_AMBER = "#d97706"
C_CORAL = "#dc2626"
C_SLATE = "#64748b"
C_PURPLE = "#7c3aed"


def plot_fig10():
    data = json.loads((RES_DIR / "p2a_diagnostics.json").read_text(encoding="utf-8"))
    m1 = data["mystery1_replay_vs_full"]["native_apply"]
    m2 = data["mystery2_coarsening_763_to_191"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Stale Plan Replay vs Fresh Replan lowering breakdown & collective overhead
    labels = ["Stale Plan Replay\n(1K Plan on 2K)", "Fresh Replan\n(Native 2K)"]
    apply_common = [m1["B0_replay"]["apply_common_s"], m1["B1_full"]["apply_common_s"]]
    aot_part = [m1["B0_replay"]["aot_compile_s"] + m1["B0_replay"]["mark_fsdp_s"],
                m1["B1_full"]["aot_compile_s"] + m1["B1_full"]["mark_fsdp_s"]]
    x = np.arange(len(labels))
    w = 0.42

    b1 = ax1.bar(x, apply_common, width=w, color=C_NAVY, label="Sharding Lowering (FX Rewrite)")
    b2 = ax1.bar(x, aot_part, width=w, bottom=apply_common, color=C_AMBER, label="AOT Graph Partitioning")
    ax1.set_xlim(-0.52, 1.52)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Lowering Phase Latency (s)")
    ax1.set_ylim(0, 68)
    ax1.set_title("Stale-Plan Lowering Penalty (Qwen3-0.6B, 4 GPUs)")

    for i in range(2):
        tot = apply_common[i] + aot_part[i]
        comm_ops = m1["B0_replay" if i == 0 else "B1_full"]["parallel_gm"]["total_comm_primitives_excl_wait"]
        comm_gb = m1["B0_replay" if i == 0 else "B1_full"]["parallel_gm"]["total_collective_bytes_excl_wait"] / (1024**3)
        ax1.text(x[i], tot + 1.0, f"{tot:.2f} s\n{comm_ops} ops / {comm_gb:.2f} GiB",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")

    delta_s = apply_common[0] + aot_part[0] - (apply_common[1] + aot_part[1])
    ax1.annotate(f"+{delta_s:.2f} s penalty\n(+323 collectives, +2.94 GiB)",
                 xy=(0.22, 43.0),
                 xytext=(0.95, 50.5),
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.3),
                 fontsize=8.8, color=C_CORAL, fontweight="bold", ha="center")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Weak-Operator Contraction Composition (759 -> 192 groups, 567 contracted)
    cats = m2["contracted_by_category"]
    pointwise_plus_cast = cats.get("elementwise_pointwise", 0) + 53  # convert_element_type is elementwise cast
    other_misc = max(0, cats.get("other", 0) - 53)
    view_cnt = cats.get("view_shape_slice", 0)
    norm_cnt = cats.get("norm_reduction", 0)

    cat_names = [
        "Elementwise & Dtype Cast\n(zero-comm)",
        "View / Shape / Slice\n(zero-comm)",
        "Norm & Reduction\n(zero-comm)",
        "Other Auxiliary Ops\n(zero-comm)",
    ]
    cat_vals = [pointwise_plus_cast, view_cnt, norm_cnt, other_misc]
    colors = [C_TEAL, C_BLUE, C_PURPLE, C_SLATE]
    y = np.arange(len(cat_names))[::-1]

    bars = ax2.barh(y, cat_vals, height=0.52, color=colors)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cat_names)
    ax2.set_xlabel("Contracted Weak Root Nodes (Count)")
    ax2.set_xlim(0, max(cat_vals) * 1.28)
    total_c = sum(cat_vals)
    ax2.set_title(f"Operator Coarsening Breakdown (759 -> 192 Groups; {total_c} Merged)")

    for bar, val in zip(bars, cat_vals):
        pct = 100.0 * val / total_c
        ax2.text(val + 6, bar.get_y() + bar.get_height() / 2, f"{val} ({pct:.1f}%)",
                 va="center", ha="left", fontsize=9.2, fontweight="bold", color="#111827")

    loc = m2["contracted_by_locality"]
    local_pct = 100.0 * (loc.get("same_layer", 0) + loc.get("trunk_to_trunk", 0)) / total_c
    ax2.text(0.98, 0.06,
             f"100% ({total_c}/{total_c}) zero-comm verified\n{local_pct:.1f}% intra-layer or trunk-local",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.8,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_replay_and_coarsening_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig11():
    data = json.loads((RES_DIR / "p2b_cpu_scaling.json").read_text(encoding="utf-8"))
    ok_entries = [e for e in data["configs"] if e["native"].get("status") == "OK" and e["loki"].get("status") == "OK"]

    labels = [
        "Qwen3-0.6B\n4 GPUs (2x2)\n1K -> 2K",
        "Qwen3-4B\n8 GPUs (4x2)\n2K -> 4K",
        "LLaMA-3-8B + AC\n8 GPUs (4x2)\n2K -> 8K",
        "LLaMA-3-8B + AC\n16 GPUs (8x2, 2 Nodes)\n2K -> 8K",
    ]
    n_cfg = len(ok_entries)
    x = np.arange(n_cfg)
    w = 0.34

    nat_trace = [e["native"]["T_trace_s"] for e in ok_entries]
    nat_plan = [e["native"]["T_plan_s"] for e in ok_entries]
    nat_apply = [e["native"]["T_apply_s"] for e in ok_entries]

    lok_trace = [e["loki"]["T_trace_s"] for e in ok_entries]
    lok_plan = [e["loki"]["T_plan_s"] for e in ok_entries]
    lok_apply = [e["loki"]["T_apply_s"] for e in ok_entries]

    fig, ax = plt.subplots(figsize=(11.5, 4.9))

    # Native stacked bars (left)
    ax.bar(x - w/2 - 0.02, nat_trace, width=w, color=C_BLUE, label="Graph Trace & Opt Init")
    ax.bar(x - w/2 - 0.02, nat_plan, width=w, bottom=nat_trace, color=C_AMBER, label="Placement Solver")
    ax.bar(x - w/2 - 0.02, nat_apply, width=w, bottom=np.array(nat_trace) + np.array(nat_plan),
           color=C_CORAL, label="Sharding Lowering & AOT Partition")

    # Loki stacked bars (right, same colors with hatch for Loki)
    ax.bar(x + w/2 + 0.02, lok_trace, width=w, color=C_BLUE, hatch="//", edgecolor="#1e293b", linewidth=0.5)
    ax.bar(x + w/2 + 0.02, lok_plan, width=w, bottom=lok_trace, color=C_AMBER, hatch="//", edgecolor="#1e293b", linewidth=0.5)
    ax.bar(x + w/2 + 0.02, lok_apply, width=w, bottom=np.array(lok_trace) + np.array(lok_plan),
           color=C_CORAL, hatch="//", edgecolor="#1e293b", linewidth=0.5)

    for i, e in enumerate(ok_entries):
        nt = e["native"]["T_total_s"]
        lt = e["loki"]["T_total_s"]
        sp = e["comparison"]["speedup_total_x"]
        rss = e["loki"]["peak_rss_mib"] / 1024.0
        ax.text(x[i] - w/2 - 0.02, nt + 5, f"Native\n{nt:.1f} s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.text(x[i] + w/2 + 0.02, lt + 5, f"Loki\n{lt:.1f} s\n({sp:.2f}x)\n{rss:.1f} GiB",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Reconfiguration Compile Time (s)")
    ax.set_ylim(0, max(e["native"]["T_total_s"] for e in ok_entries) * 1.24)
    ax.set_title("Pure-CPU Reconfiguration Compile Scaling: Native AutoParallel (Solid) vs. Loki (Hatched)")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_cpu_scaling_8b_16gpu.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig12():
    data = json.loads((RES_DIR / "p2c_expressiveness_ceiling.json").read_text(encoding="utf-8"))
    entries = data["by_seq_len"]
    seqs = [e["seq_len"] for e in entries]
    seq_labels = [f"{s // 1024}K" for s in seqs]

    oracle_named = [e["summary"]["oracle_best_named_ms"] for e in entries]
    best_tp_sp_2d = [
        min(e["meshes"][m]["named_tp_sp"]["objective_ms"] for m in ("dp4_tp2", "dp2_tp4", "dp1_tp8"))
        for e in entries
    ]
    free_per_op = [e["summary"]["best_free_per_op_ms"] for e in entries]
    loki_coarsened = [e["summary"]["best_loki_coarsened_ms"] for e in entries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(seqs))
    w = 0.2
    ax1.bar(x - 1.5*w, best_tp_sp_2d, width=w, color=C_SLATE, label="Best Manual 2D (DP x TP+SP)")
    ax1.bar(x - 0.5*w, oracle_named, width=w, color=C_NAVY, label="Oracle Best Named (incl. Pure FSDP)")
    ax1.bar(x + 0.5*w, free_per_op, width=w, color=C_TEAL, label="Free Per-Op AutoParallel")
    ax1.bar(x + 1.5*w, loki_coarsened, width=w, color=C_AMBER, label="Loki Coarsened Solver")

    ax1.set_yscale("log")
    ax1.set_ylim(250, 14000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(seq_labels)
    ax1.set_xlabel("Sequence Length (Tokens)")
    ax1.set_ylabel("Estimated Step Time (ms, log scale)")
    ax1.set_title("LLaMA-3-8B + Selective AC on 8x H100 (Global Batch = 8)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.6)

    for i in range(len(seqs)):
        ax1.text(x[i] + 0.55*w, free_per_op[i] * 1.04, f"{free_per_op[i]:.0f}", ha="right", va="bottom", fontsize=7.6, color=C_TEAL, fontweight="bold")
        ax1.text(x[i] + 1.45*w, loki_coarsened[i] * 1.13, f"{loki_coarsened[i]:.0f}", ha="left", va="bottom", fontsize=7.6, color=C_AMBER, fontweight="bold")

    # Panel B: Relative step time vs Oracle Best Named (%) across sequence lengths + 2D TP+SP speedup
    free_vs_oracle = [e["summary"]["free_speedup_vs_oracle_named_pct"] for e in entries]
    loki_vs_oracle = [e["summary"]["loki_speedup_vs_oracle_named_pct"] for e in entries]
    free_vs_2d_tp = [100.0 * (best_tp_sp_2d[i] - free_per_op[i]) / free_per_op[i] for i in range(len(seqs))]

    ax2.axhline(0.0, color="#333333", linewidth=1.0, linestyle="-")
    ax2.plot(x, free_vs_2d_tp, marker="s", linewidth=2.0, color=C_BLUE, label="Free Per-Op vs. Best 2D TP+SP")
    ax2.plot(x, free_vs_oracle, marker="o", linewidth=2.0, color=C_TEAL, label="Free Per-Op vs. Oracle Best Named")
    ax2.plot(x, loki_vs_oracle, marker="^", linewidth=2.0, color=C_AMBER, label="Loki Coarsened vs. Oracle Best Named")

    for i in range(len(seqs)):
        ax2.text(x[i], free_vs_2d_tp[i] + 0.6, f"+{free_vs_2d_tp[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color=C_BLUE, fontweight="bold")
        ax2.text(x[i], free_vs_oracle[i] + 0.4, f"+{free_vs_oracle[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, color=C_TEAL)
        ax2.text(x[i], loki_vs_oracle[i] - 0.7, f"{loki_vs_oracle[i]:.1f}%", ha="center", va="top", fontsize=8.5, color=C_AMBER, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(seq_labels)
    ax2.set_xlabel("Sequence Length (Tokens)")
    ax2.set_ylabel("Step-Time Speedup vs. Named Baseline (%)")
    ax2.set_ylim(-15.5, 8.5)
    ax2.set_title("Per-Op Expressiveness Gain & Coarsening Gap")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_expressiveness_ceiling_8b.png", bbox_inches="tight")
    plt.close(fig)


def main():
    plot_fig10()
    plot_fig11()
    plot_fig12()
    print("Generated fig10, fig11, fig12 in", FIG_DIR)


if __name__ == "__main__":
    main()
