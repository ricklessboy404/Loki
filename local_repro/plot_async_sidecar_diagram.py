"""Generate a minimalist vertical UML sequence diagram for async Sidecar reconfiguration."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(
    ax,
    cx: float,
    y_bot: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.5,
    radius: float = 0.07,
    linestyle: str = "-",
    alpha: float = 1.0,
    zorder: int = 3,
):
    """Draw a rounded box centered horizontally at cx."""
    patch = FancyBboxPatch(
        (cx - w / 2, y_bot),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    linewidth: float = 1.7,
    linestyle: str = "-",
    bidirectional: bool = False,
    mutation_scale: float = 13.5,
    zorder: int = 4,
):
    """Draw a single- or double-headed horizontal/vertical UML arrow."""
    style = "<|-|>,head_length=0.45,head_width=0.28" if bidirectional else "-|>,head_length=0.5,head_width=0.3"
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13.5, 9.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    # ------------------------------------------------------------------
    # Title
    # ------------------------------------------------------------------
    ax.text(
        6.75,
        8.76,
        "Asynchronous Reconfiguration Sequence (Step-Boundary Commit)",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
    )

    # ------------------------------------------------------------------
    # Time Axis (Far Left)
    # ------------------------------------------------------------------
    ax.text(
        0.58,
        7.95,
        "Time",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#64748B",
    )
    draw_arrow(
        ax,
        (0.58, 7.72),
        (0.58, 0.55),
        color="#94A3B8",
        linewidth=1.8,
        mutation_scale=14.0,
        zorder=2,
    )

    # ------------------------------------------------------------------
    # 3 Vertical Lifelines
    # ------------------------------------------------------------------
    x_r0 = 2.85
    x_r13 = 6.75
    x_sc = 10.85

    y_head_bot = 7.65
    y_line_bot = 0.48

    for x_pos in (x_r0, x_r13, x_sc):
        ax.plot(
            [x_pos, x_pos],
            [y_line_bot, y_head_bot],
            color="#CBD5E1",
            linestyle="--",
            linewidth=1.6,
            zorder=1,
        )

    # Lifeline Headers
    draw_box(ax, x_r0, y_head_bot, 2.35, 0.62, "#EFF6FF", "#2563EB", linewidth=1.6, zorder=3)
    ax.text(x_r0, y_head_bot + 0.31, "Rank 0 (GPU 0)", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#1E3A8A", zorder=4)

    draw_box(ax, x_r13, y_head_bot, 2.55, 0.62, "#EFF6FF", "#2563EB", linewidth=1.6, zorder=3)
    ax.text(x_r13, y_head_bot + 0.31, "Ranks 1–3 (GPU 1–3)", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#1E3A8A", zorder=4)

    draw_box(ax, x_sc, y_head_bot, 2.75, 0.62, "#FFFBEB", "#D97706", linewidth=1.6, zorder=3)
    ax.text(x_sc, y_head_bot + 0.40, "CPU Sidecar", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#92400E", zorder=4)
    ax.text(x_sc, y_head_bot + 0.16, "5th Proc · Isolated Cores", ha="center", va="center", fontsize=8.8, color="#B45309", zorder=4)

    # ------------------------------------------------------------------
    # 1. Step t (Old Plan)
    # ------------------------------------------------------------------
    step_w = 1.65
    draw_box(ax, x_r0, 6.95, step_w, 0.44, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r0, 7.17, "Step t (Old Plan)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A", zorder=4)

    draw_box(ax, x_r13, 6.95, step_w, 0.44, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r13, 7.17, "Step t (Old Plan)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A", zorder=4)

    # ------------------------------------------------------------------
    # 2. Arrow 1: Rank 0 -> CPU Sidecar (Async Trigger)
    # ------------------------------------------------------------------
    sc_w = 1.85
    y_trig = 6.62
    draw_arrow(ax, (x_r0, y_trig), (x_sc - sc_w / 2, y_trig), color="#2563EB", linewidth=1.8, zorder=4)
    ax.text(
        4.80,
        y_trig + 0.08,
        "1. Async Trigger (S: 1024 → 2048)",
        ha="center",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color="#1D4ED8",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 1.5},
        zorder=5,
    )

    # ------------------------------------------------------------------
    # 3. Concurrent Overlap Region
    # ------------------------------------------------------------------
    # Foreground uninterrupted steps
    draw_box(ax, x_r0, 5.92, step_w, 0.44, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r0, 6.14, "Step t+1", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A", zorder=4)

    draw_box(ax, x_r13, 5.92, step_w, 0.44, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r13, 6.14, "Step t+1", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E3A8A", zorder=4)

    for x_pos in (x_r0, x_r13):
        ax.text(
            x_pos,
            5.48,
            "⋮",
            ha="center",
            va="center",
            fontsize=13.0,
            fontweight="bold",
            color="#475569",
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 2.0},
            zorder=4,
        )
        ax.text(
            x_pos + 0.18,
            5.48,
            "(~24 steps)",
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#64748B",
            zorder=4,
        )

    # Step t+24 (taller bar to show Sidecar finishes mid-step)
    y_t24_bot = 3.92
    y_t24_h = 1.12
    draw_box(ax, x_r0, y_t24_bot, step_w, y_t24_h, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r0, 4.76, "Step t+24 (Old Plan)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A8A", zorder=4)

    draw_box(ax, x_r13, y_t24_bot, step_w, y_t24_h, "#DBEAFE", "#2563EB", linewidth=1.4, zorder=3)
    ax.text(x_r13, 4.76, "Step t+24 (Old Plan)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E3A8A", zorder=4)

    # CPU Sidecar concurrent activation bar (finishes midway through Step t+24!)
    y_sc_bot = 4.44
    y_sc_top = 6.62
    draw_box(ax, x_sc, y_sc_bot, sc_w, y_sc_top - y_sc_bot, "#FEF3C7", "#D97706", linewidth=1.6, zorder=3)
    ax.text(
        x_sc,
        (y_sc_bot + y_sc_top) / 2,
        "Trace & Patch\n↓\nPlan\n↓\nLower → Pure Code",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#92400E",
        linespacing=1.45,
        zorder=4,
    )

    # Arrow 2: CPU Sidecar -> Rank 0 (Code Ready midway through Step t+24)
    # Routed cleanly behind Ranks 1-3 bar (zorder=2) with label between Ranks 1-3 and Sidecar
    draw_arrow(
        ax,
        (x_sc - sc_w / 2, y_sc_bot),
        (x_r0 + step_w / 2, y_sc_bot),
        color="#D97706",
        linewidth=1.8,
        linestyle="--",
        zorder=2,
    )
    ax.text(
        8.78,
        y_sc_bot + 0.08,
        "2. Code Ready (1.94 MB)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#B45309",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 1.5},
        zorder=5,
    )

    # Wait-for-step-end callout inside/next to lower half of Step t+24
    ax.text(
        x_r0,
        4.18,
        "Wait for step end",
        ha="center",
        va="center",
        fontsize=9.0,
        fontstyle="italic",
        fontweight="bold",
        color="#B45309",
        zorder=4,
    )

    # ------------------------------------------------------------------
    # 4. Step Boundary Line
    # ------------------------------------------------------------------
    y_boundary = 3.74
    ax.plot(
        [1.45, 12.25],
        [y_boundary, y_boundary],
        color="#DC2626",
        linestyle="--",
        linewidth=2.0,
        zorder=4,
    )
    ax.text(
        10.85,
        y_boundary + 0.09,
        "Step Boundary",
        ha="center",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color="#DC2626",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 2.0},
        zorder=5,
    )

    # ------------------------------------------------------------------
    # 5. Shaded Commit Band (0.71 s)
    # ------------------------------------------------------------------
    y_band_bot = 1.62
    y_band_top = 3.60
    band = FancyBboxPatch(
        (1.65, y_band_bot),
        6.35,
        y_band_top - y_band_bot,
        boxstyle="round,pad=0,rounding_size=0.09",
        facecolor="#FEF2F2",
        edgecolor="#FCA5A5",
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(band)

    # Right-side summary callout in the idle Sidecar lane
    draw_box(ax, x_sc, 2.22, 2.65, 0.80, "#FEF2F2", "#DC2626", linewidth=1.5, zorder=3)
    ax.text(x_sc, 2.74, "Commit Pause: 0.71 s", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(x_sc, 2.44, "vs. 34.91 s Sync (49.4×)", ha="center", va="center", fontsize=9.4, color="#B91C1C", zorder=4)

    # Arrow 3: Broadcast Code (Rank 0 -> Ranks 1-3)
    y_bcast = 3.22
    draw_arrow(ax, (x_r0, y_bcast), (x_r13, y_bcast), color="#B91C1C", linewidth=1.8, zorder=4)
    ax.text(
        4.80,
        y_bcast + 0.08,
        "3. Broadcast Code (0.01 s)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#991B1B",
        bbox={"facecolor": "#FEF2F2", "edgecolor": "none", "pad": 1.2},
        zorder=5,
    )

    # Paired Local Bind boxes on Rank 0 & Ranks 1-3
    y_bind_bot = 2.34
    y_bind_h = 0.56
    bind_w = 1.75
    draw_box(ax, x_r0, y_bind_bot, bind_w, y_bind_h, "#FFFFFF", "#DC2626", linewidth=1.4, zorder=3)
    ax.text(x_r0, y_bind_bot + y_bind_h / 2, "Local Bind\n(0.53 s)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#7F1D1D", zorder=4)

    draw_box(ax, x_r13, y_bind_bot, bind_w, y_bind_h, "#FFFFFF", "#DC2626", linewidth=1.4, zorder=3)
    ax.text(x_r13, y_bind_bot + y_bind_h / 2, "Local Bind\n(0.53 s)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#7F1D1D", zorder=4)

    # Arrow 4: In-GPU Migrate & Barrier (Rank 0 <-> Ranks 1-3)
    y_mig = 1.88
    draw_arrow(ax, (x_r0, y_mig), (x_r13, y_mig), color="#B91C1C", linewidth=1.8, bidirectional=True, zorder=4)
    ax.text(
        4.80,
        y_mig + 0.08,
        "4. In-GPU Migrate & Barrier (0.16 s)",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#991B1B",
        bbox={"facecolor": "#FEF2F2", "edgecolor": "none", "pad": 1.2},
        zorder=5,
    )

    # ------------------------------------------------------------------
    # 6. Step t+25 (New Plan, S=2048)
    # ------------------------------------------------------------------
    y_t25_bot = 0.72
    y_t25_h = 0.56
    draw_box(ax, x_r0, y_t25_bot, 1.85, y_t25_h, "#D1FAE5", "#059669", linewidth=1.5, zorder=3)
    ax.text(x_r0, y_t25_bot + y_t25_h / 2, "Step t+25\n(New Plan, S=2048)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#065F46", zorder=4)

    draw_box(ax, x_r13, y_t25_bot, 1.85, y_t25_h, "#D1FAE5", "#059669", linewidth=1.5, zorder=3)
    ax.text(x_r13, y_t25_bot + y_t25_h / 2, "Step t+25\n(New Plan, S=2048)", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#065F46", zorder=4)

    draw_box(ax, x_sc, 0.78, 2.25, 0.44, "#ECFDF5", "#059669", linewidth=1.3, zorder=3)
    ax.text(x_sc, 1.00, "Loss Error = 0.0", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#065F46", zorder=4)

    out_path = Path(r"e:\Auto Parallel Gemini\figures\fig_async_sidecar_timeline.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    plt.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
