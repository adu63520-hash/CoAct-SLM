"""Figure 1: Combined Concept (Micro->Meso->Macro) & Technical Framework.

Strictly pure-vector (open-source SVG icons parsed to Matplotlib PathPatches).
ALL orthogonal arrows use exact welded Polygon arrowheads (ZERO floating gap /
ZERO shrinkA/shrinkB detachment bug from FancyArrowPatch).
Low-saturation Morandi editorial palette, 100% Times New Roman + STIX math.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, Arc, FancyArrowPatch

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure
from src.viz.plot_fig1_concept import place_svg_icon

# Low-saturation Morandi editorial palette (unified across all 6 figures)
NAVY   = "#2B3F5C"
TEAL   = "#4D8B86"
TEAL_B = "#5B9A94"
TEAL_D = "#3E7570"
TEAL_L = "#E3EEEE"
RED    = "#B36455"
PLUM   = "#7D6E83"
SAND   = "#A67C52"
SLATE  = "#7B8694"
LINE   = "#D3DAE2"
BG_ALT = "#F6F8FA"
INK    = "#1F2937"
MUT    = "#556070"


def _rect(ax, x, y, w, h, fc="#FFFFFF", ec=NAVY, lw=0.8, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _welded_h_arrow(ax, x0: float, x1: float, y: float, color: str = NAVY, lw: float = 1.25, hl: float = 0.12, hw: float = 0.065, z: int = 5):
    """Draw a flush horizontal shaft + welded solid Polygon arrowhead (ZERO gap)."""
    sgn = 1.0 if x1 >= x0 else -1.0
    tip_x = x1
    base_x = x1 - sgn * hl
    ax.plot([x0, base_x], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(
        Polygon([(tip_x, y), (base_x, y + hw), (base_x, y - hw)],
                closed=True, facecolor=color, edgecolor="none", zorder=z + 1)
    )


def _welded_v_arrow(ax, x: float, y0: float, y1: float, color: str = NAVY, lw: float = 1.15, hl: float = 0.11, hw: float = 0.060, ls: str = "-", z: int = 5):
    """Draw a flush vertical shaft + welded solid Polygon arrowhead (ZERO gap)."""
    sgn = 1.0 if y1 >= y0 else -1.0
    tip_y = y1
    base_y = y1 - sgn * hl
    ax.plot([x, x], [y0, base_y], color=color, lw=lw, linestyle=ls, solid_capstyle="butt", zorder=z)
    ax.add_patch(
        Polygon([(x, tip_y), (x + hw, base_y), (x - hw, base_y)],
                closed=True, facecolor=color, edgecolor="none", zorder=z + 1)
    )


def _curved_arrow(ax, x0, y0, x1, y1, color=TEAL_B, lw=2.0, ls="-", rad=0.18, ms=11.0, z=5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle=f"-|>,head_length={ms*0.56},head_width={ms*0.34}",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z,
        )
    )


def build_combined_fig1(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.0, dpi=300)
    # Two clean horizontal bands stacked vertically:
    #   Top band (y = 3.85..7.55): Concept (a Micro | b Meso | c Macro)
    #   Bottom band (y = 0.00..3.60): Technical Framework (d)
    fig, ax = plt.subplots(figsize=(11.6, 7.35), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 7.55)
    ax.axis("off")

    # =========================================================================
    # TOP BAND: CONCEPT (a Micro -> b Meso -> c Macro)
    # =========================================================================
    yc = 5.66
    headers_top = [
        (1.92, "a   Micro · Individual Reaction",    TEAL_B, 0.30, 3.48),
        (5.80, "b   Meso · Cooperative Interaction", NAVY,   4.12, 7.48),
        (9.68, "c   Macro · Emergent Systems",       RED,    8.08, 11.28),
    ]
    for cx, title, col, x0, x1 in headers_top:
        ax.plot([x0, x1], [7.02, 7.02], color=col, lw=1.65)
        ax.text(cx, 7.15, title, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=INK)

    # Flush welded inter-scale arrows (Micro -> Meso -> Macro)
    _welded_h_arrow(ax, 3.58, 4.10, yc, color=NAVY, lw=2.3, hl=0.18, hw=0.11, z=6)
    _welded_h_arrow(ax, 7.50, 8.02, yc, color=NAVY, lw=2.3, hl=0.18, hw=0.11, z=6)

    # --- Panel a: Micro ---
    sx, sy = 0.80, 5.76
    for r, alp in [(0.40, 0.85), (0.62, 0.50), (0.84, 0.24)]:
        ax.add_patch(Arc((sx, sy), r * 2, r * 2, theta1=-36, theta2=36, color=RED, lw=1.6, alpha=alp, zorder=3))
    place_svg_icon(ax, "bolt", sx - 0.04, sy, height=0.60, color=RED, z=5)
    ax.text(sx - 0.02, sy - 0.42, "Shock $c'$", ha="center", va="top", fontsize=7.2, color=RED, style="italic", fontweight="bold")

    ax.add_patch(Ellipse((1.92, 4.94), 0.82, 0.12, facecolor="#E6EAF0", edgecolor="none", zorder=1))
    place_svg_icon(ax, "person_walk", 1.92, 5.70, height=1.50, color=NAVY, z=5)

    _curved_arrow(ax, 2.34, 5.64, 3.38, 5.30, color=SLATE, lw=1.7, ls="--", rad=-0.06, ms=10.5, z=4)
    ax.text(2.88, 5.14, r"static $\pi(\cdot\mid c)$", ha="center", va="top", fontsize=6.8, color=MUT, style="italic")
    _curved_arrow(ax, 2.34, 5.76, 3.38, 6.24, color=TEAL_B, lw=2.4, rad=0.18, ms=12.5, z=5)
    ax.text(2.88, 6.30, r"adaptive $\Delta\pi$", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL_D)

    bx, by = 0.54, 4.54
    for i, (h0, h1) in enumerate([(0.34, 0.14), (0.18, 0.40), (0.12, 0.24)]):
        xx = bx + i * 0.21
        ax.add_patch(Rectangle((xx, by), 0.08, h0, facecolor="#CBD5E1", edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((xx + 0.09, by), 0.08, h1, facecolor=TEAL_B, edgecolor="none", zorder=4))
    ax.plot([bx - 0.04, bx + 0.63], [by, by], color=INK, lw=0.7)
    ax.text(bx + 0.29, by - 0.08, r"$c \to c'$ shift", ha="center", va="top", fontsize=6.6, color=MUT)

    # --- Panel b: Meso (clean diamond + welded flush arrows!) ---
    mcx, mcy = 5.80, 5.72
    ax.add_patch(Circle((mcx, mcy), 1.12, facecolor="#F5F8FC", edgecolor=NAVY, lw=1.05, ls="--", zorder=1))
    agents = [
        (mcx - 0.68, mcy + 0.50, TEAL_B, 0.48),
        (mcx + 0.68, mcy + 0.50, NAVY,   0.48),
        (mcx - 0.68, mcy - 0.50, NAVY,   0.48),
        (mcx + 0.68, mcy - 0.50, TEAL_B, 0.48),
        (mcx,        mcy,        RED,    0.39),
    ]
    for r, alp in [(0.29, 0.45), (0.39, 0.22)]:
        ax.add_patch(Circle((mcx, mcy), r, facecolor="none", edgecolor=RED, lw=0.85, alpha=alp, zorder=2))

    # Welded straight outer arrows (exact radial start/end)
    _welded_h_arrow(ax, mcx - 0.40, mcx + 0.40, mcy + 0.50, color=NAVY,   lw=1.35, hl=0.11, hw=0.06, z=3)
    _welded_v_arrow(ax, mcx + 0.68, mcy + 0.22, mcy - 0.22, color=TEAL_B, lw=1.35, hl=0.11, hw=0.06, z=3)
    _welded_h_arrow(ax, mcx + 0.40, mcx - 0.40, mcy - 0.50, color=NAVY,   lw=1.35, hl=0.11, hw=0.06, z=3)
    _welded_v_arrow(ax, mcx - 0.68, mcy - 0.22, mcy + 0.22, color=TEAL_B, lw=1.35, hl=0.11, hw=0.06, z=3)

    # Diagonal support arrows pointing cleanly at center vulnerable node
    for idx, col in [(0, TEAL_B), (1, NAVY)]:
        x0, y0 = agents[idx][0], agents[idx][1]
        dx, dy = mcx - x0, mcy - y0
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        sx0, sy0 = x0 + ux * 0.27, y0 + uy * 0.27
        ex0, ey0 = mcx - ux * 0.24, mcy - uy * 0.24
        ax.add_patch(FancyArrowPatch((sx0, sy0), (ex0, ey0), arrowstyle="-|>,head_length=5.0,head_width=3.0",
                                     color=col, lw=1.3, shrinkA=0, shrinkB=0, zorder=3))

    for ax_x, ax_y, col, ht in agents:
        rad = 0.24 if col != RED else 0.21
        ax.add_patch(Circle((ax_x, ax_y), rad, facecolor="#FFFFFF", edgecolor=col, lw=1.35, zorder=4))
        place_svg_icon(ax, "person_navy" if col == NAVY else ("person_teal" if col == TEAL_B else "person_red"),
                       ax_x, ax_y, height=ht * 0.64, color=col, z=5)

    for lx, col, txt in [(4.66, NAVY, "agile / coord."), (5.68, TEAL_B, "yielding peer"), (6.72, RED, "vulnerable")]:
        ax.add_patch(Circle((lx, 4.40), 0.056, facecolor=col, edgecolor="none", zorder=5))
        ax.text(lx + 0.11, 4.40, txt, ha="left", va="center", fontsize=6.6, color=MUT)

    # --- Panel c: Macro ---
    place_svg_icon(ax, "building", 8.58, 6.46, height=0.80, color=NAVY, z=5)
    _curved_arrow(ax, 8.46, 6.02, 8.16, 5.76, color=TEAL_B, lw=1.9, rad=-0.16, ms=9.5, z=5)
    _curved_arrow(ax, 8.70, 6.02, 9.00, 5.76, color=TEAL_B, lw=1.9, rad=0.16, ms=9.5, z=5)
    ax.text(9.18, 6.56, "EvacCoop", ha="left", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(9.18, 6.31, "balanced exits & aid", ha="left", va="center", fontsize=6.6, color=MUT)

    place_svg_icon(ax, "water", 10.22, 5.44, height=0.58, color=TEAL_B, z=5)
    place_svg_icon(ax, "tree",  10.74, 5.54, height=0.66, color=TEAL, z=5)
    ax.text(9.78, 5.48, "CommonsShare", ha="right", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(9.78, 5.24, "shared pool & norms", ha="right", va="center", fontsize=6.6, color=MUT)

    place_svg_icon(ax, "solar_home", 8.28, 4.66, height=0.66, color=NAVY, z=5)
    place_svg_icon(ax, "solar_home", 9.36, 4.66, height=0.66, color=NAVY, z=5)
    ax.add_patch(FancyArrowPatch((8.57, 4.76), (9.07, 4.76), arrowstyle="<|-|>,head_length=4.8,head_width=3.0",
                                 connectionstyle="arc3,rad=-0.22", color=RED, lw=1.6, shrinkA=0, shrinkB=0, zorder=6))
    ax.text(9.76, 4.76, "GridCoord", ha="left", va="center", fontsize=8.0, fontweight="bold", color=RED)
    ax.text(9.76, 4.51, "solar & load sharing", ha="left", va="center", fontsize=6.6, color=MUT)

    # Subtle horizontal separator dividing Concept (top) and Framework (bottom)
    ax.plot([0.30, 11.28], [3.98, 3.98], color=LINE, lw=1.0, ls="-")

    # =========================================================================
    # BOTTOM BAND: d  TECHNICAL ARCHITECTURE & PRETRAINING FRAMEWORK
    # =========================================================================
    ax.text(0.30, 3.63, "d   CoAct Architecture & Two-Stage Pretraining Framework", ha="left", va="bottom",
            fontsize=9.8, fontweight="bold", color=INK)
    ax.plot([0.30, 11.28], [3.50, 3.50], color=INK, lw=0.85)

    # Subtle section column dividers
    for xv in (2.34, 5.92, 8.44):
        ax.plot([xv, xv], [0.54, 3.40], color="#E5E9EE", lw=0.85, zorder=0)

    # Sub-headers
    for cx, txt in [(1.16, "1. Unified Input Grammar"), (4.14, "2. Dual-Channel Backbone (×L)"),
                    (7.18, "3. Factorized Heads"), (9.92, "4. Pretraining Objectives")]:
        ax.text(cx, 3.24, txt, ha="center", va="center", fontsize=8.1, fontweight="bold", color=MUT)

    # --- COL 1: Input Grammar ---
    rows = [
        ("CTX",  "urgency · cap · shock",   TEAL, 2.58),
        ("SELF", "role · disp · state",     NAVY, 2.12),
        ("PEER", "density · coop · intent", PLUM, 1.66),
        ("TEAM", "phase · balance",         SAND, 1.20),
    ]
    for tag, desc, col, y in rows:
        _rect(ax, 0.28, y, 0.54, 0.33, fc=col, ec=col, lw=0.4)
        ax.text(0.55, y + 0.165, tag, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF")
        _rect(ax, 0.82, y, 1.20, 0.33, fc=BG_ALT, ec=LINE, lw=0.65)
        ax.text(0.90, y + 0.165, desc, ha="left", va="center", fontsize=6.2, color=MUT)
        ax.plot([2.02, 2.16], [y + 0.165, y + 0.165], color=SLATE, lw=0.95, zorder=3)

    _rect(ax, 0.28, 0.72, 1.74, 0.33, fc="#FFFFFF", ec=NAVY, lw=0.75, ls="--")
    ax.text(1.15, 0.885, r"8 continuous scalars $\mathbf{x}_t \in \mathbb{R}^8$", ha="center", va="center", fontsize=6.4, color=NAVY)
    ax.plot([2.02, 2.16], [0.885, 0.885], color=SLATE, lw=0.95, zorder=3)

    # Welded collector bus -> single flush horizontal arrow into Embed
    ax.plot([2.16, 2.16], [0.885, 2.745], color=SLATE, lw=1.05, zorder=3)
    _welded_h_arrow(ax, 2.16, 2.60, 1.94, color=INK, lw=1.25, hl=0.11, hw=0.06)

    # --- COL 2: Dual-Channel Backbone (ALL welded 90-deg flush arrows!) ---
    _rect(ax, 3.38, 0.70, 2.28, 2.34, fc="#FAFBFC", ec=LINE, lw=0.85, ls="--", z=1)
    ax.text(4.52, 2.90, r"shared weights for paired $(c, c')$  ·  repeat $L$ layers",
            ha="center", va="center", fontsize=6.0, color=MUT, style="italic")

    _rect(ax, 2.60, 1.52, 0.62, 0.84, fc=BG_ALT, ec=NAVY, lw=0.9)
    ax.text(2.91, 1.94, "Embed\n+ LN", ha="center", va="center", fontsize=6.9, fontweight="bold", color=NAVY)

    # Fork T-junction (exact coordinates, ZERO gap!)
    ax.plot([3.22, 3.54], [1.94, 1.94], color=NAVY, lw=1.15, solid_capstyle="butt", zorder=3)
    ax.plot([3.54, 3.54], [1.42, 2.42], color=NAVY, lw=1.15, solid_capstyle="butt", zorder=3)
    _welded_h_arrow(ax, 3.54, 3.72, 2.42, color=TEAL_D, lw=1.15, hl=0.10, hw=0.055)
    _welded_h_arrow(ax, 3.54, 3.72, 1.42, color=NAVY,   lw=1.15, hl=0.10, hw=0.055)

    _rect(ax, 3.72, 2.14, 1.32, 0.56, fc="#EFF6F5", ec=TEAL, lw=0.9)
    ax.text(4.38, 2.49, r"Sparse Top-$K$ Attn", ha="center", va="center", fontsize=6.9, fontweight="bold", color=TEAL_D)
    ax.text(4.38, 2.29, "targeted peer cues", ha="center", va="center", fontsize=6.1, color=MUT)

    _rect(ax, 3.72, 1.14, 1.32, 0.56, fc="#EFF3F7", ec=NAVY, lw=0.9)
    ax.text(4.38, 1.49, "Global Mean-Field", ha="center", va="center", fontsize=6.9, fontweight="bold", color=NAVY)
    ax.text(4.38, 1.29, r"$O(N)$ group summary", ha="center", va="center", fontsize=6.1, color=MUT)

    # Merge T-junction (exact coordinates, ZERO gap into circle rim!)
    ax.plot([5.04, 5.19], [2.42, 2.42], color=TEAL_D, lw=1.15, solid_capstyle="butt", zorder=3)
    ax.plot([5.04, 5.19], [1.42, 1.42], color=NAVY,   lw=1.15, solid_capstyle="butt", zorder=3)
    ax.plot([5.19, 5.19], [1.42, 2.42], color=NAVY,   lw=1.15, solid_capstyle="butt", zorder=3)
    _welded_h_arrow(ax, 5.19, 5.31, 1.94, color=INK, lw=1.15, hl=0.08, hw=0.048)

    ax.add_patch(Circle((5.44, 1.94), 0.13, facecolor="#FFFFFF", edgecolor=INK, lw=0.95, zorder=5))
    ax.text(5.44, 1.94, "+", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=6)

    # Rectangular 90-degree residual skip path (flush welded arrow pointing straight up into bottom rim!)
    ax.plot([2.91, 2.91], [1.52, 0.90], color=SLATE, lw=0.95, ls="--", zorder=2)
    ax.plot([2.91, 5.44], [0.90, 0.90], color=SLATE, lw=0.95, ls="--", zorder=2)
    _welded_v_arrow(ax, 5.44, 0.90, 1.81, color=SLATE, lw=0.95, hl=0.10, hw=0.052, ls="--", z=3)
    ax.text(4.50, 0.83, "residual + Pre-Norm FFN", ha="center", va="center", fontsize=5.9, color=MUT,
            bbox=dict(boxstyle="square,pad=0.12", facecolor="#FAFBFC", edgecolor="none"), zorder=4)

    # Flush single exit arrow directly into vertical Heads branch bus
    _welded_h_arrow(ax, 5.57, 6.14, 1.94, color=INK, lw=1.25, hl=0.11, hw=0.06)

    # --- COL 3: Factorized Heads (exact welded vertical branch bus!) ---
    ax.plot([6.14, 6.14], [1.22, 2.66], color=SLATE, lw=1.05, solid_capstyle="butt", zorder=3)
    heads = [
        ("Action Head (6)",     "domain action probs", NAVY,   2.42),
        ("Intent Head (8)",     "discrete peer msg.",  TEAL_D, 1.70),
        ("PAP Head (6)", "next peer action",    PLUM,   0.98),
    ]
    for hl, hd, hc, hy in heads:
        ymid = hy + 0.24
        _welded_h_arrow(ax, 6.14, 6.38, ymid, color=hc, lw=1.15, hl=0.10, hw=0.055)
        _rect(ax, 6.38, hy, 1.84, 0.48, fc="#FFFFFF", ec=hc, lw=0.9)
        _rect(ax, 6.38, hy, 0.11, 0.48, fc=hc, ec=hc, lw=0.3)
        ax.text(6.59, hy + 0.30, hl, ha="left", va="center", fontsize=7.0, fontweight="bold", color=hc)
        ax.text(6.59, hy + 0.12, hd, ha="left", va="center", fontsize=6.1, color=MUT)

    # --- COL 4: Multi-Task Pretraining Objectives ---
    ax.plot([8.70, 8.70], [2.04, 2.94], color=TEAL, lw=2.2)
    ax.text(8.86, 2.84, "Stage 1 · Individual Reaction", ha="left", va="center", fontsize=7.1, fontweight="bold", color=TEAL_D)
    for sym, desc, y in [
        (r"$\mathcal{L}_{\mathrm{CE}}$", "hard action supervision", 2.57),
        (r"$\mathcal{L}_{\mathrm{KL}}$", "Gemma 3 (4B) soft priors", 2.33),
        (r"$\mathcal{L}_{\mathrm{CF}}$", r"paired shift $\|\hat{\Delta\pi}-\Delta\pi^*\|_2^2$", 2.09),
    ]:
        ax.text(8.92, y, sym, ha="left", va="center", fontsize=7.1, color=INK)
        ax.text(9.42, y, desc, ha="left", va="center", fontsize=6.2, color=MUT)

    ax.plot([8.70, 8.70], [0.74, 1.84], color=NAVY, lw=2.2)
    ax.text(8.86, 1.74, "Stage 2 · Cooperation & PAP", ha="left", va="center", fontsize=7.1, fontweight="bold", color=NAVY)
    for sym, desc, y in [
        (r"$\mathcal{L}_{\mathrm{MAP}}$", "masked agent completion", 1.48),
        (r"$\mathcal{L}_{\mathrm{PAP}}$", "peer next-action belief", 1.24),
        (r"$\mathrm{AWR}$", "advantage-weighted clone", 1.00),
        (r"$\mathcal{L}_{\mathrm{div}}$", "anti-herding entropy reg.", 0.76),
    ]:
        ax.text(8.92, y, sym, ha="left", va="center", fontsize=7.1, color=INK)
        ax.text(9.46, y, desc, ha="left", va="center", fontsize=6.2, color=MUT)

    # Bottom clean baseline caption
    ax.plot([0.30, 11.28], [0.46, 0.46], color=LINE, lw=0.75)
    ax.text(
        5.80, 0.24,
        "CoAct:  2.08M parameters (4 layers, $d=192$, 4 heads, top-$K=4$; +0.10M for CoAct-Mem GRU)   ·   2.75 ms / 8-agent step on AMD Radeon 8060S   ·   BDG2 & Sandy GIS evaluated",
        ha="center", va="center", fontsize=6.7, color=MUT,
    )

    save_pub_figure(fig, out_dir / "fig1_concept_and_framework")


if __name__ == "__main__":
    build_combined_fig1(ROOT / "figures")
    print("Generated combined fig1_concept_and_framework (PDF + PNG)")
