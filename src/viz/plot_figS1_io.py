"""Supplementary Figure S1: Concrete Visual Worked Example of CoAct Input -> Output.

Instead of abstract text boxes, shows ONE real EvacCoop step with open-source
SVG icons and real-style probability bars:
  Left:   What Agent i actually sees (Shock, Self, Peers, Team)
  Center: CoAct processes peers + group context
  Right:  What Agent i outputs (probability shift before vs after shock, msg, peer forecast)

100% pure vector PDF + 300-DPI PNG, Times New Roman + STIX math, Morandi palette.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure
from src.viz.plot_fig1_concept import place_svg_icon

NAVY   = "#2B3F5C"
TEAL   = "#4D8B86"
TEAL_D = "#3E7570"
RED    = "#B36455"
PLUM   = "#7D6E83"
SAND   = "#A67C52"
SLATE  = "#8C95A2"
LINE   = "#D3DAE2"
BG     = "#F6F8FA"
INK    = "#1F2937"
MUT    = "#556070"


def _h_arr(ax, x0, x1, y, color=NAVY, lw=1.8, hl=0.22, hw=0.115, z=5):
    ax.plot([x0, x1 - hl], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(Polygon([(x1, y), (x1 - hl, y + hw), (x1 - hl, y - hw)], closed=True, facecolor=color, edgecolor="none", zorder=z + 1))


def build_figS1(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.2, dpi=300)
    fig, ax = plt.subplots(figsize=(11.4, 4.45), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    # Clean title & rule
    ax.text(5.70, 4.10, "A Concrete Step Inside CoAct  (EvacCoop Example: Exit A Blocked)",
            ha="center", va="center", fontsize=10.8, fontweight="bold", color=INK)
    ax.plot([0.30, 11.10], [3.84, 3.84], color=INK, lw=0.9)

    # Section labels
    ax.text(1.90, 3.55, "What agent $i$ sees  (inputs)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK)
    ax.text(5.48, 3.55, "CoAct  (2.08M)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY)
    ax.text(9.05, 3.55, "What agent $i$ decides  (outputs)", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK)

    # =========================================================================
    # LEFT: Visual icon rows (concrete snapshot — NO abstract jargon walls!)
    # =========================================================================
    rows = [
        (2.86, RED,  "bolt",        "CTX",  "Exit A blocked (hazard = 0.92)"),
        (2.14, NAVY, "person_walk", "SELF", "Agile · prosocial · 40% out"),
        (1.42, TEAL, "person_teal", "PEER", "Exit A jammed · 2 peers nearby"),
        (0.70, SAND, "building",    "TEAM", "Half evacuated · Exit B open"),
    ]
    for ry, col, icon, tag, desc in rows:
        # Clean circular icon badge on pure white
        ax.add_patch(Circle((0.76, ry), 0.25, facecolor="#FFFFFF", edgecolor=col, lw=1.35, zorder=3))
        place_svg_icon(ax, icon, 0.76, ry, height=0.28, color=col, z=5)
        ax.text(1.16, ry + 0.11, tag, ha="left", va="center", fontsize=7.6, fontweight="bold", color=col)
        ax.text(1.16, ry - 0.11, desc, ha="left", va="center", fontsize=7.7, color=INK)
        if ry > 0.8:
            ax.plot([1.16, 3.45], [ry - 0.34, ry - 0.34], color="#ECEFF3", lw=0.75)

    # Bold welded arrow Left -> Center
    _h_arr(ax, 3.62, 4.30, 1.88, color=INK, lw=2.0)

    # =========================================================================
    # CENTER: Visual Dual-Channel Mini-Icon Card (compact & intuitive!)
    # =========================================================================
    ax.add_patch(Rectangle((4.34, 0.96), 2.28, 1.84, facecolor="#F3F7F7", edgecolor=TEAL, lw=1.15, zorder=2))
    # Mini network graphic inside the model card
    ncx, ncy = 5.48, 2.08
    ax.add_patch(Circle((ncx, ncy), 0.44, facecolor="#FFFFFF", edgecolor=NAVY, lw=0.95, ls="--", zorder=3))
    pts = [(ncx - 0.26, ncy + 0.20, TEAL), (ncx + 0.26, ncy + 0.20, NAVY), (ncx, ncy - 0.26, RED)]
    for px, py, pc in pts:
        ax.plot([ncx, px], [ncy, py], color=SLATE, lw=1.0, zorder=4)
        ax.add_patch(Circle((px, py), 0.085, facecolor=pc, edgecolor="#FFFFFF", lw=0.8, zorder=5))
    ax.add_patch(Circle((ncx, ncy), 0.105, facecolor=NAVY, edgecolor="#FFFFFF", lw=0.9, zorder=6))

    ax.text(5.48, 1.38, "4× Dual-Channel Layers", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(5.48, 1.16, "peer attention  +  group mean", ha="center", va="center", fontsize=7.0, color=MUT)

    # Bold welded arrow Center -> Right
    _h_arr(ax, 6.66, 7.34, 1.88, color=INK, lw=2.0)

    # =========================================================================
    # RIGHT: Real Visual Probability Bars (before vs. after Exit A blocked!)
    # =========================================================================
    ax.text(7.52, 3.12, "Action probabilities  (gray: before shock  ·  color: after shock)",
            ha="left", va="center", fontsize=7.0, color=MUT, style="italic")

    actions = [
        ("Exit A",  0.42, 0.04, RED),
        ("Exit B",  0.34, 0.52, TEAL),
        ("Shelter", 0.06, 0.11, SLATE),
        ("Yield",   0.06, 0.11, TEAL),
        ("Assist",  0.07, 0.12, NAVY),
        ("Warn",    0.05, 0.10, SAND),
    ]
    bar_x0 = 8.20
    max_w = 2.15
    by = 2.74
    for lbl, p0, p1, col in actions:
        ax.text(bar_x0 - 0.10, by, lbl, ha="right", va="center", fontsize=7.6, color=INK, fontweight="bold" if lbl in ("Exit A", "Exit B") else "normal")
        # Before-shock gray bar (thin, upper)
        ax.add_patch(Rectangle((bar_x0, by + 0.03), p0 * max_w, 0.085, facecolor="#CBD5E1", edgecolor="none", zorder=3))
        # After-shock colored bar (thicker, lower)
        ax.add_patch(Rectangle((bar_x0, by - 0.09), p1 * max_w, 0.105, facecolor=col, edgecolor="none", zorder=4))
        # Clean percentage label after shock
        ax.text(bar_x0 + max(p0, p1) * max_w + 0.08, by - 0.01, f"{int(p1*100)}%", ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=col)
        by -= 0.29

    # Two crisp mini output chips below the bars (Intent & Peer Forecast)
    ax.add_patch(Rectangle((7.50, 0.48), 1.66, 0.46, facecolor="#EFF6F5", edgecolor=TEAL, lw=0.85))
    ax.text(8.33, 0.78, "Intent (8 tokens)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=TEAL_D)
    ax.text(8.33, 0.59, "“Use Exit B”", ha="center", va="center", fontsize=6.8, color=MUT, style="italic")

    ax.add_patch(Rectangle((9.30, 0.48), 1.76, 0.46, facecolor="#F3F1F5", edgecolor=PLUM, lw=0.85))
    ax.text(10.18, 0.78, "Peer Forecast (6)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=PLUM)
    ax.text(10.18, 0.59, "next move: Exit B", ha="center", va="center", fontsize=6.8, color=MUT, style="italic")

    # Subtle bottom caption note
    ax.plot([0.30, 11.10], [0.24, 0.24], color=LINE, lw=0.7)
    ax.text(5.70, 0.09, "Illustrative step showing how CoAct shifts Exit A (42% → 4%) to Exit B (34% → 52%) and cooperative actions when a shock hits. CommonsShare & GridCoord share the exact same schema.",
            ha="center", va="center", fontsize=6.8, style="italic", color=MUT)

    save_pub_figure(fig, out_dir / "figS1_io_detail")


if __name__ == "__main__":
    build_figS1(ROOT / "figures")
    print("Generated concrete visual figS1_io_detail (PDF + PNG)")
