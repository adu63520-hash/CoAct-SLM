"""Supplementary Figure S1: Clean, Scannable Input-Output Diagram of CoAct.

Minimalist Nature Communications style:
  - Understandable in 2 seconds: What goes IN -> Model -> What comes OUT
  - Generous whitespace, large readable Times New Roman typography (>=7.5 pt)
  - Exact welded solid Polygon arrowheads (zero gap), low-saturation Morandi palette
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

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


def _box(ax, x, y, w, h, fc="#FFFFFF", ec=NAVY, lw=0.85, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _h_arr(ax, x0, x1, y, color=INK, lw=1.35, hl=0.17, hw=0.09, z=5):
    ax.plot([x0, x1 - hl], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(Polygon([(x1, y), (x1 - hl, y + hw), (x1 - hl, y - hw)], closed=True, facecolor=color, edgecolor="none", zorder=z + 1))


def _v_arr(ax, x, y0, y1, color=NAVY, lw=1.25, hl=0.15, hw=0.08, z=5):
    ax.plot([x, x], [y0, y1 + hl], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(Polygon([(x, y1), (x + hw, y1 + hl), (x - hw, y1 + hl)], closed=True, facecolor=color, edgecolor="none", zorder=z + 1))


def build_figS1(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.2, dpi=300)
    fig, ax = plt.subplots(figsize=(11.0, 4.35), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Clean top headers + single rule
    headers = [
        (1.65, "1.  Inputs (per agent)"),
        (5.25, "2.  CoAct Model (2.08M)"),
        (9.05, "3.  Outputs"),
    ]
    for cx, txt in headers:
        ax.text(cx, 3.92, txt, ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK)
    ax.plot([0.30, 10.70], [3.68, 3.68], color=INK, lw=0.9)

    # =========================================================================
    # COL 1: Simple scannable Inputs (4 pills + 1 continuous bar)
    # =========================================================================
    inputs = [
        ("CTX",  "Situation & shock",    TEAL, 2.94),
        ("SELF", "Role & own state",     NAVY, 2.34),
        ("PEER", "Neighbor cues",        PLUM, 1.74),
        ("TEAM", "Phase & balance",      SAND, 1.14),
    ]
    for tag, desc, col, y in inputs:
        _box(ax, 0.35, y, 0.72, 0.44, fc=col, ec=col, lw=0.4)
        ax.text(0.71, y + 0.22, tag, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF")
        _box(ax, 1.07, y, 1.88, 0.44, fc=BG, ec=LINE, lw=0.7)
        ax.text(1.22, y + 0.22, desc, ha="left", va="center", fontsize=8.0, color=INK)
        ax.plot([2.95, 3.18], [y + 0.22, y + 0.22], color=SLATE, lw=1.0)

    # 8 continuous scalars pill
    _box(ax, 0.35, 0.50, 2.60, 0.44, fc="#FFFFFF", ec=NAVY, lw=0.85, ls="--")
    ax.text(1.65, 0.72, "8 continuous scalars", ha="center", va="center", fontsize=8.0, color=NAVY)
    ax.plot([2.95, 3.18], [0.72, 0.72], color=SLATE, lw=1.0)

    # Welded collector bus -> single bold arrow straight into Input Embedding
    ax.plot([3.18, 3.18], [0.72, 3.16], color=SLATE, lw=1.15)
    _h_arr(ax, 3.18, 3.74, 3.02, color=INK, lw=1.5)

    # =========================================================================
    # COL 2: Clean 3-step vertical model stack
    # =========================================================================
    _box(ax, 3.76, 2.68, 2.98, 0.68, fc=BG, ec=NAVY, lw=0.95)
    ax.text(5.25, 3.11, "Input Embedding", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(5.25, 2.86, r"12 fields + 8 scalars $\rightarrow$ 192-d", ha="center", va="center", fontsize=7.6, color=MUT)

    _v_arr(ax, 5.25, 2.68, 2.34, color=NAVY)

    _box(ax, 3.76, 1.44, 2.98, 0.90, fc="#EFF6F5", ec=TEAL, lw=1.05)
    ax.text(5.25, 2.05, "4× Dual-Channel Blocks", ha="center", va="center", fontsize=8.9, fontweight="bold", color=TEAL_D)
    ax.text(5.25, 1.78, "Top-$K$ peer attention ($K=4$)", ha="center", va="center", fontsize=7.7, color=MUT)
    ax.text(5.25, 1.59, "+ global mean-field summary", ha="center", va="center", fontsize=7.7, color=MUT)

    _v_arr(ax, 5.25, 1.44, 1.12, color=NAVY)

    _box(ax, 3.76, 0.50, 2.98, 0.62, fc=BG, ec=NAVY, lw=0.95)
    ax.text(5.25, 0.90, "Shared Representation", ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax.text(5.25, 0.66, "192-d per agent", ha="center", va="center", fontsize=7.6, color=MUT)

    # Welded bus from Shared Representation -> 3 Output Heads
    ax.plot([6.74, 7.06], [0.81, 0.81], color=INK, lw=1.45)
    ax.plot([7.06, 7.06], [0.81, 2.92], color=SLATE, lw=1.15)
    _h_arr(ax, 7.06, 7.42, 2.92, color=NAVY,   lw=1.35)
    _h_arr(ax, 7.06, 7.42, 1.88, color=TEAL_D, lw=1.35)
    _h_arr(ax, 7.06, 7.42, 0.92, color=PLUM,   lw=1.35)

    # =========================================================================
    # COL 3: Three ultra-clean Output cards
    # =========================================================================
    outs = [
        (2.44, 0.92, NAVY,   "Action  (6 choices)",
         "EvacCoop: exit · shelter · yield · assist · warn\nCommons: conserve · withdraw · contribute · warn\nGridCoord: run · defer · share · shed · charge"),
        (1.50, 0.72, TEAL_D, "Intent Message  (8 tokens)",
         "Short signal sent to neighbors next step"),
        (0.56, 0.72, PLUM,   "Peer Action Prediction  (6)",
         "Forecasts neighbors' next-step action"),
    ]
    for oy, oh, oc, ot, od in outs:
        _box(ax, 7.44, oy, 3.24, oh, fc="#FFFFFF", ec=oc, lw=0.95)
        _box(ax, 7.44, oy, 0.14, oh, fc=oc, ec=oc, lw=0.3)
        ax.text(7.72, oy + oh - 0.22, ot, ha="left", va="center", fontsize=8.4, fontweight="bold", color=oc)
        ax.text(7.72, oy + (oh - 0.30) / 2, od, ha="left", va="center", fontsize=6.95, color=MUT, linespacing=1.38)

    # Subtle bottom caption line
    ax.plot([0.30, 10.70], [0.24, 0.24], color=LINE, lw=0.7)
    ax.text(5.50, 0.08, "SFT-Transformer baselines use the exact same inputs, width (192-d), depth (4 layers), and heads with both peer branches disabled.",
            ha="center", va="center", fontsize=7.2, style="italic", color=MUT)

    save_pub_figure(fig, out_dir / "figS1_io_detail")


if __name__ == "__main__":
    build_figS1(ROOT / "figures")
    print("Generated clean minimalist figS1_io_detail (PDF + PNG)")
