"""Figure 2: Clean Orthogonal Technical Framework Diagram for CoAct-SLM.

Design principles (Nature Communications / Cell Patterns):
  - Strictly orthogonal (90-degree) bus routing — ZERO diagonal crossings or spaghetti curves
  - Low-saturation Morandi editorial palette matching fig1 and all data plots
  - Pure Times New Roman + STIX math, Type-42 editable PDF + 300-DPI PNG
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure


NAVY   = "#2B3F5C"
TEAL   = "#5B9A94"
TEAL_D = "#3E7570"
RED    = "#B36455"
PLUM   = "#7D6E83"
SAND   = "#A67C52"
SLATE  = "#8C95A2"
LINE   = "#D3DAE2"
BG_ALT = "#F6F8FA"
INK    = "#1F2937"
MUT    = "#556070"


def _rect(ax, x, y, w, h, fc="#FFFFFF", ec=NAVY, lw=0.8, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _h_arrow(ax, x0, x1, y, color=NAVY, lw=1.15, ms=8.5, z=4):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y), (x1, y),
            arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.33}",
            color=color, linewidth=lw, zorder=z,
        )
    )


def _v_arrow(ax, x, y0, y1, color=NAVY, lw=1.0, ms=7.5, z=4):
    ax.add_patch(
        FancyArrowPatch(
            (x, y0), (x, y1),
            arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.33}",
            color=color, linewidth=lw, zorder=z,
        )
    )


def build_framework(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.0, dpi=300)
    fig, ax = plt.subplots(figsize=(11.5, 3.85), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    # Clean top horizontal rule + 4 balanced section headers
    headers = [
        (1.16, "1.  Unified Input Grammar"),
        (4.12, "2.  Dual-Channel Backbone (×L)"),
        (7.12, "3.  Factorized Heads"),
        (9.92, "4.  Pretraining Objectives"),
    ]
    for cx, title in headers:
        ax.text(cx, 3.53, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    ax.plot([0.22, 11.28], [3.34, 3.34], color=INK, lw=0.85)

    # Subtle vertical section dividers
    for xv in (2.34, 5.90, 8.40):
        ax.plot([xv, xv], [0.54, 3.24], color="#E5E9EE", lw=0.85, zorder=0)

    # =========================================================================
    # COL 1: Unified Input Grammar -> clean vertical orthogonal collector bus
    # =========================================================================
    rows = [
        ("CTX",  "urgency · cap · shock",     TEAL, 2.66),
        ("SELF", "role · disp · state",       NAVY, 2.18),
        ("PEER", "density · coop · intent",   PLUM, 1.70),
        ("TEAM", "phase · balance",           SAND, 1.22),
    ]
    for tag, desc, col, y in rows:
        _rect(ax, 0.26, y, 0.54, 0.34, fc=col, ec=col, lw=0.4)
        ax.text(0.53, y + 0.17, tag, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF")
        _rect(ax, 0.80, y, 1.22, 0.34, fc=BG_ALT, ec=LINE, lw=0.65)
        ax.text(0.88, y + 0.17, desc, ha="left", va="center", fontsize=6.3, color=MUT)
        # horizontal stub to collector bus
        ax.plot([2.02, 2.16], [y + 0.17, y + 0.17], color=SLATE, lw=0.85, zorder=3)

    # Continuous scalars bar
    _rect(ax, 0.26, 0.72, 1.76, 0.34, fc="#FFFFFF", ec=NAVY, lw=0.75, ls="--")
    ax.text(1.14, 0.89, r"8 continuous scalars $\mathbf{x}_t \in \mathbb{R}^8$", ha="center", va="center", fontsize=6.5, color=NAVY)
    ax.plot([2.02, 2.16], [0.89, 0.89], color=SLATE, lw=0.85, zorder=3)

    # Vertical collector bus + single straight arrow into Embed
    ax.plot([2.16, 2.16], [0.89, 2.83], color=SLATE, lw=0.95, zorder=3)
    _h_arrow(ax, 2.16, 2.58, 1.98, color=INK, lw=1.15)

    # =========================================================================
    # COL 2: Dual-Channel Backbone — strictly orthogonal Manhattan routing
    # =========================================================================
    # Subtle outer frame marking repeated L-layer block
    _rect(ax, 3.38, 0.74, 2.26, 2.34, fc="#FAFBFC", ec=LINE, lw=0.85, ls="--", z=1)
    ax.text(4.51, 2.94, r"shared weights for paired $(c, c')$  ·  repeat $L$ layers",
            ha="center", va="center", fontsize=6.1, color=MUT, style="italic")

    # Embedding box (aligned on main spine y=1.98)
    _rect(ax, 2.60, 1.56, 0.62, 0.84, fc=BG_ALT, ec=NAVY, lw=0.9)
    ax.text(2.91, 1.98, "Embed\n+ LN", ha="center", va="center", fontsize=6.9, fontweight="bold", color=NAVY)

    # Straight stub -> vertical fork T-junction at x=3.54
    ax.plot([3.22, 3.54], [1.98, 1.98], color=NAVY, lw=1.05, zorder=3)
    ax.plot([3.54, 3.54], [1.46, 2.46], color=NAVY, lw=1.05, zorder=3)
    _h_arrow(ax, 3.54, 3.70, 2.46, color=TEAL_D, lw=1.05, ms=7.8)
    _h_arrow(ax, 3.54, 3.70, 1.46, color=NAVY,   lw=1.05, ms=7.8)

    # Parallel Dual-Channel Blocks
    _rect(ax, 3.72, 2.18, 1.32, 0.56, fc="#EFF6F5", ec=TEAL, lw=0.9)
    ax.text(4.38, 2.53, r"Sparse Top-$K$ Attn", ha="center", va="center", fontsize=7.0, fontweight="bold", color=TEAL_D)
    ax.text(4.38, 2.33, "targeted peer cues", ha="center", va="center", fontsize=6.2, color=MUT)

    _rect(ax, 3.72, 1.18, 1.32, 0.56, fc="#EFF3F7", ec=NAVY, lw=0.9)
    ax.text(4.38, 1.53, "Global Mean-Field", ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
    ax.text(4.38, 1.33, r"$O(N)$ group summary", ha="center", va="center", fontsize=6.2, color=MUT)

    # Clean orthogonal merge T-junction at x=5.20 -> sum node (+) at x=5.42
    ax.plot([5.04, 5.20], [2.46, 2.46], color=TEAL_D, lw=1.05, zorder=3)
    ax.plot([5.04, 5.20], [1.46, 1.46], color=NAVY,   lw=1.05, zorder=3)
    ax.plot([5.20, 5.20], [1.46, 2.46], color=NAVY,   lw=1.05, zorder=3)
    _h_arrow(ax, 5.20, 5.30, 1.98, color=INK, lw=1.05, ms=6.2)

    ax.add_patch(Circle((5.42, 1.98), 0.13, facecolor="#FFFFFF", edgecolor=INK, lw=0.95, zorder=5))
    ax.text(5.42, 1.98, "+", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=6)

    # Crisp 90-degree rectangular residual skip path underneath (ZERO grazing!)
    ax.plot([2.91, 2.91], [1.56, 0.94], color=SLATE, lw=0.85, ls="--", zorder=2)
    ax.plot([2.91, 5.42], [0.94, 0.94], color=SLATE, lw=0.85, ls="--", zorder=2)
    _v_arrow(ax, 5.42, 0.94, 1.84, color=SLATE, lw=0.85, ms=6.8, z=3)
    ax.text(4.50, 0.87, "residual + Pre-Norm FFN", ha="center", va="center", fontsize=6.0, color=MUT,
            bbox=dict(boxstyle="square,pad=0.14", facecolor="#FAFBFC", edgecolor="none"), zorder=4)

    # Single straight horizontal exit arrow to Heads bus
    _h_arrow(ax, 5.55, 6.12, 1.98, color=INK, lw=1.15)

    # =========================================================================
    # COL 3: Three Factorized Heads — clean 90-degree vertical branch bus
    # =========================================================================
    ax.plot([6.12, 6.12], [1.26, 2.70], color=SLATE, lw=0.95, zorder=3)
    heads = [
        ("Action Head (6)",     "domain action probs", NAVY, 2.46),
        ("Intent Head (8)",     "discrete peer msg.",  TEAL_D, 1.74),
        ("ToM Belief Head (6)", "next peer action",    PLUM, 1.02),
    ]
    for hl, hd, hc, hy in heads:
        ymid = hy + 0.24
        _h_arrow(ax, 6.12, 6.32, ymid, color=hc, lw=1.0, ms=7.2)
        _rect(ax, 6.34, hy, 1.84, 0.48, fc="#FFFFFF", ec=hc, lw=0.9)
        _rect(ax, 6.34, hy, 0.11, 0.48, fc=hc, ec=hc, lw=0.3)
        ax.text(6.55, hy + 0.30, hl, ha="left", va="center", fontsize=7.1, fontweight="bold", color=hc)
        ax.text(6.55, hy + 0.12, hd, ha="left", va="center", fontsize=6.2, color=MUT)

    # =========================================================================
    # COL 4: Multi-Task Pretraining Objectives (clean typographic table, zero arrows!)
    # =========================================================================
    ax.plot([8.66, 8.66], [2.10, 3.04], color=TEAL, lw=2.2)
    ax.text(8.82, 2.94, "Stage 1 · Individual Reaction", ha="left", va="center", fontsize=7.2, fontweight="bold", color=TEAL_D)
    s1 = [
        (r"$\mathcal{L}_{\mathrm{CE}}$", "hard action supervision", 2.66),
        (r"$\mathcal{L}_{\mathrm{KL}}$", "Gemma 3 (4B) soft priors", 2.41),
        (r"$\mathcal{L}_{\mathrm{CF}}$", r"paired shift $\|\hat{\Delta\pi}-\Delta\pi^*\|_2^2$", 2.16),
    ]
    for sym, desc, y in s1:
        ax.text(8.88, y, sym, ha="left", va="center", fontsize=7.2, color=INK)
        ax.text(9.38, y, desc, ha="left", va="center", fontsize=6.3, color=MUT)

    ax.plot([8.66, 8.66], [0.74, 1.90], color=NAVY, lw=2.2)
    ax.text(8.82, 1.80, "Stage 2 · Cooperation & ToM", ha="left", va="center", fontsize=7.2, fontweight="bold", color=NAVY)
    s2 = [
        (r"$\mathcal{L}_{\mathrm{MAP}}$", "masked agent completion", 1.52),
        (r"$\mathcal{L}_{\mathrm{ToM}}$", "peer next-action belief", 1.27),
        (r"$\mathrm{AWR}$", "advantage-weighted clone", 1.02),
        (r"$\mathcal{L}_{\mathrm{div}}$", "anti-herding entropy reg.", 0.77),
    ]
    for sym, desc, y in s2:
        ax.text(8.88, y, sym, ha="left", va="center", fontsize=7.2, color=INK)
        ax.text(9.44, y, desc, ha="left", va="center", fontsize=6.3, color=MUT)

    # Bottom clean baseline caption
    ax.plot([0.22, 11.28], [0.46, 0.46], color=LINE, lw=0.75)
    ax.text(
        5.75, 0.24,
        "CoAct-SLM:  2.08M parameters (4 layers, $d=192$, 4 heads, top-$K=4$)   ·   2.75 ms per 8-agent step on AMD Radeon 8060S   ·   BDG2 & Gemma 3 (4B/12B) evaluated",
        ha="center", va="center", fontsize=6.8, color=MUT,
    )

    save_pub_figure(fig, out_dir / "fig2_architecture_framework")


if __name__ == "__main__":
    build_framework(ROOT / "figures")
    print("Generated clean orthogonal fig2_architecture_framework (PDF + PNG)")
