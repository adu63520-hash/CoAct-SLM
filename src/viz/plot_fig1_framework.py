"""Figure 1: Micro -> Meso -> Macro Conceptual & Overall Framework of CoAct-SLM.

A clean, Nature Communications / Patterns editorial-grade vector schematic
enforcing 100% Times New Roman typography and STIX math.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure


def _card(ax, x, y, w, h, fc, ec, lw=1.0, r=0.14, ls="-", z=2, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha,
    )
    ax.add_patch(box)
    return box


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.35, ls="-", rad=0.0, ms=11, z=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(arr)
    return arr


def _node(ax, cx, cy, rad, fc, ec="#FFFFFF", lw=1.2, label="", txt_color="#FFFFFF", fs=7.0, z=5):
    c = Circle((cx, cy), rad, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(c)
    if label:
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=txt_color, zorder=z + 1)
    return c


def build_fig1(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.0, dpi=300)
    fig, ax = plt.subplots(figsize=(11.6, 5.25))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    # Refined Nature / Patterns editorial palette
    c_micro_bg, c_micro_bd = "#F0F7F7", "#1F7A7A"
    c_meso_bg,  c_meso_bd  = "#EEF3FA", "#1B365D"
    c_macro_bg, c_macro_bd = "#FBF5EE", "#B85D19"

    # Outer 3-scale columns (Micro | Meso | Macro)
    cols = [
        (0.18, 0.35, 3.60, 4.58, c_micro_bg, c_micro_bd, "MICRO  |  Individual Context–Reaction"),
        (4.12, 0.35, 3.82, 4.58, c_meso_bg,  c_meso_bd,  "MESO  |  Multi-Agent Cooperation"),
        (8.28, 0.35, 3.54, 4.58, c_macro_bg, c_macro_bd, "MACRO  |  Emergent Swarm & Reality"),
    ]
    for x, y, w, h, fc, ec, title in cols:
        _card(ax, x, y, w, h, fc=fc, ec=ec, lw=1.25, r=0.18, z=1)
        # Header pill
        _card(ax, x + 0.14, y + h - 0.48, w - 0.28, 0.36, fc=ec, ec=ec, lw=0.6, r=0.10, z=2)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", color="#FFFFFF", fontsize=8.5, fontweight="bold", zorder=3)

    # Top Figure Title Banner (subtle, clean)
    ax.text(
        6.0, 5.20,
        "CoAct-SLM: Unified Pretraining from Individual Context–Reaction to Cooperative Population Simulation",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color="#111827",
    )

    # =========================================================================
    # PANEL A: MICRO (Context -> Response + Counterfactual Pair Pretraining)
    # =========================================================================
    # 4-segment structured token bar
    ax.text(1.98, 4.21, "4-Segment Unified State Grammar", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F4C4C")
    segs = [("CTX", "#0F766E"), ("SELF", "#1D4ED8"), ("PEER", "#6D28D9"), ("TEAM", "#B45309")]
    sx = 0.42
    for lbl, col in segs:
        _card(ax, sx, 3.74, 0.72, 0.34, fc=col, ec="#FFFFFF", lw=0.9, r=0.07, z=3)
        ax.text(sx + 0.36, 3.91, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFFFFF", zorder=4)
        sx += 0.78
    ax.text(1.98, 3.55, "+ 8 continuous differentiable scalars", ha="center", va="center", fontsize=6.9, style="italic", color="#334155")

    # Counterfactual pair boxes (c vs c')
    _card(ax, 0.42, 2.52, 1.38, 0.78, fc="#FFFFFF", ec="#1F7A7A", lw=0.95, r=0.10, z=3)
    ax.text(1.11, 3.09, r"Base Context $c$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F4C4C")
    ax.text(1.11, 2.83, "Normal load / hazard\nOutput: $\\pi(\\cdot \\mid c)$", ha="center", va="center", fontsize=6.8, color="#334155")

    _card(ax, 2.14, 2.52, 1.40, 0.78, fc="#FFF1F0", ec="#B83A2D", lw=0.95, r=0.10, z=3)
    ax.text(2.84, 3.09, r"Perturbed $c'$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#991B1B")
    ax.text(2.84, 2.83, "1-variable causal shock\nOutput: $\\pi(\\cdot \\mid c')$", ha="center", va="center", fontsize=6.8, color="#334155")

    _arrow(ax, 1.82, 2.91, 2.12, 2.91, color="#B83A2D", lw=1.25, ms=9)
    _arrow(ax, 1.40, 3.47, 1.15, 3.32, color="#1F7A7A", lw=1.0, ms=8)
    _arrow(ax, 2.55, 3.47, 2.80, 3.32, color="#B83A2D", lw=1.0, ms=8)

    # Response encoder block
    _card(ax, 0.56, 1.56, 2.84, 0.68, fc="#DDF2F1", ec="#0F766E", lw=1.0, r=0.11, z=3)
    ax.text(1.98, 1.98, "Stage 1: Reaction Pretraining", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F4C4C")
    ax.text(1.98, 1.74, r"$\mathcal{L}_{\mathrm{CE}} + \mathcal{L}_{\mathrm{KL}}^{\mathrm{Gemma3}} + \mathcal{L}_{\mathrm{CF}}\!(\hat{\Delta\pi}, \Delta\pi^*)$", ha="center", va="center", fontsize=7.5, color="#111827")

    _arrow(ax, 1.11, 2.50, 1.38, 2.26, color="#1F7A7A", lw=1.1, ms=8)
    _arrow(ax, 2.84, 2.50, 2.58, 2.26, color="#B83A2D", lw=1.1, ms=8)

    # Google Gemma 3 teacher anchor chip
    _card(ax, 0.56, 0.66, 2.84, 0.58, fc="#FFFFFF", ec="#64748B", lw=0.85, r=0.10, ls="--", z=3)
    ax.text(1.98, 1.03, "Google Gemma 3 Teacher Anchors", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#334155")
    ax.text(1.98, 0.81, "gemma3:4b  ·  12 live context priors (no VL)", ha="center", va="center", fontsize=6.7, color="#475569")
    _arrow(ax, 1.98, 1.26, 1.98, 1.54, color="#64748B", lw=1.05, ls="--", ms=8)

    # =========================================================================
    # PANEL B: MESO (Dual-Channel Interaction + Cooperative Pretraining)
    # =========================================================================
    # Interaction graph illustration (agent i + top-K peers + global MF ring)
    cx, cy = 6.03, 3.45
    mf_ring = Circle((cx, cy), 0.78, facecolor="#E0E7F5", edgecolor="#1B365D", linewidth=1.05, linestyle="--", zorder=2, alpha=0.75)
    ax.add_patch(mf_ring)
    ax.text(cx, cy + 0.90, "Dual-Channel Cooperative Block", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1B365D")

    peer_coords = [(cx - 0.56, cy + 0.25), (cx + 0.56, cy + 0.25), (cx - 0.44, cy - 0.42), (cx + 0.48, cy - 0.36)]
    peer_labels = ["$j_1$", "$j_2$", "$j_3$", "$j_4$"]
    for px, py, pl in zip([p[0] for p in peer_coords], [p[1] for p in peer_coords], peer_labels):
        _arrow(ax, px, py, cx, cy, color="#1D4ED8", lw=1.05, ms=7, z=3)
        fc = "#94A3B8" if pl == "$j_4$" else "#3B82F6"
        ls_lbl = "[M]" if pl == "$j_4$" else pl
        _node(ax, px, py, 0.16, fc=fc, label=ls_lbl, fs=6.6, z=5)
    _node(ax, cx, cy, 0.21, fc="#1B365D", label="$i$", fs=8.0, z=6)

    # Mini channel callouts
    _card(ax, 4.34, 2.16, 1.62, 0.46, fc="#FFFFFF", ec="#1D4ED8", lw=0.85, r=0.08, z=3)
    ax.text(5.15, 2.39, "Sparse Top-$K$ Attn\n(yield / assist / pair)", ha="center", va="center", fontsize=6.4, color="#1E3A8A")
    _card(ax, 6.10, 2.16, 1.62, 0.46, fc="#FFFFFF", ec="#1B365D", lw=0.85, r=0.08, z=3)
    ax.text(6.91, 2.39, "Global Mean-Field\n($O(N)$ load context)", ha="center", va="center", fontsize=6.4, color="#1B365D")

    # Stage 2 objectives card
    _card(ax, 4.34, 1.24, 3.38, 0.72, fc="#DCE6F5", ec="#1B365D", lw=1.0, r=0.11, z=3)
    ax.text(6.03, 1.74, "Stage 2: Cooperative Pretraining Objectives", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1B365D")
    ax.text(6.03, 1.47, r"$\mathcal{L}_{\mathrm{MAP}}$ (fill [M])  +  $\mathcal{L}_{\mathrm{ToM}}$ (peer belief)  +  AWR  +  Anti-Herding", ha="center", va="center", fontsize=6.7, color="#111827")

    # Factorized output heads
    heads = [("Action (6)", "#1B365D"), ("Intent (8)", "#1F7A7A"), ("ToM Belief (6)", "#6A4C93")]
    hx = 4.36
    for hlbl, hcol in heads:
        _card(ax, hx, 0.62, 1.04, 0.40, fc=hcol, ec="#FFFFFF", lw=0.8, r=0.08, z=3)
        ax.text(hx + 0.52, 0.82, hlbl, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=4)
        hx += 1.14
    _arrow(ax, 6.03, 1.22, 6.03, 1.04, color="#1B365D", lw=1.1, ms=8)

    # =========================================================================
    # PANEL C: MACRO (3 Orthogonal Domains + Real Data + Mixed LLM Swarms)
    # =========================================================================
    doms = [
        (8.52, 3.55, "EvacCoop  (Spatial & Altruism)", "Blocked exits · yield bottlenecks · assist peers", "#B83A2D", "#FDECEC"),
        (8.52, 2.72, "CommonsShare  (Social Dilemma)", "Scarcity · reciprocity · free-rider resilience", "#1F7A7A", "#E6F4F3"),
        (8.52, 1.89, "GridCoord  (Temporal Load)", "Peak stress · stagger shift · battery share", "#1B365D", "#E8EEF7"),
    ]
    for dx, dy, dt, dd, dc, dfc in doms:
        _card(ax, dx, dy, 3.06, 0.68, fc=dfc, ec=dc, lw=0.95, r=0.10, z=3)
        ax.text(dx + 0.14, dy + 0.45, dt, ha="left", va="center", fontsize=7.6, fontweight="bold", color=dc)
        ax.text(dx + 0.14, dy + 0.19, dd, ha="left", va="center", fontsize=6.5, color="#334155")

    # Real-world validation & mixed LLM chips
    _card(ax, 8.52, 0.62, 1.48, 0.96, fc="#FFFFFF", ec="#2E6F40", lw=0.95, r=0.10, z=3)
    ax.text(9.26, 1.32, "Real-Data Replay", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#2E6F40")
    ax.text(9.26, 0.94, "BDG2 (Sci. Data)\n20 real buildings\n56% → 11% overload", ha="center", va="center", fontsize=6.3, color="#334155")

    _card(ax, 10.10, 0.62, 1.48, 0.96, fc="#FFFFFF", ec="#B85D19", lw=0.95, r=0.10, z=3)
    ax.text(10.84, 1.32, "Mixed LLM Teams", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#9A3412")
    ax.text(10.84, 0.94, "Gemma 3 (4B / 12B)\n5-shot LODO transfer\n738×–1,935× faster", ha="center", va="center", fontsize=6.3, color="#334155")

    # Big Inter-Scale Arrows (Micro -> Meso -> Macro)
    _arrow(ax, 3.80, 2.65, 4.10, 2.65, color="#0F766E", lw=2.3, ms=13, z=6)
    _arrow(ax, 7.96, 2.65, 8.26, 2.65, color="#1B365D", lw=2.3, ms=13, z=6)

    # Bottom caption strip
    ax.text(
        6.0, 0.14,
        "Scale hierarchy:  (Micro) counterfactual individual elasticity  →  (Meso) sparse relational & mean-field teamwork  →  (Macro) emergent 3-domain population dynamics",
        ha="center", va="center", fontsize=7.6, style="italic", color="#475569",
    )

    save_pub_figure(fig, out_dir / "fig1_framework_micro_meso_macro")


if __name__ == "__main__":
    build_fig1(ROOT / "figures")
    print("Generated fig1_framework_micro_meso_macro (PDF + PNG)")
