"""Nature Communications–style composite figure:
(a) Multi-panel 'Same Individual, Different Crowd' (A–F) with subtle spread & color-coded method titles
(b) 2D JSD vs. Return space per domain (EvacCoop / CommonsShare / GridCoord) — NO bar-chart clutter!
(c) Between-agent heterogeneity across domains showing Rule-ABM collapse to 0.000 in CommonsShare

Aesthetic inspired by Nature Communications empirical multi-agent figures:
  - Crisp 4-sided thin black spines (top/right ON), zero background gridlines
  - White-bordered solid scatter markers + faint reference/context layers
  - Color-coded column titles directly above small multiples (eliminates legend bloat)
  - Pure Times New Roman + STIX math, Type-42 editable PDF + 300-DPI PNG
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

# NC-inspired refined palette (high clarity, zero neon garishness)
C_ABM    = "#D9534F"  # warm crimson (baseline)
C_SFT    = "#E69F00"  # amber (SFT-Only)
C_NOPEER = "#7D6E83"  # muted plum (CoAct No-Peer)
C_FULL   = "#2A9D8F"  # emerald teal (CoAct Full)
C_MEM    = "#2B3F5C"  # deep navy (CoAct-Mem)
INK      = "#1A1A1A"
GRAY_BG  = "#CBD5E1"


def _nc_axes(ax, tick_dir: str = "in"):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.75)
    ax.grid(False)
    ax.tick_params(direction=tick_dir, length=3.0, width=0.7, top=False, right=False, colors=INK)


def _panel_tag(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="bottom", ha="left", color=INK)


def build_fig_abm_crowd_nc(res_path: Path, out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.6)
    d = json.load(open(res_path))
    abm = d["abm_comparison"]
    af = d["same_agent_diff_crowd_AF"]["models"]
    doms = ["EvacCoop", "CommonsShare", "GridCoord"]

    fig = plt.figure(figsize=(11.4, 5.1))
    outer = gridspec.GridSpec(2, 2, width_ratios=[1.12, 1.38], height_ratios=[1.05, 0.95],
                              wspace=0.25, hspace=0.46)

    # =========================================================================
    # PANEL A (Top-Left): Same Individual, Different Crowd (A–F) — Focal Prob
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    _nc_axes(ax_a)
    tags = list("ABCDEF")
    xp = np.arange(6)
    specs = [
        ("rule_abm",     "Rule-Based ABM",    C_ABM,    "--", "^"),
        ("sft_only",     "SFT-Only",          C_SFT,    ":",  "s"),
        ("coact_nopeer", "CoAct (No-Peer)",   C_NOPEER, "-.", "d"),
        ("coact_full",   "CoAct Full",        C_FULL,   "-",  "o"),
        ("coact_mem",    "CoAct-Mem (GRU)",   C_MEM,    "-",  "D"),
    ]
    for k, lbl, col, ls, mk in specs:
        ys = np.array([af[k][t]["focal_coop_prob"] for t in tags])
        sds = np.array([af[k][t]["focal_coop_sd"] for t in tags])
        ax_a.fill_between(xp, ys - 0.35 * sds, ys + 0.35 * sds, color=col, alpha=0.09, lw=0)
        ax_a.plot(xp, ys, color=col, ls=ls, marker=mk, markersize=5.2,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.6, lw=1.7, label=lbl, zorder=4)
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(["A\n100/0/0", "B\n75/25/0", "C\n50/50/0", "D\n25/75/0", "E\n25/25/50", "F\n0/50/50"], fontsize=7.0)
    ax_a.set_ylim(0.39, 0.99)
    ax_a.set_ylabel("Focal Restraint Prob.")
    ax_a.set_title("Same Individual, Different Crowd (A–F)", fontsize=9.0, fontweight="bold", pad=7)
    ax_a.legend(loc="upper left", fontsize=6.4, frameon=False, handlelength=1.8, ncol=2, columnspacing=0.9)
    _panel_tag(ax_a, "A", x=-0.14, y=1.06)

    # =========================================================================
    # PANEL B (Bottom-Left): Group Return across A–F (highlights C=-4.69 vs +4.31)
    # =========================================================================
    ax_b = fig.add_subplot(outer[1, 0])
    _nc_axes(ax_b)
    ax_b.axhline(0.0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    for k, lbl, col, ls, mk in specs:
        rs = np.array([af[k][t]["group_return"] for t in tags])
        ax_b.plot(xp, rs, color=col, ls=ls, marker=mk, markersize=5.2,
                  markeredgecolor="#FFFFFF", markeredgewidth=0.6, lw=1.7, zorder=4)
    # Subtle callout box around C (50/50)
    ax_b.axvspan(1.78, 2.22, color="#F1F5F9", zorder=0)
    ax_b.annotate("SFT: −4.69", xy=(2, af["sft_only"]["C"]["group_return"]), xytext=(1.05, -7.8),
                  fontsize=6.3, color=C_SFT, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color=C_SFT, lw=0.7))
    ax_b.annotate("Mem: +4.31", xy=(2, af["coact_mem"]["C"]["group_return"]), xytext=(2.42, 6.2),
                  fontsize=6.3, color=C_MEM, fontweight="bold",
                  arrowprops=dict(arrowstyle="-", color=C_MEM, lw=0.7))
    ax_b.set_xticks(xp)
    ax_b.set_xticklabels(["A", "B", "C", "D", "E", "F"], fontsize=7.6)
    ax_b.set_xlabel("Crowd Composition (% Coop / Selfish / Conformist)")
    ax_b.set_ylabel("Group Return")
    ax_b.set_ylim(-10.5, 22.0)
    ax_b.set_title("Closed-Loop Group Return Across A–F", fontsize=9.0, fontweight="bold", pad=7)
    _panel_tag(ax_b, "B", x=-0.14, y=1.06)

    # =========================================================================
    # PANEL C (Top-Right, 3 small multiples): 2D Fidelity (JSD) vs. Return Space
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 1], wspace=0.28)
    order = ["rule_abm", "sft_only", "coact_nopeer", "coact_full", "coact_mem"]
    colors = [C_ABM, C_SFT, C_NOPEER, C_FULL, C_MEM]
    markers = ["^", "s", "d", "o", "D"]
    dom_titles = [("EvacCoop", C_FULL), ("CommonsShare", C_MEM), ("GridCoord", C_SFT)]

    for di, (dm, tcol) in enumerate(dom_titles):
        ax = fig.add_subplot(gs_c[0, di])
        _nc_axes(ax)
        # Background guide arrow direction: lower JSD (left) & higher return (up) = better
        for k, col, mk in zip(order, colors, markers):
            x_v = abm[k][dm]["action_jsd"]
            y_v = abm[k][dm]["mean_return"]
            ax.scatter(x_v, y_v, s=68 if k in ("coact_full", "coact_mem", "rule_abm") else 52,
                       color=col, marker=mk, edgecolors="#FFFFFF", linewidths=0.85, zorder=4)
        # Label key extremes cleanly with tiny offset
        ax.set_title(dm, fontsize=8.4, fontweight="bold", color=tcol, pad=6)
        ax.set_xlabel("Action JSD (↓)", fontsize=7.6)
        if di == 0:
            ax.set_ylabel("Mean Team Return (↑)", fontsize=8.0)
        # Give clean padding around scatter
        xs = [abm[k][dm]["action_jsd"] for k in order]
        ys = [abm[k][dm]["mean_return"] for k in order]
        ax.set_xlim(-0.025, max(xs) * 1.15)
        yr = max(ys) - min(ys)
        pad_y = max(0.22, yr * 0.25)
        ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
        if di == 0:
            _panel_tag(ax, "C", x=-0.34, y=1.06)

    # =========================================================================
    # PANEL D (Bottom-Right, 3 small multiples): Individual Heterogeneity per Domain
    #   (Visually exposes Rule-ABM's 0.0000 collapse in CommonsShare!)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1, 1], wspace=0.28)
    short_lbls = ["ABM", "SFT", "No-P", "Full", "Mem"]
    for di, (dm, tcol) in enumerate(dom_titles):
        ax = fig.add_subplot(gs_d[0, di])
        _nc_axes(ax)
        vals = [abm[k][dm]["heterogeneity_jsd"] for k in order]
        xp2 = np.arange(len(order))
        # Crisp lollipop stems + solid white-bordered dots (much cleaner than chunky bars!)
        for i, (v, col, mk) in enumerate(zip(vals, colors, markers)):
            ax.plot([i, i], [0, v], color=col, lw=1.6, zorder=2)
            ax.scatter(i, v, s=56, color=col, marker=mk, edgecolors="#FFFFFF", linewidths=0.75, zorder=4)
            if v == 0.0:
                ax.text(i, max(vals) * 0.14 if max(vals) > 0 else 0.003, "0.000\n(collapse)",
                        ha="center", va="bottom", fontsize=5.8, color=C_ABM, fontweight="bold")
        ax.set_xticks(xp2)
        ax.set_xticklabels(short_lbls, fontsize=6.6, rotation=0)
        ax.set_ylim(-max(vals) * 0.06, max(vals) * 1.24)
        ax.set_title(dm, fontsize=8.4, fontweight="bold", color=tcol, pad=6)
        if di == 0:
            ax.set_ylabel("Between-Agent JSD (↑)", fontsize=8.0)
            _panel_tag(ax, "D", x=-0.34, y=1.06)

    save_pub_figure(fig, out_dir / "fig_abm_and_same_agent_crowd")
    print(f"Generated NC-style fig_abm_and_same_agent_crowd (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_fig_abm_crowd_nc(ROOT / "results" / "coact_abm_memory_suite.json", ROOT / "figures")
