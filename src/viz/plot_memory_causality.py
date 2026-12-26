"""Render pure-vector figure:
(a) 'Same present, different past' causal memory intervention (5 seeds)
    showing intact memory (Δ=0.018), reset h=0 (Δ=0.000), and swapped mirror flip.
(b) Lower Manhattan 10,000-agent Hurricane Sandy flood exposure across neural models
    at dt=20 min (36 steps) and dt=10 min (72 steps) sensitivity check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

NAVY  = "#2B3F5C"
TEAL  = "#4D8B86"
SLATE = "#7D6E83"
CORAL = "#B36455"
OCHRE = "#A67C52"
INK   = "#1F2937"


def _tag(ax, letter: str, x: float = -0.14, y: float = 1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold",
            va="bottom", ha="left", color=INK)


def build_fig_memory_sandy(mem_path: Path, sandy_path: Path, out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.0)
    md = json.load(open(mem_path))["same_present_different_past"]["results"]
    sd = json.load(open(sandy_path))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 3.75),
        gridspec_kw={"width_ratios": [1.18, 0.96], "wspace": 0.30},
    )

    # (a) Same present, different past — paired shift vs reset h=0 (5 seeds)
    regimes = ["all_coop", "defect_then_coop", "coop_then_defect", "all_defect"]
    rlbls = ["All Coop\n(10C)", "Defect → Coop\n(5D→5C)", "Coop → Defect\n(5C→5D)", "All Defect\n(10D)"]
    xp = np.arange(len(regimes))

    # Plot clean mean lines anchored at reset h=0 baseline so causal symmetry shines clearly
    base_mem = np.array([md["coact_mem_reset"][r]["mean"] for r in regimes])
    y_intact = np.array([md["coact_mem_intact"][r]["mean"] for r in regimes]) - base_mem
    y_reset  = np.zeros(len(regimes))
    y_swap   = np.array([md["coact_mem_swapped"][r]["mean"] for r in regimes]) - base_mem
    y_stateless = np.zeros(len(regimes))  # CoAct Full Δ=0.000

    ax1.axhline(0.0, color="#CBD5E1", lw=1.0, zorder=1)
    ax1.plot(xp, y_intact,    color=NAVY,  ls="-",  marker="o", markersize=5.4, lw=2.0, label="CoAct-Mem (intact, Δ=0.018)", zorder=4)
    ax1.plot(xp, y_swap,      color=CORAL, ls=":",  marker="D", markersize=5.0, lw=1.9, label="CoAct-Mem (swapped, flip)", zorder=4)
    ax1.plot(xp, y_reset,     color=OCHRE, ls="--", marker="s", markersize=4.6, lw=1.5, label="CoAct-Mem (reset h=0, Δ=0.000)", zorder=3)
    ax1.plot(xp, y_stateless, color=TEAL,  ls="-.", marker="^", markersize=4.2, lw=1.2, alpha=0.8, label="CoAct Full / SFT-Only (stateless)", zorder=2)

    ax1.set_xticks(xp)
    ax1.set_xticklabels(rlbls, fontsize=7.6)
    ax1.set_ylabel("Memory Shift vs. Reset (Δ Restraint Prob.)")
    ax1.set_ylim(-0.018, 0.022)
    ax1.set_title("Same Present, Different Past (5 Seeds)", pad=8)
    ax1.legend(loc="upper center", fontsize=6.6, frameon=False, ncol=2, columnspacing=1.0)
    _tag(ax1, "a", x=-0.15, y=1.05)

    # (b) Hurricane Sandy 10k flood exposure (neural head-to-head + dt sensitivity)
    models = ["sft_only", "coact_full", "coact_mem"]
    mlbls = ["SFT-Only", "CoAct Full", "CoAct-Mem\n(GRU)"]
    x = np.arange(len(models))
    w = 0.34
    y20 = [sd["dt_20min_36steps"][m]["total_flood_person_m"] for m in models]
    y10 = [sd["dt_10min_72steps"][m]["total_flood_person_m"] for m in models]

    b1 = ax2.bar(x - w / 2, y20, width=w, color=NAVY, edgecolor="#FFFFFF", lw=0.6,
                 label=r"$\Delta t = 20$ min (36 steps)", zorder=3)
    b2 = ax2.bar(x + w / 2, y10, width=w, color=TEAL, edgecolor="#FFFFFF", lw=0.6,
                 label=r"$\Delta t = 10$ min (72 steps)", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 5.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(mlbls, fontsize=7.9)
    ax2.set_ylim(0, max(y20) * 1.24)
    ax2.set_ylabel("Cumulative Flood Exposure (person-m, ↓)")
    ax2.set_title("Hurricane Sandy 10k Exposure & Step Check", pad=8)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=False)
    _tag(ax2, "b", x=-0.16, y=1.05)

    save_pub_figure(fig, out_dir / "fig_memory_causality_sandy")
    print(f"Generated fig_memory_causality_sandy (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_fig_memory_sandy(
        ROOT / "results" / "coact_memory_causality_5seed.json",
        ROOT / "results" / "sandy_gis_10k_abm_mem.json",
        ROOT / "figures",
    )
