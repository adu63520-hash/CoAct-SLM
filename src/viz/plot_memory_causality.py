"""Nature Communications–style composite figure:
(A) 'Same present, different past' causal memory intervention (5 seeds)
    with mirror-symmetry cross + color-coded inline labels (no heavy legend box)
(B) Hurricane Sandy 10k evacuation — 2D Exposure vs. Vulnerable Evacuation (%)
    across dt=20 min (solid) and dt=10 min (hollow) showing CoAct-Mem Pareto lead!
(C) Corridor-sync vs. staggered flow timelines across Rule-ABMs & Neural models

Times New Roman + STIX math, crisp 4-sided spines, zero gridlines, white-bordered dots.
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

C_ABM  = "#D9534F"
C_SFT  = "#E69F00"
C_FULL = "#2A9D8F"
C_MEM  = "#2B3F5C"
C_SWP  = "#C0392B"
C_RST  = "#8C96A5"
INK    = "#1A1A1A"


def _nc_axes(ax):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.75)
    ax.grid(False)
    ax.tick_params(direction="in", length=3.0, width=0.7, top=False, right=False, colors=INK)


def _panel_tag(ax, letter: str, x: float = -0.16, y: float = 1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold",
            va="bottom", ha="left", color=INK)


def build_fig_memory_sandy_nc(mem_path: Path, sandy_path: Path, out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.6)
    md = json.load(open(mem_path))["same_present_different_past"]["results"]
    sd = json.load(open(sandy_path))

    fig = plt.figure(figsize=(11.4, 3.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.14, 1.00, 1.06], wspace=0.30)

    # =========================================================================
    # PANEL A: Same Present, Different Past (5 seeds) — causal mirror flip
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    _nc_axes(ax_a)
    regimes = ["all_coop", "defect_then_coop", "coop_then_defect", "all_defect"]
    rlbls = ["10C", "5D→5C", "5C→5D", "10D"]
    xp = np.arange(4)

    base = np.array([md["coact_mem_reset"][r]["mean"] for r in regimes])
    y_intact = np.array([md["coact_mem_intact"][r]["mean"] for r in regimes]) - base
    y_swap   = np.array([md["coact_mem_swapped"][r]["mean"] for r in regimes]) - base
    y_zero   = np.zeros(4)

    ax_a.axhline(0.0, color="#CBD5E1", lw=0.8, zorder=1)
    ax_a.plot(xp, y_intact, color=C_MEM, lw=1.9, marker="o", ms=5.8, mec="#FFFFFF", mew=0.7,
              label="CoAct-Mem (intact, Δ=0.018)", zorder=4)
    ax_a.plot(xp, y_swap, color=C_SWP, lw=1.7, ls=":", marker="D", ms=5.2, mec="#FFFFFF", mew=0.7,
              label="CoAct-Mem (swapped, flip)", zorder=4)
    ax_a.plot(xp, y_zero, color=C_RST, lw=1.4, ls="--", marker="s", ms=4.5, mec="#FFFFFF", mew=0.6,
              label="Reset h=0 / Stateless (Δ=0.000)", zorder=3)

    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(rlbls, fontsize=8.0)
    ax_a.set_xlabel("Prior 10-Step History Regime")
    ax_a.set_ylabel("Memory Shift vs. Reset (Δ Restraint)")
    ax_a.set_ylim(-0.018, 0.022)
    ax_a.set_title("Same Present, Different Past (n=5)", fontsize=9.0, fontweight="bold", pad=7)
    ax_a.legend(loc="upper center", fontsize=6.5, frameon=False, handlelength=1.8)
    _panel_tag(ax_a, "A", x=-0.20, y=1.06)

    # =========================================================================
    # PANEL B: 2D Safety Frontier (Flood Exposure vs Vulnerable Evac %)
    #   Solid = Δt=20 min (36 steps) | Hollow = Δt=10 min (72 steps)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    _nc_axes(ax_b)
    models = [("sft_only", "SFT-Only", C_SFT, "s"),
              ("coact_full", "CoAct Full", C_FULL, "o"),
              ("coact_mem", "CoAct-Mem", C_MEM, "D")]
    for k, lbl, col, mk in models:
        x20 = sd["dt_20min_36steps"][k]["total_flood_person_m"]
        y20 = sd["dt_20min_36steps"][k]["vuln_evac_rate"] * 100.0
        x10 = sd["dt_10min_72steps"][k]["total_flood_person_m"]
        y10 = sd["dt_10min_72steps"][k]["vuln_evac_rate"] * 100.0
        ax_b.plot([x20, x10], [y20, y10], color=col, lw=1.1, ls=":", alpha=0.8, zorder=2)
        ax_b.scatter(x20, y20, s=78, color=col, marker=mk, edgecolors="#FFFFFF", linewidths=0.85,
                     label=f"{lbl} (20 min)", zorder=4)
        ax_b.scatter(x10, y10, s=64, facecolors="#FFFFFF", edgecolors=col, marker=mk, linewidths=1.35, zorder=4)

    ax_b.text(28, 98.25, "CoAct-Mem\n(10 min: 32.0 p·m)", fontsize=6.0, color=C_MEM, fontweight="bold", ha="left", va="bottom")
    ax_b.set_xlim(10, 290)
    ax_b.set_ylim(93.0, 99.6)
    ax_b.set_xlabel("Flood Exposure (person-m, ↓)")
    ax_b.set_ylabel("Vulnerable Evacuated (%, ↑)")
    ax_b.set_title("Sandy 10k Safety Frontier", fontsize=9.0, fontweight="bold", pad=7)
    ax_b.legend(loc="lower left", fontsize=6.5, frameon=False)
    _panel_tag(ax_b, "B", x=-0.18, y=1.06)

    # =========================================================================
    # PANEL C: Evacuation Trajectories (Rule-ABMs lock up vs Neural stagger)
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    _nc_axes(ax_c)
    hrs = np.linspace(0, 12, 36)
    tspecs = [
        ("shortest_path",        "Shortest Path",   "#A0A8B3", ":",  1.3),
        ("hazard_aware_abm",     "Hazard ABM",      C_ABM,     "--", 1.5),
        ("congestion_aware_abm", "Congestion ABM",  "#7D6E83", "-.", 1.4),
        ("sft_only",             "SFT-Only",        C_SFT,     "-",  1.6),
        ("coact_full",           "CoAct Full",      C_FULL,    "-",  1.7),
        ("coact_mem",            "CoAct-Mem",       C_MEM,     "-",  2.0),
    ]
    for k, lbl, col, ls, lw in tspecs:
        y = np.array(sd["dt_20min_36steps"][k]["evac_timeline"]) * 100.0
        ax_c.plot(hrs, y, color=col, ls=ls, lw=lw, label=lbl, zorder=4 if k == "coact_mem" else 3)

    ax_c.set_xlim(0, 12)
    ax_c.set_ylim(0, 106)
    ax_c.set_xlabel("Elapsed Hours (14:00 Oct 29 – 02:00 Oct 30)")
    ax_c.set_ylabel("Evacuated Population (%)")
    ax_c.set_title("Rule-ABM Lockup vs. Neural Flow", fontsize=9.0, fontweight="bold", pad=7)
    ax_c.legend(loc="upper left", fontsize=6.2, frameon=False, handlelength=1.8)
    _panel_tag(ax_c, "C", x=-0.18, y=1.06)

    save_pub_figure(fig, out_dir / "fig_memory_causality_sandy")
    print(f"Generated NC-style fig_memory_causality_sandy (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_fig_memory_sandy_nc(
        ROOT / "results" / "coact_memory_causality_5seed.json",
        ROOT / "results" / "sandy_gis_10k_abm_mem.json",
        ROOT / "figures",
    )
