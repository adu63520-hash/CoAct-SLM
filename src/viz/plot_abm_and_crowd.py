"""Render Figure: Traditional Rule-ABM Comparison, Behavioral Realism & Same-Agent-Different-Crowd (A–F).

Low-saturation Morandi palette, pure Times New Roman + STIX math,
Type-42 editable vector PDF + 300-DPI PNG.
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

C_MEM    = "#2B3F5C"
C_FULL   = "#4D8B86"
C_NOPEER = "#7D6E83"
C_SFT    = "#B36455"
C_ABM    = "#A67C52"
INK      = "#1F2937"


def _tag(ax, letter: str, x: float = -0.15, y: float = 1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color=INK)


def build_fig_abm_crowd(res_path: Path, out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.1)
    d = json.load(open(res_path))
    abm = d["abm_comparison"]
    af = d["same_agent_diff_crowd_AF"]["models"]
    doms = ["EvacCoop", "CommonsShare", "GridCoord"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.65), gridspec_kw={"width_ratios": [1.32, 0.96, 0.96], "wspace": 0.32})

    # (a) Same Individual, Different Crowd (A–F)
    tags = list("ABCDEF")
    xp = np.arange(6)
    specs = [
        ("rule_abm",     "Rule-Based ABM",    C_ABM,    "--", "^"),
        ("sft_only",     "SFT-Only (Indep.)", C_SFT,    ":",  "s"),
        ("coact_nopeer", "CoAct (No-Peer)",   C_NOPEER, "-.", "d"),
        ("coact_full",   "CoAct (Full)",      C_FULL,   "-",  "o"),
        ("coact_mem",    "CoAct-Mem (GRU)",   C_MEM,    "-",  "D"),
    ]
    for k, lbl, col, ls, mk in specs:
        ys = [af[k][t]["focal_coop_prob"] for t in tags]
        ax1.plot(xp, ys, color=col, ls=ls, marker=mk, markersize=4.8, lw=1.9, label=lbl, zorder=3)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(["A\n100/0/0", "B\n75/25/0", "C\n50/50/0", "D\n25/75/0", "E\n25/25/50", "F\n0/50/50"], fontsize=7.0)
    ax1.set_xlabel("Crowd Composition (% Coop / Selfish / Herd)")
    ax1.set_ylabel("Focal Agent Coop. Probability")
    ax1.set_title("Same Individual, Different Crowd (A–F)", pad=8)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=False)
    _tag(ax1, "a", x=-0.14, y=1.05)

    # (b) Action Distribution JSD vs Reference (↓ realism)
    order = ["rule_abm", "sft_only", "coact_nopeer", "coact_full", "coact_mem"]
    lbls = ["Rule\nABM", "SFT\nOnly", "CoAct\nNo-Peer", "CoAct\nFull", "CoAct\nMem"]
    cols = [C_ABM, C_SFT, C_NOPEER, C_FULL, C_MEM]
    x = np.arange(5)
    jsds = [float(np.mean([abm[k][dm]["action_jsd"] for dm in doms])) for k in order]
    ax2.bar(x, jsds, width=0.60, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, v in enumerate(jsds):
        ax2.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=7.4)
    ax2.set_ylim(0, max(jsds) * 1.25)
    ax2.set_ylabel("Mean Action Distribution JSD (↓)")
    ax2.set_title("Behavioral Realism (3 Domains)", pad=8)
    _tag(ax2, "b", x=-0.17, y=1.05)

    # (c) Individual Heterogeneity (between-agent pairwise JSD ↑)
    hets = [float(np.mean([abm[k][dm]["heterogeneity_jsd"] for dm in doms])) for k in order]
    ax3.bar(x, hets, width=0.60, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, v in enumerate(hets):
        ax3.text(i, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(lbls, fontsize=7.4)
    ax3.set_ylim(0, max(hets) * 1.26)
    ax3.set_ylabel("Between-Agent JSD (↑)")
    ax3.set_title("Individual Heterogeneity", pad=8)
    _tag(ax3, "c", x=-0.17, y=1.05)

    save_pub_figure(fig, out_dir / "fig_abm_and_same_agent_crowd")
    print(f"Generated fig_abm_and_same_agent_crowd (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_fig_abm_crowd(ROOT / "results" / "coact_abm_memory_suite.json", ROOT / "figures")
