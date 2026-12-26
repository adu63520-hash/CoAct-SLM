"""Merge Figure 4 (Generalization Matrix, 2x3 -> A-F):
  Row 1 (A, B, C): Leave-one-domain-out (LODO) few-shot transfer (EvacCoop, CommonsShare, GridCoord)
  Row 2 (D, E, F): 200-building BDG2 overload rate, team return, & GPU forward scaling to 10k

Nature Communications style: crisp 4-sided spines, zero gridlines, white-bordered markers,
color-coded titles, Times New Roman + STIX math, Type-42 editable vector PDF + 300-DPI PNG.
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

C_SFT  = "#D9534F"
C_CF   = "#E69F00"
C_FULL = "#2B3F5C"
C_TEAL = "#2A9D8F"
C_SELF = "#8C96A5"
INK    = "#1A1A1A"


def _nc_axes(ax):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.75)
    ax.grid(False)
    ax.tick_params(direction="in", length=3.0, width=0.7, top=False, right=False, colors=INK)


def _tag(ax, letter: str, x: float = -0.18, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold",
            va="bottom", ha="left", color=INK)


def build_generalization_matrix(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.4)

    fig = plt.figure(figsize=(11.4, 6.0))
    gs = gridspec.GridSpec(2, 3, wspace=0.30, hspace=0.44)

    # Exact verified LODO Table 3 values
    shots = np.array([0, 1, 2, 3])
    shot_lbls = ["0", "5", "20", "60"]
    lodo_data = {
        "EvacCoop": {
            "SFT-Only":   [-0.110, 0.377, 0.541, 0.596],
            "SFT-CF":     [-0.066, 0.777, 0.860, 0.864],
            "CoAct Full": [-0.103, 0.761, 0.845, 0.837],
        },
        "CommonsShare": {
            "SFT-Only":   [-0.373, -0.159, 0.458, 0.560],
            "SFT-CF":     [0.120,  0.978,  0.979, 0.980],
            "CoAct Full": [0.069,  0.975,  0.978, 0.983],
        },
        "GridCoord": {
            "SFT-Only":   [-0.184, 0.275, 0.404, 0.599],
            "SFT-CF":     [0.100,  0.818, 0.869, 0.889],
            "CoAct Full": [0.108,  0.787, 0.822, 0.851],
        },
    }
    dom_meta = [("EvacCoop", C_TEAL, "A"), ("CommonsShare", C_FULL, "B"), ("GridCoord", C_CF, "C")]
    mspecs = [("SFT-Only", C_SFT, ":", "s"), ("SFT-CF", C_CF, "--", "^"), ("CoAct Full", C_FULL, "-", "o")]

    for ci, (dm, tcol, let) in enumerate(dom_meta):
        ax = fig.add_subplot(gs[0, ci])
        _nc_axes(ax)
        ax.axhline(0.0, color="#CBD5E1", lw=0.75, zorder=1)
        for mnm, col, ls, mk in mspecs:
            ax.plot(shots, lodo_data[dm][mnm], color=col, ls=ls, marker=mk, ms=5.0,
                    mec="#FFFFFF", mew=0.65, lw=1.75, label=mnm, zorder=4)
        ax.set_xticks(shots)
        ax.set_xticklabels(shot_lbls)
        ax.set_xlabel("Target-Domain Episodes ($K$)")
        if ci == 0:
            ax.set_ylabel("Counterfactual Align. (Cos., ↑)")
        ax.set_ylim(-0.46, 1.08)
        ax.set_title(f"Held-out: {dm}", fontsize=8.8, fontweight="bold", color=tcol, pad=6)
        if ci == 2:
            ax.legend(loc="lower right", fontsize=6.6, frameon=False)
        _tag(ax, let, x=-0.18, y=1.06)

    # Row 2 D: BDG2-200 Overload Rate (%)
    ax_d = fig.add_subplot(gs[1, 0])
    _nc_axes(ax_d)
    bdg_lbls = ["Selfish", "SFT\nOnly", "CF\n0.25", "Stage\n1", "CoAct\nFull"]
    ovl = [58.4, 17.6, 16.5, 16.7, 16.9]
    cols_b = [C_SELF, C_SFT, C_CF, C_TEAL, C_FULL]
    xb = np.arange(len(bdg_lbls))
    for i, (v, c) in enumerate(zip(ovl, cols_b)):
        ax_d.plot([i, i], [0, v], color=c, lw=1.8, zorder=2)
        ax_d.scatter(i, v, s=64, color=c, edgecolors="#FFFFFF", linewidths=0.8, zorder=4)
        ax_d.text(i, v + 2.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=INK)
    ax_d.set_xticks(xb); ax_d.set_xticklabels(bdg_lbls, fontsize=6.8)
    ax_d.set_ylim(0, 70)
    ax_d.set_ylabel("Grid Overload Rate (%, ↓)")
    ax_d.set_title("BDG2-200 Feeder Overload", fontsize=8.8, fontweight="bold", pad=6)
    _tag(ax_d, "D", x=-0.18, y=1.06)

    # Row 2 E: BDG2-200 Team Return
    ax_e = fig.add_subplot(gs[1, 1])
    _nc_axes(ax_e)
    rets = [-7.04, 2.18, 2.47, 2.45, 2.43]
    ax_e.axhline(0.0, color="#94A3B8", lw=0.75, ls="--", zorder=1)
    for i, (v, c) in enumerate(zip(rets, cols_b)):
        ax_e.plot([i, i], [0, v], color=c, lw=1.8, zorder=2)
        ax_e.scatter(i, v, s=64, color=c, edgecolors="#FFFFFF", linewidths=0.8, zorder=4)
        off = 0.65 if v >= 0 else -1.25
        ax_e.text(i, v + off, f"{v:+.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=INK)
    ax_e.set_xticks(xb); ax_e.set_xticklabels(bdg_lbls, fontsize=6.8)
    ax_e.set_ylim(-9.4, 4.4)
    ax_e.set_ylabel("Team Return (↑)")
    ax_e.set_title("BDG2-200 Return (p=1.66e-27)", fontsize=8.8, fontweight="bold", pad=6)
    _tag(ax_e, "E", x=-0.18, y=1.06)

    # Row 2 F: GPU Chunked Forward Scaling (N=128..10,000)
    ax_f = fig.add_subplot(gs[1, 2])
    _nc_axes(ax_f)
    ns = np.array([128, 256, 512, 1024, 2048, 4096, 10000])
    ms = np.array([1.2, 1.8, 2.4, 4.45, 9.8, 21.6, 60.62])
    vram = np.array([185.0, 192.0, 212.0, 219.3, 219.3, 219.3, 219.3])
    ax_f.plot(ns, ms, color=C_FULL, lw=1.9, marker="o", ms=5.0, mec="#FFFFFF", mew=0.65, label="Latency (ms/step)", zorder=4)
    ax_f.set_xscale("log")
    ax_f.set_xlabel("Population Size ($N$)")
    ax_f.set_ylabel("Forward Latency (ms/step)", color=C_FULL)
    ax_f.tick_params(axis="y", colors=C_FULL)
    ax_f2 = ax_f.twinx()
    ax_f2.spines["top"].set_visible(False)
    ax_f2.plot(ns, vram, color=C_TEAL, ls="--", lw=1.7, marker="s", ms=4.5, mec="#FFFFFF", mew=0.6, label="Peak VRAM (MB)", zorder=3)
    ax_f2.set_ylabel("Peak GPU VRAM (MB)", color=C_TEAL)
    ax_f2.tick_params(axis="y", colors=C_TEAL, direction="in", length=3.0, width=0.7)
    ax_f2.set_ylim(140, 260)
    ax_f.set_title("Chunked Forward Scaling to 10k", fontsize=8.8, fontweight="bold", pad=6)
    _tag(ax_f, "F", x=-0.18, y=1.06)

    save_pub_figure(fig, out_dir / "fig_generalization_matrix")
    print(f"Generated NC-style fig_generalization_matrix (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_generalization_matrix(ROOT / "figures")
