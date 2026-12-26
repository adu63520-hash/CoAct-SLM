"""Nature Communications–style Figure 6 (2x3 matrix):
  A: Lower Manhattan real OSM street network + coastal proxy + NOAA Sandy tide inset
  B: Street-level flood exposure — Heterogeneous Utility ABM (2,899 p·m)
  C: Street-level flood exposure — SFT-Only (277 p·m)
  D: Street-level flood exposure — CoAct-Mem Dynamic (159 p·m, -42.7% vs SFT, -74.2% vs Stochastic ABM)
  E: 5-seed overall evacuation completion (%)
  F: 5-seed vulnerable evacuation completion (%)

Times New Roman + STIX math, shared log colorbar, crisp 4-sided spines, zero clutter.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

C_UTIL = "#8C96A5"
C_STOC = "#D9534F"
C_SFT  = "#E69F00"
C_FULL = "#2A9D8F"
C_RST  = "#7D6E83"
C_MEM  = "#2B3F5C"
INK    = "#1A1A1A"


def _nc_axes(ax):
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#222222")
        ax.spines[sp].set_linewidth(0.75)
    ax.grid(False)
    ax.tick_params(direction="in", length=2.8, width=0.65, top=False, right=False, colors=INK)


def _tag(ax, let: str, x: float = -0.05, y: float = 1.04):
    ax.text(x, y, let, transform=ax.transAxes, fontsize=11.0, fontweight="bold",
            va="bottom", ha="left", color=INK)


def build_fig6_final(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.3)
    geom = json.load(open(ROOT / "results" / "sandy_gis_10k_results.json"))
    cred = json.load(open(ROOT / "results" / "sandy_credibility_5seed.json"))["summary"]
    heats = json.load(open(ROOT / "results" / "sandy_heatmaps_final.json"))

    lats = np.array(geom["node_lats"])
    lons = np.array(geom["node_lons"])
    edges = np.array(geom["edges_idx"])
    segs = np.stack([
        np.column_stack([lons[edges[:, 0]], lats[edges[:, 0]]]),
        np.column_stack([lons[edges[:, 1]], lats[edges[:, 1]]]),
    ], axis=1)
    slats = [s["lat"] for s in geom["shelters"]]
    slons = [s["lon"] for s in geom["shelters"]]
    surge = np.array(geom["surge_curve_m"])

    # Shared log scale across B, C, D
    norm = Normalize(vmin=0.0, vmax=3.2)
    cmap = plt.get_cmap("YlOrRd")

    fig = plt.figure(figsize=(11.4, 6.2))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.12, 0.88],
                           wspace=0.22, hspace=0.34)

    # Panel A: GIS Map + NOAA inset
    ax_a = fig.add_subplot(gs[0, 0])
    _nc_axes(ax_a)
    lc = LineCollection(segs, colors="#C7D0DB", linewidths=0.45, zorder=1)
    ax_a.add_collection(lc)
    ax_a.scatter(slons, slats, marker="^", s=58, color=C_FULL, edgecolors="#FFFFFF",
                 linewidths=0.75, zorder=4, label="OSM Destinations")
    ax_a.set_xlim(lons.min() - 0.001, lons.max() + 0.001)
    ax_a.set_ylim(lats.min() - 0.001, lats.max() + 0.001)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.set_title("Lower Manhattan OSM & Sandy Surge", fontsize=8.4, fontweight="bold", pad=6)
    ax_a.legend(loc="upper left", fontsize=6.1, frameon=False)
    # NOAA tide inset
    ins = ax_a.inset_axes([0.55, 0.07, 0.42, 0.28])
    t_h = np.linspace(0, 12, len(surge))
    ins.fill_between(t_h, 1.3, surge, color="#93B7BE", alpha=0.55)
    ins.plot(t_h, surge, color=C_MEM, lw=1.1)
    ins.set_title("NOAA 8518750", fontsize=5.8, pad=2, color=C_MEM, fontweight="bold")
    ins.set_xticks([0, 7, 12]); ins.set_xticklabels(["14h", "21h", "02h"], fontsize=5.2)
    ins.set_yticks([1.5, 4.3]); ins.set_yticklabels(["1.5", "4.3"], fontsize=5.2)
    ins.tick_params(length=1.5, pad=1)
    _tag(ax_a, "A", x=-0.04, y=1.04)

    # Panels B, C, D: Shared-scale flood exposure heatmaps
    h_specs = [
        ("hetero_utility_abm", "Hetero. Utility ABM", C_UTIL, "B"),
        ("sft_only",           "SFT-Only",            C_SFT,  "C"),
        ("coact_mem_dynamic",  "CoAct-Mem (Dynamic)", C_MEM,  "D"),
    ]
    axes_bcd = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0])]
    for ax, (key, title, tcol, let) in zip(axes_bcd, h_specs):
        _nc_axes(ax)
        ax.add_collection(LineCollection(segs, colors="#DDE3EA", linewidths=0.38, zorder=1))
        hv = np.log10(1.0 + np.array(heats[key]))
        nz = hv > 0.08
        ax.scatter(lons[nz], lats[nz], c=hv[nz], cmap=cmap, norm=norm, s=5.5, alpha=0.85,
                   edgecolors="none", zorder=3)
        ax.scatter(slons, slats, marker="^", s=38, color=C_FULL, edgecolors="#FFFFFF", linewidths=0.55, zorder=4)
        fm = cred[key]["flood_mean"]
        em = cred[key]["evac_mean"] * 100.0
        ax.text(0.03, 0.04, f"Flood: {fm:,.0f} p·m\nEvac: {em:.1f}%",
                transform=ax.transAxes, fontsize=6.2, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec="#CBD5E1", alpha=0.90, lw=0.6))
        ax.set_xlim(lons.min() - 0.001, lons.max() + 0.001)
        ax.set_ylim(lats.min() - 0.001, lats.max() + 0.001)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=8.5, fontweight="bold", color=tcol, pad=6)
        _tag(ax, let, x=-0.04, y=1.04)

    # Compact horizontal colorbar neatly below panel D
    cax = fig.add_axes([0.132, 0.055, 0.225, 0.018])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(r"$\log_{10}(1 + \mathrm{flood\ agent\text{-}steps})$", fontsize=6.4, labelpad=2)
    cb.ax.tick_params(labelsize=5.8, length=2.0)

    # Panels E & F: 5-seed Overall Evac % & Flood Exposure (p·m) — crisp NC lollipops!
    order_s = [
        ("hetero_utility_abm", "Util.\nABM", C_UTIL),
        ("stochastic_abm",     "Stoc.\nABM", C_STOC),
        ("sft_only",           "SFT\nOnly",  C_SFT),
        ("coact_full",         "CoAct\nFull", C_FULL),
        ("coact_mem_reset",    "Mem\nReset", C_RST),
        ("coact_mem_dynamic",  "Mem\nDyn.",  C_MEM),
    ]
    xs = np.arange(len(order_s))

    # Panel E: Flood Exposure (p·m, ↓) excluding Utility ABM outlier via clean annotation
    ax_e = fig.add_subplot(gs[1, 1])
    _nc_axes(ax_e)
    for i, (k, lbl, col) in enumerate(order_s):
        m = cred[k]["flood_mean"]
        s = cred[k]["flood_sd"]
        if k == "hetero_utility_abm":
            ax_e.text(i, 660, "2,899\n↑", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_UTIL)
            ax_e.plot([i, i], [0, 650], color=col, lw=1.4, ls=":", zorder=2)
        else:
            ax_e.plot([i, i], [0, m], color=col, lw=1.6, zorder=2)
            ax_e.errorbar(i, m, yerr=s, fmt="o", ms=6.2, color=col, ecolor=col,
                          elinewidth=1.0, capsize=2.0, mec="#FFFFFF", mew=0.7, zorder=4)
            ax_e.text(i, m + s + 18, f"{m:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=INK)
    ax_e.set_xticks(xs); ax_e.set_xticklabels([o[1] for o in order_s], fontsize=6.4)
    ax_e.set_ylim(0, 760)
    ax_e.set_ylabel("Flood Exposure (p·m, ↓)")
    ax_e.set_title("5-Seed Flood Exposure (↓)", fontsize=8.5, fontweight="bold", pad=6)
    _tag(ax_e, "E", x=-0.16, y=1.05)

    # Panel F: Vulnerable Evacuation Rate (%, ↑)
    ax_f = fig.add_subplot(gs[1, 2])
    _nc_axes(ax_f)
    for i, (k, lbl, col) in enumerate(order_s):
        m = cred[k]["vuln_mean"] * 100.0
        s = cred[k]["vuln_sd"] * 100.0
        if k == "hetero_utility_abm":
            ax_f.text(i, 95.35, "53.3%\n↓", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_UTIL)
        else:
            ax_f.errorbar(i, m, yerr=s, fmt="o", ms=6.4, color=col, ecolor=col,
                          elinewidth=1.0, capsize=2.0, mec="#FFFFFF", mew=0.7, zorder=4)
            ax_f.text(i, m + s + 0.16, f"{m:.1f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=INK)
    ax_f.set_xticks(xs); ax_f.set_xticklabels([o[1] for o in order_s], fontsize=6.4)
    ax_f.set_ylim(95.1, 99.6)
    ax_f.set_ylabel("Vulnerable Evacuated (%, ↑)")
    ax_f.set_title("5-Seed Vulnerable Completion (↑)", fontsize=8.5, fontweight="bold", pad=6)
    _tag(ax_f, "F", x=-0.16, y=1.05)

    save_pub_figure(fig, out_dir / "fig_sandy_gis_10k")
    print(f"Generated NC-style final Figure 6 (2x3 matrix) in {out_dir}")


if __name__ == "__main__":
    build_fig6_final(ROOT / "figures")
