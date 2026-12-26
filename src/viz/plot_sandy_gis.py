"""Render Nature Communications Grand Finale GIS Figure:
Hurricane Sandy (29 Oct 2012) Lower Manhattan 10,000-Agent Evacuation Simulation.

4 panels on real OpenStreetMap street network + real NOAA tide gauge:
  a: Real Lower Manhattan GIS map, surge zone, 4 named inland shelters + NOAA tide inset
  b: SFT-Only (N = 10,000) street-level flood-exposure & congestion heatmap
  c: CoAct Full (N = 10,000) street-level flood-exposure & congestion heatmap (same scale)
  d: Real-time Evacuation Completion (%) & Flood-Exposed Fraction aligned to 21:00 Sandy peak
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

NAVY  = "#2B3F5C"
TEAL  = "#4D8B86"
RED   = "#B36455"
INK   = "#1F2937"
MUT   = "#556070"


def _tag(ax, letter: str, x: float = -0.06, y: float = 1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color=INK)


def build_sandy_gis_fig(res_path: Path, out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.0, dpi=300)
    data = json.load(open(res_path))

    lats = np.array(data["node_lats"])
    lons = np.array(data["node_lons"])
    elev = np.array(data["node_elev_m"])
    edges = np.array(data["edges_idx"], dtype=np.int64)
    segs = np.stack([
        np.column_stack([lons[edges[:, 0]], lats[edges[:, 0]]]),
        np.column_stack([lons[edges[:, 1]], lats[edges[:, 1]]]),
    ], axis=1)

    shelters = data["shelters"]
    slons = [s["lon"] for s in shelters]
    slats = [s["lat"] for s in shelters]

    # Soft muted Morandi heatmap colormap (pale slate -> warm sand -> dusty terracotta)
    cmap_flood = LinearSegmentedColormap.from_list("morandi_heat", ["#E6ECF0", "#C49363", "#B36455", "#6E2C23"])
    cmap_elev = LinearSegmentedColormap.from_list("surge_zone", ["#8FAFC4", "#D6E3EB", "#ECEFF2"])

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), gridspec_kw={"hspace": 0.24, "wspace": 0.16})
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    lon_min, lon_max = lons.min() - 0.001, lons.max() + 0.001
    lat_min, lat_max = lats.min() - 0.0008, lats.max() + 0.0012

    def _base_map(ax, lc_col="#D2D9E0", lw=0.45):
        ax.set_facecolor("#FAFBFD")
        ax.add_collection(LineCollection(segs, colors=lc_col, linewidths=lw, zorder=1))
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_aspect(1.0 / np.cos(np.radians(40.71)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#CBD5E1"); sp.set_linewidth(0.75)

    # --- Panel a: Real Lower Manhattan GIS + Flood Zone + Shelters + NOAA inset ---
    _base_map(ax_a, lc_col="#C6CFD8", lw=0.45)
    sc_z = ax_a.scatter(lons, lats, c=elev, cmap=cmap_elev, vmin=1.8, vmax=5.6, s=2.2, alpha=0.85, zorder=2)
    ax_a.scatter(slons, slats, marker="^", s=72, color=TEAL, edgecolor="#FFFFFF", linewidth=0.9, zorder=5, label="OSM Simulation Destinations")
    ax_a.text(lon_min + 0.002, lat_min + 0.0018, "Battery Park\n(NOAA 8518750)", fontsize=6.6, color=NAVY, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.9, lw=0.5))
    ax_a.set_title("Lower Manhattan GIS & Sandy Surge Zone (29 Oct 2012)", pad=6)
    ax_a.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _tag(ax_a, "a")

    # Inset: Real observed NOAA Battery Park tide gauge
    ins = ax_a.inset_axes([0.59, 0.07, 0.38, 0.30])
    surge = np.array(data["surge_curve_m"])
    hrs = np.linspace(14, 26, len(surge))
    ins.fill_between(hrs, 1.3, surge, color=NAVY, alpha=0.18)
    ins.plot(hrs, surge, color=NAVY, lw=1.4)
    ins.axvline(21.0, color=RED, ls="--", lw=0.9)
    ins.set_title("NOAA 8518750 (m MLLW)", fontsize=6.5, pad=2, color=INK)
    ins.set_xticks([14, 21, 26]); ins.set_xticklabels(["14h", "21h", "02h"], fontsize=5.8)
    ins.set_yticks([1.5, 4.3]); ins.tick_params(axis="y", labelsize=5.8)
    ins.set_facecolor("#FFFFFF")
    ins.grid(False)

    # --- Panel b & c: SFT-Only vs CoAct Full Flood Exposure Heatmaps (shared color scale!) ---
    h_sft = np.log1p(np.array(data["models"]["sft_transformer"]["node_flood_exposure"]))
    h_coa = np.log1p(np.array(data["models"]["coact_full"]["node_flood_exposure"]))
    vmax = float(max(h_sft.max(), h_coa.max()))

    for ax, h, title, let, stats in [
        (ax_b, h_sft, r"$\mathbf{SFT\text{-}Only}$ ($N = 10{,}000$)", "b", data["models"]["sft_transformer"]),
        (ax_c, h_coa, r"$\mathbf{CoAct\ Full}$ ($N = 10{,}000$)", "c", data["models"]["coact_full"]),
    ]:
        _base_map(ax, lc_col="#D8DFE6", lw=0.40)
        act = h > 0.05
        sc = ax.scatter(lons[act], lats[act], c=h[act], cmap=cmap_flood, vmin=0, vmax=vmax, s=9.5, alpha=0.88, zorder=3)
        ax.scatter(slons, slats, marker="^", s=58, color=TEAL, edgecolor="#FFFFFF", linewidth=0.8, zorder=5)
        ax.set_title(title, pad=6)
        ax.text(0.03, 0.05, f"Evacuated: {stats['evac_rate_final']*100:.1f}%\nFlood exp.: {stats['total_flood_person_m']:.0f} p·m\nPeak load: {stats['peak_corridor_load']:.2f}",
                transform=ax.transAxes, fontsize=6.9, color=INK, va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92, lw=0.5))
        _tag(ax, let)
    cb_ax = fig.add_axes([0.56, 0.505, 0.30, 0.014])
    cb = fig.colorbar(sc, cax=cb_ax, orientation="horizontal")
    cb.set_label("Log(1 + flood-exposed agent-steps)", fontsize=6.8, color=INK, labelpad=2)
    cb.ax.tick_params(labelsize=6.2, pad=1)

    # --- Panel d: Real-time Evacuation Completion & Flood Exposure Timeline ---
    t_hrs = np.linspace(14, 26, len(surge))
    m_sft = data["models"]["sft_transformer"]
    m_st1 = data["models"]["coact_stage1"]
    m_coa = data["models"]["coact_full"]

    ax_d.axvspan(19.5, 22.5, color=RED, alpha=0.08, label="Peak surge window")
    ax_d.plot(t_hrs, np.array(m_sft["evac_timeline"]) * 100.0, ls="--", lw=1.8, color=RED, label="SFT-Only evac. (%)")
    ax_d.plot(t_hrs, np.array(m_st1["evac_timeline"]) * 100.0, ls="-.", lw=1.8, color=TEAL, label="CoAct Stage 1 evac. (%)")
    ax_d.plot(t_hrs, np.array(m_coa["evac_timeline"]) * 100.0, ls="-",  lw=2.2, color=NAVY, label="CoAct Full evac. (%)")
    ax_d.axvline(21.0, color=RED, ls=":", lw=1.0)
    ax_d.text(21.0, 12, "Peak\n4.26 m", ha="center", va="bottom", fontsize=6.8, color=RED)

    # Clean zoomed inset around peak surge (19:30–23:30)
    zin = ax_d.inset_axes([0.53, 0.24, 0.43, 0.38])
    zin.plot(t_hrs, np.array(m_sft["evac_timeline"]) * 100.0, ls="--", lw=1.6, color=RED)
    zin.plot(t_hrs, np.array(m_st1["evac_timeline"]) * 100.0, ls="-.", lw=1.6, color=TEAL)
    zin.plot(t_hrs, np.array(m_coa["evac_timeline"]) * 100.0, ls="-",  lw=2.0, color=NAVY)
    zin.axvline(21.0, color=RED, ls=":", lw=0.8)
    zin.set_xlim(19.5, 23.5); zin.set_ylim(78, 100)
    zin.set_xticks([20, 21, 22, 23]); zin.set_xticklabels(["20h", "21h", "22h", "23h"], fontsize=5.8)
    zin.set_yticks([80, 90, 100]); zin.tick_params(axis="y", labelsize=5.8)
    zin.set_title("Peak surge zoom", fontsize=6.4, pad=2, color=INK)
    zin.set_facecolor("#FFFFFF"); zin.grid(alpha=0.2)

    ax_d.set_xlabel("Hurricane Sandy Timeline (29–30 Oct 2012, Local Time)")
    ax_d.set_ylabel("Evacuation Completed (%)")
    ax_d.set_xticks([14, 16, 18, 20, 22, 24, 26])
    ax_d.set_xticklabels(["14:00", "16:00", "18:00", "20:00", "22:00", "00:00", "02:00"])
    ax_d.set_ylim(0, 105)
    ax_d.set_title("Real-Time 10,000-Agent Evacuation Dynamics", pad=6)
    ax_d.legend(loc="upper left", fontsize=7.2, frameon=False)
    _tag(ax_d, "d")

    save_pub_figure(fig, out_dir / "fig_sandy_gis_10k")
    print(f"Generated fig_sandy_gis_10k (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_sandy_gis_fig(ROOT / "results" / "sandy_gis_10k_results.json", ROOT / "figures")
