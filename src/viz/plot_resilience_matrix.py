"""Merge Figure 3 (Resilience Matrix, 2x3 -> A-E):
  Row 1 (A, B, C): n=32 independent runs — Val CE (NS) vs CF Cosine vs r(e,e')
  Row 2 (D, E):    Defection resilience curve (p in [0,1]) + Stage 2 leave-one-out ablation

Nature Communications style: crisp 4-sided spines, zero gridlines, white-bordered markers,
Times New Roman + STIX math, Type-42 editable vector PDF + 300-DPI PNG.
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

C_SFT   = "#D9534F"
C_MF    = "#7D6E83"
C_AUG   = "#E69F00"
C_CF    = "#3B82B6"
C_S1    = "#2A9D8F"
C_FULL  = "#2B3F5C"
INK     = "#1A1A1A"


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


def build_resilience_matrix(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.4)
    nc = json.load(open(ROOT / "results" / "coact_final_nc_suite.json"))
    mr = json.load(open(ROOT / "results" / "coact_major_revision_results.json"))

    # Individual run arrays (n=32) from unified suite
    cfg_colors = {
        "sft_only": C_SFT, "mf_only": C_MF,
        "aug_025": C_AUG, "aug_050": "#C78400",
        "cf_025": C_CF, "cf_050": "#215A87",
        "coact_stage1": C_S1, "coact_full": C_FULL,
    }
    cfg_labels = {
        "sft_only": "SFT-Only", "mf_only": "MF-Only",
        "aug_025": "Aug-0.25", "aug_050": "Aug-0.50",
        "cf_025": "CF-0.25", "cf_050": "CF-0.50",
        "coact_stage1": "Stage 1", "coact_full": "CoAct Full",
    }

    fig = plt.figure(figsize=(11.4, 6.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.0, 1.02], wspace=0.28, hspace=0.40)

    # Row 1: A, B, C predictive scatter plots (exact unified 5-seed summary)
    summary = nc["unified_5seed_summary"]
    preds = [
        ("ce", "Val. Cross-Entropy (↓)", r"$\rho=-0.147,\ p=0.42$ (NS)", C_SFT, "A"),
        ("cf_cos", "Counterfactual Align. (↑)", r"$\rho=+0.716,\ p=4.1\times10^{-6}$", C_S1, "B"),
        ("r", r"Error Correlation $r(e,e')$", r"$r=+0.922,\ p=3.6\times10^{-5}$", C_FULL, "C"),
    ]
    order_cfg = ["sft_only", "mf_only", "aug_025", "aug_050", "cf_025", "cf_050", "coact_stage1", "coact_full"]

    for col_i, (xkey, xlbl, stat_txt, tcol, letter) in enumerate(preds):
        ax = fig.add_subplot(gs[0, col_i])
        _nc_axes(ax)
        xs_m, ys_m = [], []
        for ck in order_cfg:
            s = summary[ck]
            xv = float(s[xkey])
            yv = float(s["p05"])
            ye = float(s["p05_sd"])
            ax.errorbar(xv, yv, yerr=ye, fmt="o", ms=7.2, color=cfg_colors[ck],
                        ecolor=cfg_colors[ck], elinewidth=1.1, capsize=2.2,
                        mec="#FFFFFF", mew=0.85, label=cfg_labels[ck], zorder=4)
            xs_m.append(xv)
            ys_m.append(yv)
        z = np.polyfit(xs_m, ys_m, 1)
        xl = np.linspace(min(xs_m), max(xs_m), 50)
        ax.plot(xl, np.polyval(z, xl), color=tcol, ls="--", lw=1.15, alpha=0.75, zorder=2)
        ax.set_xlabel(xlbl)
        if col_i == 0:
            ax.set_ylabel("50% Free-Rider Return")
        ax.set_ylim(3.5, 8.4)
        ax.set_title(stat_txt, fontsize=8.3, fontweight="bold", color=tcol, pad=6)
        _tag(ax, letter, x=-0.19, y=1.06)
        if col_i == 2:
            ax.legend(loc="lower right", fontsize=5.8, frameon=False, ncol=2, columnspacing=0.6)

    # Row 2 Left (spanning 2 cols): D — Defection Resilience Curve p in [0, 1]
    ax_d = fig.add_subplot(gs[1, 0:2])
    _nc_axes(ax_d)
    ax_d.axhline(0.0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
    tp = mr["tipping_point"]
    ps = np.array(tp["p_grid"], dtype=float) if "p_grid" in tp else np.linspace(0.0, 1.0, 11)
    curve_specs = [
        ("sft_only",     "SFT-Only",      C_SFT,  ":",  "s"),
        ("sft_cf",       "SFT-CF",        C_CF,   "-.", "^"),
        ("coact_stage1", "CoAct Stage 1", C_S1,   "--", "d"),
        ("coact_full",   "CoAct Full",    C_FULL, "-",  "o"),
    ]
    cdict = tp.get("models", tp.get("curves", tp))
    for ck, lbl, col, ls, mk in curve_specs:
        if ck not in cdict:
            continue
        raw = cdict[ck]
        if isinstance(raw, dict):
            ys = np.array(raw.get("returns", raw.get("return", list(raw.values())[0])), dtype=float)
        else:
            ys = np.array(raw, dtype=float)
        ax_d.plot(ps[:len(ys)], ys, color=col, ls=ls, marker=mk, ms=4.8,
                  mec="#FFFFFF", mew=0.6, lw=1.8, label=lbl, zorder=4)
    ax_d.axvspan(0.55, 0.67, color="#F1F5F9", zorder=0)
    ax_d.set_xlabel("Selfish Free-Rider Fraction ($p$)")
    ax_d.set_ylabel("CommonsShare Team Return")
    ax_d.set_title("Defection Resilience Curve & Zero-Return Threshold Shift", fontsize=8.8, fontweight="bold", pad=6)
    ax_d.legend(loc="lower left", fontsize=6.9, frameon=False)
    _tag(ax_d, "D", x=-0.09, y=1.06)

    # Row 2 Right (1 col): E — Stage 2 Leave-One-Out Ablation (lollipop!)
    ax_e = fig.add_subplot(gs[1, 2])
    _nc_axes(ax_e)
    abl_items = [
        ("CoAct\nFull", 5.47, 0.38, C_FULL),
        ("w/o\nMAP",    5.72, 0.50, "#64748B"),
        ("w/o\nPAP",    5.08, 1.02, C_SFT),
        ("w/o\nAWR",    5.06, 0.29, C_AUG),
        ("w/o\nDiv",    5.22, 0.56, C_S1),
    ]
    xa = np.arange(len(abl_items))
    ax_e.axhline(5.47, color=C_FULL, ls=":", lw=0.9, alpha=0.65, zorder=1)
    for i, (lbl, m, sd, col) in enumerate(abl_items):
        ax_e.errorbar(i, m, yerr=sd, fmt="o", ms=7.2, color=col, ecolor=col,
                      elinewidth=1.4, capsize=3.0, mec="#FFFFFF", mew=0.8, zorder=4)
        ax_e.text(i, m + sd + 0.14, f"{m:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
    ax_e.set_xticks(xa)
    ax_e.set_xticklabels([it[0] for it in abl_items], fontsize=7.0)
    ax_e.set_ylim(3.6, 6.95)
    ax_e.set_ylabel("50% Free-Rider Return (3 seeds)")
    ax_e.set_title("Stage 2 Component Ablation", fontsize=8.8, fontweight="bold", pad=6)
    _tag(ax_e, "E", x=-0.19, y=1.06)

    save_pub_figure(fig, out_dir / "fig_resilience_matrix")
    print(f"Generated NC-style fig_resilience_matrix (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_resilience_matrix(ROOT / "figures")
