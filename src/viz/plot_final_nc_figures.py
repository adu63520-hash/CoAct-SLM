"""Generate final Nature Communications Main Figures (fig2 & fig4) from coact_final_nc_suite.json.

Strict Times New Roman + STIX math, low-saturation Morandi palette,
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

C_COACT   = "#2B3F5C"
C_STAGE1  = "#5B9A94"
C_SFT_CF  = "#4E7A60"
C_SFT_AUG = "#C49363"
C_SFT     = "#B36455"
C_MF      = "#7D6E83"
INK       = "#1F2937"


def _tag(ax, letter: str, x: float = -0.15, y: float = 1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color=INK)


def plot_fig2_predictive_correlation(nc: dict, fig_dir: Path) -> None:
    """Direct title-proving figure: Val CE vs CF Cosine vs r_uncentered predicting resilience (n=32 runs)."""
    apply_times_new_roman_style(base_fontsize=9.1)
    u = nc["unified_5seed_summary"]
    pc = nc["predictive_correlations_n32"]

    v_order = ["sft_only", "mf_only", "aug_025", "aug_050", "cf_025", "cf_050", "coact_stage1", "coact_full"]
    v_label = {
        "sft_only": "SFT-Only", "mf_only": "MF-Only", "aug_025": "Aug-0.25", "aug_050": "Aug-0.50",
        "cf_025": "CF-0.25", "cf_050": "CF-0.50", "coact_stage1": "CoAct Stg1", "coact_full": "CoAct Full",
    }
    v_color = {
        "sft_only": C_SFT, "mf_only": C_MF, "aug_025": C_SFT_AUG, "aug_050": "#B88450",
        "cf_025": C_SFT_CF, "cf_050": "#3B614C", "coact_stage1": C_STAGE1, "coact_full": C_COACT,
    }

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.65), sharey=True, gridspec_kw={"wspace": 0.16})

    panels = [
        (ax1, "ce",     "Validation Cross-Entropy (↓)",       pc["val_ce_vs_ret_p05"],       "a"),
        (ax2, "cf_cos", r"CF Shift Alignment ($\Delta\pi$ Cosine ↑)", pc["cf_cos_vs_ret_p05"],       "b"),
        (ax3, "r",      r"Uncentered Error Corr. $r(e,e')$ ↑", pc["r_uncentered_vs_ret_p05"], "c"),
    ]

    for ax, key, xlabel, stat, let in panels:
        xs, ys = [], []
        for k in v_order:
            x, y, ye = u[k][key], u[k]["p05"], u[k]["p05_sd"]
            xs.append(x); ys.append(y)
            ax.errorbar(x, y, yerr=ye, fmt="o", markersize=7.2, color=v_color[k],
                        ecolor=v_color[k], elinewidth=1.2, capsize=2.8, markeredgecolor="#FFFFFF",
                        markeredgewidth=0.6, label=v_label[k], zorder=4)
        # Clean linear trendline (muted dashed)
        z = np.polyfit(xs, ys, 1)
        xg = np.linspace(min(xs) - 0.01 * (max(xs) - min(xs) + 1e-4), max(xs) + 0.01 * (max(xs) - min(xs) + 1e-4), 50)
        ax.plot(xg, np.polyval(z, xg), ls="--", lw=1.25, color="#64748B", alpha=0.8, zorder=2)

        p_txt = f"p = {stat['p']:.2f} (NS)" if stat["p"] >= 0.05 else f"p = {stat['p']:.1e}"
        ax.text(0.05, 0.94, f"n = 32 runs\nSpearman $\\rho$ = {stat['rho']:+.3f}\nPearson $r$ = {stat['pearson_r']:+.3f}\n{p_txt}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.0, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F6F8FA", edgecolor="#D3DAE2", lw=0.6))
        ax.set_xlabel(xlabel)
        ax.set_ylim(3.5, 8.6)
        _tag(ax, let, x=-0.10 if let != "a" else -0.17, y=1.05)

    ax1.set_ylabel("50% Free-Rider Return ($J$, ↑)")
    ax1.set_title("Static Loss: Weak Predictor", pad=8)
    ax2.set_title("CF Alignment: Strong Predictor", pad=8)
    ax3.set_title("Error Corr.: Strong Predictor", pad=8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=8, frameon=False, fontsize=7.4, columnspacing=0.9)
    save_pub_figure(fig, fig_dir / "fig2_predictive_correlation")


def plot_fig4_lodo_with_sft_cf(nc: dict, fig_dir: Path) -> None:
    """LODO few-shot transfer including SFT-Only, SFT-CF, and CoAct Full."""
    apply_times_new_roman_style(base_fontsize=9.2)
    doms = ["EvacCoop", "CommonsShare", "GridCoord"]
    shots = [0, 5, 20, 60]
    xp = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.45), sharex=True, sharey=True)
    for idx, (ax, d) in enumerate(zip(axes, doms)):
        dd = nc["lodo_with_sft_cf"][d]
        ax.plot(xp, dd["sft_only"],   marker="^", markersize=5.0, lw=1.7, ls="--", color=C_SFT,    label="SFT-Only")
        ax.plot(xp, dd["sft_cf"],     marker="s", markersize=4.8, lw=1.9, ls="-.", color=C_SFT_CF, label="SFT-CF (plain Transformer)")
        ax.plot(xp, dd["coact_full"], marker="o", markersize=5.0, lw=1.9, color=C_COACT, label="CoAct Full")
        ax.axhline(0.0, color="#64748B", lw=0.75, ls=":")
        ax.set_title(f"Held-out: {d}", pad=8)
        ax.set_xticks(xp); ax.set_xticklabels([str(s) for s in shots])
        ax.set_xlabel("Target-Domain Episodes ($K$-shot)")
        if idx == 0:
            ax.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine ↑")
        ax.set_ylim(-0.46, 1.12)
        _tag(ax, ["a", "b", "c"][idx], x=-0.10 if idx > 0 else -0.16, y=1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, frameon=False, fontsize=8.4)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_pub_figure(fig, fig_dir / "fig4_lodo_fewshot_transfer")


def main() -> None:
    nc = json.load(open(ROOT / "results" / "coact_final_nc_suite.json"))
    fig_dir = ROOT / "figures"
    plot_fig2_predictive_correlation(nc, fig_dir)
    plot_fig4_lodo_with_sft_cf(nc, fig_dir)
    print("Generated fig2_predictive_correlation and updated fig4_lodo_fewshot_transfer.")


if __name__ == "__main__":
    main()
