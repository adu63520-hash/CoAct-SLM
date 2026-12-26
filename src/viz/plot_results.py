"""Generate Times New Roman publication figures for CoAct-SLM (PDF + 300-DPI PNG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure, PALETTE, DOMAIN_COLORS

DOMAINS = ["EvacCoop", "CommonsShare", "GridCoord"]
VARIANT_ORDER = ["mlp_bc", "sft_transformer", "mf_only", "coact_stage1", "coact_full"]
VARIANT_LABELS = {
    "mlp_bc": "MLP-BC",
    "sft_transformer": "SFT-Transformer",
    "mf_only": "MF-Only (2018)",
    "coact_stage1": "CoAct (Stage 1)",
    "coact_full": "CoAct-SLM (Full)",
}
VARIANT_COLORS = {
    "mlp_bc": PALETTE["slate"],
    "sft_transformer": PALETTE["crimson"],
    "mf_only": PALETTE["purple"],
    "coact_stage1": PALETTE["teal"],
    "coact_full": PALETTE["navy"],
}


def norm_score(val: float, selfish: float, oracle: float) -> float:
    return 100.0 * (val - selfish) / max(1e-6, oracle - selfish)


def plot_fig01_main_benchmark(res: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35), sharey=False)

    for ax, d in zip(axes, DOMAINS):
        ref_o = res["reference"]["oracle"][d]["mean_return"]
        ref_s = res["reference"]["selfish"][d]["mean_return"]
        means, stds, labels, cols = [], [], [], []
        for v in VARIANT_ORDER:
            ep_r = np.array(res["main_benchmark"][v]["domains"][d]["per_ep_returns"], dtype=np.float32)
            means.append(float(ep_r.mean()))
            stds.append(float(1.96 * ep_r.std() / np.sqrt(len(ep_r))))
            labels.append(VARIANT_LABELS[v])
            cols.append(VARIANT_COLORS[v])

        x = np.arange(len(VARIANT_ORDER))
        bars = ax.bar(x, means, yerr=stds, color=cols, width=0.66, capsize=2.8, edgecolor="#222222", linewidth=0.5, alpha=0.92, zorder=3)
        ax.axhline(ref_o, color=PALETTE["forest"], linestyle="--", linewidth=1.1, label="Coop. Oracle", zorder=2)
        ax.axhline(ref_s, color=PALETTE["crimson"], linestyle=":", linewidth=1.1, label="Selfish Baseline", zorder=2)
        ax.set_title(d)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        if ax is axes[0]:
            ax.set_ylabel("Closed-Loop Team Return ($J$)")
        ymin = min(min(means), ref_s)
        ymax = max(max(means), ref_o)
        pad = 0.16 * max(1.0, ymax - ymin)
        ax.set_ylim(ymin - pad * 0.35, ymax + pad * 1.18)
        for b, m, e in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + e + pad * 0.08, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_pub_figure(fig, fig_dir / "fig01_main_benchmark")


def plot_fig02_counterfactual_and_learning(res: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3))

    # (a) Learning curves (val CE)
    for v in VARIANT_ORDER:
        hist = res["learning_curves"][v]
        ep = [h["epoch"] for h in hist]
        ce = [h["val_ce"] for h in hist]
        ax1.plot(ep, ce, marker="o", markersize=3.8, linewidth=1.6, color=VARIANT_COLORS[v], label=VARIANT_LABELS[v])
    ax1.set_title("(a) Multi-Domain Pretraining Convergence")
    ax1.set_xlabel("Pretraining Epoch")
    ax1.set_ylabel("Validation Cross-Entropy (↓)")
    ax1.legend(loc="upper right")

    # (b) Counterfactual Elasticity
    x = np.arange(len(VARIANT_ORDER))
    cos_vals = [res["main_benchmark"][v]["offline"]["cf_delta_cos"] for v in VARIANT_ORDER]
    mse_vals = [res["main_benchmark"][v]["offline"]["cf_delta_mse"] for v in VARIANT_ORDER]
    cols = [VARIANT_COLORS[v] for v in VARIANT_ORDER]
    bars = ax2.bar(x, cos_vals, color=cols, width=0.62, edgecolor="#222222", linewidth=0.5, zorder=3)
    for b, c in zip(bars, cos_vals):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.015, f"{c:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_title(r"(b) Counterfactual Shift Alignment ($\Delta\pi$ Cosine ↑)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([VARIANT_LABELS[v] for v in VARIANT_ORDER], rotation=26, ha="right")
    ax2.set_ylabel(r"Cosine Similarity($\hat{\Delta\pi}, \Delta\pi^*$)")
    ax2.set_ylim(0, min(1.08, max(cos_vals) * 1.18))

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig02_counterfactual_and_learning")


def plot_fig03_lodo_and_adhoc(res: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.1, 3.35))

    # (a) LODO Zero-Shot Cross-Domain Transfer (normalized vs selfish->oracle)
    x = np.arange(len(DOMAINS))
    w = 0.34
    sft_lodo, coact_lodo = [], []
    for d in DOMAINS:
        ref_o = res["reference"]["oracle"][d]["mean_return"]
        ref_s = res["reference"]["selfish"][d]["mean_return"]
        sft_lodo.append(norm_score(res["lodo_transfer"][d]["sft_transformer"]["closed_loop"]["mean_return"], ref_s, ref_o))
        coact_lodo.append(norm_score(res["lodo_transfer"][d]["coact_full"]["closed_loop"]["mean_return"], ref_s, ref_o))

    b1 = ax1.bar(x - w / 2, sft_lodo, width=w, color=PALETTE["crimson"], edgecolor="#222222", linewidth=0.5, label="SFT-Transformer (Zero-Shot)", zorder=3)
    b2 = ax1.bar(x + w / 2, coact_lodo, width=w, color=PALETTE["navy"], edgecolor="#222222", linewidth=0.5, label="CoAct-SLM Full (Zero-Shot)", zorder=3)
    ax1.axhline(0, color="#444444", linewidth=0.7)
    ax1.set_title("(a) Leave-One-Domain-Out Zero-Shot Transfer")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Held-out:\n{d}" for d in DOMAINS])
    ax1.set_ylabel("Normalized Coop. Score (%)")
    ax1.legend(loc="best")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            va = "bottom" if h >= 0 else "top"
            ax1.text(b.get_x() + b.get_width() / 2, h + (1.5 if h >= 0 else -1.5), f"{h:.0f}%", ha="center", va=va, fontsize=7.0)

    # (b) Ad-hoc partner robustness (mean normalized score across 3 domains)
    modes = [("all_model", "Homogeneous Team"), ("half_noisy", "50% Noisy Partners"), ("half_selfish", "50% Selfish Free-Riders")]
    xm = np.arange(len(modes))
    width = 0.16
    for i, v in enumerate(VARIANT_ORDER):
        vals = []
        for mode_key, _ in modes:
            sc = []
            for d in DOMAINS:
                ref_o = res["reference"]["oracle"][d]["mean_return"]
                ref_s = res["reference"]["selfish"][d]["mean_return"]
                if mode_key == "all_model":
                    r = res["main_benchmark"][v]["domains"][d]["mean_return"]
                else:
                    r = res["adhoc_robustness"][v][mode_key][d]["mean_return"]
                sc.append(norm_score(r, ref_s, ref_o))
            vals.append(float(np.mean(sc)))
        offset = (i - (len(VARIANT_ORDER) - 1) / 2) * width
        ax2.bar(xm + offset, vals, width=width, color=VARIANT_COLORS[v], edgecolor="#222222", linewidth=0.4, label=VARIANT_LABELS[v], zorder=3)

    ax2.set_title("(b) Ad-Hoc Teamwork Robustness (Mean Across 3 Domains)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[1] for m in modes], rotation=12, ha="center")
    ax2.set_ylabel("Mean Normalized Coop. Score (%)")
    ax2.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig03_lodo_and_adhoc")


def plot_fig04_scaling_laws(res: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    sc = res["scaling_model_size"]
    keys = ["XS", "S", "M", "L"]
    params_m = [sc[k]["n_params"] / 1e6 for k in keys]
    ces = [sc[k]["offline"]["val_ce"] for k in keys]
    cos_v = [sc[k]["offline"]["cf_delta_cos"] for k in keys]
    mean_norm = []
    for k in keys:
        vals = [
            norm_score(sc[k]["mean_returns"][d], res["reference"]["selfish"][d]["mean_return"], res["reference"]["oracle"][d]["mean_return"])
            for d in DOMAINS
        ]
        mean_norm.append(float(np.mean(vals)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2))
    ax1.plot(params_m, ces, marker="s", linewidth=1.8, color=PALETTE["crimson"], label="Val Cross-Entropy (↓)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Model Parameters (Millions, log scale)")
    ax1.set_ylabel("Validation Cross-Entropy", color=PALETTE["crimson"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["crimson"])
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(params_m, cos_v, marker="o", linewidth=1.8, linestyle="--", color=PALETTE["navy"], label=r"CF $\Delta\pi$ Cosine (↑)")
    ax1_r.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine", color=PALETTE["navy"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["navy"])
    ax1.set_title("(a) Capacity Scaling: Fit & Responsiveness")

    ax2.plot(params_m, mean_norm, marker="D", markersize=5.5, linewidth=1.9, color=PALETTE["forest"])
    for pm, mn, k in zip(params_m, mean_norm, keys):
        ax2.text(pm, mn + 1.0, f"{k} ({pm:.2f}M)", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xscale("log")
    ax2.set_xlabel("Model Parameters (Millions, log scale)")
    ax2.set_ylabel("Mean Normalized Coop. Score (%)")
    ax2.set_title("(b) Capacity Scaling: Closed-Loop Cooperation")

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig04_scaling_laws")


def main() -> None:
    res_path = ROOT / "results" / "coact_main_results.json"
    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    fig_dir = ROOT / "figures"
    plot_fig01_main_benchmark(res, fig_dir)
    plot_fig02_counterfactual_and_learning(res, fig_dir)
    plot_fig03_lodo_and_adhoc(res, fig_dir)
    plot_fig04_scaling_laws(res, fig_dir)
    print(f"Generated 4 Times New Roman publication figures (PDF + PNG) in {fig_dir}")


if __name__ == "__main__":
    main()
