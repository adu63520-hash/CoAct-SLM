"""Generate Phase 3 Times New Roman publication figures (PDF + 300-DPI PNG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure, PALETTE

DOMAINS = ["EvacCoop", "CommonsShare", "GridCoord"]


def plot_fig07_3seed_and_gemma12b(p3: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.45), gridspec_kw={"width_ratios": [1.1, 1.35]})

    # (a) 3-seed training replication: CF Cosine + seed dots
    order = ["sft_transformer", "mf_only", "coact_stage1", "coact_full"]
    lbls = ["SFT-\nTransf.", "MF-Only\n(2018)", "CoAct\n(Stage 1)", "CoAct-SLM\n(Full)"]
    cols = [PALETTE["crimson"], PALETTE["purple"], PALETTE["teal"], PALETTE["navy"]]
    x = np.arange(len(order))
    means = [p3["replication_3seed"]["variants"][v]["cf_cos_mean"] for v in order]
    sds = [p3["replication_3seed"]["variants"][v]["cf_cos_sd"] for v in order]
    bars = ax1.bar(x, means, yerr=sds, width=0.58, color=cols, capsize=3, edgecolor="#222222", linewidth=0.5, alpha=0.92, zorder=3)
    for i, v in enumerate(order):
        pts = [r["offline"]["cf_delta_cos"] for r in p3["replication_3seed"]["variants"][v]["runs"]]
        ax1.scatter(np.full(len(pts), i) + np.linspace(-0.08, 0.08, len(pts)), pts, color="#111111", s=16, zorder=4)
        ax1.text(i, means[i] + sds[i] + 0.03, f"{means[i]:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine (3-Seed Mean ± SD)")
    ax1.set_title("(a) 3-Seed Pretraining Replication")

    # (b) Live Google Gemma 3 (12B) mixed-team cooperation
    modes = [
        ("pure_gemma12b", "Pure Gemma 3 (12B)", PALETTE["amber"]),
        ("mixed_sft", "Gemma 12B + SFT", PALETTE["crimson"]),
        ("mixed_coact", "Gemma 12B + CoAct-SLM", PALETTE["teal"]),
        ("pure_coact", "Pure CoAct-SLM", PALETTE["navy"]),
    ]
    xd = np.arange(len(DOMAINS))
    w = 0.19
    for i, (mk, ml, mc) in enumerate(modes):
        vals = [p3["gemma12b_mixed_team"]["domains"][d][mk]["mean_return"] for d in DOMAINS]
        off = (i - (len(modes) - 1) / 2) * w
        ax2.bar(xd + off, vals, width=w, color=mc, edgecolor="#222222", linewidth=0.45, label=ml, zorder=3)
    ax2.axhline(0.0, color="#444444", linewidth=0.7)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(DOMAINS)
    ax2.set_ylabel("Episode Team Return ($J$)")
    ax2.set_title("(b) Live Google Gemma 3 (12B) Mixed-Team Eval.")
    ax2.legend(loc="best", fontsize=7.2)

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig07_3seed_and_gemma12b")


def plot_fig08_bdg2_validation(p3: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    b = p3["bdg2_real_validation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # (a) Representative real BDG2 building load trajectory
    t_hr = np.linspace(0, 24, 36)
    ex = b["example_curves"]
    ax1.plot(t_hr, ex["base_load"], linestyle=":", linewidth=1.3, color=PALETTE["slate"], label="Real BDG2 Base Load")
    ax1.plot(t_hr, ex["total_loads"]["selfish"], linewidth=1.5, color=PALETTE["crimson"], label="Selfish Prosumers")
    ax1.plot(t_hr, ex["total_loads"]["sft_transformer"], linewidth=1.5, linestyle="--", color=PALETTE["purple"], label="SFT-Transformer")
    ax1.plot(t_hr, ex["total_loads"]["coact_full"], linewidth=1.9, color=PALETTE["navy"], label="CoAct-SLM (Full)")
    ax1.axhline(0.72, color="#222222", linestyle="--", linewidth=1.0, label="Grid Cap (0.72)")
    ax1.set_title("(a) Zero-Shot Replay on Real BDG2 Meter Curve")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Normalized Feeder Load")
    ax1.set_xlim(0, 24)
    ax1.legend(loc="upper right", fontsize=7.0)

    # (b) Aggregate across 20 real BDG2 building-days: Team Return & Overload %
    order = ["selfish", "sft_transformer", "mf_only", "coact_full"]
    lbls = ["Selfish", "SFT-\nTransf.", "MF-Only\n(2018)", "CoAct-SLM\n(Full)"]
    cols = [PALETTE["crimson"], PALETTE["purple"], PALETTE["teal"], PALETTE["navy"]]
    x = np.arange(len(order))
    ovs = [b["methods"][k]["mean_overload_rate"] * 100.0 for k in order]
    bars = ax2.bar(x, ovs, width=0.58, color=cols, edgecolor="#222222", linewidth=0.5, zorder=3)
    for bbar, v in zip(bars, ovs):
        ax2.text(bbar.get_x() + bbar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls)
    ax2.set_ylabel("Grid Overload Rate (%, ↓)")
    ax2.set_ylim(0, max(ovs) * 1.22)
    ax2.set_title("(b) Real-Data Validation (20 BDG2 Buildings)")

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig08_bdg2_real_data_validation")


def main() -> None:
    p3 = json.load(open(ROOT / "results" / "coact_phase3_results.json"))
    fig_dir = ROOT / "figures"
    plot_fig07_3seed_and_gemma12b(p3, fig_dir)
    plot_fig08_bdg2_validation(p3, fig_dir)
    print(f"Generated fig07 and fig08 (Times New Roman PDF + PNG) in {fig_dir}")


if __name__ == "__main__":
    main()
