"""Generate Phase 2 Times New Roman publication figures (PDF + 300-DPI PNG)."""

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


def plot_fig05_lodo_fewshot(p2: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharex=True)
    for ax, d in zip(axes, DOMAINS):
        sft_c = p2["lodo_fewshot"]["domains"][d]["sft_transformer"]
        co_c = p2["lodo_fewshot"]["domains"][d]["coact_full"]
        shots = [x["shots"] for x in sft_c]
        x_pos = np.arange(len(shots))

        ax.plot(x_pos, [x["cf_cos"] for x in sft_c], marker="s", linewidth=1.7, linestyle="--", color=PALETTE["crimson"], label="SFT-Transformer")
        ax.plot(x_pos, [x["cf_cos"] for x in co_c], marker="o", linewidth=1.9, color=PALETTE["navy"], label="CoAct-SLM (Full)")
        ax.axhline(0.0, color="#555555", linewidth=0.7, linestyle=":")
        ax.set_title(f"Held-out: {d}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{s}" for s in shots])
        ax.set_xlabel("Target-Domain Adaptation Episodes ($K$-shot)")
        if ax is axes[0]:
            ax.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine (↑)")
        ax.set_ylim(-0.45, 1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_pub_figure(fig, fig_dir / "fig05_lodo_fewshot_adaptation")


def plot_fig06_gemma3_mixed(p2: dict, fig_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35), gridspec_kw={"width_ratios": [1.45, 1.0]})

    modes = [
        ("pure_gemma3", "Pure Gemma 3 (4B)", PALETTE["amber"]),
        ("mixed_sft", "Gemma 3 + SFT", PALETTE["crimson"]),
        ("mixed_coact", "Gemma 3 + CoAct-SLM", PALETTE["teal"]),
        ("pure_coact", "Pure CoAct-SLM", PALETTE["navy"]),
    ]
    x = np.arange(len(DOMAINS))
    w = 0.19
    for i, (mkey, mlabel, mcol) in enumerate(modes):
        vals = [p2["gemma3_mixed_team"]["domains"][d][mkey]["mean_return"] for d in DOMAINS]
        off = (i - (len(modes) - 1) / 2) * w
        ax1.bar(x + off, vals, width=w, color=mcol, edgecolor="#222222", linewidth=0.45, label=mlabel, zorder=3)
    ax1.axhline(0.0, color="#444444", linewidth=0.7)
    ax1.set_title("(a) Live Google Gemma 3 (4B) Mixed-Team Cooperation")
    ax1.set_xticks(x)
    ax1.set_xticklabels(DOMAINS)
    ax1.set_ylabel("Episode Team Return ($J$)")
    ax1.legend(loc="best", fontsize=7.3)

    lat = p2["gemma3_mixed_team"]["latency_ms"]
    lbls = ["Gemma 3 (4B)\n8-Agent Seq.", "CoAct-SLM\n8-Agent Batch"]
    ms_vals = [lat["gemma3_8agents_seq_ms"], lat["coact_8agents_batch_ms"]]
    bars = ax2.bar([0, 1], ms_vals, width=0.52, color=[PALETTE["amber"], PALETTE["navy"]], edgecolor="#222222", linewidth=0.5, zorder=3)
    ax2.set_yscale("log")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(lbls)
    ax2.set_ylabel("Latency per Step (ms, log scale)")
    ax2.set_title(f"(b) Step Latency ({lat['speedup_8agents']:.0f}× Speedup)")
    for b, v in zip(bars, ms_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.1f} ms", ha="center", va="bottom", fontsize=7.8)
    ax2.set_ylim(min(ms_vals) * 0.35, max(ms_vals) * 3.5)

    fig.tight_layout()
    save_pub_figure(fig, fig_dir / "fig06_gemma3_mixed_team_and_speed")


def main() -> None:
    p2 = json.load(open(ROOT / "results" / "coact_phase2_results.json"))
    fig_dir = ROOT / "figures"
    plot_fig05_lodo_fewshot(p2, fig_dir)
    plot_fig06_gemma3_mixed(p2, fig_dir)
    print(f"Generated fig05 and fig06 (Times New Roman PDF + PNG) in {fig_dir}")


if __name__ == "__main__":
    main()
