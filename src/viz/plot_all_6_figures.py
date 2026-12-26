"""Consolidated 5 quantitative publication figures (fig2–fig6) for CoAct-SLM.

Nature Communications / Patterns visual craft:
  - Strict Times New Roman + STIX math (Type-42 editable PDF + 300-DPI PNG)
  - Bold lowercase panel tags (a, b, c, ...)
  - Soft refined gridlines, clean spines, generous whitespace, zero overlaps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

# Refined muted Nature/Patterns editorial palette (low-saturation Morandi tones)
C_COACT   = "#2B3F5C"  # Muted slate-navy (Ours Full)
C_STAGE1  = "#5B9A94"  # Muted sage-teal (Ours Stage 1)
C_MF      = "#7D6E83"  # Muted heather-plum (MF-Only 2018)
C_SFT     = "#B36455"  # Muted dusty terracotta (SFT-Transformer)
C_MLP     = "#8C95A2"  # Muted cool slate (MLP-BC)
C_GEMMA   = "#C49363"  # Muted sand-amber (Gemma 3)
C_ORACLE  = "#4E7A60"  # Muted forest-sage (Oracle)
C_SELFISH = "#A8564B"  # Muted crimson (Selfish)

DOMAINS = ["EvacCoop", "CommonsShare", "GridCoord"]
V_ORDER = ["mlp_bc", "sft_transformer", "mf_only", "coact_stage1", "coact_full"]
V_LABEL = {
    "mlp_bc": "MLP-BC",
    "sft_transformer": "SFT-Transformer",
    "mf_only": "MF-Only (2018)",
    "coact_stage1": "CoAct (Stage 1)",
    "coact_full": "CoAct-SLM (Full)",
}
V_COLOR = {
    "mlp_bc": C_MLP,
    "sft_transformer": C_SFT,
    "mf_only": C_MF,
    "coact_stage1": C_STAGE1,
    "coact_full": C_COACT,
}


def _tag(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="#111827")


def _norm(val: float, selfish: float, oracle: float) -> float:
    return 100.0 * (val - selfish) / max(1e-6, oracle - selfish)


def plot_fig2_main_and_cf(res: dict, p3: dict, fig_dir: Path) -> None:
    """Fig 2: Convergence (a) + 3-seed Counterfactual Alignment (b) + 3-domain Closed-Loop (c–e)."""
    apply_times_new_roman_style(base_fontsize=9.2)
    fig = plt.figure(figsize=(10.8, 6.2))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.02], hspace=0.46, wspace=0.58)

    # Row 1: (a) Learning curve | (b) 3-seed CF cosine alignment (the headline insight!)
    ax_a = fig.add_subplot(gs[0, :3])
    for v in V_ORDER:
        h = res["learning_curves"][v]
        ax_a.plot([x["epoch"] for x in h], [x["val_ce"] for x in h], marker="o", markersize=4.0, lw=1.8, color=V_COLOR[v], label=V_LABEL[v])
    ax_a.set_xlabel("Pretraining Epoch")
    ax_a.set_ylabel("Validation Cross-Entropy (↓)")
    ax_a.set_title("Static Fit Converges Almost Identically", pad=8)
    ax_a.legend(loc="upper right", ncol=2, fontsize=7.5)
    _tag(ax_a, "a", x=-0.10, y=1.05)

    ax_b = fig.add_subplot(gs[0, 3:])
    r3_order = ["sft_transformer", "mf_only", "coact_stage1", "coact_full"]
    r3_lbls = ["SFT-\nTransf.", "MF-Only\n(2018)", "CoAct\n(Stage 1)", "CoAct-SLM\n(Full)"]
    x = np.arange(len(r3_order))
    means = [p3["replication_3seed"]["variants"][v]["cf_cos_mean"] for v in r3_order]
    sds = [p3["replication_3seed"]["variants"][v]["cf_cos_sd"] for v in r3_order]
    bars = ax_b.bar(x, means, yerr=sds, width=0.56, color=[V_COLOR[v] for v in r3_order],
                    capsize=3.2, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    for i, v in enumerate(r3_order):
        pts = [r["offline"]["cf_delta_cos"] for r in p3["replication_3seed"]["variants"][v]["runs"]]
        ax_b.scatter(np.full(len(pts), i) + np.linspace(-0.09, 0.09, len(pts)), pts, color="#111827", s=18, zorder=4)
        ax_b.text(i, means[i] + sds[i] + 0.035, f"{means[i]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(r3_lbls)
    ax_b.set_ylim(0, 1.12)
    ax_b.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine (↑)")
    ax_b.set_title("...Yet Causal Responsiveness Jumps +0.39 (3-Seed)", pad=8)
    _tag(ax_b, "b", x=-0.11, y=1.05)

    # Row 2: (c, d, e) Closed-loop team returns across 3 orthogonal domains
    panel_letters = ["c", "d", "e"]
    for idx, d in enumerate(DOMAINS):
        ax = fig.add_subplot(gs[1, idx * 2 : (idx + 1) * 2])
        ref_o = res["reference"]["oracle"][d]["mean_return"]
        ref_s = res["reference"]["selfish"][d]["mean_return"]
        dm, dci = [], []
        for v in V_ORDER:
            ep_r = np.array(res["main_benchmark"][v]["domains"][d]["per_ep_returns"], dtype=np.float32)
            dm.append(float(ep_r.mean()))
            dci.append(float(1.96 * ep_r.std() / np.sqrt(len(ep_r))))
        xv = np.arange(len(V_ORDER))
        ax.bar(xv, dm, yerr=dci, width=0.64, color=[V_COLOR[v] for v in V_ORDER],
               capsize=2.6, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
        ax.axhline(ref_o, color=C_ORACLE, ls="--", lw=1.15, label="Coop. Oracle", zorder=2)
        ax.axhline(ref_s, color=C_SELFISH, ls=":", lw=1.2, label="Selfish Baseline", zorder=2)
        ymin, ymax = min(min(dm), ref_s), max(max(dm), ref_o)
        pad = 0.18 * max(1.0, ymax - ymin)
        ax.set_ylim(ymin - pad * 0.25, ymax + pad * 1.15)
        for i, (m, e) in enumerate(zip(dm, dci)):
            ax.text(i, m + e + pad * 0.08, f"{m:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(xv)
        ax.set_xticklabels(["MLP", "SFT", "MF", "Stg1", "Full"], fontsize=8.0)
        ax.set_title(d, pad=7)
        if idx == 0:
            ax.set_ylabel("Closed-Loop Team Return ($J$)")
        _tag(ax, panel_letters[idx], x=-0.16, y=1.05)

    handles, labels = fig.axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=8.5)
    save_pub_figure(fig, fig_dir / "fig2_main_benchmark_and_counterfactual")


def plot_fig3_adhoc_resilience(res: dict, p3: dict, fig_dir: Path) -> None:
    """Fig 3: Ad-Hoc Partner Robustness (a) + 3-Seed Free-Rider Collapse vs Resilience (b)."""
    apply_times_new_roman_style(base_fontsize=9.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30})

    modes = [("all_model", "Homogeneous\nTeam"), ("half_noisy", "50% Noisy\nPartners"), ("half_selfish", "50% Selfish\nFree-Riders")]
    xm = np.arange(len(modes))
    w = 0.155
    for i, v in enumerate(V_ORDER):
        vals = []
        for mk, _ in modes:
            sc = []
            for d in DOMAINS:
                ref_o = res["reference"]["oracle"][d]["mean_return"]
                ref_s = res["reference"]["selfish"][d]["mean_return"]
                r = res["main_benchmark"][v]["domains"][d]["mean_return"] if mk == "all_model" else res["adhoc_robustness"][v][mk][d]["mean_return"]
                sc.append(_norm(r, ref_s, ref_o))
            vals.append(float(np.mean(sc)))
        ax1.bar(xm + (i - 2) * w, vals, width=w, color=V_COLOR[v], edgecolor="#FFFFFF", linewidth=0.5, label=V_LABEL[v], zorder=3)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[1] for m in modes])
    ax1.set_ylabel("Mean Normalized Coop. Score (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("Ad-Hoc Partner Generalization (3 Domains)", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), fontsize=6.7, ncol=3, columnspacing=0.9)
    _tag(ax1, "a", x=-0.11, y=1.08)

    # (b) 3-seed CommonsShare with 50% unseen free-riders
    r3_order = ["sft_transformer", "mf_only", "coact_stage1", "coact_full"]
    r3_lbls = ["SFT-\nTransf.", "MF-Only\n(2018)", "CoAct\n(Stage 1)", "CoAct-SLM\n(Full)"]
    means = [p3["replication_3seed"]["variants"][v]["half_selfish_mean"]["CommonsShare"] for v in r3_order]
    sds = [p3["replication_3seed"]["variants"][v]["half_selfish_sd"]["CommonsShare"] for v in r3_order]
    x = np.arange(len(r3_order))
    ax2.bar(x, means, yerr=sds, width=0.58, color=[V_COLOR[v] for v in r3_order], capsize=3.2, edgecolor="#FFFFFF", linewidth=0.7, zorder=3)
    ax2.axhline(0.0, color="#334155", lw=0.85)
    for i, v in enumerate(r3_order):
        pts = [r["half_selfish"]["CommonsShare"] for r in p3["replication_3seed"]["variants"][v]["runs"]]
        ax2.scatter(np.full(len(pts), i) + np.linspace(-0.08, 0.08, len(pts)), pts, color="#111827", s=18, zorder=4)
        if means[i] >= 0:
            y_txt = max(means[i] + sds[i], max(pts)) + 0.45
            ax2.text(i, y_txt, f"{means[i]:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        else:
            y_txt = min(means[i] - sds[i], min(pts)) - 0.45
            ax2.text(i, y_txt, f"{means[i]:+.2f}", ha="center", va="top", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(r3_lbls)
    ax2.set_ylim(-6.4, 8.8)
    ax2.set_ylabel("Team Return under 50% Free-Riders ($J$)")
    ax2.set_title("CommonsShare Collapse Test (3-Seed)", pad=14)
    _tag(ax2, "b", x=-0.14, y=1.08)

    save_pub_figure(fig, fig_dir / "fig3_adhoc_and_free_rider_resilience")


def plot_fig4_lodo_fewshot(p2: dict, fig_dir: Path) -> None:
    """Fig 4: Leave-One-Domain-Out Few-Shot Adaptation across all 3 held-out domains."""
    apply_times_new_roman_style(base_fontsize=9.4)
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.45), sharex=True, sharey=True)
    panel_letters = ["a", "b", "c"]
    for idx, (ax, d) in enumerate(zip(axes, DOMAINS)):
        sft_c = p2["lodo_fewshot"]["domains"][d]["sft_transformer"]
        co_c = p2["lodo_fewshot"]["domains"][d]["coact_full"]
        shots = [x["shots"] for x in sft_c]
        xp = np.arange(len(shots))
        y_sft = np.array([x["cf_cos"] for x in sft_c])
        y_co = np.array([x["cf_cos"] for x in co_c])

        ax.fill_between(xp, y_sft, y_co, where=(y_co >= y_sft), color=C_COACT, alpha=0.11, zorder=1)
        ax.plot(xp, y_sft, marker="s", markersize=4.8, lw=1.8, ls="--", color=C_SFT, label="SFT-Transformer", zorder=3)
        ax.plot(xp, y_co, marker="o", markersize=5.2, lw=2.1, color=C_COACT, label="CoAct-SLM (Full)", zorder=4)
        ax.axhline(0.0, color="#64748B", lw=0.75, ls=":")
        # Highlight 5-shot jump!
        ax.annotate(f"{y_co[1]:.2f}", xy=(1, y_co[1]), xytext=(1.0, y_co[1] + 0.08),
                    ha="center", fontsize=7.6, fontweight="bold", color=C_COACT)
        ax.set_title(f"Held-out: {d}", pad=8)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"{s}" for s in shots])
        ax.set_xlabel("Target-Domain Episodes ($K$-shot)")
        if idx == 0:
            ax.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine (↑)")
        ax.set_ylim(-0.46, 1.12)
        _tag(ax, panel_letters[idx], x=-0.10 if idx > 0 else -0.16, y=1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_pub_figure(fig, fig_dir / "fig4_lodo_fewshot_transfer")


def plot_fig5_gemma3_and_speed(p2: dict, p3: dict, fig_dir: Path) -> None:
    """Fig 5: Live Google Gemma 3 (4B & 12B) Mixed-Team Cooperation + Inference Speedup."""
    apply_times_new_roman_style(base_fontsize=9.2)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.5), gridspec_kw={"width_ratios": [1.22, 1.22, 0.92], "wspace": 0.34})

    x = np.arange(len(DOMAINS))
    w = 0.19

    # (a) Gemma 3 (4B)
    m4 = [("pure_gemma3", "Pure Gemma 3", C_GEMMA), ("mixed_sft", "Gemma + SFT", C_SFT),
          ("mixed_coact", "Gemma + CoAct", C_STAGE1), ("pure_coact", "Pure CoAct-SLM", C_COACT)]
    for i, (mk, ml, mc) in enumerate(m4):
        vals = [p2["gemma3_mixed_team"]["domains"][d][mk]["mean_return"] for d in DOMAINS]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, color=mc, edgecolor="#FFFFFF", linewidth=0.45, label=ml, zorder=3)
    ax1.axhline(0, color="#334155", lw=0.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Evac", "Commons", "Grid"])
    ax1.set_ylabel("Episode Team Return ($J$)")
    ax1.set_title("Mixed Team w/ Gemma 3 (4B)", pad=8)
    _tag(ax1, "a", x=-0.16, y=1.05)

    # (b) Gemma 3 (12B)
    m12 = [("pure_gemma12b", "Pure Gemma 3", C_GEMMA), ("mixed_sft", "Gemma + SFT", C_SFT),
           ("mixed_coact", "Gemma + CoAct", C_STAGE1), ("pure_coact", "Pure CoAct-SLM", C_COACT)]
    for i, (mk, ml, mc) in enumerate(m12):
        vals = [p3["gemma12b_mixed_team"]["domains"][d][mk]["mean_return"] for d in DOMAINS]
        ax2.bar(x + (i - 1.5) * w, vals, width=w, color=mc, edgecolor="#FFFFFF", linewidth=0.45, zorder=3)
    ax2.axhline(0, color="#334155", lw=0.75)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Evac", "Commons", "Grid"])
    ax2.set_title("Mixed Team w/ Gemma 3 (12B)", pad=8)
    _tag(ax2, "b", x=-0.12, y=1.05)

    # (c) Latency speedup (log scale)
    lat4 = p2["gemma3_mixed_team"]["latency_ms"]
    ms_coact = lat4["coact_8agents_batch_ms"]
    ms_4b = lat4["gemma3_8agents_seq_ms"]
    ms_12b = p3["gemma12b_mixed_team"]["gemma12b_per_agent_ms"] * 8.0
    lbls = ["CoAct-SLM\n(Batch)", "Gemma 3\n4B (Seq.)", "Gemma 3\n12B (Seq.)"]
    vals_ms = [ms_coact, ms_4b, ms_12b]
    cols = [C_COACT, C_STAGE1, C_GEMMA]
    bars = ax3.bar([0, 1, 2], vals_ms, width=0.58, color=cols, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    ax3.set_yscale("log")
    ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(lbls, fontsize=7.6)
    ax3.set_ylabel("8-Agent Step Latency (ms)")
    ax3.set_ylim(0.8, ms_12b * 4.5)
    ax3.set_title("Inference Cost (Log Scale)", pad=8)
    tags = [f"{ms_coact:.1f} ms\n(1×)", f"{ms_4b:.0f} ms\n({ms_4b/ms_coact:.0f}×)", f"{ms_12b:.0f} ms\n({ms_12b/ms_coact:.0f}×)"]
    for b, t_txt in zip(bars, tags):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25, t_txt, ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    _tag(ax3, "c", x=-0.20, y=1.05)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.38, 1.07), ncol=4, frameon=False, fontsize=8.0)
    save_pub_figure(fig, fig_dir / "fig5_gemma3_mixed_team_and_speed")


def plot_fig6_bdg2_and_scaling(res: dict, p3: dict, fig_dir: Path) -> None:
    """Fig 6: Real BDG2 Replay (a), Aggregate Overload (b), and Capacity Scaling Law (c)."""
    apply_times_new_roman_style(base_fontsize=9.2)
    b = p3["bdg2_real_validation"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.45), gridspec_kw={"width_ratios": [1.35, 0.92, 1.05], "wspace": 0.34})

    # (a) Real BDG2 trajectory
    t_hr = np.linspace(0, 24, 36)
    ex = b["example_curves"]
    l_self = np.array(ex["total_loads"]["selfish"])
    l_sft = np.array(ex["total_loads"]["sft_transformer"])
    l_co = np.array(ex["total_loads"]["coact_full"])
    ax1.fill_between(t_hr, 0.72, np.maximum(0.72, l_self), color=C_SFT, alpha=0.12, label="Selfish Overload")
    ax1.plot(t_hr, ex["base_load"], ls=":", lw=1.25, color=C_MLP, label="BDG2 Base Load")
    ax1.plot(t_hr, l_self, lw=1.55, color=C_SFT, label="Selfish")
    ax1.plot(t_hr, l_sft, lw=1.45, ls="--", color=C_MF, label="SFT-Transf.")
    ax1.plot(t_hr, l_co, lw=2.0, color=C_COACT, label="CoAct-SLM (Full)")
    ax1.axhline(0.72, color="#111827", ls="--", lw=0.95)
    ax1.set_xlim(0, 24)
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Normalized Feeder Load")
    ax1.set_title("Zero-Shot Replay: Real BDG2 Meter", pad=8)
    ax1.legend(loc="upper right", fontsize=6.6, ncol=2)
    _tag(ax1, "a", x=-0.14, y=1.05)

    # (b) Overload rate across 20 real buildings
    order = ["selfish", "sft_transformer", "mf_only", "coact_full"]
    lbls = ["Selfish", "SFT", "MF\n(2018)", "CoAct\n(Full)"]
    cols = [C_SFT, C_MF, C_STAGE1, C_COACT]
    ovs = [b["methods"][k]["mean_overload_rate"] * 100.0 for k in order]
    bars = ax2.bar(np.arange(4), ovs, width=0.60, color=cols, edgecolor="#FFFFFF", linewidth=0.6, zorder=3)
    for bar, v in zip(bars, ovs):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_ylim(0, max(ovs) * 1.24)
    ax2.set_ylabel("Grid Overload Rate (%, ↓)")
    ax2.set_title("20 Real BDG2 Buildings", pad=8)
    _tag(ax2, "b", x=-0.19, y=1.05)

    # (c) Capacity scaling law
    sc = res["scaling_model_size"]
    keys = ["XS", "S", "M", "L"]
    pm = [sc[k]["n_params"] / 1e6 for k in keys]
    ces = [sc[k]["offline"]["val_ce"] for k in keys]
    cos_v = [sc[k]["offline"]["cf_delta_cos"] for k in keys]
    ax3.plot(pm, ces, marker="s", lw=1.8, color=C_SFT, label="Val CE (↓)")
    ax3.set_xscale("log")
    ax3.set_xticks(pm)
    ax3.set_xticklabels([f"{v:.2f}" for v in pm], fontsize=7.8)
    ax3.minorticks_off()
    ax3.set_xlabel("Parameters (M, log scale)")
    ax3.set_ylabel("Validation CE", color=C_SFT)
    ax3.tick_params(axis="y", labelcolor=C_SFT)
    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.plot(pm, cos_v, marker="o", lw=1.9, ls="--", color=C_COACT, label=r"CF $\Delta\pi$ Cos (↑)")
    ax3_r.set_ylabel(r"CF $\Delta\pi$ Cosine", color=C_COACT)
    ax3_r.tick_params(axis="y", labelcolor=C_COACT)
    ax3.set_title("Model Capacity Scaling Law", pad=8)
    _tag(ax3, "c", x=-0.18, y=1.05)

    save_pub_figure(fig, fig_dir / "fig6_bdg2_validation_and_scaling")


def main() -> None:
    res = json.load(open(ROOT / "results" / "coact_main_results.json"))
    p2 = json.load(open(ROOT / "results" / "coact_phase2_results.json"))
    p3 = json.load(open(ROOT / "results" / "coact_phase3_results.json"))
    fig_dir = ROOT / "figures"
    plot_fig2_main_and_cf(res, p3, fig_dir)
    plot_fig3_adhoc_resilience(res, p3, fig_dir)
    plot_fig4_lodo_fewshot(p2, fig_dir)
    plot_fig5_gemma3_and_speed(p2, p3, fig_dir)
    plot_fig6_bdg2_and_scaling(res, p3, fig_dir)
    print("Generated fig2–fig6 successfully.")


if __name__ == "__main__":
    main()
