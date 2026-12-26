"""Regenerate Figures 2–6 with Major Revision P0/P1 Results (strictly 6 figures total).

All figures:
  - Low-saturation Morandi editorial palette (unified with Fig. 1)
  - 100% Times New Roman + STIX math, Type-42 editable vector PDF + 300-DPI PNG
  - Zero overlaps, bold lowercase Nature-style panel labels (a, b, c)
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

# Unified low-saturation Morandi palette
C_COACT   = "#2B3F5C"  # Muted slate-navy (CoAct Full)
C_STAGE1  = "#5B9A94"  # Muted sage-teal (CoAct Stage 1)
C_SFT_CF  = "#4E7A60"  # Muted forest-sage (SFT-CF)
C_SFT_AUG = "#C49363"  # Muted sand-amber (SFT-Aug)
C_SFT     = "#B36455"  # Muted dusty terracotta (SFT-Only)
C_PLUM    = "#7D6E83"  # Muted heather-plum
C_SLATE   = "#8C95A2"  # Muted cool slate
INK       = "#1F2937"


def _tag(ax, letter: str, x: float = -0.14, y: float = 1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color=INK)


def plot_fig2_fair_controls_and_error_decomp(rev: dict, fig_dir: Path) -> None:
    """Fig 2: Fair CF Controls (a: CF_cos vs r(e,e')), (b: Error Decomp), (c: OOD Unseen/Comp/Spurious)."""
    apply_times_new_roman_style(base_fontsize=9.1)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.55), gridspec_kw={"width_ratios": [1.28, 1.0, 1.05], "wspace": 0.34})

    fv = rev["fair_controls"]["variants"]
    order = ["sft_only", "sft_aug", "sft_cf", "coact_aug", "coact_stage1", "coact_full"]
    lbls = ["SFT\nOnly", "SFT\nAug", "SFT\nCF", "CoAct\nAug", "CoAct\nStg1", "CoAct\nFull"]
    cols = [C_SFT, C_SFT_AUG, C_SFT_CF, C_PLUM, C_STAGE1, C_COACT]
    x = np.arange(len(order))

    # (a) Fair CF cosine alignment (3-seed mean ± SD)
    cf_m = [fv[k]["cf_cos_mean"] for k in order]
    cf_s = [fv[k]["cf_cos_sd"] for k in order]
    ax1.bar(x, cf_m, yerr=cf_s, width=0.62, color=cols, capsize=2.8, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, k in enumerate(order):
        ax1.text(i, cf_m[i] + cf_s[i] + 0.025, f"{cf_m[i]:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel(r"CF Shift Alignment ($\Delta\pi$ Cosine ↑)")
    ax1.set_title("Fair Controls (Identical Val CE)", pad=8)
    _tag(ax1, "a", x=-0.15, y=1.05)

    # (b) Cross-context error correlation r(e, e') validating Eq. decomposition
    r_vals = [fv[k]["err_corr_mean"] for k in order]
    ax2.bar(x, r_vals, width=0.62, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, rv in enumerate(r_vals):
        ax2.text(i, rv + 0.025, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=7.6)
    ax2.set_ylim(0, 0.96)
    ax2.set_ylabel(r"Error Correlation $r(e(c), e(c'))$ ↑")
    ax2.set_title("Error Decomposition Mechanism", pad=8)
    _tag(ax2, "b", x=-0.17, y=1.05)

    # (c) Unseen shock=3 & Compositional 2-factor generalization
    u = rev["unseen_shock_type3"]
    cats = ["Unseen\nShock=3", "2-Factor\nComp."]
    xc = np.arange(2)
    w = 0.24
    sft_vals = [u["sft_only"]["cf_cos"], fv["sft_only"]["comp_cos_mean"]]
    scf_vals = [u["sft_cf"]["cf_cos"], fv["sft_cf"]["comp_cos_mean"]]
    coa_vals = [u["coact_full"]["cf_cos"], fv["coact_full"]["comp_cos_mean"]]
    ax3.bar(xc - w, sft_vals, width=w, color=C_SFT, edgecolor="#FFFFFF", lw=0.5, label="SFT-Only", zorder=3)
    ax3.bar(xc,     scf_vals, width=w, color=C_SFT_CF, edgecolor="#FFFFFF", lw=0.5, label="SFT-CF", zorder=3)
    ax3.bar(xc + w, coa_vals, width=w, color=C_COACT, edgecolor="#FFFFFF", lw=0.5, label="CoAct Full", zorder=3)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=8.0)
    ax3.set_ylim(0, 1.08)
    ax3.set_ylabel(r"OOD $\Delta\pi$ Cosine ↑")
    ax3.set_title("OOD Intervention Generalization", pad=8)
    ax3.legend(loc="upper left", fontsize=6.9, frameon=False)
    _tag(ax3, "c", x=-0.18, y=1.05)

    save_pub_figure(fig, fig_dir / "fig2_main_benchmark_and_counterfactual")


def plot_fig3_tipping_and_ablation(rev: dict, fig_dir: Path) -> None:
    """Fig 3: Collective Tipping-Point Curve (a: p=0..1) + Stage 2 Component Ablation (b)."""
    apply_times_new_roman_style(base_fontsize=9.2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.55), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30})

    # (a) Collective tipping-point curve (p from 0.0 to 1.0)
    tp = rev["tipping_point"]
    p = tp["p_grid"]
    tm = tp["models"]
    ax1.plot(p, tm["sft_only"]["mean_return"],     marker="^", lw=1.8, ls="--", color=C_SFT,    label="SFT-Only")
    ax1.plot(p, tm["sft_cf"]["mean_return"],       marker="s", lw=1.8, ls="-.", color=C_SFT_CF, label="SFT-CF")
    ax1.plot(p, tm["coact_stage1"]["mean_return"], marker="d", lw=1.8, color=C_STAGE1, label="CoAct Stage 1")
    ax1.plot(p, tm["coact_full"]["mean_return"],   marker="o", lw=2.1, color=C_COACT,  label="CoAct Full")
    ax1.axhline(0.0, color="#64748B", lw=0.8, ls=":")
    ax1.axvspan(0.45, 0.75, color=C_COACT, alpha=0.06, zorder=0)
    ax1.text(0.60, 15.2, "Resilience gap\n(+3.2 at $p=0.5$)", ha="center", va="top", fontsize=7.0, color=C_COACT)
    ax1.set_xlabel("Selfish Free-Rider Fraction ($p$)")
    ax1.set_ylabel("CommonsShare Team Return ($J$)")
    ax1.set_title("Collective Defection Phase Transition", pad=8)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=False)
    _tag(ax1, "a", x=-0.12, y=1.05)

    # (b) Stage 2 Leave-One-Out Ablation (3-seed mean ± SD under 50% free-riders)
    fv = rev["fair_controls"]["variants"]
    ab = rev["stage2_ablations"]
    labels = ["CoAct\nFull", "w/o\nMAP", "w/o\nPAP", "w/o\nAWR", "w/o\nDiv"]
    means = [fv["coact_full"]["hs_commons_mean"], ab["wo_map"]["hs_commons_mean"], ab["wo_pap"]["hs_commons_mean"],
             ab["wo_awr"]["hs_commons_mean"], ab["wo_div"]["hs_commons_mean"]]
    sds = [fv["coact_full"]["hs_commons_sd"], ab["wo_map"]["hs_commons_sd"], ab["wo_pap"]["hs_commons_sd"],
           ab["wo_awr"]["hs_commons_sd"], ab["wo_div"]["hs_commons_sd"]]
    cols = [C_COACT, C_SLATE, C_SFT, C_SFT_AUG, C_PLUM]
    x = np.arange(len(labels))
    ax2.bar(x, means, yerr=sds, width=0.58, color=cols, capsize=3.0, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, (m, s) in enumerate(zip(means, sds)):
        ax2.text(i, m + s + 0.18, f"{m:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 7.3)
    ax2.set_ylabel("50% Free-Rider Return (3-Seed ± SD)")
    ax2.set_title("Stage 2 Component Ablation", pad=8)
    _tag(ax2, "b", x=-0.15, y=1.05)

    save_pub_figure(fig, fig_dir / "fig3_adhoc_and_free_rider_resilience")


def plot_fig4_lodo_fewshot(p2: dict, fig_dir: Path) -> None:
    """Fig 4: Leave-One-Domain-Out Few-Shot Adaptation across 3 held-out domains."""
    apply_times_new_roman_style(base_fontsize=9.3)
    doms = ["EvacCoop", "CommonsShare", "GridCoord"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.45), sharex=True, sharey=True)
    for idx, (ax, d) in enumerate(zip(axes, doms)):
        sft_c = p2["lodo_fewshot"]["domains"][d]["sft_transformer"]
        co_c = p2["lodo_fewshot"]["domains"][d]["coact_full"]
        shots = [x["shots"] for x in sft_c]
        xp = np.arange(len(shots))
        ys = np.array([x["cf_cos"] for x in sft_c])
        yc = np.array([x["cf_cos"] for x in co_c])
        ax.fill_between(xp, ys, yc, where=(yc >= ys), color=C_COACT, alpha=0.10, zorder=1)
        ax.plot(xp, ys, marker="s", markersize=4.6, lw=1.8, ls="--", color=C_SFT, label="SFT-Only", zorder=3)
        ax.plot(xp, yc, marker="o", markersize=5.0, lw=2.0, color=C_COACT, label="CoAct Full", zorder=4)
        ax.axhline(0.0, color="#64748B", lw=0.75, ls=":")
        ax.annotate(f"{yc[1]:.2f}", xy=(1, yc[1]), xytext=(1.0, yc[1] + 0.08),
                    ha="center", fontsize=7.5, fontweight="bold", color=C_COACT)
        ax.set_title(f"Held-out: {d}", pad=8)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"{s}" for s in shots])
        ax.set_xlabel("Target-Domain Episodes ($K$-shot)")
        if idx == 0:
            ax.set_ylabel(r"Counterfactual $\Delta\pi$ Cosine ↑")
        ax.set_ylim(-0.46, 1.12)
        _tag(ax, ["a", "b", "c"][idx], x=-0.10 if idx > 0 else -0.16, y=1.05)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False, fontsize=8.6)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_pub_figure(fig, fig_dir / "fig4_lodo_fewshot_transfer")


def plot_fig5_gemma3_and_speed(p2: dict, p3: dict, fig_dir: Path) -> None:
    """Fig 5: Live Google Gemma 3 (4B & 12B) Mixed Teams + Inference Cost."""
    apply_times_new_roman_style(base_fontsize=9.1)
    doms = ["EvacCoop", "CommonsShare", "GridCoord"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.5), gridspec_kw={"width_ratios": [1.22, 1.22, 0.92], "wspace": 0.34})
    x, w = np.arange(3), 0.19
    m4 = [("pure_gemma3", "Pure Gemma 3", C_SFT_AUG), ("mixed_sft", "Gemma + SFT", C_SFT),
          ("mixed_coact", "Gemma + CoAct", C_STAGE1), ("pure_coact", "Pure CoAct", C_COACT)]
    for i, (mk, ml, mc) in enumerate(m4):
        ax1.bar(x + (i - 1.5) * w, [p2["gemma3_mixed_team"]["domains"][d][mk]["mean_return"] for d in doms],
                width=w, color=mc, edgecolor="#FFFFFF", lw=0.45, label=ml, zorder=3)
    ax1.axhline(0, color="#334155", lw=0.75)
    ax1.set_xticks(x); ax1.set_xticklabels(["Evac", "Commons", "Grid"])
    ax1.set_ylabel("Episode Team Return ($J$)")
    ax1.set_title("Mixed Team w/ Gemma 3 (4B)", pad=8)
    _tag(ax1, "a", x=-0.16, y=1.05)

    m12 = [("pure_gemma12b", C_SFT_AUG), ("mixed_sft", C_SFT), ("mixed_coact", C_STAGE1), ("pure_coact", C_COACT)]
    for i, (mk, mc) in enumerate(m12):
        ax2.bar(x + (i - 1.5) * w, [p3["gemma12b_mixed_team"]["domains"][d][mk]["mean_return"] for d in doms],
                width=w, color=mc, edgecolor="#FFFFFF", lw=0.45, zorder=3)
    ax2.axhline(0, color="#334155", lw=0.75)
    ax2.set_xticks(x); ax2.set_xticklabels(["Evac", "Commons", "Grid"])
    ax2.set_title("Mixed Team w/ Gemma 3 (12B)", pad=8)
    _tag(ax2, "b", x=-0.12, y=1.05)

    lat4 = p2["gemma3_mixed_team"]["latency_ms"]
    ms_c, ms_4b = lat4["coact_8agents_batch_ms"], lat4["gemma3_8agents_seq_ms"]
    ms_12b = p3["gemma12b_mixed_team"]["gemma12b_per_agent_ms"] * 8.0
    bars = ax3.bar([0, 1, 2], [ms_c, ms_4b, ms_12b], width=0.58, color=[C_COACT, C_STAGE1, C_SFT_AUG], edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax3.set_yscale("log"); ax3.set_xticks([0, 1, 2])
    ax3.set_xticklabels(["CoAct\n(Batch)", "Gemma 3\n4B (Seq.)", "Gemma 3\n12B (Seq.)"], fontsize=7.5)
    ax3.set_ylabel("8-Agent Step Latency (ms)"); ax3.set_ylim(0.8, ms_12b * 4.5)
    ax3.set_title("Inference Cost (Log Scale)", pad=8)
    for b, t in zip(bars, [f"{ms_c:.1f} ms\n(1×)", f"{ms_4b:.0f} ms\n({ms_4b/ms_c:.0f}×)", f"{ms_12b:.0f} ms\n({ms_12b/ms_c:.0f}×)"]):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25, t, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    _tag(ax3, "c", x=-0.20, y=1.05)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.38, 1.07), ncol=4, frameon=False, fontsize=8.0)
    save_pub_figure(fig, fig_dir / "fig5_gemma3_mixed_team_and_speed")


def plot_fig6_bdg2_and_scale(rev: dict, fig_dir: Path) -> None:
    """Fig 6: Expanded 200-Building BDG2 Replay (a: overload, b: return) + GPU Scaling N=128..10k (c)."""
    apply_times_new_roman_style(base_fontsize=9.1)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.45), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15], "wspace": 0.36})

    bm = rev["bdg2_200"]["methods"]
    order = ["selfish", "sft_only", "sft_aug", "sft_cf", "coact_stage1", "coact_full"]
    lbls = ["Selfish", "SFT\nOnly", "SFT\nAug", "SFT\nCF", "CoAct\nStg1", "CoAct\nFull"]
    cols = [C_SFT, C_SLATE, C_SFT_AUG, C_SFT_CF, C_STAGE1, C_COACT]
    x = np.arange(len(order))

    ovs = [bm[k]["mean_overload"] * 100.0 for k in order]
    ax1.bar(x, ovs, width=0.62, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    for i, v in enumerate(ovs):
        ax1.text(i, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=7.4)
    ax1.set_ylim(0, 70); ax1.set_ylabel("Grid Overload Rate (%, ↓)")
    ax1.set_title("BDG2 Replay: Overload (200 Bldgs)", pad=8)
    _tag(ax1, "a", x=-0.16, y=1.05)

    rets = [bm[k]["mean_return"] for k in order]
    ax2.bar(x, rets, width=0.62, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax2.axhline(0, color="#334155", lw=0.75)
    for i, v in enumerate(rets):
        ax2.text(i, v + (0.35 if v >= 0 else -0.45), f"{v:+.2f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=6.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=7.4)
    ax2.set_ylim(-9.0, 4.1); ax2.set_ylabel("Team Return ($J$, ↑)")
    ax2.set_title("BDG2 Replay: Return (200 Bldgs)", pad=8)
    _tag(ax2, "b", x=-0.16, y=1.05)

    # (c) Chunked GPU Throughput & Flat VRAM (N = 128 -> 10,000)
    thr = rev["scale_and_throughput"]["throughput"]
    ns = [128, 512, 1024, 4096, 10000]
    ms_v = [thr[str(n)]["ms_per_step"] for n in ns]
    vr_v = [thr[str(n)]["vram_mb"] for n in ns]
    ax3.plot(ns, ms_v, marker="o", lw=1.9, color=C_COACT, label="Latency (ms/step)")
    ax3.set_xscale("log"); ax3.set_xticks(ns); ax3.set_xticklabels(["128", "512", "1k", "4k", "10k"], fontsize=7.6)
    ax3.minorticks_off()
    ax3.set_xlabel("Population Size ($N$)")
    ax3.set_ylabel("Step Latency (ms)", color=C_COACT)
    ax3.tick_params(axis="y", labelcolor=C_COACT)
    ax3_r = ax3.twinx(); ax3_r.spines["top"].set_visible(False)
    ax3_r.plot(ns, vr_v, marker="s", lw=1.7, ls="--", color=C_STAGE1, label="Peak VRAM (MB)")
    ax3_r.set_ylabel("Peak VRAM (MB)", color=C_STAGE1)
    ax3_r.set_ylim(180, 260)
    ax3_r.tick_params(axis="y", labelcolor=C_STAGE1)
    ax3.set_title("GPU Scaling ($N=128\\to 10\\mathrm{k}$)", pad=8)
    _tag(ax3, "c", x=-0.17, y=1.05)

    save_pub_figure(fig, fig_dir / "fig6_bdg2_validation_and_scaling")


def main() -> None:
    rev = json.load(open(ROOT / "results" / "coact_major_revision_results.json"))
    p2 = json.load(open(ROOT / "results" / "coact_phase2_results.json"))
    p3 = json.load(open(ROOT / "results" / "coact_phase3_results.json"))
    fig_dir = ROOT / "figures"
    plot_fig2_fair_controls_and_error_decomp(rev, fig_dir)
    plot_fig3_tipping_and_ablation(rev, fig_dir)
    plot_fig4_lodo_fewshot(p2, fig_dir)
    plot_fig5_gemma3_and_speed(p2, p3, fig_dir)
    plot_fig6_bdg2_and_scale(rev, fig_dir)
    print("Regenerated Figures 2–6 with Major Revision P0/P1 data.")


if __name__ == "__main__":
    main()
