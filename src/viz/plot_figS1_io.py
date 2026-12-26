"""Supplementary Figure S1: Detailed Input-Output Schema of CoAct.

Shows EVERY exact discrete input field (12 fields, cardinality), EVERY continuous
scalar (8 scalars per domain), exact embedding/backbone tensor shapes, and EVERY
output head + domain action mapping across EvacCoop, CommonsShare, and GridCoord.
Pure vector Matplotlib with welded solid Polygon arrowheads, low-saturation Morandi
palette, and 100% Times New Roman + STIX math.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

NAVY   = "#2B3F5C"
TEAL   = "#4D8B86"
TEAL_D = "#3E7570"
RED    = "#B36455"
PLUM   = "#7D6E83"
SAND   = "#A67C52"
SLATE  = "#7B8694"
LINE   = "#D3DAE2"
BG     = "#F6F8FA"
INK    = "#1F2937"
MUT    = "#556070"


def _rect(ax, x, y, w, h, fc="#FFFFFF", ec=NAVY, lw=0.75, ls="-", z=2):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def _h_arr(ax, x0, x1, y, color=NAVY, lw=1.2, hl=0.14, hw=0.075, z=5):
    ax.plot([x0, x1 - hl], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z)
    ax.add_patch(Polygon([(x1, y), (x1 - hl, y + hw), (x1 - hl, y - hw)], closed=True, facecolor=color, edgecolor="none", zorder=z + 1))


def build_figS1(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.6, dpi=300)
    fig, ax = plt.subplots(figsize=(12.2, 6.2), facecolor="#FFFFFF")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.10, 5.90, "Supplementary Fig. 1  |  Exact Input–Output Tensor Specification of CoAct (2.08M Parameters)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK)
    ax.plot([0.24, 11.96], [5.68, 5.68], color=INK, lw=0.9)

    # Column headers
    for cx, txt in [
        (2.10, "A.  Model Inputs  (per agent $i$, step $t$)"),
        (6.05, "B.  Tensor Shapes & Backbone"),
        (9.95, "C.  Model Outputs & Domain Action Mapping"),
    ]:
        ax.text(cx, 5.45, txt, ha="center", va="center", fontsize=8.6, fontweight="bold", color=NAVY)

    # =========================================================================
    # COL A: ALL 12 Discrete Fields + ALL 8 Continuous Scalars
    # =========================================================================
    _rect(ax, 0.28, 2.26, 3.68, 2.98, fc="#FAFBFC", ec=LINE, lw=0.8)
    ax.text(0.40, 5.06, "12 Discrete Structured Fields   tokens $\\in \\mathbb{Z}^{B\\times N\\times 12}$",
            ha="left", va="center", fontsize=7.2, fontweight="bold", color=INK)

    disc_rows = [
        ("CTX",  TEAL, "0. domain_id(3)  1. urgency(5)  2. cap/stock(5)  3. shock(4)"),
        ("SELF", NAVY, "4. role_trait(4)  5. coop_disp(3)  6. local_state(5)"),
        ("PEER", PLUM, "7. density(5)  8. peer_coop(5)  9. dominant_intent(8)"),
        ("TEAM", SAND, "10. episode_phase(4)  11. team_balance(5)"),
    ]
    ry = 4.52
    for seg, col, txt in disc_rows:
        _rect(ax, 0.40, ry, 0.50, 0.36, fc=col, ec=col, lw=0.3)
        ax.text(0.65, ry + 0.18, seg, ha="center", va="center", fontsize=6.6, fontweight="bold", color="#FFFFFF")
        _rect(ax, 0.90, ry, 2.94, 0.36, fc="#FFFFFF", ec=LINE, lw=0.6)
        ax.text(0.98, ry + 0.18, txt, ha="left", va="center", fontsize=5.65, color=MUT)
        ry -= 0.48
    ax.text(0.42, 2.48, "Each field embeds to $\\mathbb{R}^{48}$  $\\rightarrow$  concat ($\\mathbb{R}^{576}$)  $\\rightarrow$  linear ($\\mathbb{R}^{192}$)",
            ha="left", va="center", fontsize=6.2, style="italic", color=TEAL_D)

    # Continuous scalars box
    _rect(ax, 0.28, 0.58, 3.68, 1.50, fc="#FAFBFC", ec=NAVY, lw=0.8, ls="--")
    ax.text(0.40, 1.88, "8 Continuous Scalars   cont $\\in \\mathbb{R}^{B\\times N\\times 8}$",
            ha="left", va="center", fontsize=7.2, fontweight="bold", color=NAVY)
    cont_txt = [
        ("EvacCoop:",     "hazA, hazB, loadA, loadB, urgency, prog, speed, active"),
        ("CommonsShare:", "stock, regen, coop, norm, scarcity, need, overdraw, t/T"),
        ("GridCoord:",    "load, price, solar, cap, stress, SOC, backlog, deadline"),
    ]
    cy = 1.50
    for dtag, fields in cont_txt:
        ax.text(0.42, cy, dtag, ha="left", va="center", fontsize=6.2, fontweight="bold", color=INK)
        ax.text(1.28, cy, fields, ha="left", va="center", fontsize=5.95, color=MUT)
        cy -= 0.30
    ax.text(0.42, 0.69, "2-layer SiLU MLP ($8 \\rightarrow 192 \\rightarrow 192$)  +  mask $[B,N,6]$ & peer_idx $[B,N,4]$",
            ha="left", va="center", fontsize=5.55, style="italic", color=MUT)

    # Orthogonal collector bus -> Col B (aimed directly at Input Fusion + LayerNorm!)
    ax.plot([3.96, 4.18], [3.75, 3.75], color=SLATE, lw=1.0)
    ax.plot([3.96, 4.18], [1.33, 1.33], color=SLATE, lw=1.0)
    ax.plot([4.18, 4.18], [1.33, 4.50], color=SLATE, lw=1.0)
    _h_arr(ax, 4.18, 4.60, 4.50, color=INK, lw=1.25)

    # =========================================================================
    # COL B: Compact Architecture Tensor Flow
    # =========================================================================
    blocks = [
        (4.62, 4.14, 2.86, 0.72, BG,        NAVY, "Input Fusion + LayerNorm", r"$\mathbf{H}^{(0)} \in \mathbb{R}^{B\times N\times 192}$  (20% [MASK] during MAP)"),
        (4.62, 3.00, 2.86, 0.86, "#EFF6F5", TEAL, "Dual-Channel Block  ($\\times 4$ layers)", "Top-$K=4$ peer attn (4 heads)  $+$  gated Mean-Field\n+ residual + Pre-Norm FFN ($192 \\to 576 \\to 192$)"),
        (4.62, 2.00, 2.86, 0.66, BG,        NAVY, "Final LayerNorm", r"$\mathbf{H}^{(4)} \in \mathbb{R}^{B\times N\times 192}$"),
        (4.62, 0.72, 2.86, 0.96, "#F7F3EE", SAND, "Training Hyperparameters", "AdamW · lr $1.5\\times 10^{-3}$ · wd $10^{-2}$ · bs 128\n12--14 epochs · Cosine LR · 2,082,800 params\nAMD Radeon 8060S (219 MB peak VRAM @ 10k)"),
    ]
    for x, y, w, h, fc, ec, title, desc in blocks:
        _rect(ax, x, y, w, h, fc=fc, ec=ec, lw=0.85)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center", fontsize=7.3, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + (h - 0.30) / 2, desc, ha="center", va="center", fontsize=6.15, color=MUT)

    # Vertical welded arrows between stacked backbone blocks
    ax.plot([6.05, 6.05], [4.14, 3.96], color=NAVY, lw=1.15)
    ax.add_patch(Polygon([(6.05, 3.86), (5.98, 3.98), (6.12, 3.98)], closed=True, facecolor=NAVY, edgecolor="none", zorder=5))
    ax.plot([6.05, 6.05], [3.00, 2.76], color=NAVY, lw=1.15)
    ax.add_patch(Polygon([(6.05, 2.66), (5.98, 2.78), (6.12, 2.78)], closed=True, facecolor=NAVY, edgecolor="none", zorder=5))

    # Branch bus from Col B -> Col C
    ax.plot([7.48, 7.82], [2.33, 2.33], color=INK, lw=1.2)
    ax.plot([7.82, 7.82], [1.45, 4.46], color=SLATE, lw=1.0)
    _h_arr(ax, 7.82, 8.10, 4.46, color=NAVY, lw=1.1)
    _h_arr(ax, 7.82, 8.10, 2.40, color=TEAL_D, lw=1.1)
    _h_arr(ax, 7.82, 8.10, 1.45, color=PLUM, lw=1.1)

    # =========================================================================
    # COL C: Three Output Heads + Complete Action Index Mapping Table
    # =========================================================================
    _rect(ax, 8.12, 2.98, 3.80, 2.26, fc="#FFFFFF", ec=NAVY, lw=0.9)
    _rect(ax, 8.12, 4.90, 3.80, 0.34, fc=NAVY, ec=NAVY, lw=0.4)
    ax.text(10.02, 5.07, "Action Head   logits $\\in \\mathbb{R}^{B\\times N\\times 6}$  (masked softmax)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF")

    act_rows = [
        ("id", "EvacCoop",       "CommonsShare",    "GridCoord"),
        ("0",  "move_exit_A",    "conserve_zero",   "run_now"),
        ("1",  "move_exit_B",    "withdraw_low",    "defer_short"),
        ("2",  "safe_shelter",   "withdraw_fair",   "defer_long"),
        ("3",  "yield_vuln.",    "withdraw_high",   "discharge_share"),
        ("4",  "assist_peer",    "contribute_pool", "shed_nonessent."),
        ("5",  "warn_reroute",   "norm_warn",       "charge_surplus"),
    ]
    ay = 4.66
    for r_i, (aid, e_t, c_t, g_t) in enumerate(act_rows):
        fw = "bold" if r_i == 0 else "normal"
        fc_t = INK if r_i == 0 else MUT
        ax.text(8.30, ay, aid, ha="center", va="center", fontsize=6.0, fontweight=fw, color=fc_t)
        ax.text(8.98, ay, e_t, ha="center", va="center", fontsize=5.9, fontweight=fw, color=RED if r_i == 0 else fc_t)
        ax.text(10.06, ay, c_t, ha="center", va="center", fontsize=5.9, fontweight=fw, color=TEAL_D if r_i == 0 else fc_t)
        ax.text(11.24, ay, g_t, ha="center", va="center", fontsize=5.9, fontweight=fw, color=NAVY if r_i == 0 else fc_t)
        if r_i == 0:
            ax.plot([8.20, 11.84], [ay - 0.12, ay - 0.12], color=LINE, lw=0.7)
        ay -= 0.26

    # Intent Head
    _rect(ax, 8.12, 2.02, 3.80, 0.74, fc="#FFFFFF", ec=TEAL, lw=0.9)
    _rect(ax, 8.12, 2.02, 0.14, 0.74, fc=TEAL, ec=TEAL, lw=0.3)
    ax.text(8.38, 2.52, "Intent / Message Head   $\\in \\mathbb{R}^{B\\times N\\times 8}$", ha="left", va="center", fontsize=7.0, fontweight="bold", color=TEAL_D)
    ax.text(8.38, 2.24, "Compact discrete protocol broadcast to PEER segment at step $t+1$.", ha="left", va="center", fontsize=6.0, color=MUT)

    # PAP Head
    _rect(ax, 8.12, 1.06, 3.80, 0.74, fc="#FFFFFF", ec=PLUM, lw=0.9)
    _rect(ax, 8.12, 1.06, 0.14, 0.74, fc=PLUM, ec=PLUM, lw=0.3)
    ax.text(8.38, 1.56, "Peer Action Prediction (PAP) Head   $\\in \\mathbb{R}^{B\\times N\\times 6}$", ha="left", va="center", fontsize=7.0, fontweight="bold", color=PLUM)
    ax.text(8.38, 1.28, "Predicts mean next-step action distribution of top-$K=4$ peers.", ha="left", va="center", fontsize=6.0, color=MUT)

    ax.plot([0.24, 11.96], [0.36, 0.36], color=LINE, lw=0.75)
    ax.text(6.10, 0.18, "Note: SFT-Transformer baselines share the exact same encoder, layer count, width, and heads with both peer attention and mean-field branches disabled.",
            ha="center", va="center", fontsize=6.4, style="italic", color=MUT)

    save_pub_figure(fig, out_dir / "figS1_io_detail")


if __name__ == "__main__":
    build_figS1(ROOT / "figures")
    print("Generated figS1_io_detail (PDF + PNG)")
