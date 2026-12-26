"""Render publication-grade pure-vector theory diagram:
(a) Dual-channel local-global collective organization (Eq. 2)
(b) Dual-timescale gated residual GRU memory fusion (Eq. 3)

Times New Roman + STIX math, low-saturation Morandi palette,
welded zero-gap solid arrowheads, Type-42 editable vector PDF + 300-DPI PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

# Low-saturation Morandi palette (consistent across all paper figures)
NAVY   = "#2B3F5C"
TEAL   = "#4D8B86"
SLATE  = "#7D6E83"
CORAL  = "#B36455"
OCHRE  = "#A67C52"
INK    = "#1F2937"
MUTED  = "#5B6472"
BORDER = "#94A3B8"
BG_SOFT = "#F6F7F9"
BG_TEAL = "#EEF4F3"
BG_NAVY = "#EEF1F6"
BG_CORAL = "#F7F0EE"
BG_OCHRE = "#F6F2EC"


def _box(ax, x, y, w, h, text, fc="#FFFFFF", ec=NAVY, lw=1.1, fs=7.6,
         color=INK, bold=False, r=0.12, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs, color=color,
        fontweight="bold" if bold else "normal",
        linespacing=1.22, zorder=zorder + 1,
    )
    return patch


def _arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.15, ls="-", head=0.13, hw=0.075, zorder=2):
    """Draw a crisp welded line + solid triangle arrowhead with ZERO gap."""
    dx, dy = x1 - x0, y1 - y0
    L = float(np.hypot(dx, dy))
    if L < 1e-6:
        return
    ux, uy = dx / L, dy / L
    # Stop shaft at base of triangle so stroke never pokes past tip
    bx, by = x1 - ux * head, y1 - uy * head
    ax.plot([x0, bx], [y0, by], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
    px, py = -uy * hw, ux * hw
    tri = Polygon(
        [(x1, y1), (bx + px, by + py), (bx - px, by - py)],
        closed=True, facecolor=color, edgecolor="none", zorder=zorder + 0.5,
    )
    ax.add_patch(tri)


def _polyline_arrow(ax, pts, color=NAVY, lw=1.15, ls="-", head=0.13, hw=0.075, zorder=2):
    """Orthogonal polyline ending with a welded solid triangle arrowhead."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    _arrow(ax, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls=ls, head=head, hw=hw, zorder=zorder)


def _circle_node(ax, cx, cy, r, label, fc, ec, lw=1.2, fs=7.6, color=INK, bold=True, zorder=4):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", zorder=zorder + 1)
    return c


def build_fig_theory(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=8.8)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.35),
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.14},
    )
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10.0)
        ax.set_ylim(0, 6.4)
        ax.set_aspect("equal")
        ax.axis("off")

    # =========================================================================
    # PANEL (a): Collective Organization — Dual-Channel Coupling (Eq. 2)
    # =========================================================================
    ax1.text(0.15, 6.18, "a", fontsize=11.5, fontweight="bold", color=INK, va="center", ha="left")
    ax1.text(0.65, 6.18, "Collective organization: dual-channel coupling (Eq. 2)",
             fontsize=9.4, fontweight="bold", color=INK, va="center", ha="left")

    # Subtle outer frame for Panel a
    frame_a = FancyBboxPatch((0.15, 0.25), 9.7, 5.55, boxstyle="round,pad=0.02,rounding_size=0.18",
                             facecolor=BG_SOFT, edgecolor="#D8DEE6", lw=0.9, zorder=0)
    ax1.add_patch(frame_a)

    # Top-left sub-zone: Micro–Meso Dyadic Neighborhood (Top-K)
    zone_dyad = FancyBboxPatch((0.55, 2.95), 4.25, 2.45, boxstyle="round,pad=0.02,rounding_size=0.14",
                               facecolor=BG_TEAL, edgecolor=TEAL, lw=0.9, ls="--", zorder=1)
    ax1.add_patch(zone_dyad)
    ax1.text(2.68, 5.15, r"Micro–meso: top-$K$ neighborhood $\mathcal{N}_i^t$",
             ha="center", va="center", fontsize=6.7, color=TEAL, fontweight="bold", zorder=2)

    # Focal agent i + 4 neighbors
    fi_x, fi_y = 2.68, 3.92
    nbrs = [(1.30, 4.45, "$j_1$"), (1.35, 3.40, "$j_2$"), (4.05, 4.45, "$j_3$"), (4.00, 3.40, "$j_4$")]
    for nx, ny, lbl in nbrs:
        _arrow(ax1, nx, ny, fi_x + (nx - fi_x) * 0.30, fi_y + (ny - fi_y) * 0.30,
               color=TEAL, lw=1.1, head=0.12, hw=0.068, zorder=3)
        _circle_node(ax1, nx, ny, 0.30, lbl, fc="#FFFFFF", ec=TEAL, lw=1.0, fs=7.2, color=NAVY, bold=False)
    _circle_node(ax1, fi_x, fi_y, 0.38, "$i$", fc=NAVY, ec=NAVY, lw=1.2, fs=8.5, color="#FFFFFF")

    # Bottom-left sub-zone: Meso–Macro Empirical Population Distribution
    zone_mf = FancyBboxPatch((0.55, 1.05), 4.25, 1.55, boxstyle="round,pad=0.02,rounding_size=0.14",
                             facecolor=BG_OCHRE, edgecolor=OCHRE, lw=0.9, ls="--", zorder=1)
    ax1.add_patch(zone_mf)
    ax1.text(2.68, 2.34, r"Meso–macro: population $\mu_N^t$",
             ha="center", va="center", fontsize=6.7, color=OCHRE, fontweight="bold", zorder=2)

    # Tiny crowd dots symbolizing N agents -> mean-field bar u
    rng = np.random.default_rng(7)
    dx_pts = rng.uniform(0.95, 2.75, 14)
    dy_pts = rng.uniform(1.30, 2.02, 14)
    ax1.scatter(dx_pts, dy_pts, s=22, color=OCHRE, alpha=0.55, edgecolors="#FFFFFF", linewidths=0.4, zorder=3)
    _arrow(ax1, 2.88, 1.66, 3.36, 1.66, color=OCHRE, lw=1.05, head=0.11, hw=0.062)
    _box(ax1, 3.40, 1.32, 1.16, 0.68, r"$\bar{u}^{(\ell-1)}$" + "\nmean", fc="#FFFFFF", ec=OCHRE, lw=1.0, fs=6.9, color=INK)

    # Right side: Two channel operator blocks -> Sum -> Norm -> u_i^(l)
    _box(ax1, 5.45, 3.56, 1.95, 0.78, "Sparse Peer\n" + r"$\mathrm{Attn}(u_i, \{u_j\})$", fc="#FFFFFF", ec=TEAL, lw=1.15, fs=7.2, color=INK)
    _box(ax1, 5.45, 1.28, 1.95, 0.78, "Mean-Field\n" + r"$\gamma_i^{(\ell)} \odot \phi(\bar{u})$", fc="#FFFFFF", ec=OCHRE, lw=1.15, fs=7.2, color=INK)

    # Connectors into operator blocks
    _arrow(ax1, 4.82, 3.95, 5.43, 3.95, color=TEAL, lw=1.2)
    _arrow(ax1, 4.82, 1.67, 5.43, 1.67, color=OCHRE, lw=1.2)

    # Residual skip line from top of focal agent zone down to sum
    _polyline_arrow(ax1, [(2.68, 5.42), (2.68, 5.56), (8.20, 5.56), (8.20, 3.23)],
                    color=MUTED, lw=1.0, ls=":", head=0.11, hw=0.06)
    ax1.text(5.45, 5.65, r"residual $u_i^{(\ell-1)}$", ha="center", va="bottom", fontsize=6.9, color=MUTED)

    # Sum circle + Norm + output
    _circle_node(ax1, 8.20, 2.86, 0.34, "+", fc="#FFFFFF", ec=NAVY, lw=1.2, fs=12.0, color=NAVY)
    _polyline_arrow(ax1, [(7.42, 3.95), (7.86, 3.95), (8.05, 3.16)], color=TEAL, lw=1.15)
    _polyline_arrow(ax1, [(7.42, 1.67), (7.86, 1.67), (8.05, 2.56)], color=OCHRE, lw=1.15)

    _box(ax1, 8.78, 2.48, 0.86, 0.76, "Norm\n" + r"$u_i^{(\ell)}$", fc=NAVY, ec=NAVY, lw=1.1, fs=7.3, color="#FFFFFF", bold=True)
    _arrow(ax1, 8.55, 2.86, 8.76, 2.86, color=NAVY, lw=1.2)

    # Bottom 3 theoretical property pills
    pills = [
        (0.55, 2.95, "Permutation equivariant"),
        (3.68, 2.65, "Scale-invariant ($N$)"),
        (6.51, 3.12, r"Symmetry breaking $(p_i, h_i^t)$"),
    ]
    for px, pw, ptxt in pills:
        _box(ax1, px, 0.42, pw, 0.42, ptxt, fc=BG_NAVY, ec="#B9C4D4", lw=0.8, fs=6.6, color=NAVY, bold=True, r=0.10)

    # =========================================================================
    # PANEL (b): Dual-Timescale Memory Fusion — Gated Residual GRU (Eq. 3)
    # =========================================================================
    ax2.text(0.15, 6.18, "b", fontsize=11.5, fontweight="bold", color=INK, va="center", ha="left")
    ax2.text(0.65, 6.18, "Dual-timescale memory fusion: gated residual GRU (Eq. 3)",
             fontsize=9.4, fontweight="bold", color=INK, va="center", ha="left")

    frame_b = FancyBboxPatch((0.15, 0.25), 9.7, 5.55, boxstyle="round,pad=0.02,rounding_size=0.18",
                             facecolor=BG_SOFT, edgecolor="#D8DEE6", lw=0.9, zorder=0)
    ax2.add_patch(frame_b)

    # Input node z_i^t
    _box(ax2, 0.48, 3.18, 1.32, 0.90, "Backbone\n" + r"$z_i^t = u_i^{(L)}$", fc="#FFFFFF", ec=NAVY, lw=1.2, fs=7.3, bold=True)

    # Top FAST PATH (instant shock reactivity)
    fast_band = FancyBboxPatch((2.14, 4.18), 5.44, 0.94, boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor=BG_TEAL, edgecolor=TEAL, lw=0.85, ls="--", zorder=1)
    ax2.add_patch(fast_band)
    ax2.text(4.86, 4.82, "Fast path: direct residual (instant shock reactivity)",
             ha="center", va="center", fontsize=6.5, color=TEAL, fontweight="bold")
    _polyline_arrow(ax2, [(1.82, 3.82), (2.06, 3.82), (2.06, 4.42), (7.95, 4.42), (7.95, 3.96)],
                    color=TEAL, lw=1.35)

    # Bottom SLOW PATH (persistent per-agent memory)
    slow_band = FancyBboxPatch((2.14, 1.02), 5.44, 2.58, boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor=BG_CORAL, edgecolor=CORAL, lw=0.85, ls="--", zorder=1)
    ax2.add_patch(slow_band)
    ax2.text(4.86, 3.38, "Slow path: persistent per-agent memory",
             ha="center", va="center", fontsize=6.5, color=CORAL, fontweight="bold")

    # Inside slow path: tanh -> GRUCell -> h_i^t
    _box(ax2, 2.38, 1.88, 1.28, 0.72, r"$\tanh(W_{\mathrm{in}} z_i^t)$", fc="#FFFFFF", ec=CORAL, lw=1.05, fs=6.9)
    _box(ax2, 4.02, 1.80, 1.32, 0.88, "Shared\nGRU Cell\n" + r"($d_m=64$)", fc=CORAL, ec=CORAL, lw=1.1, fs=7.0, color="#FFFFFF", bold=True)
    _box(ax2, 5.72, 1.88, 0.90, 0.72, r"$h_i^t$", fc="#FFFFFF", ec=CORAL, lw=1.15, fs=8.0, color=CORAL, bold=True)

    # Split from z_i^t into tanh
    _polyline_arrow(ax2, [(1.82, 3.44), (2.06, 3.44), (2.06, 2.24), (2.36, 2.24)], color=CORAL, lw=1.2)
    _arrow(ax2, 3.68, 2.24, 4.00, 2.24, color=CORAL, lw=1.2)
    _arrow(ax2, 5.36, 2.24, 5.70, 2.24, color=CORAL, lw=1.2)

    # Persistent memory loop h_i^{t-1} -> GRU -> h_i^t
    _box(ax2, 3.92, 1.15, 1.54, 0.40, r"$h_i^{t-1}$ (prev. step)", fc="#FFFFFF", ec=CORAL, lw=0.85, fs=6.1, color=MUTED, r=0.08)
    _arrow(ax2, 4.68, 1.56, 4.68, 1.78, color=CORAL, lw=1.05, head=0.10, hw=0.058)
    _polyline_arrow(ax2, [(6.17, 1.86), (6.17, 1.35), (5.48, 1.35)], color=CORAL, lw=1.0, ls=":", head=0.10, hw=0.058)

    # Gated fusion: Gate node + Projection W_p + Multiply circle + Sum circle
    _box(ax2, 6.22, 2.75, 1.24, 0.44, r"$g=\sigma(W_g[z\|h])$", fc=BG_NAVY, ec=NAVY, lw=0.95, fs=5.7, color=NAVY, r=0.08)
    _box(ax2, 6.72, 1.88, 0.72, 0.72, r"$W_p h_i^t$", fc="#FFFFFF", ec=NAVY, lw=1.0, fs=6.6)

    _polyline_arrow(ax2, [(6.10, 2.62), (6.10, 2.97), (6.20, 2.97)], color=NAVY, lw=0.95, head=0.09, hw=0.052)
    _arrow(ax2, 6.64, 2.24, 6.70, 2.24, color=NAVY, lw=1.0, head=0.08, hw=0.048)

    # Multiply node
    _circle_node(ax2, 7.95, 2.24, 0.28, r"$\odot$", fc="#FFFFFF", ec=NAVY, lw=1.15, fs=11.0, color=NAVY)
    _arrow(ax2, 7.46, 2.24, 7.65, 2.24, color=NAVY, lw=1.1)
    _polyline_arrow(ax2, [(7.48, 2.97), (7.74, 2.97), (7.86, 2.50)], color=NAVY, lw=1.05, head=0.10, hw=0.058)

    # Sum node combining fast z_i^t and gated memory
    _circle_node(ax2, 7.95, 3.63, 0.31, "+", fc="#FFFFFF", ec=NAVY, lw=1.2, fs=12.0, color=NAVY)
    _arrow(ax2, 7.95, 2.54, 7.95, 3.30, color=NAVY, lw=1.15)

    # Output node h~_i^t -> Heads
    _box(ax2, 8.50, 3.16, 1.12, 0.94, r"$\tilde{h}_i^t$" + "\nAction\nIntent / PAP",
         fc=NAVY, ec=NAVY, lw=1.1, fs=6.9, color="#FFFFFF", bold=True)
    _arrow(ax2, 8.28, 3.63, 8.48, 3.63, color=NAVY, lw=1.2)

    # Bottom summary pill: linear state memory scaling
    _box(ax2, 0.55, 0.42, 8.95, 0.42,
         r"Shared $\theta$ across $N$ agents  |  Memory $O(N d_m)$:  $10{,}000 \times 64$ FP16 = $1.28$ MB",
         fc=BG_NAVY, ec="#B9C4D4", lw=0.8, fs=6.3, color=NAVY, bold=True, r=0.10)

    save_pub_figure(fig, out_dir / "fig_theory_org_memory")
    print(f"Generated fig_theory_org_memory (PDF + PNG) in {out_dir}")


if __name__ == "__main__":
    build_fig_theory(ROOT / "figures")
