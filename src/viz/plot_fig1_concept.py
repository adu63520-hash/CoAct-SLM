"""Figure 1: Pure-Vector Concept Schematic (Micro -> Meso -> Macro).

Uses downloaded open-source SVG icons (FontAwesome 6 / Material Design Icons)
parsed directly into infinite-resolution Matplotlib vector PathPatches.
ZERO raster / AI-generated images. Enforces Times New Roman + STIX math.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import (
    Circle,
    Ellipse,
    PathPatch,
    Rectangle,
    Arc,
    FancyArrowPatch,
)

ROOT = Path("/home/liudeli/Documents/Paper/multiagent")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz.pub_style import apply_times_new_roman_style, save_pub_figure

ICON_DIR = ROOT / "assets" / "icons"

NAVY   = "#2B3F5C"
TEAL   = "#4D8B86"
TEAL_B = "#5B9A94"
TEAL_L = "#E3EEEE"
RED    = "#B36455"
BLUE_L = "#E8EEF4"
LINE   = "#D3DAE2"
INK    = "#1F2937"
MUT    = "#556070"

_TOKEN_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _arc_to_cubic(x0, y0, rx, ry, x_rot_deg, large_arc, sweep, x1, y1):
    """Convert SVG elliptical arc to cubic Bezier segments."""
    if rx == 0 or ry == 0 or (x0 == x1 and y0 == y1):
        return [(x1, y1)]
    phi = math.radians(x_rot_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x0 - x1) / 2.0, (y0 - y1) / 2.0
    x1p = cp * dx + sp * dy
    y1p = -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = (x1p ** 2) / (rx ** 2) + (y1p ** 2) / (ry ** 2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx ** 2 * ry ** 2 - rx ** 2 * y1p ** 2 - ry ** 2 * x1p ** 2)
    den = rx ** 2 * y1p ** 2 + ry ** 2 * x1p ** 2
    coef = math.sqrt(num / max(den, 1e-12))
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p) / ry
    cyp = coef * (-ry * x1p) / rx
    cx = cp * cxp - sp * cyp + (x0 + x1) / 2.0
    cy = sp * cxp + cp * cyp + (y0 + y1) / 2.0

    def _ang(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        mag = math.sqrt((ux ** 2 + uy ** 2) * (vx ** 2 + vy ** 2))
        a = math.acos(max(-1.0, min(1.0, dot / max(mag, 1e-12))))
        return -a if (ux * vy - uy * vx) < 0 else a

    t1 = _ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = _ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi

    segs = max(1, int(math.ceil(abs(dt) / (math.pi / 2.0))))
    d_seg = dt / segs
    out = []
    for k in range(segs):
        a0 = t1 + k * d_seg
        a1 = a0 + d_seg
        alpha = (4.0 / 3.0) * math.tan((a1 - a0) / 4.0)
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        pts = [
            (rx * (c0 - alpha * s0), ry * (s0 + alpha * c0)),
            (rx * (c1 + alpha * s1), ry * (s1 - alpha * c1)),
            (rx * c1, ry * s1),
        ]
        for px, py in pts:
            out.append((cp * (cxp + px) - sp * (cyp + py) + (x0 + x1) / 2.0,
                        sp * (cxp + px) + cp * (cyp + py) + (y0 + y1) / 2.0))
    return out


def load_svg_path(svg_file: Path) -> Tuple[MplPath, Tuple[float, float, float, float]]:
    txt = svg_file.read_text(encoding="utf-8")
    vb_m = re.search(r'viewBox="([^"]+)"', txt)
    vx, vy, vw, vh = [float(x) for x in vb_m.group(1).split()] if vb_m else (0, 0, 24, 24)
    d_m = re.search(r'\bd="([^"]+)"', txt)
    tokens = _TOKEN_RE.findall(d_m.group(1)) if d_m else []

    verts: List[Tuple[float, float]] = []
    codes: List[int] = []
    i = 0
    cmd = ""
    cx = cy = sx = sy = 0.0
    prev_c2x = prev_c2y = 0.0

    def _next():
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        if cmd in ("M", "m"):
            x, y = _next(), _next()
            if cmd == "m":
                x += cx; y += cy
            verts.append((x, y)); codes.append(MplPath.MOVETO)
            cx = sx = x; cy = sy = y
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = _next(), _next()
            if cmd == "l":
                x += cx; y += cy
            verts.append((x, y)); codes.append(MplPath.LINETO)
            cx, cy = x, y
        elif cmd in ("H", "h"):
            x = _next() + (cx if cmd == "h" else 0.0)
            verts.append((x, cy)); codes.append(MplPath.LINETO)
            cx = x
        elif cmd in ("V", "v"):
            y = _next() + (cy if cmd == "v" else 0.0)
            verts.append((cx, y)); codes.append(MplPath.LINETO)
            cy = y
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = [_next() for _ in range(6)]
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            verts.extend([(x1, y1), (x2, y2), (x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            prev_c2x, prev_c2y = x2, y2
            cx, cy = x, y
        elif cmd in ("S", "s"):
            x2, y2, x, y = [_next() for _ in range(4)]
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            x1, y1 = 2 * cx - prev_c2x, 2 * cy - prev_c2y
            verts.extend([(x1, y1), (x2, y2), (x, y)])
            codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
            prev_c2x, prev_c2y = x2, y2
            cx, cy = x, y
        elif cmd in ("A", "a"):
            rx, ry, rot, la, sw, x, y = [_next() for _ in range(7)]
            if cmd == "a":
                x += cx; y += cy
            pts = _arc_to_cubic(cx, cy, rx, ry, rot, int(la) != 0, int(sw) != 0, x, y)
            if len(pts) == 1:
                verts.append(pts[0]); codes.append(MplPath.LINETO)
            else:
                for pt in pts:
                    verts.append(pt); codes.append(MplPath.CURVE4)
            cx, cy = x, y
        elif cmd in ("Z", "z"):
            verts.append((sx, sy)); codes.append(MplPath.CLOSEPOLY)
            cx, cy = sx, sy
            cmd = ""
        else:
            i += 1
        if cmd not in ("C", "c", "S", "s"):
            prev_c2x, prev_c2y = cx, cy

    return MplPath(verts, codes), (vx, vy, vw, vh)


def place_svg_icon(ax, name: str, cx: float, cy: float, height: float, color: str, z: int = 5):
    """Place an open-source SVG icon centered at (cx, cy) with exact vector fidelity."""
    path, (vx, vy, vw, vh) = load_svg_path(ICON_DIR / f"{name}.svg")
    scale = height / vh
    v = path.vertices.copy()
    # Flip Y (SVG is Y-down) and center at (cx, cy)
    v[:, 0] = (v[:, 0] - (vx + vw / 2.0)) * scale + cx
    v[:, 1] = -(v[:, 1] - (vy + vh / 2.0)) * scale + cy
    ax.add_patch(PathPatch(MplPath(v, path.codes), facecolor=color, edgecolor="none", zorder=z))


def _big_arrow(ax, x0, y0, x1, y1, color=TEAL_B, lw=2.1, ls="-", rad=0.0, ms=13.5, z=5):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.36}",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw, linestyle=ls, zorder=z,
        )
    )


def build_fig1_concept(out_dir: Path) -> None:
    apply_times_new_roman_style(base_fontsize=9.4, dpi=300)
    fig, ax = plt.subplots(figsize=(11.6, 3.95), facecolor="#FFFFFF")
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 3.95)
    ax.axis("off")

    # Top hairline section headers
    headers = [
        (1.92, "a   Micro · Individual Reaction",    TEAL_B, 0.35, 3.48),
        (5.80, "b   Meso · Cooperative Interaction", NAVY,   4.12, 7.48),
        (9.68, "c   Macro · Emergent Systems",       RED,    8.08, 11.25),
    ]
    for cx, title, col, x0, x1 in headers:
        ax.plot([x0, x1], [3.42, 3.42], color=col, lw=1.65)
        ax.text(cx, 3.55, title, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=INK)

    # Clear bold inter-scale flow arrows (Micro -> Meso -> Macro)
    for x0, x1 in [(3.56, 4.18), (7.40, 8.02)]:
        _big_arrow(ax, x0, 2.02, x1, 2.02, color=NAVY, lw=2.3, ms=14.0, z=6)

    # =========================================================================
    # PANEL a: MICRO — Real FontAwesome / MDI walking agent + Shock + Clear Arrows
    # =========================================================================
    # Shockwave arcs + real lightning icon
    sx, sy = 0.80, 2.12
    for r, alp in [(0.42, 0.88), (0.64, 0.52), (0.86, 0.25)]:
        ax.add_patch(Arc((sx, sy), r * 2, r * 2, theta1=-36, theta2=36, color=RED, lw=1.7, alpha=alp, zorder=3))
    place_svg_icon(ax, "bolt", sx - 0.04, sy, height=0.62, color=RED, z=5)
    ax.text(sx - 0.02, sy - 0.44, "Shock $c'$", ha="center", va="top", fontsize=7.2, color=RED, style="italic", fontweight="bold")

    # Subtle ground ellipse + real crisp walking human icon!
    ax.add_patch(Ellipse((1.94, 1.30), 0.84, 0.12, facecolor="#E2E8F0", edgecolor="none", zorder=1))
    place_svg_icon(ax, "person_walk", 1.94, 2.06, height=1.52, color=NAVY, z=5)

    # Bold, unmistakable bifurcated response arrows
    _big_arrow(ax, 2.38, 2.00, 3.42, 1.66, color="#64748B", lw=1.75, ls="--", rad=-0.06, ms=11.5, z=4)
    ax.text(2.90, 1.50, r"static $\pi(\cdot\mid c)$", ha="center", va="top", fontsize=6.9, color="#475569", style="italic")

    _big_arrow(ax, 2.38, 2.12, 3.42, 2.60, color=TEAL_B, lw=2.6, rad=0.20, ms=13.5, z=5)
    ax.text(2.88, 2.66, r"adaptive $\Delta\pi$", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)

    # Compact counterfactual probability shift inset bar
    bx, by = 0.56, 0.90
    for i, (h0, h1) in enumerate([(0.36, 0.14), (0.18, 0.42), (0.12, 0.25)]):
        xx = bx + i * 0.22
        ax.add_patch(Rectangle((xx, by), 0.08, h0, facecolor="#CBD5E1", edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((xx + 0.09, by), 0.08, h1, facecolor=TEAL_B, edgecolor="none", zorder=4))
    ax.plot([bx - 0.04, bx + 0.65], [by, by], color=INK, lw=0.75)
    ax.text(bx + 0.30, by - 0.09, r"$c \to c'$ shift", ha="center", va="top", fontsize=6.7, color=MUT)

    # =========================================================================
    # PANEL b: MESO — Real person icons inside crisp Mean-Field cooperation ring
    # =========================================================================
    cx, cy = 5.80, 2.08
    ax.add_patch(Circle((cx, cy), 1.12, facecolor="#F5F8FC", edgecolor=NAVY, lw=1.1, ls="--", zorder=1))

    # Cooperative agent positions (x, y, icon_color, height) — spacious symmetric diamond around center
    agents = [
        (cx - 0.68, cy + 0.50, TEAL_B, 0.48),
        (cx + 0.68, cy + 0.50, NAVY,   0.48),
        (cx - 0.68, cy - 0.50, NAVY,   0.48),
        (cx + 0.68, cy - 0.50, TEAL_B, 0.48),
        (cx,        cy,        RED,    0.39),  # vulnerable agent at center being yielded to
    ]
    # Vulnerable agent subtle concentric awareness ripple (cleanly inside arrow endpoints)
    vx, vy = agents[4][0], agents[4][1]
    for r, alp in [(0.29, 0.45), (0.39, 0.22)]:
        ax.add_patch(Circle((vx, vy), r, facecolor="none", edgecolor=RED, lw=0.85, alpha=alp, zorder=2))

    # Clean, well-spaced outer cooperation arrows (exact radial padding, zero overlap)
    outer_links = [
        (0, 1,  0.00, NAVY,   1.45),  # top: yield/coordinate
        (1, 3,  0.00, TEAL_B, 1.45),  # right: signal
        (3, 2,  0.00, NAVY,   1.45),  # bottom: balance
        (2, 0,  0.00, TEAL_B, 1.45),  # left: inform
    ]
    for i, j, rad, col, lw in outer_links:
        x0, y0 = agents[i][0], agents[i][1]
        x1, y1 = agents[j][0], agents[j][1]
        dx, dy = x1 - x0, y1 - y0
        d = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / d, dy / d
        pad = 0.30
        _big_arrow(ax, x0 + ux * pad, y0 + uy * pad, x1 - ux * pad, y1 - uy * pad,
                   color=col, lw=lw, rad=rad, ms=8.5, z=3)

    # Clean straight diagonal support arrows pointing to vulnerable center node
    for i, col in [(0, TEAL_B), (1, NAVY)]:
        x0, y0 = agents[i][0], agents[i][1]
        x1, y1 = agents[4][0], agents[4][1]
        dx, dy = x1 - x0, y1 - y0
        d = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / d, dy / d
        _big_arrow(ax, x0 + ux * 0.29, y0 + uy * 0.29, x1 - ux * 0.26, y1 - uy * 0.26,
                   color=col, lw=1.35, ls="-", rad=0.0, ms=8.0, z=3)

    # White circular badges holding crisp FontAwesome person icons
    for ax_x, ax_y, col, ht in agents:
        rad = 0.24 if col != RED else 0.21
        ax.add_patch(Circle((ax_x, ax_y), rad, facecolor="#FFFFFF", edgecolor=col, lw=1.35, zorder=4))
        place_svg_icon(ax, "person_navy" if col == NAVY else ("person_teal" if col == TEAL_B else "person_red"),
                       ax_x, ax_y, height=ht * 0.64, color=col, z=5)

    # Clean bottom legend inside panel b
    ly = 0.78
    for lx, col, txt in [(4.66, NAVY, "agile / coord."), (5.68, TEAL_B, "yielding peer"), (6.72, RED, "vulnerable")]:
        ax.add_patch(Circle((lx, ly), 0.06, facecolor=col, edgecolor="none", zorder=5))
        ax.text(lx + 0.11, ly, txt, ha="left", va="center", fontsize=6.7, color=MUT)

    # =========================================================================
    # PANEL c: MACRO — Three real open-source SVG system emblems
    # =========================================================================
    # 1. EvacCoop
    place_svg_icon(ax, "building", 8.58, 2.86, height=0.80, color=NAVY, z=5)
    _big_arrow(ax, 8.46, 2.42, 8.16, 2.18, color=TEAL_B, lw=2.0, rad=-0.16, ms=9.5, z=5)
    _big_arrow(ax, 8.70, 2.42, 9.00, 2.18, color=TEAL_B, lw=2.0, rad=0.16, ms=9.5, z=5)
    ax.text(9.18, 2.96, "EvacCoop", ha="left", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(9.18, 2.71, "balanced exits & aid", ha="left", va="center", fontsize=6.6, color=MUT)

    # 2. CommonsShare
    place_svg_icon(ax, "water", 10.22, 1.84, height=0.58, color=TEAL_B, z=5)
    place_svg_icon(ax, "tree",  10.74, 1.94, height=0.66, color=TEAL, z=5)
    ax.text(9.78, 1.88, "CommonsShare", ha="right", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.text(9.78, 1.64, "shared pool & norms", ha="right", va="center", fontsize=6.6, color=MUT)

    # 3. GridCoord
    place_svg_icon(ax, "solar_home", 8.28, 1.06, height=0.66, color=NAVY, z=5)
    place_svg_icon(ax, "solar_home", 9.36, 1.06, height=0.66, color=NAVY, z=5)
    ax.add_patch(FancyArrowPatch((8.57, 1.16), (9.07, 1.16),
                                 arrowstyle="<|-|>,head_length=5.0,head_width=3.2",
                                 connectionstyle="arc3,rad=-0.22", color=RED, lw=1.7, zorder=6))
    ax.text(9.76, 1.16, "GridCoord", ha="left", va="center", fontsize=8.0, fontweight="bold", color=RED)
    ax.text(9.76, 0.91, "solar & load sharing", ha="left", va="center", fontsize=6.6, color=MUT)

    # Clean bottom strip
    ax.plot([0.35, 11.25], [0.54, 0.54], color=LINE, lw=0.75)
    ax.text(1.92, 0.29, "Context shock $c \\rightarrow c'$ triggers adaptive shift $\\Delta\\pi$\n(counterfactual reaction pretraining)",
            ha="center", va="center", fontsize=7.3, color=MUT)
    ax.text(5.80, 0.29, "Shared awareness, yielding & role division\n(masked agent prediction + ToM belief)",
            ha="center", va="center", fontsize=7.3, color=MUT)
    ax.text(9.68, 0.29, "Population-scale coordination across 3 domains\n(zero-shot BDG2 replay & Gemma 3 teams)",
            ha="center", va="center", fontsize=7.3, color=MUT)

    save_pub_figure(fig, out_dir / "fig1_concept_illustration")


if __name__ == "__main__":
    build_fig1_concept(ROOT / "figures")
    print("Generated vector fig1_concept_illustration using open-source SVG icons.")
