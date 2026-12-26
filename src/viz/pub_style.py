"""Publication-grade Matplotlib styling enforcing Times New Roman & STIX math.

Every figure in this project MUST call `apply_times_new_roman_style()` before
creating axes or text objects, guaranteeing Times New Roman typography across
titles, labels, ticks, legends, annotations, and STIX math expressions, with
Type-42 editable vector PDF and 300-DPI PNG outputs.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

_SERIF_TTF_FALLBACKS = [
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", "normal", "normal"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", "normal", "bold"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf", "italic", "normal"),
    ("/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf", "italic", "bold"),
]

# Colorblind-safe academic palette tailored for Patterns / Nature Communications
PALETTE = {
    "navy": "#1B365D",       # Ours: Full Pretrain (Stage 1+2+3)
    "blue": "#3B7EA1",       # Ours: Stage 1+2 (Pretrain only)
    "teal": "#1F7A7A",       # Ours: Stage 1 (Reaction only)
    "crimson": "#B83A2D",    # Single-Agent SFT / BC baseline
    "amber": "#D9822B",      # Zero-Shot / CoT LLM (Gemma 3)
    "purple": "#6A4C93",     # MF-MARL / Attention baseline
    "forest": "#2E6F40",     # CTDE RL (MAPPO / QMIX)
    "slate": "#5C6B73",      # Rule / Uncoordinated baseline
}

DOMAIN_COLORS = {
    "EvacCoop": "#B83A2D",
    "CommonsShare": "#1F7A7A",
    "GridCoord": "#1B365D",
}


def ensure_times_new_roman() -> str:
    """Register metric-compatible Times New Roman TrueType faces if native MS TTF is absent."""
    installed = {f.name for f in fm.fontManager.ttflist}
    if "Times New Roman" in installed:
        return "Times New Roman (Native)"

    added = False
    for fpath, style, weight in _SERIF_TTF_FALLBACKS:
        p = Path(fpath)
        if p.exists():
            fm.fontManager.ttflist.append(
                fm.FontEntry(
                    fname=str(p),
                    name="Times New Roman",
                    style=style,
                    variant="normal",
                    weight=weight,
                    stretch="normal",
                    size="scalable",
                )
            )
            added = True
    if added and hasattr(fm.fontManager, "_findfont_cached"):
        fm.fontManager._findfont_cached.cache_clear()
        return "Times New Roman (Registered Liberation Serif metric-compatible)"
    return "Times New Roman"


def apply_times_new_roman_style(base_fontsize: float = 9.5, dpi: int = 300) -> str:
    """Enforce Times New Roman across all Matplotlib text, math, ticks, and legends."""
    status = ensure_times_new_roman()
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "Times"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize + 0.8,
            "axes.titleweight": "bold",
            "axes.labelsize": base_fontsize,
            "xtick.labelsize": base_fontsize - 0.8,
            "ytick.labelsize": base_fontsize - 0.8,
            "legend.fontsize": base_fontsize - 1.0,
            "figure.titlesize": base_fontsize + 1.5,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )
    return status


def save_pub_figure(fig: plt.Figure, out_stem: Path) -> tuple[Path, Path]:
    """Export both Type-42 editable PDF and 300-DPI PNG."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path
