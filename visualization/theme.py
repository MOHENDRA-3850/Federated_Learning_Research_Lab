"""Centralized Nature / IEEE Transactions scientific visualization theme.

Color System:
- Background: Pure White (#FFFFFF)
- Secondary Background: Soft Gray (#F7F9FC)
- Primary Text: Deep Navy (#172B4D)
- Secondary Text: Slate Gray (#64748B)
- Primary Accent: Professional Blue (#356AE6)
- Secondary Accent: Muted Teal (#159D9A)
"""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SCIENTIFIC_COLORS: Dict[str, str] = {
    "bg": "#FFFFFF",
    "bg_alt": "#F7F9FC",
    "text": "#172B4D",
    "text_muted": "#64748B",
    "blue": "#356AE6",
    "teal": "#159D9A",
    "slate": "#475569",
    "amber": "#B45309",
    "grid": "#E2E8F0",
    "border": "#CBD5E1",
}

# Colorblind-friendly restrained multi-series palette (max 4 clients/series)
SERIES_PALETTE: List[str] = [
    "#356AE6",  # Professional Blue
    "#159D9A",  # Muted Teal
    "#475569",  # Slate
    "#B45309",  # Muted Ochre/Amber
]

# Scientific colormaps: sequential (0..1) and diverging (-1..1)
CMAP_SEQUENTIAL = LinearSegmentedColormap.from_list(
    "sci_seq", ["#F7F9FC", "#BFDBFE", "#356AE6", "#172B4D"]
)
CMAP_DIVERGING = LinearSegmentedColormap.from_list(
    "sci_div", ["#172B4D", "#356AE6", "#FFFFFF", "#E99572", "#9A3412"]
)


def apply_scientific_theme() -> None:
    """Apply consistent Nature/IEEE Matplotlib rcParams globally."""
    plt.rcParams.update(
        {
            "figure.facecolor": SCIENTIFIC_COLORS["bg"],
            "axes.facecolor": SCIENTIFIC_COLORS["bg"],
            "axes.edgecolor": SCIENTIFIC_COLORS["border"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": SCIENTIFIC_COLORS["text"],
            "axes.titlecolor": SCIENTIFIC_COLORS["text"],
            "text.color": SCIENTIFIC_COLORS["text"],
            "xtick.color": SCIENTIFIC_COLORS["text_muted"],
            "ytick.color": SCIENTIFIC_COLORS["text_muted"],
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": SCIENTIFIC_COLORS["bg_alt"],
            "legend.edgecolor": SCIENTIFIC_COLORS["border"],
            "grid.color": SCIENTIFIC_COLORS["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"],
            "savefig.dpi": 300,
            "savefig.facecolor": SCIENTIFIC_COLORS["bg"],
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Despine top/right borders and apply subtle scientific gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SCIENTIFIC_COLORS["border"])
    ax.spines["bottom"].set_color(SCIENTIFIC_COLORS["border"])
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> List[Path]:
    """Add subtle provenance caption and export at 300 DPI in PNG, SVG, and PDF."""
    fig.text(
        0.99,
        0.01,
        f"Provenance: {source_label}",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=SCIENTIFIC_COLORS["text_muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    saved: List[Path] = []
    stem = out_path.with_suffix("")
    for fmt in formats:
        target = stem.with_suffix(f".{fmt}")
        fig.savefig(target, dpi=300 if fmt == "png" else None, format=fmt)
        saved.append(target)
    plt.close(fig)
    return saved
