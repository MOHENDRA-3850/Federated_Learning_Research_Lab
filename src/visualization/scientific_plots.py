"""Publication-grade 300-DPI PNG/SVG/PDF scientific plotting library (Part 10).

All functions operate strictly on real experimental arrays/records and never fabricate data.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.theme import (
    CMAP_DIVERGING,
    CMAP_SEQUENTIAL,
    SCIENTIFIC_COLORS as C,
    SERIES_PALETTE,
    apply_scientific_theme,
    save_figure,
    style_axes,
)

ALGORITHM_COLORS: Dict[str, str] = {
    "FedAvg": "#356AE6",
    "FedProx": "#159D9A",
    "SCAFFOLD": "#475569",
    "FedBN": "#0F766E",
    "FedDF": "#1D4ED8",
    "FedMD": "#64748B",
    "FCCL": "#0284C7",
    "FCCL+": "#1E40AF",
    "FedHARM": "#0D9488",
    "FedFoA": "#B45309",
    "MAPSeg": "#334155",
    "SOLO": "#94A3B8",
}


def plot_multi_seed_curves(
    series_by_algo: Dict[str, List[Sequence[float]]],
    rounds: Sequence[int],
    ylabel: str,
    title: str,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> Optional[List[Path]]:
    """Plot mean +- 95% CI curves across seeds for one or more algorithms."""
    if not series_by_algo or not rounds:
        return None
    apply_scientific_theme()
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    style_axes(ax, grid_axis="y")
    r_arr = np.asarray(rounds)
    for idx, (algo, runs) in enumerate(series_by_algo.items()):
        if not runs:
            continue
        arr = np.asarray(runs, dtype=np.float64)
        mean = arr.mean(axis=0)
        color = ALGORITHM_COLORS.get(algo, SERIES_PALETTE[idx % len(SERIES_PALETTE)])
        ax.plot(r_arr, mean, marker="o", markersize=4.5, linewidth=2.0, color=color, label=algo)
        if arr.shape[0] > 1:
            se = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ci = 1.96 * se
            ax.fill_between(r_arr, mean - ci, mean + ci, color=color, alpha=0.14)
    ax.set_title(title, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel(ylabel)
    ax.set_xticks(r_arr)
    ax.legend(loc="best", ncol=2)
    return save_figure(fig, out_path, source_label, formats=formats)


def plot_svd_spectrum(
    singular_values: np.ndarray,
    title: str,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> Optional[List[Path]]:
    """Plot SVD singular-value spectrum and cumulative explained variance."""
    sv = np.asarray(singular_values, dtype=np.float64).ravel()
    if sv.size == 0:
        return None
    apply_scientific_theme()
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axes(ax, grid_axis="y")
    idx = np.arange(1, len(sv) + 1)
    ax.bar(idx, sv, width=0.6, color=C["blue"], alpha=0.88, label="Singular Value")
    cum_var = np.cumsum(sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12) * 100.0
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.plot(idx, cum_var, color=C["teal"], marker="o", markersize=4, linewidth=1.8, label="Cumulative Energy (%)")
    ax2.set_ylabel("Cumulative Energy (%)")
    ax2.set_ylim(0, 105)
    ax.set_title(title, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Component Index")
    ax.set_ylabel("Singular Value")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    return save_figure(fig, out_path, source_label, formats=formats)


def plot_qr_decomposition(
    Q: np.ndarray,
    R: np.ndarray,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> Optional[List[Path]]:
    """Visualize Q^T Q orthogonality error and upper-triangular R factor."""
    if Q.size == 0 or R.size == 0:
        return None
    apply_scientific_theme()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    qtq = Q.T @ Q
    im0 = axes[0].imshow(qtq, cmap=CMAP_DIVERGING, vmin=-1.0, vmax=1.0, aspect="equal")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(r"$Q^\top Q$ Orthogonality Check", fontweight="bold", loc="left")
    axes[0].set_xlabel("Basis Index")
    axes[0].set_ylabel("Basis Index")

    im1 = axes[1].imshow(R, cmap=CMAP_DIVERGING, aspect="equal")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(r"Upper-Triangular Factor $R$", fontweight="bold", loc="left")
    axes[1].set_xlabel("Column")
    axes[1].set_ylabel("Row")
    return save_figure(fig, out_path, source_label, formats=formats)


def plot_pca_embeddings(
    features: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> Optional[List[Path]]:
    """Compute exact 2D PCA projection via SVD (zero extra dependencies) and plot."""
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 2:
        return None
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ vt[:2].T
    var_ratio = (s[:2] ** 2) / max(float(np.sum(s ** 2)), 1e-12) * 100.0

    apply_scientific_theme()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    style_axes(ax, grid_axis="both")
    unique_labels = np.unique(y)
    for idx, cls in enumerate(unique_labels[:10]):
        mask = y == cls
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=22, alpha=0.82,
            color=SERIES_PALETTE[idx % len(SERIES_PALETTE)] if len(unique_labels) <= 4 else plt.cm.tab10(idx % 10),
            label=f"Class {cls}",
        )
    ax.set_title(title, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% var)")
    ax.legend(loc="best", ncol=2, fontsize=8)
    return save_figure(fig, out_path, source_label, formats=formats)


def plot_bar_comparison(
    categories: Sequence[str],
    series: Dict[str, Sequence[float]],
    ylabel: str,
    title: str,
    out_path: Path,
    source_label: str,
    formats: Tuple[str, ...] = ("png", "svg", "pdf"),
) -> Optional[List[Path]]:
    """Grouped bar chart for ablations, IID vs Non-IID, domain generalization, or fairness."""
    if not categories or not series:
        return None
    apply_scientific_theme()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    style_axes(ax, grid_axis="y")
    x = np.arange(len(categories))
    n_series = len(series)
    width = 0.72 / max(1, n_series)
    for idx, (label, vals) in enumerate(series.items()):
        offset = (idx - (n_series - 1) / 2.0) * width
        color = ALGORITHM_COLORS.get(label, SERIES_PALETTE[idx % len(SERIES_PALETTE)])
        ax.bar(x + offset, vals, width=width * 0.92, color=color, label=label)
    ax.set_title(title, fontweight="bold", loc="left", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15 if len(categories) > 5 else 0)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", ncol=2)
    return save_figure(fig, out_path, source_label, formats=formats)
