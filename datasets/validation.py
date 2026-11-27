"""Dataset, split, and partition integrity validators plus sample visualization."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from visualization.theme import apply_scientific_theme, save_figure


def validate_dataset_integrity(
    dataset: Dataset,
    expected_shape: Tuple[int, int, int],
    num_classes: int,
) -> Dict[str, int]:
    """Verify every sample shape and label range in a dataset."""
    for i in range(len(dataset)):
        x, y = dataset[i]
        if tuple(x.shape) != expected_shape:
            raise AssertionError(f"Sample {i} shape {tuple(x.shape)} != {expected_shape}")
        yi = int(y)
        if not (0 <= yi < num_classes):
            raise AssertionError(f"Sample {i} label {yi} outside [0, {num_classes - 1}]")
    return {"num_samples": len(dataset), "num_classes": num_classes}


def validate_disjoint_splits(train_sub: Subset, val_sub: Subset) -> None:
    """Ensure train and validation Subsets share zero underlying indices."""
    overlap = set(train_sub.indices).intersection(set(val_sub.indices))
    if overlap:
        raise AssertionError(f"Train/Val split overlap detected: {len(overlap)} shared indices")


def validate_partition_coverage(
    client_datasets: Sequence[Dataset],
    total_expected: int,
) -> None:
    """Verify every original sample is assigned exactly once across all client partitions."""
    seen: List[int] = []
    for ds in client_datasets:
        if hasattr(ds, "subset") and hasattr(ds.subset, "indices"):
            seen.extend(ds.subset.indices)
        elif hasattr(ds, "indices"):
            seen.extend(ds.indices)
        else:
            seen.extend(range(len(ds)))
    if len(seen) != total_expected:
        raise AssertionError(f"Partition assigned {len(seen)} samples, expected {total_expected}")
    if len(set(seen)) != total_expected:
        raise AssertionError("Duplicate sample indices detected across client partitions")


def save_sample_grid(
    dataset: Dataset,
    out_path: str = "visualization/figures/dataset_sample_grid.png",
    num_samples: int = 10,
) -> Path:
    """Save a clean grid of generated samples with their assigned labels for visual inspection."""
    apply_scientific_theme()
    cols = min(5, num_samples)
    rows = int(np.ceil(num_samples / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < min(num_samples, len(dataset)):
            img, lbl = dataset[idx]
            arr = img.permute(1, 2, 0).numpy()
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            ax.imshow(arr)
            ax.set_title(f"Label: {int(lbl)}", fontsize=9)
    fig.suptitle("Sample Inspection Grid (Normalized RGB)", fontweight="bold", y=0.98)
    target = Path(out_path)
    save_figure(fig, target, "SyntheticDomainDataset")
    return target
