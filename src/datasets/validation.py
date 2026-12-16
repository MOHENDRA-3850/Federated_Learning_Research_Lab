"""Dataset, split, and partition integrity validators plus sample visualization."""

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from src.visualization.theme import apply_scientific_theme, save_figure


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


def _extract_split_indices(split: Dataset) -> set[int]:
    """Return index set from a Subset, TransformedSubset, or UnlabeledProxyDataset."""
    if hasattr(split, "source_indices"):
        return {int(i) for i in split.source_indices}
    if hasattr(split, "subset") and hasattr(split.subset, "indices"):
        return {int(i) for i in split.subset.indices}
    if hasattr(split, "indices"):
        return {int(i) for i in split.indices}
    raise TypeError(f"Expected Subset or UnlabeledProxyDataset with indices, got {type(split).__name__}")


def _extract_image_sha256(ds: Dataset, idx: int) -> str:
    """Compute canonical content SHA-256 digest using raw image bytes when available."""
    cur: Any = ds
    cur_idx = int(idx)
    tensor: torch.Tensor | None = None
    for _ in range(5):
        if hasattr(cur, "get_raw_sample"):
            tensor = cur.get_raw_sample(cur_idx)
            break
        if hasattr(cur, "raw_images"):
            tensor = cur.raw_images[cur_idx]
            break
        if hasattr(cur, "images"):
            tensor = cur.images[cur_idx]
            break
        if isinstance(cur, Subset):
            cur_idx = int(cur.indices[cur_idx])
            cur = cur.dataset
        elif hasattr(cur, "subset"):
            cur = cur.subset
        else:
            item = cur[cur_idx]
            tensor = item[0] if isinstance(item, tuple) else item
            break
    if tensor is None:
        item = ds[idx]
        tensor = item[0] if isinstance(item, tuple) else item
    raw_bytes = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_image_hash_index(dataset: Dataset) -> Dict[str, List[int]]:
    """Map image content SHA-256 digests to sample indices inside a dataset."""
    out: Dict[str, List[int]] = {}
    for i in range(len(dataset)):
        digest = _extract_image_sha256(dataset, i)
        out.setdefault(digest, []).append(i)
    return out


def validate_no_duplicate_images(dataset: Dataset) -> None:
    """Reject any dataset containing duplicate sample content hashes."""
    hash_map = compute_image_hash_index(dataset)
    dups = {h: idxs for h, idxs in hash_map.items() if len(idxs) > 1}
    if dups:
        sample_dups = next(iter(dups.values()))
        raise AssertionError(
            f"Detected {len(dups)} duplicate image hash group(s) inside dataset (e.g., indices {sample_dups[:4]})."
        )


def validate_disjoint_splits(*splits: Dataset) -> None:
    """Ensure all passed splits share zero underlying indices across every pair."""
    if len(splits) < 2:
        raise ValueError("validate_disjoint_splits requires at least 2 splits.")
    idx_sets = [_extract_split_indices(sp) for sp in splits]
    for i in range(len(idx_sets)):
        for j in range(i + 1, len(idx_sets)):
            overlap = idx_sets[i].intersection(idx_sets[j])
            if overlap:
                raise AssertionError(f"Split overlap detected between splits ({i}, {j}): {len(overlap)} shared indices")


def validate_disjoint_image_hashes(*datasets: Dataset) -> None:
    """Verify pixel-content SHA-256 disjointness across multiple splits/datasets."""
    if len(datasets) < 2:
        raise ValueError("validate_disjoint_image_hashes requires at least 2 datasets.")
    hash_sets = []
    for ds in datasets:
        hashes = {_extract_image_sha256(ds, i) for i in range(len(ds))}
        hash_sets.append(hashes)
    for i in range(len(hash_sets)):
        for j in range(i + 1, len(hash_sets)):
            overlap = hash_sets[i].intersection(hash_sets[j])
            if overlap:
                raise AssertionError(
                    f"Image content SHA-256 overlap detected between dataset {i} and {j}: {len(overlap)} shared images"
                )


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
    out_path: str = "results/figures/dataset_sample_grid.png",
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
