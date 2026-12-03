"""Preprocessing and deterministic domain-shift transforms."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from src.implementation.common.data import DomainShiftedSubset, apply_domain_shift_tensor


def split_subset_train_val(
    dataset: Dataset,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[Subset, Subset]:
    """Split a Dataset into strictly disjoint train and validation Subsets."""
    n = len(dataset)
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    val_n = max(1, int(round(n * val_ratio)))
    return Subset(dataset, indices[val_n:].tolist()), Subset(dataset, indices[:val_n].tolist())


__all__ = ["apply_domain_shift_tensor", "DomainShiftedSubset", "split_subset_train_val"]
