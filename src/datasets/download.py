"""Dataset loading and domain-shift preprocessing utilities."""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from src.implementation.common.data import SyntheticDomainDataset


def load_synthetic_splits(
    num_train_pool: int = 800,
    num_test: int = 200,
    val_ratio: float = 0.2,
    num_classes: int = 10,
    in_channels: int = 3,
    image_size: int = 32,
    seed: int = 42,
) -> Tuple[Subset, Subset, SyntheticDomainDataset]:
    """Create strictly disjoint (train_subset, val_subset, test_dataset) splits."""
    full_train = SyntheticDomainDataset(
        num_samples=num_train_pool,
        num_classes=num_classes,
        in_channels=in_channels,
        image_size=image_size,
        seed=seed,
    )
    test_ds = SyntheticDomainDataset(
        num_samples=num_test,
        num_classes=num_classes,
        in_channels=in_channels,
        image_size=image_size,
        seed=seed + 1000,
    )
    rng = np.random.default_rng(seed)
    indices = np.arange(num_train_pool)
    rng.shuffle(indices)
    val_size = max(num_classes, int(round(num_train_pool * val_ratio)))
    val_idx = indices[:val_size].tolist()
    train_idx = indices[val_size:].tolist()
    return Subset(full_train, train_idx), Subset(full_train, val_idx), test_ds
