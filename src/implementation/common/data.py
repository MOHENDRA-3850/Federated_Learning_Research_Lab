"""Dataset generation, domain shift transforms, and IID / label-skew Non-IID partitioning."""

import warnings
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class SyntheticDomainDataset(Dataset):
    """Non-trivial multi-class image dataset with controllable domain shift and label noise.

    Features:
    - Higher Gaussian background noise (default scale=1.0) and moderate signal (0.65)
    - Random spatial jitter (+-2 px) on class patterns
    - Optional label noise (default 5%)
    - Domain-specific shifts (mean shift, contrast scaling, channel permutation)
    """

    def __init__(
        self,
        num_samples: int = 800,
        num_classes: int = 10,
        in_channels: int = 3,
        image_size: int = 32,
        domain_id: int = 0,
        domain_shift: float = 0.0,
        noise_scale: float = 1.0,
        signal_amp: float = 0.65,
        label_noise: float = 0.05,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        raw_labels = rng.integers(0, num_classes, size=num_samples)
        noisy_labels = raw_labels.copy()
        if label_noise > 0.0:
            flip_mask = rng.random(num_samples) < label_noise
            noisy_labels[flip_mask] = rng.integers(0, num_classes, size=int(flip_mask.sum()))
        self.labels = torch.tensor(noisy_labels, dtype=torch.long)

        images = rng.normal(
            loc=domain_shift,
            scale=noise_scale,
            size=(num_samples, in_channels, image_size, image_size),
        ).astype(np.float32)

        patch = max(4, image_size // 4)
        for idx in range(num_samples):
            c = int(raw_labels[idx])
            jitter_r = int(rng.integers(-2, 3))
            jitter_c = int(rng.integers(-2, 3))
            base_r = (c % 4) * (image_size // 4)
            base_c = ((c // 4) % 4) * (image_size // 4)
            row = max(0, min(image_size - patch, base_r + jitter_r))
            col = max(0, min(image_size - patch, base_c + jitter_c))
            channel = c % in_channels
            images[idx, channel, row : row + patch, col : col + patch] += signal_amp

        # Apply deterministic domain-specific shift when domain_id > 0
        if domain_id > 0:
            images = apply_domain_shift_tensor(images, domain_id=domain_id)

        self.images = torch.from_numpy(images)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def apply_domain_shift_tensor(images: np.ndarray | torch.Tensor, domain_id: int) -> np.ndarray | torch.Tensor:
    """Apply deterministic contrast, bias, and channel-permutation shift for domain_id > 0."""
    if domain_id <= 0:
        return images
    in_channels = images.shape[1] if images.ndim == 4 else images.shape[0]
    contrast = 1.0 + 0.15 * ((domain_id % 3) - 1)
    bias = 0.25 * (domain_id % 4)
    perm = np.roll(np.arange(in_channels), domain_id % in_channels)
    if isinstance(images, torch.Tensor):
        perm_t = torch.tensor(perm, dtype=torch.long, device=images.device)
        shifted = images.index_select(dim=-3, index=perm_t) * contrast + bias
        return shifted
    return images[:, perm, :, :] * contrast + bias


class DomainShiftedSubset(Dataset):
    """Wraps a client Subset and applies a client-specific domain shift to its training images."""

    def __init__(self, subset: Subset, domain_id: int):
        self.subset = subset
        self.domain_id = domain_id

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, label = self.subset[idx]
        if self.domain_id > 0:
            img = apply_domain_shift_tensor(img, self.domain_id)
        return img, label


def partition_data_iid(
    labels: np.ndarray, num_clients: int, seed: int = 42
) -> Dict[int, List[int]]:
    """Randomly split sample indices equally across clients (IID)."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {cid: splits[cid].tolist() for cid in range(num_clients)}


def partition_data_dirichlet(
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples: int = 10,
) -> Dict[int, List[int]]:
    """Partition indices across clients using Dirichlet(alpha) label-skew Non-IID."""
    rng = np.random.default_rng(seed)
    num_classes = int(np.max(labels)) + 1

    for _ in range(25):
        client_indices: Dict[int, List[int]] = {cid: [] for cid in range(num_clients)}
        for c in range(num_classes):
            c_idx = np.where(labels == c)[0]
            rng.shuffle(c_idx)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            counts = (proportions * len(c_idx)).astype(int)
            diff = len(c_idx) - int(counts.sum())
            for j in range(diff):
                counts[j % num_clients] += 1
            start = 0
            for cid in range(num_clients):
                end = start + counts[cid]
                client_indices[cid].extend(c_idx[start:end].tolist())
                start = end
        if all(len(v) >= min_samples for v in client_indices.values()):
            return client_indices

    warnings.warn(
        f"Dirichlet(alpha={alpha}) failed to satisfy min_samples={min_samples} after 25 attempts; "
        "falling back to IID partition.",
        RuntimeWarning,
        stacklevel=2,
    )
    return partition_data_iid(labels, num_clients, seed=seed)


def compute_class_histogram(subset: Subset, num_classes: int) -> List[int]:
    """Return exact per-class sample counts for a client Subset."""
    counts = [0] * num_classes
    for idx in subset.indices:
        label = int(subset.dataset[idx][1])
        counts[label] += 1
    return counts


def make_client_subsets(
    dataset: Dataset,
    num_clients: int,
    partition: str = "iid",
    alpha: float = 0.5,
    seed: int = 42,
) -> List[Subset]:
    """Create PyTorch Subset objects for each client."""
    labels = np.array([int(dataset[i][1]) for i in range(len(dataset))])
    if partition == "iid":
        mapping = partition_data_iid(labels, num_clients, seed=seed)
    elif partition == "dirichlet":
        mapping = partition_data_dirichlet(labels, num_clients, alpha=alpha, seed=seed)
    else:
        raise ValueError(f"Unsupported partition '{partition}'. Use 'iid' or 'dirichlet'.")
    return [Subset(dataset, mapping[cid]) for cid in range(num_clients)]
