"""Federated data partitioning: IID, label-skew, quantity-skew, and domain-shift."""

import warnings
from typing import Dict, List

import numpy as np
from torch.utils.data import Dataset, Subset

from src.datasets.preprocessing import DomainShiftedSubset


def partition_iid(labels: np.ndarray, num_clients: int, seed: int = 42) -> Dict[int, List[int]]:
    """Assign samples uniformly at random across clients (IID)."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    splits = np.array_split(indices, num_clients)
    return {cid: splits[cid].tolist() for cid in range(num_clients)}


def partition_label_skew(
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples: int = 10,
    allow_fallback: bool = False,
) -> Dict[int, List[int]]:
    """Dirichlet(alpha) label-skew Non-IID partitioning. Never silently falls back to IID."""
    if alpha <= 0:
        raise ValueError(f"Dirichlet alpha must be > 0, got {alpha}")
    rng = np.random.default_rng(seed)
    num_classes = int(np.max(labels)) + 1

    for _ in range(30):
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

    if not allow_fallback:
        raise ValueError(
            f"Label-skew Dirichlet(alpha={alpha}) could not satisfy min_samples={min_samples} "
            "after 30 attempts. Lower min_samples or increase dataset size."
        )
    warnings.warn(
        f"Dirichlet(alpha={alpha}) failed min_samples={min_samples}; explicit fallback to IID.",
        RuntimeWarning,
        stacklevel=2,
    )
    return partition_iid(labels, num_clients, seed=seed)


def partition_quantity_skew(
    labels: np.ndarray,
    num_clients: int,
    beta: float = 0.5,
    seed: int = 42,
    min_samples: int = 10,
) -> Dict[int, List[int]]:
    """Quantity-skew Non-IID partitioning where client sample counts follow Dirichlet(beta)."""
    if beta <= 0:
        raise ValueError(f"Quantity-skew beta must be > 0, got {beta}")
    rng = np.random.default_rng(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)

    for _ in range(30):
        props = rng.dirichlet(np.repeat(beta, num_clients))
        counts = (props * len(indices)).astype(int)
        diff = len(indices) - int(counts.sum())
        for j in range(diff):
            counts[j % num_clients] += 1
        if all(c >= min_samples for c in counts):
            mapping: Dict[int, List[int]] = {}
            start = 0
            for cid in range(num_clients):
                end = start + counts[cid]
                mapping[cid] = indices[start:end].tolist()
                start = end
            return mapping

    raise ValueError(
        f"Quantity-skew Dirichlet(beta={beta}) failed min_samples={min_samples}."
    )


def compute_class_histogram(subset: Subset, num_classes: int) -> List[int]:
    """Count samples per class inside a Subset."""
    counts = [0] * num_classes
    for i in range(len(subset)):
        _, label = subset[i]
        counts[int(label)] += 1
    return counts


def _extract_labels_for_partition(dataset: Dataset) -> np.ndarray:
    """Read integer labels without advancing stochastic transform RNG state when possible."""
    if (
        hasattr(dataset, "subset")
        and hasattr(dataset, "indices")
        and hasattr(dataset.subset, "dataset")
        and hasattr(dataset.subset.dataset, "labels")
    ):
        return np.array([int(dataset.subset.dataset.labels[idx]) for idx in dataset.indices], dtype=np.int64)
    if isinstance(dataset, Subset) and hasattr(dataset.dataset, "labels"):
        return np.array([int(dataset.dataset.labels[idx]) for idx in dataset.indices], dtype=np.int64)
    if hasattr(dataset, "labels"):
        return np.array([int(v) for v in dataset.labels], dtype=np.int64)
    return np.array([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def build_federated_partitions(
    dataset: Dataset,
    num_clients: int,
    partition: str = "dirichlet",
    alpha: float = 0.5,
    beta: float = 0.5,
    use_domain_shift: bool = False,
    seed: int = 42,
    min_samples: int = 10,
) -> List[Dataset]:
    """Partition dataset into client Datasets supporting iid, label_skew/dirichlet, quantity_skew, and domain_shift."""
    labels = _extract_labels_for_partition(dataset)

    if partition == "iid":
        mapping = partition_iid(labels, num_clients, seed=seed)
    elif partition in ("dirichlet", "label_skew"):
        mapping = partition_label_skew(
            labels, num_clients, alpha=alpha, seed=seed, min_samples=min_samples, allow_fallback=False
        )
    elif partition == "quantity_skew":
        mapping = partition_quantity_skew(
            labels, num_clients, beta=beta, seed=seed, min_samples=min_samples
        )
    elif partition == "domain_shift":
        mapping = partition_iid(labels, num_clients, seed=seed)
        use_domain_shift = True
    else:
        raise ValueError(f"Unsupported partition '{partition}'.")

    has_stochastic_clone = (
        hasattr(dataset, "transform")
        and hasattr(dataset, "subset")
        and getattr(dataset.transform, "is_stochastic", False)
        and hasattr(dataset.transform, "clone")
    )

    client_datasets: List[Dataset] = []
    for cid in range(num_clients):
        if has_stochastic_clone:
            from src.datasets.download import TransformedSubset

            client_orig_idx = [int(dataset.indices[k]) for k in mapping[cid]]
            raw_sub = Subset(dataset.subset.dataset, client_orig_idx)
            client_tf = dataset.transform.clone(seed=int(dataset.transform.seed) + cid * 1009)
            sub: Dataset = TransformedSubset(raw_sub, transform=client_tf, split_role=getattr(dataset, "split_role", "train"))
        else:
            sub = Subset(dataset, mapping[cid])
        if use_domain_shift:
            client_datasets.append(DomainShiftedSubset(sub, domain_id=cid))
        else:
            client_datasets.append(sub)
    return client_datasets
