"""Dataset loading and deterministic split utilities."""

from typing import Any, Callable, Dict, List, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from src.datasets.augmentations import ensure_eval_transform_only
from src.datasets.partitioning import compute_class_histogram
from src.datasets.validation import (
    _extract_image_sha256,
    validate_disjoint_image_hashes,
    validate_disjoint_splits,
    validate_no_duplicate_images,
)
from src.implementation.common.data import SyntheticDomainDataset


class TransformedSubset(Dataset):
    """Non-mutating Subset wrapper applying an explicit transform with val/test stochasticity guards."""

    def __init__(
        self,
        subset: Subset,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        split_role: str = "train",
    ) -> None:
        ensure_eval_transform_only(split_role, transform)
        self.subset = subset
        self.indices: List[int] = [int(i) for i in subset.indices]
        self.transform = transform
        self.split_role = split_role

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.subset.dataset, "raw_images") and hasattr(self.subset.dataset, "labels"):
            orig_idx = int(self.subset.indices[idx])
            img = self.subset.dataset.raw_images[orig_idx]
            lbl = self.subset.dataset.labels[orig_idx]
            if self.transform is not None:
                return self.transform(img), lbl
            return self.subset.dataset._prepare_base_tensor(img), lbl
        img, lbl = self.subset[idx]
        if self.transform is not None:
            return self.transform(img), lbl
        return img, lbl


class UnlabeledProxyDataset(Dataset):
    """Image-only public proxy dataset exposing zero labels or label-bearing attributes.

    For adapters exposing ``raw_images`` (`uint8`), uses a zero-copy index-backed
    tensor reference (`_raw_image_source` + `_source_idx_tensor`) preserving the
    underlying image buffer lifetime with zero label/adapter attributes and zero
    duplicate selected-image tensor copies. For synthetic datasets without
    ``raw_images``, preserves existing float tensor stacking compatibility.
    """

    def __init__(
        self,
        subset: Subset,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if len(subset) == 0:
            raise ValueError("UnlabeledProxyDataset cannot be constructed from an empty Subset.")
        self.source_indices: Tuple[int, ...] = tuple(int(i) for i in subset.indices)
        self._transform = transform
        if hasattr(subset.dataset, "raw_images"):
            # Reference ONLY the raw_images tensor storage (O(1), zero copy, zero label handle)
            self._raw_image_source: torch.Tensor | None = subset.dataset.raw_images
            self._source_idx_tensor: torch.Tensor = torch.tensor(self.source_indices, dtype=torch.long)
            self._images: torch.Tensor | None = None
            self.is_index_backed: bool = True
            self.storage_mode: str = "index_backed_uint8_view"
        else:
            self._raw_image_source = None
            self._source_idx_tensor = torch.tensor(self.source_indices, dtype=torch.long)
            float_tensors = []
            for idx in range(len(subset)):
                item = subset[idx]
                img = item[0] if isinstance(item, tuple) else item
                float_tensors.append(img.detach().clone())
            self._images = torch.stack(float_tensors, dim=0).contiguous()
            self.is_index_backed = False
            self.storage_mode = "materialized_float32_buffer"

    @property
    def images(self) -> torch.Tensor:
        """Return image tensor stack (materialized only when explicitly requested on synthetic/indexed view)."""
        if self._images is not None:
            return self._images
        assert self._raw_image_source is not None
        return self._raw_image_source[self._source_idx_tensor].to(dtype=torch.float32) / 255.0

    @property
    def allocated_bytes(self) -> int:
        """Return resident memory actually allocated by this proxy wrapper (index array or float buffer)."""
        if self.is_index_backed:
            return int(self._source_idx_tensor.numel() * self._source_idx_tensor.element_size())
        assert self._images is not None
        return int(self._images.numel() * self._images.element_size())

    @property
    def referenced_source_slice_bytes(self) -> int:
        """Return logical byte size of the selected proxy samples inside the source tensor."""
        if self.is_index_backed:
            assert self._raw_image_source is not None
            per_item = int(np.prod(self._raw_image_source.shape[1:])) * int(self._raw_image_source.element_size())
            return len(self.source_indices) * per_item
        return self.allocated_bytes

    @property
    def upstream_source_storage_bytes(self) -> int:
        """Return total byte size of the referenced upstream storage tensor."""
        if self.is_index_backed and self._raw_image_source is not None:
            return int(self._raw_image_source.numel() * self._raw_image_source.element_size())
        return self.allocated_bytes

    def get_raw_sample(self, idx: int) -> torch.Tensor:
        """Return O(1) view of single un-augmented source tensor for transform pipelines."""
        if self.is_index_backed:
            assert self._raw_image_source is not None
            return self._raw_image_source[int(self._source_idx_tensor[idx].item())]
        assert self._images is not None
        return self._images[idx]

    def __len__(self) -> int:
        return len(self.source_indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        base = self.get_raw_sample(idx)
        if self.is_index_backed:
            if self._transform is not None:
                return self._transform(base)
            return base.to(dtype=torch.float32) / 255.0
        return self._transform(base) if self._transform is not None else base


def select_deterministic_proxy_indices(
    eligible_indices: Sequence[int],
    max_proxy_samples: int | None,
    selection_seed: int,
) -> Tuple[List[int], Dict[str, Any]]:
    """Deterministically select up to ``max_proxy_samples`` indices without silent head truncation."""
    if isinstance(selection_seed, bool) or int(selection_seed) < 0:
        raise ValueError(f"proxy_selection_seed must be a non-negative integer, got {selection_seed!r}.")
    n_eligible = len(eligible_indices)
    if n_eligible == 0:
        raise ValueError("No eligible proxy samples remain after overlap/duplicate filtering.")

    if max_proxy_samples is None:
        selected = [int(i) for i in eligible_indices]
        return selected, {
            "eligible_pool_size": n_eligible,
            "selected_proxy_samples": len(selected),
            "max_proxy_samples": None,
            "selection_applied": False,
            "selection_method": "full_eligible_pool",
            "proxy_selection_seed": int(selection_seed),
        }

    if isinstance(max_proxy_samples, bool) or int(max_proxy_samples) < 2:
        raise ValueError(f"max_proxy_samples must be an integer >= 2 when specified, got {max_proxy_samples!r}.")

    cap = int(max_proxy_samples)
    if n_eligible <= cap:
        selected = [int(i) for i in eligible_indices]
        return selected, {
            "eligible_pool_size": n_eligible,
            "selected_proxy_samples": len(selected),
            "max_proxy_samples": cap,
            "selection_applied": False,
            "selection_method": "full_eligible_pool_within_cap",
            "proxy_selection_seed": int(selection_seed),
        }

    rng = np.random.default_rng(int(selection_seed))
    perm = rng.permutation(n_eligible)[:cap]
    selected = [int(eligible_indices[int(p)]) for p in perm]
    return selected, {
        "eligible_pool_size": n_eligible,
        "selected_proxy_samples": len(selected),
        "max_proxy_samples": cap,
        "selection_applied": True,
        "selection_method": "deterministic_seeded_permutation",
        "proxy_selection_seed": int(selection_seed),
    }


def estimate_proxy_materialization_bytes(
    source_dataset: Any,
    selected_count: int,
    *,
    target_channels: int | None = None,
    target_size: Tuple[int, int] | None = None,
    batch_size: int = 32,
    dual_views: bool = False,
    proxy_labeled: bool = False,
) -> Dict[str, Any]:
    """Estimate detailed component memory breakdown BEFORE proxy selection or round materialization."""
    if selected_count < 0:
        raise ValueError(f"selected_count must be >= 0, got {selected_count}.")
    has_raw_buffer = hasattr(source_dataset, "raw_images")
    if has_raw_buffer:
        sample_shape = tuple(int(d) for d in source_dataset.raw_images.shape[1:])
        elem_bytes = int(source_dataset.raw_images.element_size())
        full_adapter_bytes = int(source_dataset.raw_images.numel() * elem_bytes)
    else:
        item = source_dataset[0]
        img = item[0] if isinstance(item, tuple) else item
        sample_shape = tuple(int(d) for d in img.shape)
        elem_bytes = int(img.element_size())
        full_adapter_bytes = len(source_dataset) * int(np.prod(sample_shape)) * elem_bytes

    per_sample_storage = int(np.prod(sample_shape)) * elem_bytes
    selected_proxy_storage_bytes = int(selected_count) * per_sample_storage
    index_array_bytes = int(selected_count) * 8 * 2  # source_idx tensor + perm index list (int64)
    wrapper_resident_bytes = index_array_bytes if has_raw_buffer else selected_proxy_storage_bytes

    out_c = int(target_channels) if target_channels is not None else int(sample_shape[0])
    out_h, out_w = (
        tuple(int(v) for v in target_size)
        if target_size is not None
        else (int(sample_shape[1]), int(sample_shape[2]))
    )
    eff_bs = min(max(1, int(batch_size)), max(1, int(selected_count)))
    single_batch_bytes = eff_bs * out_c * out_h * out_w * 4
    fccl_plus_dual_view_bytes = (2 * single_batch_bytes) if dual_views else 0
    fedharm_shared_tensors_bytes = (
        (single_batch_bytes + int(selected_count) * 1920 * 4) if proxy_labeled else 0
    )
    working_batch_bytes = fccl_plus_dual_view_bytes if dual_views else single_batch_bytes
    transform_intermediate_bytes = 2 * single_batch_bytes  # bilinear resize / pad / noise temp buffers
    schedule_tensor_bytes = 0  # Lazy round schedule materializes zero future/past round batches
    dataloader_worker_bytes = 0  # num_workers=0 single-process execution

    estimated_total_bytes = (
        selected_proxy_storage_bytes
        + working_batch_bytes
        + (int(selected_count) * 1920 * 4 if proxy_labeled else 0)
    )
    return {
        "selected_count": int(selected_count),
        "raw_sample_shape": sample_shape,
        "raw_element_bytes": elem_bytes,
        "per_sample_storage_bytes": per_sample_storage,
        "full_adapter_dataset_bytes": int(full_adapter_bytes),
        "resident_storage_bytes": int(selected_proxy_storage_bytes),
        "selected_proxy_storage_bytes": int(selected_proxy_storage_bytes),
        "wrapper_allocated_bytes": int(wrapper_resident_bytes),
        "index_array_bytes": int(index_array_bytes),
        "schedule_tensor_bytes": int(schedule_tensor_bytes),
        "current_round_batch_bytes": int(single_batch_bytes),
        "fccl_plus_dual_view_bytes": int(fccl_plus_dual_view_bytes),
        "fedharm_shared_tensors_bytes": int(fedharm_shared_tensors_bytes),
        "transform_intermediate_bytes": int(transform_intermediate_bytes),
        "dataloader_and_worker_bytes": int(dataloader_worker_bytes),
        "working_batch_bytes": int(working_batch_bytes),
        "estimated_total_bytes": int(estimated_total_bytes),
        "estimated_total_mb": round(estimated_total_bytes / (1024.0 * 1024.0), 6),
        "is_index_backed_eligible": bool(has_raw_buffer),
        "memory_scope": "proxy_component_cpu_ram_estimate_not_total_process_ram",
    }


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


def split_four_way_pool(
    full_pool: Dataset,
    val_ratio: float = 0.2,
    proxy_ratio: float = 0.1,
    num_classes: int = 10,
    seed: int = 42,
    proxy_labeled: bool = False,
) -> Tuple[Subset, Union[UnlabeledProxyDataset, Subset], Subset]:
    """Split a Dataset pool into strictly disjoint (train_sub, proxy_sub, val_sub).

    Never falls back silently on degenerate ratios or insufficient sample counts.
    """
    n_total = len(full_pool)
    if val_ratio <= 0.0 or proxy_ratio <= 0.0 or (val_ratio + proxy_ratio) >= 1.0:
        raise ValueError(
            f"Invalid split ratios val_ratio={val_ratio}, proxy_ratio={proxy_ratio}; "
            "both must be > 0 and sum strictly < 1.0."
        )

    val_size = max(num_classes, int(round(n_total * val_ratio)))
    min_proxy = num_classes if proxy_labeled else 2
    proxy_size = max(min_proxy, int(round(n_total * proxy_ratio)))
    train_size = n_total - val_size - proxy_size
    if train_size < num_classes:
        raise ValueError(
            f"Insufficient samples in pool ({n_total}) for disjoint 4-way split: "
            f"train={train_size}, proxy={proxy_size}, val={val_size}."
        )

    rng = np.random.default_rng(seed)
    indices = np.arange(n_total)
    rng.shuffle(indices)

    val_idx = indices[:val_size].tolist()
    proxy_idx = indices[val_size : val_size + proxy_size].tolist()
    train_idx = indices[val_size + proxy_size :].tolist()

    train_sub = Subset(full_pool, train_idx)
    raw_proxy_sub = Subset(full_pool, proxy_idx)
    val_sub = Subset(full_pool, val_idx)
    proxy_out: Union[UnlabeledProxyDataset, Subset] = (
        raw_proxy_sub if proxy_labeled else UnlabeledProxyDataset(raw_proxy_sub)
    )
    validate_disjoint_splits(train_sub, proxy_out, val_sub)
    return train_sub, proxy_out, val_sub


def load_synthetic_four_way_splits(
    num_train_pool: int = 1000,
    num_test: int = 200,
    val_ratio: float = 0.2,
    proxy_ratio: float = 0.1,
    num_classes: int = 10,
    in_channels: int = 3,
    image_size: int = 32,
    seed: int = 42,
    proxy_labeled: bool = False,
    test_seed_offset: int = 1000,
) -> Tuple[Subset, Union[UnlabeledProxyDataset, Subset], Subset, SyntheticDomainDataset]:
    """Create strictly disjoint (train_sub, proxy_sub, val_sub, test_ds) splits.

    - `proxy_sub` contains image-only `UnlabeledProxyDataset` when `proxy_labeled=False`,
      preventing unlabeled algorithms (FCCL, FCCL+) from accessing ground-truth labels.
    - `test_ds` uses disjoint generator seed `seed + test_seed_offset` and never shares
      samples with train/proxy/val. Confirmatory runs use `test_seed_offset=50000` so the
      confirmatory held-out test split is independent of exploratory pilot splits (`1000`).
    """
    if test_seed_offset <= 0:
        raise ValueError(f"test_seed_offset must be positive to avoid train/test seed collision; got {test_seed_offset}")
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
        seed=seed + test_seed_offset,
    )
    train_sub, proxy_sub, val_sub = split_four_way_pool(
        full_train,
        val_ratio=val_ratio,
        proxy_ratio=proxy_ratio,
        num_classes=num_classes,
        seed=seed,
        proxy_labeled=proxy_labeled,
    )
    return train_sub, proxy_sub, val_sub, test_ds


_METHOD_PROXY_POLICY: Dict[str, Dict[str, Any]] = {
    "FedAvg": {"proxy_protocol": "none", "proxy_labels_available": False, "uses_proxy": False},
    "FCCL": {"proxy_protocol": "unlabeled_public_proxy", "proxy_labels_available": False, "uses_proxy": True},
    "FCCL+": {"proxy_protocol": "unlabeled_public_proxy", "proxy_labels_available": False, "uses_proxy": True},
    "FedHARM": {"proxy_protocol": "labeled_shared_subset", "proxy_labels_available": True, "uses_proxy": True},
    "FedFoA": {"proxy_protocol": "public_data_free", "proxy_labels_available": False, "uses_proxy": False},
}


def load_real_four_way_splits(
    train_adapter: Any,
    test_adapter: Any,
    *,
    val_ratio: float = 0.2,
    proxy_ratio: float = 0.1,
    seed: int = 42,
    method: str = "FCCL",
    external_proxy_adapter: Any | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    proxy_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    eval_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    dedup_by_content_hash: bool = True,
    max_proxy_samples: int | None = None,
    max_proxy_memory_mb: float | None = None,
    proxy_selection_seed: int | None = None,
    proxy_batch_size: int = 32,
    proxy_target_channels: int | None = None,
    proxy_target_size: Tuple[int, int] | None = None,
    proxy_dual_views: bool = False,
    extra_forbidden_hashes: set[str] | None = None,
    skip_external_proxy_materialization: bool = False,
) -> Tuple[Dataset, Union[UnlabeledProxyDataset, Dataset, None], Dataset, Dataset, Dict[str, Any]]:
    """Create strictly isolated splits from real offline 2D adapters respecting method supervision policies.

    Returns ``(train_ds, proxy_ds, val_ds, test_ds, data_protocol)``.
    """
    if method not in _METHOD_PROXY_POLICY:
        raise ValueError(f"Unsupported method '{method}'. Expected one of {sorted(_METHOD_PROXY_POLICY.keys())}.")
    ensure_eval_transform_only("val", eval_transform)
    ensure_eval_transform_only("test", eval_transform)

    num_classes = int(train_adapter.metadata.num_classes)
    policy = _METHOD_PROXY_POLICY[method]
    uses_proxy = bool(policy["uses_proxy"])
    proxy_labeled = bool(policy["proxy_labels_available"])

    # Compute held-out test hashes first so zero test content can enter train/proxy/val.
    test_hashes = {_extract_image_sha256(test_adapter, i) for i in range(len(test_adapter))}
    seen_train_hashes: set[str] = set()
    eligible_indices: List[int] = []
    excluded_test_overlap = 0
    excluded_internal_dup = 0
    for idx in range(len(train_adapter)):
        if dedup_by_content_hash:
            h = _extract_image_sha256(train_adapter, idx)
            if h in test_hashes:
                excluded_test_overlap += 1
                continue
            if h in seen_train_hashes:
                excluded_internal_dup += 1
                continue
            seen_train_hashes.add(h)
        eligible_indices.append(idx)

    n_eligible = len(eligible_indices)
    rng = np.random.default_rng(seed)
    perm = np.asarray(eligible_indices, dtype=np.int64)
    rng.shuffle(perm)

    if val_ratio <= 0.0 or val_ratio >= 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")
    val_size = max(num_classes, int(round(n_eligible * val_ratio)))

    if not uses_proxy or external_proxy_adapter is not None:
        eff_proxy_ratio = 0.0
        train_size = n_eligible - val_size
        if train_size < num_classes:
            raise ValueError(
                f"Insufficient eligible samples ({n_eligible}) for train/val split: "
                f"train={train_size}, val={val_size}."
            )
        val_idx = perm[:val_size].tolist()
        train_idx = perm[val_size:].tolist()
        proxy_idx: List[int] = []
    else:
        if proxy_ratio <= 0.0 or (val_ratio + proxy_ratio) >= 1.0:
            raise ValueError(
                f"Invalid split ratios val_ratio={val_ratio}, proxy_ratio={proxy_ratio}; "
                "both must be > 0 and sum strictly < 1.0."
            )
        eff_proxy_ratio = proxy_ratio
        min_proxy = num_classes if proxy_labeled else 2
        proxy_size = max(min_proxy, int(round(n_eligible * proxy_ratio)))
        train_size = n_eligible - val_size - proxy_size
        if train_size < num_classes:
            raise ValueError(
                f"Insufficient eligible samples ({n_eligible}) for 4-way split: "
                f"train={train_size}, proxy={proxy_size}, val={val_size}."
            )
        val_idx = perm[:val_size].tolist()
        proxy_idx = perm[val_size : val_size + proxy_size].tolist()
        train_idx = perm[val_size + proxy_size :].tolist()

    raw_train_sub = Subset(train_adapter, train_idx)
    raw_val_sub = Subset(train_adapter, val_idx)
    raw_test_sub = Subset(test_adapter, list(range(len(test_adapter))))

    train_out: Dataset = (
        TransformedSubset(raw_train_sub, transform=train_transform, split_role="train")
        if train_transform is not None
        else raw_train_sub
    )
    val_out: Dataset = (
        TransformedSubset(raw_val_sub, transform=eval_transform, split_role="val")
        if eval_transform is not None
        else raw_val_sub
    )
    test_out: Dataset = (
        TransformedSubset(raw_test_sub, transform=eval_transform, split_role="test")
        if eval_transform is not None
        else raw_test_sub
    )

    proxy_out: Union[UnlabeledProxyDataset, Dataset, None] = None
    proxy_source_name = "none"
    proxy_resource_audit: Dict[str, Any] = {
        "eligible_pool_size": 0,
        "selected_proxy_samples": 0,
        "max_proxy_samples": max_proxy_samples,
        "selection_applied": False,
        "selection_method": "none",
        "proxy_selection_seed": int(seed if proxy_selection_seed is None else proxy_selection_seed),
        "estimated_proxy_bytes": 0,
        "estimated_proxy_mb": 0.0,
        "max_proxy_memory_mb": max_proxy_memory_mb,
        "allocated_proxy_bytes": 0,
    }
    if uses_proxy and not (external_proxy_adapter is not None and skip_external_proxy_materialization):
        if max_proxy_memory_mb is not None and (not np.isfinite(max_proxy_memory_mb) or float(max_proxy_memory_mb) <= 0.0):
            raise ValueError(f"max_proxy_memory_mb must be a finite positive float, got {max_proxy_memory_mb!r}.")
        eff_proxy_seed = int(seed) if proxy_selection_seed is None else proxy_selection_seed
        if external_proxy_adapter is not None:
            proxy_source_name = external_proxy_adapter.metadata.dataset_name
            forbidden_hashes = seen_train_hashes | test_hashes
            if extra_forbidden_hashes:
                forbidden_hashes = forbidden_hashes | extra_forbidden_hashes
            seen_proxy_hashes: set[str] = set()
            clean_proxy_idx: List[int] = []
            for idx in range(len(external_proxy_adapter)):
                if dedup_by_content_hash:
                    h = _extract_image_sha256(external_proxy_adapter, idx)
                    if h in forbidden_hashes or h in seen_proxy_hashes:
                        continue
                    seen_proxy_hashes.add(h)
                clean_proxy_idx.append(idx)
            selected_proxy_idx, sel_meta = select_deterministic_proxy_indices(
                clean_proxy_idx, max_proxy_samples=max_proxy_samples, selection_seed=eff_proxy_seed
            )
            proxy_source_ds = external_proxy_adapter
        else:
            proxy_source_name = train_adapter.metadata.dataset_name
            selected_proxy_idx, sel_meta = select_deterministic_proxy_indices(
                proxy_idx, max_proxy_samples=max_proxy_samples, selection_seed=eff_proxy_seed
            )
            proxy_source_ds = train_adapter

        mem_est = estimate_proxy_materialization_bytes(
            proxy_source_ds,
            len(selected_proxy_idx),
            target_channels=proxy_target_channels,
            target_size=proxy_target_size,
            batch_size=proxy_batch_size,
            dual_views=proxy_dual_views,
            proxy_labeled=proxy_labeled,
        )
        if max_proxy_memory_mb is not None and mem_est["estimated_total_mb"] > float(max_proxy_memory_mb):
            raise ValueError(
                f"Estimated proxy materialization memory ({mem_est['estimated_total_mb']:.4f} MiB for "
                f"{len(selected_proxy_idx)} samples) exceeds configured budget max_proxy_memory_mb={max_proxy_memory_mb:.4f} MiB. "
                "Lower max_proxy_samples or explicitly increase max_proxy_memory_mb."
            )

        raw_proxy_sub = Subset(proxy_source_ds, selected_proxy_idx)
        if proxy_labeled:
            proxy_out = (
                TransformedSubset(raw_proxy_sub, transform=proxy_transform, split_role="proxy")
                if proxy_transform is not None
                else raw_proxy_sub
            )
            allocated_bytes = int(mem_est["index_array_bytes"])
            storage_mode = "index_backed_transformed_subset"
        else:
            proxy_out = UnlabeledProxyDataset(raw_proxy_sub, transform=proxy_transform)
            allocated_bytes = int(proxy_out.allocated_bytes)
            storage_mode = proxy_out.storage_mode

        proxy_resource_audit = {
            **sel_meta,
            "storage_mode": storage_mode,
            "estimated_proxy_bytes": int(mem_est["estimated_total_bytes"]),
            "estimated_proxy_mb": float(mem_est["estimated_total_mb"]),
            "max_proxy_memory_mb": float(max_proxy_memory_mb) if max_proxy_memory_mb is not None else None,
            "allocated_proxy_bytes": allocated_bytes,
            "referenced_source_slice_bytes": int(mem_est["selected_proxy_storage_bytes"]),
            "full_adapter_dataset_bytes": int(mem_est["full_adapter_dataset_bytes"]),
            "index_array_bytes": int(mem_est["index_array_bytes"]),
            "schedule_tensor_bytes": int(mem_est["schedule_tensor_bytes"]),
            "current_round_batch_bytes": int(mem_est["current_round_batch_bytes"]),
            "fccl_plus_dual_view_bytes": int(mem_est["fccl_plus_dual_view_bytes"]),
            "fedharm_shared_tensors_bytes": int(mem_est["fedharm_shared_tensors_bytes"]),
            "transform_intermediate_bytes": int(mem_est["transform_intermediate_bytes"]),
            "dataloader_and_worker_bytes": int(mem_est["dataloader_and_worker_bytes"]),
            "working_batch_bytes": int(mem_est["working_batch_bytes"]),
            "memory_scope": mem_est["memory_scope"],
        }

    # Validate strict split index & content SHA-256 disjointness
    if proxy_out is not None and external_proxy_adapter is None:
        validate_disjoint_splits(train_out, proxy_out, val_out)
    else:
        validate_disjoint_splits(train_out, val_out)

    all_splits: List[Dataset] = [train_out, val_out, test_out]
    if proxy_out is not None:
        all_splits.append(proxy_out)
    validate_disjoint_image_hashes(*all_splits)
    if dedup_by_content_hash:
        validate_no_duplicate_images(train_out)
        validate_no_duplicate_images(val_out)

    class_distributions: Dict[str, List[int] | None] = {
        "train": compute_class_histogram(raw_train_sub, num_classes),
        "val": compute_class_histogram(raw_val_sub, num_classes),
        "test": compute_class_histogram(raw_test_sub, num_classes),
        "proxy": compute_class_histogram(raw_proxy_sub, num_classes) if (uses_proxy and proxy_labeled) else None,
    }

    data_protocol: Dict[str, Any] = {
        "dataset_name": train_adapter.metadata.dataset_name,
        "dataset_version": train_adapter.metadata.dataset_version,
        "source_split_train": train_adapter.metadata.split,
        "source_split_test": test_adapter.metadata.split,
        "downloaded_automatically": False,
        "split_seed": int(seed),
        "split_proportions": {
            "train": round(len(train_idx) / max(1, n_eligible), 6),
            "proxy": round(len(proxy_out) / max(1, n_eligible), 6) if (proxy_out is not None and external_proxy_adapter is None) else eff_proxy_ratio,
            "val": round(len(val_idx) / max(1, n_eligible), 6),
        },
        "method": method,
        "public_proxy_protocol": policy["proxy_protocol"],
        "proxy_labels_available": policy["proxy_labels_available"],
        "proxy_source": proxy_source_name,
        "sample_counts": {
            "train": len(train_out),
            "proxy": len(proxy_out) if proxy_out is not None else 0,
            "val": len(val_out),
            "test": len(test_out),
        },
        "dedup_by_content_hash": dedup_by_content_hash,
        "excluded_internal_duplicates": excluded_internal_dup,
        "excluded_test_overlap_samples": excluded_test_overlap,
        "class_distributions": class_distributions,
        "preprocessing": train_adapter.metadata.preprocessing_config,
        "transforms": {
            "train": type(train_transform).__name__ if train_transform is not None else "none",
            "proxy": type(proxy_transform).__name__ if proxy_transform is not None else "none",
            "val_and_test": type(eval_transform).__name__ if eval_transform is not None else "none",
        },
        "proxy_resource_audit": proxy_resource_audit,
    }
    return train_out, proxy_out, val_out, test_out, data_protocol
