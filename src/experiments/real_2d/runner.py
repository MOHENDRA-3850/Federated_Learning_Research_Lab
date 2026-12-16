"""Offline-first, leak-free Real-2D Federated Learning and Cross-Domain Experiment Runner."""

from __future__ import annotations

import copy
import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from src.datasets.adapters import BaseReal2DAdapter, DATASET_CATALOG, load_real_2d_adapter
from src.datasets.augmentations import (
    EvaluationTransform,
    METHOD_AUGMENTATION_POLICY,
    StrongTransform,
    TransformConfig,
    WeakTransform,
    ensure_eval_transform_only,
)
from src.datasets.cross_domain import check_cross_domain_compatibility
from src.datasets.download import (
    TransformedSubset,
    UnlabeledProxyDataset,
    load_real_four_way_splits,
)
from src.datasets.validation import _extract_image_sha256
from src.datasets.partitioning import build_federated_partitions, compute_class_histogram
from src.datasets.validation import (
    validate_disjoint_image_hashes,
    validate_disjoint_splits,
    validate_partition_coverage,
)
from src.experiments.benchmark.runner import (
    _LinearProbeClassifier,
    _TrackedTestDataLoader,
    _fit_and_eval_linear_probe,
    compute_dataset_fingerprint,
)
from src.experiments.real_2d.config import (
    METHOD_SUPERVISION_GROUP,
    Real2DExperimentConfig,
)
from src.experiments.real_2d.metrics import (
    aggregate_real_2d_seed_results,
    compute_a_intra_and_a_inter,
    evaluate_cross_domain_matrix,
)
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.common.utils import set_seed
from src.implementation.fccl.fccl import FCCLClient, FCCLServer
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient, FCCLPlusServer
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier, evaluate_pooled_classifiers
from src.simulation.server import FedAvgServer


def _validate_four_way_isolation(
    train_sub: Dataset,
    proxy_sub: Any,
    val_sub: Dataset,
    test_sub: Dataset,
    has_external_proxy: bool,
    extra_disjoint_sets: Sequence[Dataset] = (),
) -> None:
    """Enforce index disjointness within the training pool and SHA-256 pixel disjointness across all splits."""
    if proxy_sub is not None and not has_external_proxy:
        validate_disjoint_splits(train_sub, proxy_sub, val_sub)
    else:
        validate_disjoint_splits(train_sub, val_sub)
    hash_targets: List[Dataset] = [train_sub, val_sub, test_sub]
    if proxy_sub is not None:
        hash_targets.append(proxy_sub)
    hash_targets.extend(extra_disjoint_sets)
    validate_disjoint_image_hashes(*hash_targets)


def _validate_multi_domain_cross_isolation(
    domain_split_records: Sequence[Dict[str, Any]],
    external_proxy: Any = None,
) -> None:
    """Verify pre-transform SHA-256 image disjointness across ALL participating domains and ALL splits."""
    k = len(domain_split_records)
    for i in range(k):
        rec_i = domain_split_records[i]
        if external_proxy is not None:
            validate_disjoint_image_hashes(external_proxy, rec_i["tr"], rec_i["val"], rec_i["te"])
        for j in range(k):
            rec_j = domain_split_records[j]
            if i != j:
                validate_disjoint_image_hashes(rec_i["tr"], rec_j["val"])
                validate_disjoint_image_hashes(rec_i["tr"], rec_j["te"])
                validate_disjoint_image_hashes(rec_i["val"], rec_j["te"])
            if rec_i["px"] is not None:
                validate_disjoint_image_hashes(rec_i["px"], rec_j["tr"], rec_j["val"], rec_j["te"])


def _deterministic_split_fingerprint(ds: Any) -> str:
    """Fingerprint underlying immutable Subset rather than advancing stochastic train transforms."""
    raw_ds = ds.subset if hasattr(ds, "subset") else ds
    return compute_dataset_fingerprint(raw_ds)


def _safe_batch_size(num_samples: int, requested: int) -> int:
    """Adjust mini-batch size safely so BatchNorm and FISL never observe a 1-sample tail batch."""
    if num_samples < 2:
        raise ValueError(f"Client partition has {num_samples} samples; >= 2 required.")
    bs = max(2, min(int(requested), num_samples))
    if num_samples > 2 and (num_samples % bs == 1):
        bs = max(2, bs - 1)
    return bs


def _compute_tensor_fingerprint(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(t.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(tuple(t.shape)).encode("utf-8"))
    return h.hexdigest()[:12]


def _compute_unlabeled_fingerprint(ds: Any, max_items: int = 32) -> str:
    """Compute SHA-256 fingerprint for image-only proxy datasets (raises if labels leak)."""
    h = hashlib.sha256()
    n = min(max_items, len(ds))
    for i in range(n):
        item = ds[i]
        if isinstance(item, tuple):
            raise RuntimeError("Proxy isolation violation: unlabeled proxy returned tuple (expected image only).")
        h.update(item.detach().cpu().numpy().tobytes())
    h.update(str(len(ds)).encode("utf-8"))
    return h.hexdigest()[:12]


def _expand_stats_for_channels(
    stats: Dict[str, Tuple[float, ...]], target_channels: int
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    mean = tuple(float(v) for v in stats["mean"])
    std = tuple(float(v) for v in stats["std"])
    if len(mean) == target_channels and len(std) == target_channels:
        return mean, std
    if len(mean) == 1 and target_channels == 3:
        return mean * 3, std * 3
    if len(mean) == 3 and target_channels == 1:
        return (sum(mean) / 3.0,), (sum(std) / 3.0,)
    raise ValueError(f"Cannot adapt normalization stats {stats} to {target_channels} channels.")


def _resolve_transform_stats(
    source_stats: Dict[str, Tuple[float, ...]],
    target_channels: int,
    normalization_policy: str,
    stats_override: Optional[Dict[str, Tuple[float, ...]]] = None,
) -> Tuple[Optional[Tuple[float, ...]], Optional[Tuple[float, ...]], bool]:
    if normalization_policy == "explicit_01_range":
        return None, None, False
    chosen = stats_override if (normalization_policy == "shared_source_stats" and stats_override is not None) else source_stats
    mean, std = _expand_stats_for_channels(chosen, target_channels)
    return mean, std, True


def _build_domain_transforms(
    meta: Any,
    channels: int,
    image_size: Tuple[int, int],
    normalization_policy: str,
    method: str,
    seed: int,
    stats_override: Optional[Dict[str, Tuple[float, ...]]] = None,
) -> Dict[str, Any]:
    mean, std, norm_flag = _resolve_transform_stats(
        meta.normalization_stats, channels, normalization_policy, stats_override=stats_override
    )
    cfg = TransformConfig(
        channels=channels,
        image_size=image_size,
        mean=mean,
        std=std,
        normalize=norm_flag,
        allow_horizontal_flip=False,  # Digits (6 vs 9, 2 vs 5) must NOT flip horizontally
    )
    eval_tf = EvaluationTransform(config=cfg)
    if method == "FedFoA":
        # Retain deterministic image alignment; FedFoAClient applies its own NT-Xent _augment() pair
        train_tf: Any = EvaluationTransform(config=cfg)
    else:
        train_tf = WeakTransform(config=cfg, seed=seed + 101)
    proxy_tf = WeakTransform(config=cfg, seed=seed + 202) if method == "FedHARM" else EvaluationTransform(config=cfg)
    return {"config": cfg, "eval": eval_tf, "train": train_tf, "proxy": proxy_tf}


def _resolve_proxy_transform_config(
    config: Real2DExperimentConfig,
    proxy_meta: Any,
    channels: int,
    image_size: Tuple[int, int],
    *,
    is_external_proxy: bool,
) -> Tuple[TransformConfig, Dict[str, Any]]:
    """Resolve explicit proxy normalization stats without ever inheriting domain-0 stats for external proxies."""
    policy = config.proxy_normalization_policy
    if policy == "unit_interval_normalization":
        mean_out: Optional[Tuple[float, ...]] = None
        std_out: Optional[Tuple[float, ...]] = None
        norm_flag = False
        channel_adapted = False
    elif policy == "explicit_shared_normalization":
        assert config.explicit_proxy_mean is not None and config.explicit_proxy_std is not None
        if len(config.explicit_proxy_mean) != channels or len(config.explicit_proxy_std) != channels:
            raise ValueError(
                f"Incompatible channels for explicit_shared_normalization: proxy uses {channels} channel(s), "
                f"but explicit_proxy_mean/std have length {len(config.explicit_proxy_mean)}."
            )
        mean_out = tuple(float(v) for v in config.explicit_proxy_mean)
        std_out = tuple(float(v) for v in config.explicit_proxy_std)
        for v in mean_out:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite mean value in explicit_proxy_mean: {v!r}.")
        for s in std_out:
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"Invalid std value in explicit_proxy_std (must be finite and > 0): {s!r}.")
        norm_flag = True
        channel_adapted = False
    elif policy == "native_proxy_normalization":
        raw_mean = tuple(float(v) for v in proxy_meta.normalization_stats["mean"])
        raw_std = tuple(float(v) for v in proxy_meta.normalization_stats["std"])
        channel_adapted = len(raw_mean) != channels
        mean_out, std_out = _expand_stats_for_channels(proxy_meta.normalization_stats, channels)
        for v in mean_out:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite native normalization mean in {proxy_meta.dataset_name}: {v!r}.")
        for s in std_out:
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"Invalid native normalization std in {proxy_meta.dataset_name}: {s!r}.")
        norm_flag = True
    else:
        raise ValueError(f"Unsupported proxy_normalization_policy: {policy!r}.")

    cfg = TransformConfig(
        channels=channels,
        image_size=image_size,
        mean=mean_out,
        std=std_out,
        normalize=norm_flag,
        allow_horizontal_flip=False,
    )
    norm_audit: Dict[str, Any] = {
        "policy": policy,
        "is_external_proxy": bool(is_external_proxy),
        "proxy_source_dataset": proxy_meta.dataset_name,
        "proxy_native_channels": int(proxy_meta.channels),
        "proxy_channels": int(channels),
        "proxy_image_size": [int(image_size[0]), int(image_size[1])],
        "resolved_mean": [round(v, 6) for v in mean_out] if mean_out is not None else None,
        "resolved_std": [round(v, 6) for v in std_out] if std_out is not None else None,
        "normalize_enabled": norm_flag,
        "inherited_from_domain0": False,
        "channel_adapted_from_native": bool(channel_adapted),
    }
    return cfg, norm_audit


def _load_adapter_pair(
    dataset_name: str,
    train_root: str,
    test_root: str,
    download: bool,
) -> Tuple[BaseReal2DAdapter, BaseReal2DAdapter]:
    if download:
        raise ValueError("download=True is forbidden; real datasets must already be staged offline.")
    train_ad = load_real_2d_adapter(
        dataset_name,
        root=train_root,
        split="train",
        download=False,
        confirm_download=False,
        split_role="train",
    )
    test_ad = load_real_2d_adapter(
        dataset_name,
        root=test_root,
        split="test",
        download=False,
        confirm_download=False,
        split_role="test",
    )
    return train_ad, test_ad


def _load_external_proxy_adapter(config: Real2DExperimentConfig) -> Optional[BaseReal2DAdapter]:
    if config.external_proxy_dataset is None:
        return None
    return load_real_2d_adapter(
        config.external_proxy_dataset,
        root=config.resolved_train_root(),
        split=config.external_proxy_split,
        download=False,
        confirm_download=False,
        split_role="proxy",
    )


def _get_proxy_source_indices(proxy_ds: Any) -> List[int]:
    """Return underlying source indices from UnlabeledProxyDataset or ConcatDataset without tensor copying."""
    if isinstance(proxy_ds, UnlabeledProxyDataset):
        return [int(i) for i in proxy_ds.source_indices]
    if isinstance(proxy_ds, ConcatDataset):
        all_indices: List[int] = []
        for sub_ds in proxy_ds.datasets:
            all_indices.extend(_get_proxy_source_indices(sub_ds))
        return all_indices
    raise TypeError(f"Expected UnlabeledProxyDataset or ConcatDataset thereof, got {type(proxy_ds).__name__}.")


def _read_proxy_raw_sample(proxy_ds: Any, pos: int) -> torch.Tensor:
    """Fetch a single raw image tensor by global position without copying the whole pool."""
    if isinstance(proxy_ds, UnlabeledProxyDataset):
        return proxy_ds.get_raw_sample(pos)
    if isinstance(proxy_ds, ConcatDataset):
        offset = pos
        for sub_ds in proxy_ds.datasets:
            n = len(sub_ds)
            if offset < n:
                return _read_proxy_raw_sample(sub_ds, offset)
            offset -= n
        raise IndexError(f"Proxy index {pos} out of range.")
    raise TypeError(f"Expected UnlabeledProxyDataset or ConcatDataset thereof, got {type(proxy_ds).__name__}.")


class LazyProxyRoundSchedule:
    """Deterministic on-demand round-by-round proxy batch schedule holding zero retained batch tensors."""

    def __init__(
        self,
        proxy_sub: Any,
        *,
        batch_size: int,
        rounds: int,
        seed: int,
        proxy_cfg: TransformConfig,
        dual_views: bool = False,
    ) -> None:
        self.proxy_sub = proxy_sub
        self.source_indices = _get_proxy_source_indices(proxy_sub)
        self.n_proxy = len(self.source_indices)
        if self.n_proxy < 2:
            raise ValueError(f"Unlabeled proxy pool requires >= 2 samples, got {self.n_proxy}.")
        self.batch_size = max(2, min(int(batch_size), self.n_proxy))
        self.rounds = int(rounds)
        self.seed = int(seed)
        self.proxy_cfg = proxy_cfg
        self.dual_views = bool(dual_views)

        self._eval_view_tf = EvaluationTransform(config=proxy_cfg)
        self._weak_tf = WeakTransform(config=proxy_cfg, seed=self.seed + 5000) if dual_views else None
        self._strong_tf = StrongTransform(config=proxy_cfg, seed=self.seed + 6000) if dual_views else None

        gen = torch.Generator().manual_seed(self.seed + 700)
        self.perm: List[int] = torch.randperm(self.n_proxy, generator=gen).tolist()
        self.schedule: List[Dict[str, Any]] = []
        self.covered_positions: set[int] = set()

    def get_round_batches(
        self, r_idx: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """Materialize ONLY round ``r_idx`` batch(es) lazily without storing previous or future rounds."""
        rel_positions = [self.perm[(r_idx * self.batch_size + j) % self.n_proxy] for j in range(self.batch_size)]
        self.covered_positions.update(rel_positions)
        if self.dual_views and self._weak_tf is not None and self._strong_tf is not None:
            x_w = torch.stack(
                [self._weak_tf(_read_proxy_raw_sample(self.proxy_sub, pos)) for pos in rel_positions], dim=0
            )
            x_s = torch.stack(
                [self._strong_tf(_read_proxy_raw_sample(self.proxy_sub, pos)) for pos in rel_positions], dim=0
            )
            entry = {
                "round": r_idx,
                "proxy_batch_size": self.batch_size,
                "source_indices": [self.source_indices[pos] for pos in rel_positions],
                "weak_batch_fingerprint": _compute_tensor_fingerprint(x_w),
                "strong_batch_fingerprint": _compute_tensor_fingerprint(x_s),
            }
            self.schedule.append(entry)
            return x_w, x_s, entry

        x_e = torch.stack(
            [self._eval_view_tf(_read_proxy_raw_sample(self.proxy_sub, pos)) for pos in rel_positions], dim=0
        )
        entry = {
            "round": r_idx,
            "proxy_batch_size": self.batch_size,
            "source_indices": [self.source_indices[pos] for pos in rel_positions],
            "batch_fingerprint": _compute_tensor_fingerprint(x_e),
        }
        self.schedule.append(entry)
        return x_e, None, entry

    def unique_proxy_bytes(self) -> int:
        if not self.covered_positions:
            return 0
        sample = self._eval_view_tf(_read_proxy_raw_sample(self.proxy_sub, next(iter(self.covered_positions))))
        return int(sample.numel() * sample.element_size()) * len(self.covered_positions)

    def coverage_summary(self) -> Dict[str, Any]:
        return {
            "sampling_policy": "deterministic_cyclic_mini_batch_lazy",
            "pool_size": self.n_proxy,
            "per_round_batch_size": self.batch_size,
            "unique_samples_covered": len(self.covered_positions),
            "coverage_fraction": round(len(self.covered_positions) / self.n_proxy, 6),
            "perm_seed": self.seed + 700,
            "dual_weak_strong_views": self.dual_views,
            "lazy_schedule_retained_batches": 0,
        }


def _collect_client_profiles(
    client_objs: Sequence[Any],
    model_names: Sequence[str],
    in_channels: int,
    image_size: Tuple[int, int],
    device: torch.device,
) -> List[Dict[str, Any]]:
    profiles_out: List[Dict[str, Any]] = []
    for idx, c in enumerate(client_objs):
        if hasattr(c, "profile"):
            prof = c.profile
            profiles_out.append(
                {
                    "client_id": idx,
                    "model_name": prof.model_name,
                    "num_params": int(prof.num_params),
                    "feature_dim": int(prof.feature_dim),
                    "memory_mb": float(prof.memory_mb),
                }
            )
        else:
            n_params = sum(p.numel() for p in c.model.parameters())
            param_bytes = sum(t.numel() * t.element_size() for t in c.model.state_dict().values())
            with torch.no_grad():
                feat, _ = c.model.forward_features(
                    torch.zeros(1, in_channels, image_size[0], image_size[1], device=device)
                )
            profiles_out.append(
                {
                    "client_id": idx,
                    "model_name": model_names[idx],
                    "num_params": int(n_params),
                    "feature_dim": int(feat.shape[1]),
                    "memory_mb": round(param_bytes / (1024.0 * 1024.0), 6),
                }
            )
    return profiles_out


def _reset_proxy_transform_seed(proxy_sub: Any, seed_val: int) -> None:
    """Deterministically reset WeakTransform RNG on TransformedSubset or ConcatDataset of FedHARM subsets."""
    if hasattr(proxy_sub, "transform") and hasattr(proxy_sub.transform, "reset_seed"):
        proxy_sub.transform.reset_seed(seed_val)
    elif isinstance(proxy_sub, ConcatDataset):
        for idx, sub_ds in enumerate(proxy_sub.datasets):
            _reset_proxy_transform_seed(sub_ds, seed_val + idx * 37)


def _prepare_fedharm_shared_plan(
    proxy_sub: Any,
    batch_size: int,
    seed: int,
) -> Tuple[DataLoader, List[int], int, int]:
    """Create a lazy DataLoader for FedHARM shared subset without retaining float32 batches in RAM."""
    n_shared = len(proxy_sub)
    if n_shared < 2:
        raise ValueError(f"FedHARM labeled shared subset requires >= 2 samples, got {n_shared}.")
    harm_bs = _safe_batch_size(n_shared, batch_size)
    loader = DataLoader(proxy_sub, batch_size=harm_bs, shuffle=False, num_workers=0)
    _reset_proxy_transform_seed(proxy_sub, seed)
    batch_sizes: List[int] = []
    provisioning_per_client = 0
    for xb, yb in loader:
        batch_sizes.append(int(xb.shape[0]))
        provisioning_per_client += int(xb.numel() * xb.element_size()) + int(yb.numel() * yb.element_size())
    return loader, batch_sizes, harm_bs, provisioning_per_client


def _build_resource_accounting(
    *,
    method: str,
    device: torch.device,
    clients: Sequence[Any],
    optimizer_label: str,
    data_protocols: Sequence[Dict[str, Any]],
    current_round_batch_peak_bytes: int,
    lazy_schedule_retained_batches: int,
) -> Dict[str, Any]:
    """Summarize all 10 resource components with measured vs estimated and CPU vs GPU separation."""
    audits = [p["proxy_resource_audit"] for p in data_protocols if p.get("proxy_resource_audit")]
    adapter_resident_bytes = sum(int(a.get("full_adapter_dataset_bytes", 0)) for a in audits)
    selected_proxy_storage_bytes = sum(int(a.get("selected_proxy_storage_bytes", 0)) for a in audits)
    referenced_source_slice_bytes = sum(int(a.get("referenced_source_slice_bytes", 0)) for a in audits)
    index_array_bytes = sum(int(a.get("index_array_bytes", 0)) for a in audits)
    dual_view_bytes = sum(int(a.get("fccl_plus_dual_view_bytes", 0)) for a in audits)
    fedharm_shared_bytes = sum(int(a.get("fedharm_shared_tensors_bytes", 0)) for a in audits)
    transform_intermediate_bytes = sum(int(a.get("transform_intermediate_bytes", 0)) for a in audits)
    storage_modes = [
        a.get("storage_mode", a.get("proxy_storage_mode"))
        for a in audits
        if a.get("storage_mode", a.get("proxy_storage_mode")) is not None
    ]

    model_param_bytes = 0
    for c in clients:
        model_obj = getattr(c, "model", None)
        if model_obj is not None:
            model_param_bytes += sum(int(t.numel() * t.element_size()) for t in model_obj.state_dict().values())

    # FedHARMClient maintains two persistent Adam optimizers (_private_opt_mgr and _align_opt_mgr)
    opt_mult = 4 if method == "FedHARM" else (2 if optimizer_label.startswith("Adam") else 1)
    optimizer_state_est_bytes = int(model_param_bytes * opt_mult)
    total_model_opt_bytes = int(model_param_bytes + optimizer_state_est_bytes)
    active_tensor_peak = max(int(current_round_batch_peak_bytes), fedharm_shared_bytes)

    cpu_ram_bytes_estimate = (
        int(adapter_resident_bytes + selected_proxy_storage_bytes + transform_intermediate_bytes + active_tensor_peak)
        + (0 if device.type == "cuda" else total_model_opt_bytes)
    )
    gpu_vram_bytes_estimate = (
        int(total_model_opt_bytes + active_tensor_peak) if device.type == "cuda" else 0
    )

    return {
        "method": method,
        "execution_device": str(device),
        "proxy_storage_modes": storage_modes,
        "adapter_resident_bytes": int(adapter_resident_bytes),
        "selected_proxy_storage_bytes": int(selected_proxy_storage_bytes),
        "referenced_source_slice_bytes": int(referenced_source_slice_bytes),
        "index_array_bytes": int(index_array_bytes),
        "retained_schedule_tensor_bytes": 0,
        "lazy_schedule_retained_batches": int(lazy_schedule_retained_batches),
        "current_round_batch_peak_bytes": int(current_round_batch_peak_bytes),
        "fccl_plus_dual_view_bytes": int(dual_view_bytes),
        "fedharm_shared_cache_bytes": int(fedharm_shared_bytes),
        "transform_intermediate_bytes": int(transform_intermediate_bytes),
        "dataloader_and_worker_bytes": 0,
        "model_parameters_bytes": int(model_param_bytes),
        "optimizer_state_estimated_bytes": int(optimizer_state_est_bytes),
        "total_model_and_optimizer_bytes": int(total_model_opt_bytes),
        "cpu_ram_bytes_estimate": int(cpu_ram_bytes_estimate),
        "gpu_vram_bytes_estimate": int(gpu_vram_bytes_estimate),
        "estimation_classification": {
            "measured": [
                "adapter_resident_bytes",
                "selected_proxy_storage_bytes",
                "referenced_source_slice_bytes",
                "index_array_bytes",
                "retained_schedule_tensor_bytes",
                "current_round_batch_peak_bytes",
                "dataloader_and_worker_bytes",
                "model_parameters_bytes",
            ],
            "estimated": [
                "fccl_plus_dual_view_bytes",
                "fedharm_shared_cache_bytes",
                "transform_intermediate_bytes",
                "optimizer_state_estimated_bytes",
                "cpu_ram_bytes_estimate",
                "gpu_vram_bytes_estimate",
            ],
        },
    }


def _execute_core_protocol(
    *,
    config: Real2DExperimentConfig,
    client_partitions: Sequence[Dataset],
    client_domain_indices: Sequence[int],
    domain_names: Sequence[str],
    val_datasets: Sequence[Dataset],
    test_datasets: Sequence[Dataset],
    probe_train_dataset: Dataset,
    proxy_sub: Any,
    proxy_cfg: TransformConfig,
    in_channels: int,
    image_size: Tuple[int, int],
    num_classes: int,
    data_protocols: Sequence[Dict[str, Any]],
    proxy_normalization: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run training, validation curve, communication accounting, and 1-time held-out evaluation."""
    set_seed(config.seed)
    device = torch.device(config.device)
    num_clients = len(client_partitions)
    num_domains = len(domain_names)
    model_names = list(config.resolved_client_models())
    lr = config.resolved_lr()

    val_loaders = [
        DataLoader(v_ds, batch_size=config.batch_size, shuffle=False, num_workers=0) for v_ds in val_datasets
    ]
    raw_test_loaders = [
        DataLoader(t_ds, batch_size=config.batch_size, shuffle=False, num_workers=0) for t_ds in test_datasets
    ]

    # Evaluation pass budgets:
    # - single-domain / cross-domain FedAvg: 1 global model pass per test loader
    # - heterogeneous methods: 1 pass per client on each domain test loader
    permitted_eval_events = len(raw_test_loaders)
    tracked_test_loaders: List[_TrackedTestDataLoader] = []
    for t_idx, raw_tl in enumerate(raw_test_loaders):
        if num_domains >= 2:
            max_passes = 1 if config.method == "FedAvg" else num_clients
        else:
            # cross-domain transfer uses raw_test_loaders = [source_test, target_test] -> 1 global or num_clients pooled each
            max_passes = 1 if config.method == "FedAvg" else num_clients
        tracked_test_loaders.append(
            _TrackedTestDataLoader(raw_tl, max_loader_passes=max_passes, max_eval_events=1)
        )

    pooled_val_loader = (
        DataLoader(ConcatDataset(list(val_datasets)), batch_size=config.batch_size, shuffle=False, num_workers=0)
        if len(val_datasets) > 1
        else val_loaders[0]
    )

    upload_bytes = 0
    download_bytes = 0
    proxy_provisioning_bytes = 0
    shared_subset_provisioning_bytes = 0
    selection_metadata_bytes = 0
    upload_transmissions = 0
    download_transmissions = 0
    metadata_transmissions = 0
    num_transmissions = 0
    train_time_sec = 0.0
    ssl_train_time_sec = 0.0
    probe_train_time_sec = 0.0
    eval_time_sec = 0.0
    comm_agg_time_sec = 0.0
    val_curve: List[float] = []
    proxy_schedule: List[Dict[str, Any]] = []
    proxy_coverage: Optional[Dict[str, Any]] = None
    protocol_fidelity: Optional[Dict[str, Any]] = None
    lazy_schedule_retained_batches = 0
    current_round_batch_peak_bytes = 0
    batches_executed_per_client = [0 for _ in range(num_clients)]
    effective_batch_sizes = [_safe_batch_size(len(p), config.batch_size) for p in client_partitions]

    if config.method == "FedAvg":
        srv = FedAvgServer(
            build_model(model_names[0], in_channels=in_channels, num_classes=num_classes), device=device
        )
        clients: List[Any] = [
            FedAvgClient(
                i,
                build_model(model_names[i], in_channels=in_channels, num_classes=num_classes),
                client_partitions[i],
                batch_size=effective_batch_sizes[i],
                lr=lr,
                optimizer_name=config.optimizer or "SGD",
                num_classes=num_classes,
                seed=config.seed,
                device=device,
            )
            for i in range(num_clients)
        ]
        optimizer_label = f"{config.optimizer or 'SGD'}(momentum=0.9)"
        batches_executed_per_client = [
            len(c.train_loader) * config.local_epochs * config.rounds for c in clients
        ]
        for _ in range(config.rounds):
            gw = srv.global_model.state_dict()
            payloads = []
            t_tr = time.perf_counter()
            for c in clients:
                c.set_weights(gw)
                p = c.local_train(local_epochs=config.local_epochs)
                upload_bytes += int(p["bytes_sent"])
                upload_transmissions += 1
                num_transmissions += 1
                payloads.append(p)
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            agg = srv.aggregate(payloads)
            download_bytes += int(agg["bytes_broadcast"])
            download_transmissions += num_clients
            num_transmissions += num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_ev = time.perf_counter()
            val_curve.append(float(evaluate_classifier(srv.global_model, pooled_val_loader, device, num_classes)["accuracy"]))
            eval_time_sec += time.perf_counter() - t_ev
        eval_models: List[torch.nn.Module] = [srv.global_model]
        client_eval_models: List[torch.nn.Module] = [srv.global_model for _ in range(num_clients)]

    elif config.method == "FCCL":
        lazy_sched = LazyProxyRoundSchedule(
            proxy_sub,
            batch_size=config.resolved_proxy_batch_size(),
            rounds=config.rounds,
            seed=config.seed,
            proxy_cfg=proxy_cfg,
            dual_views=False,
        )
        srv = FCCLServer(num_classes=num_classes)
        clients = [
            FCCLClient(
                i,
                create_client_profile(model_names[i], in_channels=in_channels, num_classes=num_classes),
                client_partitions[i],
                batch_size=effective_batch_sizes[i],
                lr=lr,
                device=device,
            )
            for i in range(num_clients)
        ]
        optimizer_label = "Adam"
        protocol_fidelity = {
            "status": "real_2d_reduced_scale_variant",
            "paper_reference": "Huang et al., CVPR 2022 (FCCL)",
            "faithful_elements": [
                "Mean-subtracted batch-normalized FCCM cross-correlation matrix (CVPR 2022 Eq. 4)",
                "Collaborative dual knowledge distillation + intra-domain teacher pretraining (CVPR 2022 Eqs. 5-7)",
                "Private supervised cross-entropy learning",
            ],
            "documented_variations": [
                "Lightweight mini-CNNs with per-client local classifier heads vs ResNet/MobileNet/EfficientNet scale",
                "Digits horizontal flips disabled (allow_horizontal_flip=False)",
                "Lazy round-by-round cyclic mini-batches from stageable real proxy pool rather than full CIFAR-100/ImageNet preload",
            ],
        }
        batches_executed_per_client = [len(c.train_loader) * config.local_epochs * config.rounds for c in clients]
        t_tr = time.perf_counter()
        for c in clients:
            c.pretrain_intra_teacher(epochs=1)
        train_time_sec += time.perf_counter() - t_tr
        for r_idx in range(config.rounds):
            x_pub, _, _ = lazy_sched.get_round_batches(r_idx)
            current_round_batch_peak_bytes = max(
                current_round_batch_peak_bytes,
                int(x_pub.numel() * x_pub.element_size()),
            )
            t_tr = time.perf_counter()
            sigs = [c.compute_public_logits(x_pub) for c in clients]
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            upload_bytes += sum(int(s.numel() * s.element_size()) for s in sigs)
            z_bar = srv.aggregate_logits(sigs)
            download_bytes += int(z_bar.numel() * z_bar.element_size()) * num_clients
            upload_transmissions += num_clients
            download_transmissions += num_clients
            num_transmissions += 2 * num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_tr = time.perf_counter()
            for c in clients:
                c.collaborative_step(x_pub, z_bar)
                c.local_continual_step(epochs=config.local_epochs)
            train_time_sec += time.perf_counter() - t_tr
            del x_pub
            t_ev = time.perf_counter()
            val_curve.append(
                float(evaluate_pooled_classifiers([c.model for c in clients], pooled_val_loader, device, num_classes)["mean_client_accuracy"])
            )
            eval_time_sec += time.perf_counter() - t_ev
        proxy_schedule = lazy_sched.schedule
        proxy_coverage = lazy_sched.coverage_summary()
        proxy_provisioning_bytes = int(lazy_sched.unique_proxy_bytes()) * num_clients
        client_eval_models = [c.model for c in clients]

    elif config.method == "FCCL+":
        lazy_sched = LazyProxyRoundSchedule(
            proxy_sub,
            batch_size=config.resolved_proxy_batch_size(),
            rounds=config.rounds,
            seed=config.seed,
            proxy_cfg=proxy_cfg,
            dual_views=True,
        )
        srv = FCCLPlusServer(num_classes=num_classes)
        clients = [
            FCCLPlusClient(
                i,
                create_client_profile(model_names[i], in_channels=in_channels, num_classes=num_classes),
                client_partitions[i],
                batch_size=effective_batch_sizes[i],
                lr=lr,
                device=device,
            )
            for i in range(num_clients)
        ]
        optimizer_label = "Adam"
        protocol_fidelity = {
            "status": "real_2d_reduced_scale_weak_to_strong_variation",
            "paper_reference": "Huang et al., IEEE TPAMI 2024 (FCCL+)",
            "faithful_elements": [
                "Mean-subtracted batch-normalized FCCM cross-correlation matrix M_i (Eqs. 1-2)",
                "Diagonal-removed cosine instance-similarity FISL loss (Eqs. 3-5)",
                "Non-target distillation FNTD against theta^{e-1} + private CE (Eqs. 13-14)",
            ],
            "documented_variations": [
                "Dual weak-signal -> strong-update proxy view variation vs TPAMI Alg. 1 single symmetric public batch per round",
                "Lightweight mini-CNNs with per-client local classifier heads vs ResNet/MobileNet/EfficientNet/GoogLeNet scale",
                "Digits horizontal flips disabled (allow_horizontal_flip=False) vs Sec. IV-A RandomHorizontalFlip(p=0.5)",
                "Lazy round-by-round cyclic mini-batches from stageable real dataset (e.g., CIFAR-10) rather than full 5000 CIFAR-100/ImageNet pool",
            ],
        }
        batches_executed_per_client = [len(c.train_loader) * config.local_epochs * config.rounds for c in clients]
        for r_idx in range(config.rounds):
            x_pub_w, x_pub_s, _ = lazy_sched.get_round_batches(r_idx)
            assert x_pub_s is not None
            current_round_batch_peak_bytes = max(
                current_round_batch_peak_bytes,
                int(x_pub_w.numel() * x_pub_w.element_size() + x_pub_s.numel() * x_pub_s.element_size()),
            )
            t_tr = time.perf_counter()
            sigs = [c.compute_public_signals(x_pub_w) for c in clients]
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            logits_list = [s[0] for s in sigs]
            sims_list = [s[1] for s in sigs]
            upload_bytes += sum(int(l.numel() * 4 + s.numel() * 4) for l, s in sigs)
            z_bar, s_bar = srv.aggregate_signals(logits_list, sims_list)
            download_bytes += int(z_bar.numel() * 4 + s_bar.numel() * 4) * num_clients
            upload_transmissions += num_clients
            download_transmissions += num_clients
            num_transmissions += 2 * num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_tr = time.perf_counter()
            for c in clients:
                c.collaborative_step(x_pub_s, z_bar, s_bar)
                c.local_fntd_step(epochs=config.local_epochs)
            train_time_sec += time.perf_counter() - t_tr
            del x_pub_w, x_pub_s
            t_ev = time.perf_counter()
            val_curve.append(
                float(evaluate_pooled_classifiers([c.model for c in clients], pooled_val_loader, device, num_classes)["mean_client_accuracy"])
            )
            eval_time_sec += time.perf_counter() - t_ev
        proxy_schedule = lazy_sched.schedule
        proxy_coverage = lazy_sched.coverage_summary()
        proxy_provisioning_bytes = int(lazy_sched.unique_proxy_bytes()) * num_clients
        client_eval_models = [c.model for c in clients]

    elif config.method == "FedHARM":
        shared_loader, shared_batch_sizes, harm_bs, provisioning_per_client = _prepare_fedharm_shared_plan(
            proxy_sub, config.resolved_proxy_batch_size(), config.seed
        )
        n_shared = len(proxy_sub)
        align_epochs = config.local_epochs
        shared_subset_provisioning_bytes = int(provisioning_per_client) * num_clients
        proxy_coverage = {
            "sampling_policy": "full_shared_subset_every_round_lazy",
            "pool_size": n_shared,
            "shared_batch_size": harm_bs,
            "shared_batches_per_round": len(shared_batch_sizes),
            "unique_samples_covered": n_shared,
            "coverage_fraction": 1.0,
            "align_epochs_per_round": align_epochs,
            "lazy_schedule_retained_batches": 0,
        }
        protocol_fidelity = {
            "status": "reduced_scale_full_shared_coverage_variant",
            "paper_reference": "Kastellos et al., ECCV 2024 (FedHARM)",
            "shared_subset_size": n_shared,
            "batch_sizes_per_round": shared_batch_sizes,
            "private_epochs_per_round": config.local_epochs,
            "align_epochs_per_round": align_epochs,
            "optimizer": "Adam",
            "learning_rate": lr,
            "lr_schedule": f"constant_lr_{lr}",
            "full_subset_coverage": True,
        }
        srv = FedHARMServer()
        clients = [
            FedHARMClient(
                i,
                create_client_profile(model_names[i], in_channels=in_channels, num_classes=num_classes),
                client_partitions[i],
                batch_size=effective_batch_sizes[i],
                lr=lr,
                device=device,
            )
            for i in range(num_clients)
        ]
        optimizer_label = "Adam"
        batches_executed_per_client = [
            (len(c.private_loader) * config.local_epochs + len(shared_batch_sizes) * (1 + align_epochs)) * config.rounds
            for c in clients
        ]
        for r_idx in range(config.rounds):
            t_tr = time.perf_counter()
            for c in clients:
                c.local_train_private(epochs=config.local_epochs)
            round_tf_seed = int(config.seed) + 202 + r_idx * 997
            _reset_proxy_transform_seed(proxy_sub, round_tf_seed)
            round_g_descs: List[torch.Tensor] = []
            for x_b, y_b in shared_loader:
                current_round_batch_peak_bytes = max(
                    current_round_batch_peak_bytes,
                    int(x_b.numel() * x_b.element_size() + y_b.numel() * y_b.element_size()),
                )
                descs_b = [c.extract_shared_descriptors(x_b, y_b) for c in clients]
                train_time_sec += time.perf_counter() - t_tr
                t_ag = time.perf_counter()
                upload_bytes += sum(int(d.numel() * d.element_size()) for d in descs_b)
                g_desc_b = srv.aggregate_descriptors(descs_b)
                download_bytes += int(g_desc_b.numel() * g_desc_b.element_size()) * num_clients
                upload_transmissions += num_clients
                download_transmissions += num_clients
                num_transmissions += 2 * num_clients
                comm_agg_time_sec += time.perf_counter() - t_ag
                round_g_descs.append(g_desc_b)
                del x_b, y_b
                t_tr = time.perf_counter()
            for _ in range(align_epochs):
                _reset_proxy_transform_seed(proxy_sub, round_tf_seed)
                for (x_b, y_b), g_desc_b in zip(shared_loader, round_g_descs):
                    for c in clients:
                        c.align_on_shared(x_b, y_b, g_desc_b)
                    del x_b, y_b
            del round_g_descs
            train_time_sec += time.perf_counter() - t_tr
            t_ev = time.perf_counter()
            val_curve.append(
                float(evaluate_pooled_classifiers([c.model for c in clients], pooled_val_loader, device, num_classes)["mean_client_accuracy"])
            )
            eval_time_sec += time.perf_counter() - t_ev
            proxy_schedule.append({"round": r_idx, "batch_sizes": shared_batch_sizes, "samples": n_shared})
        client_eval_models = [c.model for c in clients]

    elif config.method == "FedFoA":
        proj_dim = int(config.proj_dim)
        ssl_bs = max(config.batch_size, proj_dim)
        srv = FedFoAServer(proj_dim=proj_dim)
        clients = [
            FedFoAClient(
                i,
                create_client_profile(model_names[i], in_channels=in_channels, num_classes=num_classes, feat_dim=proj_dim),
                client_partitions[i],
                batch_size=ssl_bs,
                lr=lr,
                device=device,
            )
            for i in range(num_clients)
        ]
        optimizer_label = "SGD(momentum=0.9)"
        effective_batch_sizes = [c.effective_batch_size for c in clients]
        pool = None
        for r_idx in range(config.rounds):
            r_mats = []
            t_tr = time.perf_counter()
            for idx, c in enumerate(clients):
                out = c.local_ssl_epoch(server_r_pool=pool, warmup=(r_idx == 0))
                upload_bytes += int(out["bytes_uploaded"])
                download_bytes += int(out["bytes_downloaded"])
                selection_metadata_bytes += int(out["selection_metadata_bytes"])
                if int(out["selection_metadata_bytes"]) > 0:
                    metadata_transmissions += 1
                upload_transmissions += int(out["r_uploaded_count"])
                download_transmissions += int(out["r_downloaded_count"])
                num_transmissions += int(out["r_uploaded_count"]) + int(out["r_downloaded_count"])
                batches_executed_per_client[idx] += int(out["batches_executed"])
                r_mats.append(out["r_bar"])
            elapsed_ssl = time.perf_counter() - t_tr
            ssl_train_time_sec += elapsed_ssl
            train_time_sec += elapsed_ssl
            t_ag = time.perf_counter()
            pool = srv.update_pool(r_mats)
            comm_agg_time_sec += time.perf_counter() - t_ag
        probe_res = [
            _fit_and_eval_linear_probe(c.model, probe_train_dataset, pooled_val_loader, None, device, num_classes=num_classes, seed=config.seed + idx)
            for idx, c in enumerate(clients)
        ]
        probe_train_time_sec = sum(float(p["probe_train_time_sec"]) for p in probe_res)
        eval_time_sec += sum(float(p["eval_time_sec"]) for p in probe_res)
        val_curve.append(round(float(np.mean([float(p["val_accuracy"]) for p in probe_res])), 6))
        client_eval_models = [p["probed_model"] for p in probe_res]
    else:
        raise ValueError(f"Unknown method '{config.method}'.")

    client_profiles = _collect_client_profiles(clients, model_names, in_channels, image_size, device)
    resource_accounting = _build_resource_accounting(
        method=config.method,
        device=device,
        clients=clients,
        optimizer_label=optimizer_label,
        data_protocols=data_protocols,
        current_round_batch_peak_bytes=current_round_batch_peak_bytes,
        lazy_schedule_retained_batches=lazy_schedule_retained_batches,
    )
    best_val_round = int(np.argmax(val_curve)) if val_curve else None
    best_val_accuracy = round(float(max(val_curve)), 6) if val_curve else None

    # ---- HELD-OUT TEST EVALUATION STAGE (ONLY ONCE PER DOMAIN TEST LOADER) ----
    t_ev = time.perf_counter()
    for tl in tracked_test_loaders:
        tl.unlock_final_eval()

    cross_domain_metrics: Optional[Dict[str, Any]] = None
    cross_domain_transfer: Optional[Dict[str, Any]] = None
    per_client_summary: Dict[str, Any] = {}
    primary_metrics: Dict[str, Any] = {}
    final_test_accuracy: float = 0.0
    final_macro_f1: Optional[float] = None

    if num_domains >= 2:
        # Multi-domain collaborative evaluation (K x K matrix -> exact A_Intra / A_Inter)
        domain_model_groups: List[List[torch.nn.Module]] = [[] for _ in range(num_domains)]
        if config.method == "FedAvg":
            per_domain_global: List[Dict[str, Any]] = []
            for j, tl in enumerate(tracked_test_loaders):
                passes_before = tl.loader_iterations
                m_j = evaluate_classifier(eval_models[0], tl, device, num_classes=num_classes)
                tl.record_eval_event(f"global_domain_{domain_names[j]}_eval", tl.loader_iterations - passes_before)
                per_domain_global.append(m_j)
            accs_row = [round(float(m["accuracy"]), 6) for m in per_domain_global]
            matrix = [list(accs_row) for _ in range(num_domains)]
            cross_domain_metrics = compute_a_intra_and_a_inter(matrix, domain_names=domain_names)
            cross_domain_metrics["evaluation_scope"] = "homogeneous_global_consensus_evaluated_per_domain"
            final_test_accuracy = float(cross_domain_metrics["a_intra_avg"])
            f1_vals = [float(m["macro_f1"]) for m in per_domain_global if m.get("macro_f1") is not None]
            final_macro_f1 = round(float(np.mean(f1_vals)), 6) if f1_vals else None
            primary_metrics = per_domain_global[0]
        else:
            for cid, d_idx in enumerate(client_domain_indices):
                domain_model_groups[d_idx].append(client_eval_models[cid])
            passes_before_list = [tl.loader_iterations for tl in tracked_test_loaders]
            cross_domain_metrics = evaluate_cross_domain_matrix(
                domain_models=domain_model_groups,
                domain_test_loaders=tracked_test_loaders,
                domain_names=domain_names,
                device=device,
                num_classes=num_classes,
            )
            for j, tl in enumerate(tracked_test_loaders):
                tl.record_eval_event(
                    f"multi_domain_matrix_{domain_names[j]}_eval",
                    tl.loader_iterations - passes_before_list[j],
                )
            final_test_accuracy = float(cross_domain_metrics["a_intra_avg"])
            # Macro F1 across diagonal (intra-domain) client evaluations
            diag_f1 = []
            for d_idx in range(num_domains):
                cell_f1 = [v for v in cross_domain_metrics["cell_details"][d_idx][d_idx]["client_macro_f1"] if v is not None]
                diag_f1.extend(cell_f1)
            final_macro_f1 = round(float(np.mean(diag_f1)), 6) if diag_f1 else None
            primary_metrics = {
                "accuracy": final_test_accuracy,
                "macro_f1": final_macro_f1,
                "a_intra_avg": cross_domain_metrics["a_intra_avg"],
                "a_inter_avg": cross_domain_metrics["a_inter_avg"],
            }
    elif len(tracked_test_loaders) == 2:
        # Cross-domain transfer evaluation: source held-out test + target held-out test
        src_tl, tgt_tl = tracked_test_loaders
        if config.method == "FedAvg":
            pb = src_tl.loader_iterations
            src_m = evaluate_classifier(eval_models[0], src_tl, device, num_classes=num_classes)
            src_tl.record_eval_event("source_global_test_eval", src_tl.loader_iterations - pb)
            pb_t = tgt_tl.loader_iterations
            tgt_m = evaluate_classifier(eval_models[0], tgt_tl, device, num_classes=num_classes)
            tgt_tl.record_eval_event("target_global_test_eval", tgt_tl.loader_iterations - pb_t)
            src_acc = float(src_m["accuracy"])
            tgt_acc = float(tgt_m["accuracy"])
            primary_metrics = tgt_m
            final_macro_f1 = tgt_m.get("macro_f1")
        else:
            pb = src_tl.loader_iterations
            src_pooled = evaluate_pooled_classifiers(client_eval_models, src_tl, device, num_classes=num_classes)
            src_tl.record_eval_event("source_pooled_test_eval", src_tl.loader_iterations - pb)
            pb_t = tgt_tl.loader_iterations
            tgt_pooled = evaluate_pooled_classifiers(client_eval_models, tgt_tl, device, num_classes=num_classes)
            tgt_tl.record_eval_event("target_pooled_test_eval", tgt_tl.loader_iterations - pb_t)
            src_acc = float(src_pooled["mean_client_accuracy"])
            tgt_acc = float(tgt_pooled["mean_client_accuracy"])
            primary_metrics = tgt_pooled["pooled_metrics"]
            final_macro_f1 = primary_metrics.get("macro_f1")
            per_client_summary = {"source_test": src_pooled["per_client"], "target_test": tgt_pooled["per_client"]}
        final_test_accuracy = tgt_acc
        cross_domain_transfer = {
            "source_domain": config.source_domain,
            "target_domain": config.target_domain,
            "source_test_accuracy": round(src_acc, 6),
            "target_test_accuracy": round(tgt_acc, 6),
            "accuracy_delta_target_minus_source": round(tgt_acc - src_acc, 6),
            "evaluation_protocol": "preprocessing_aligned_zero_target_adaptation_transfer",
            "a_inter_avg": None,
            "a_inter_note": "Single trained domain; multi-domain A_Inter requires >= 2 distinct trained domain groups.",
        }
    else:
        # Standard single-domain evaluation
        tl = tracked_test_loaders[0]
        if config.method == "FedAvg":
            pb = tl.loader_iterations
            test_m = evaluate_classifier(eval_models[0], tl, device, num_classes=num_classes)
            tl.record_eval_event("global_model_eval", tl.loader_iterations - pb)
            primary_metrics = test_m
            final_test_accuracy = float(test_m["accuracy"])
            final_macro_f1 = test_m.get("macro_f1")
            per_client_summary = evaluate_pooled_classifiers(client_eval_models, val_loaders[0], device, num_classes=num_classes)
            per_client_summary["evaluation_split"] = "val"
        else:
            pb = tl.loader_iterations
            per_client_summary = evaluate_pooled_classifiers(client_eval_models, tl, device, num_classes=num_classes)
            tl.record_eval_event("pooled_clients_eval", tl.loader_iterations - pb)
            per_client_summary["evaluation_split"] = "test"
            primary_metrics = per_client_summary["pooled_metrics"]
            final_test_accuracy = float(per_client_summary["mean_client_accuracy"])
            final_macro_f1 = primary_metrics.get("macro_f1")

    eval_time_sec += time.perf_counter() - t_ev

    for tl in tracked_test_loaders:
        if len(tl.eval_events) != 1:
            raise RuntimeError(f"Expected 1 held-out evaluation event per test loader, got {tl.eval_events}.")

    bytes_transferred = int(upload_bytes + download_bytes)
    total_time_sec = float(train_time_sec + eval_time_sec + comm_agg_time_sec + probe_train_time_sec)

    out: Dict[str, Any] = {
        "seed": int(config.seed),
        "method": config.method,
        "execution_mode": config.execution_mode(),
        "supervision_group": METHOD_SUPERVISION_GROUP[config.method],
        "config": config.to_dict(),
        "config_fingerprint": config.config_fingerprint(),
        "augmentation_policy": METHOD_AUGMENTATION_POLICY[config.method],
        "num_workers": 0,
        "client_profiles": client_profiles,
        "optimizer": optimizer_label,
        "learning_rate": lr,
        "effective_batch_sizes": effective_batch_sizes,
        "batches_executed_per_client": batches_executed_per_client,
        "val_accuracy_curve": [round(float(v), 6) for v in val_curve],
        "best_val_round": best_val_round,
        "best_val_accuracy": best_val_accuracy,
        "final_test_accuracy": round(float(final_test_accuracy), 6),
        "final_macro_f1": round(float(final_macro_f1), 6) if final_macro_f1 is not None else None,
        "primary_metrics": primary_metrics,
        "per_client": per_client_summary,
        "cross_domain_metrics": cross_domain_metrics,
        "cross_domain_transfer": cross_domain_transfer,
        "communication": {
            "algo_upload_bytes": int(upload_bytes),
            "algo_download_bytes": int(download_bytes),
            "algo_total_bytes": bytes_transferred,
            "proxy_provisioning_bytes": int(proxy_provisioning_bytes),
            "shared_subset_provisioning_bytes": int(shared_subset_provisioning_bytes),
            "modeled_control_metadata_bytes": int(selection_metadata_bytes),
            "upload_transmissions": int(upload_transmissions),
            "download_transmissions": int(download_transmissions),
            "metadata_transmissions": int(metadata_transmissions),
            "total_transmissions": int(num_transmissions),
        },
        "timing": {
            "train_time_sec": round(train_time_sec, 6),
            "ssl_train_time_sec": round(ssl_train_time_sec, 6),
            "probe_train_time_sec": round(probe_train_time_sec, 6),
            "comm_agg_time_sec": round(comm_agg_time_sec, 6),
            "eval_time_sec": round(eval_time_sec, 6),
            "total_time_sec": round(total_time_sec, 6),
        },
        "data_protocol": list(data_protocols),
        "proxy_normalization": proxy_normalization,
        "proxy_schedule": proxy_schedule,
        "proxy_coverage": proxy_coverage,
        "protocol_fidelity": protocol_fidelity,
        "resource_accounting": resource_accounting,
        "test_eval_audit": {
            "num_test_loaders": len(tracked_test_loaders),
            "events_per_loader": [list(tl.eval_events) for tl in tracked_test_loaders],
            "passes_per_loader": [int(tl.loader_iterations) for tl in tracked_test_loaders],
        },
    }
    if extra_metadata:
        out["domain_metadata"] = extra_metadata
    return out


def _run_single_domain(config: Real2DExperimentConfig) -> Dict[str, Any]:
    train_ad, test_ad = _load_adapter_pair(
        config.dataset_name, config.resolved_train_root(), config.resolved_test_root(), config.download
    )
    ext_proxy_ad = _load_external_proxy_adapter(config)

    channels = config.target_channels or train_ad.metadata.channels
    image_size = config.target_size or train_ad.metadata.image_size
    tfs = _build_domain_transforms(
        train_ad.metadata, channels, image_size, config.normalization_policy, config.method, config.seed
    )
    uses_proxy = config.method in ("FCCL", "FCCL+", "FedHARM")
    proxy_meta = ext_proxy_ad.metadata if ext_proxy_ad is not None else train_ad.metadata
    if uses_proxy:
        proxy_cfg, proxy_norm_meta = _resolve_proxy_transform_config(
            config,
            proxy_meta,
            channels,
            image_size,
            is_external_proxy=(ext_proxy_ad is not None),
        )
        proxy_tf: Any = (
            WeakTransform(config=proxy_cfg, seed=config.seed + 202)
            if config.method == "FedHARM"
            else EvaluationTransform(config=proxy_cfg)
        )
    else:
        proxy_cfg = tfs["config"]
        proxy_norm_meta = None
        proxy_tf = tfs["proxy"]

    train_sub, proxy_sub, val_sub, test_sub, protocol = load_real_four_way_splits(
        train_ad,
        test_ad,
        val_ratio=config.val_ratio,
        proxy_ratio=config.proxy_ratio,
        seed=config.seed,
        method=config.method,
        external_proxy_adapter=ext_proxy_ad,
        train_transform=tfs["train"],
        proxy_transform=proxy_tf,
        eval_transform=tfs["eval"],
        dedup_by_content_hash=config.dedup_by_content_hash,
        max_proxy_samples=config.max_proxy_samples,
        max_proxy_memory_mb=config.max_proxy_memory_mb,
        proxy_selection_seed=config.resolved_proxy_selection_seed(),
        proxy_batch_size=config.resolved_proxy_batch_size(),
        proxy_target_channels=channels,
        proxy_target_size=image_size,
        proxy_dual_views=(config.method == "FCCL+"),
    )
    protocol["proxy_normalization"] = proxy_norm_meta
    _validate_four_way_isolation(
        train_sub, proxy_sub, val_sub, test_sub, has_external_proxy=ext_proxy_ad is not None
    )
    ext_proxy_ad = None

    parts = build_federated_partitions(
        train_sub,
        num_clients=config.num_clients,
        partition=config.partition,
        alpha=config.alpha,
        beta=config.beta,
        seed=config.seed,
        min_samples=config.min_client_samples,
    )
    validate_partition_coverage(parts, len(train_sub))
    protocol["client_sample_counts"] = [len(p) for p in parts]
    protocol["client_class_histograms"] = [
        compute_class_histogram(p, train_ad.metadata.num_classes) for p in parts
    ]
    protocol["split_fingerprints"] = {
        "train": _deterministic_split_fingerprint(train_sub),
        "val": compute_dataset_fingerprint(val_sub),
        "test": compute_dataset_fingerprint(test_sub),
        "proxy": (
            _compute_unlabeled_fingerprint(proxy_sub)
            if isinstance(proxy_sub, UnlabeledProxyDataset)
            else (compute_dataset_fingerprint(proxy_sub) if proxy_sub is not None else None)
        ),
    }

    return _execute_core_protocol(
        config=config,
        client_partitions=parts,
        client_domain_indices=[0 for _ in range(config.num_clients)],
        domain_names=[config.dataset_name],
        val_datasets=[val_sub],
        test_datasets=[test_sub],
        probe_train_dataset=TransformedSubset(train_sub.subset, transform=tfs["eval"], split_role="train")
        if hasattr(train_sub, "subset")
        else train_sub,
        proxy_sub=proxy_sub,
        proxy_cfg=proxy_cfg,
        in_channels=channels,
        image_size=image_size,
        num_classes=train_ad.metadata.num_classes,
        data_protocols=[protocol],
        proxy_normalization=proxy_norm_meta,
    )


def _run_cross_domain_transfer(config: Real2DExperimentConfig) -> Dict[str, Any]:
    assert config.source_domain is not None and config.target_domain is not None
    src_train_ad, src_test_ad = _load_adapter_pair(
        config.source_domain, config.resolved_train_root(), config.resolved_test_root(), config.download
    )
    _, tgt_test_ad = _load_adapter_pair(
        config.target_domain, config.resolved_train_root(), config.resolved_test_root(), config.download
    )
    ext_proxy_ad = _load_external_proxy_adapter(config)

    compat = check_cross_domain_compatibility(
        src_train_ad.metadata,
        tgt_test_ad.metadata,
        target_channels=config.target_channels,
        target_size=config.target_size,
        normalization_policy=config.normalization_policy,
    )
    channels = int(compat["target_channels"])
    image_size = tuple(compat["target_size"])

    src_tfs = _build_domain_transforms(
        src_train_ad.metadata, channels, image_size, config.normalization_policy, config.method, config.seed
    )
    tgt_tfs = _build_domain_transforms(
        tgt_test_ad.metadata,
        channels,
        image_size,
        config.normalization_policy,
        config.method,
        config.seed,
        stats_override=src_train_ad.metadata.normalization_stats,
    )
    ensure_eval_transform_only("test", tgt_tfs["eval"])
    uses_proxy = config.method in ("FCCL", "FCCL+", "FedHARM")
    proxy_meta = ext_proxy_ad.metadata if ext_proxy_ad is not None else src_train_ad.metadata
    if uses_proxy:
        proxy_cfg, proxy_norm_meta = _resolve_proxy_transform_config(
            config,
            proxy_meta,
            channels,
            image_size,
            is_external_proxy=(ext_proxy_ad is not None),
        )
        proxy_tf_cd: Any = (
            WeakTransform(config=proxy_cfg, seed=config.seed + 202)
            if config.method == "FedHARM"
            else EvaluationTransform(config=proxy_cfg)
        )
    else:
        proxy_cfg = src_tfs["config"]
        proxy_norm_meta = None
        proxy_tf_cd = src_tfs["proxy"]

    train_sub, proxy_sub, val_sub, src_test_sub, protocol = load_real_four_way_splits(
        src_train_ad,
        src_test_ad,
        val_ratio=config.val_ratio,
        proxy_ratio=config.proxy_ratio,
        seed=config.seed,
        method=config.method,
        external_proxy_adapter=ext_proxy_ad,
        train_transform=src_tfs["train"],
        proxy_transform=proxy_tf_cd,
        eval_transform=src_tfs["eval"],
        dedup_by_content_hash=config.dedup_by_content_hash,
        max_proxy_samples=config.max_proxy_samples,
        max_proxy_memory_mb=config.max_proxy_memory_mb,
        proxy_selection_seed=config.resolved_proxy_selection_seed(),
        proxy_batch_size=config.resolved_proxy_batch_size(),
        proxy_target_channels=channels,
        proxy_target_size=image_size,
        proxy_dual_views=(config.method == "FCCL+"),
    )
    protocol["proxy_normalization"] = proxy_norm_meta
    tgt_test_sub = TransformedSubset(
        Subset(tgt_test_ad, list(range(len(tgt_test_ad)))),
        transform=tgt_tfs["eval"],
        split_role="test",
    )
    _validate_four_way_isolation(
        train_sub,
        proxy_sub,
        val_sub,
        src_test_sub,
        has_external_proxy=ext_proxy_ad is not None,
        extra_disjoint_sets=(tgt_test_sub,),
    )
    ext_proxy_ad = None

    parts = build_federated_partitions(
        train_sub,
        num_clients=config.num_clients,
        partition=config.partition,
        alpha=config.alpha,
        beta=config.beta,
        seed=config.seed,
        min_samples=config.min_client_samples,
    )
    validate_partition_coverage(parts, len(train_sub))
    protocol["target_domain"] = config.target_domain
    protocol["target_test_samples"] = len(tgt_test_sub)
    protocol["split_fingerprints"] = {
        "source_train": _deterministic_split_fingerprint(train_sub),
        "source_val": compute_dataset_fingerprint(val_sub),
        "source_test": compute_dataset_fingerprint(src_test_sub),
        "target_test": compute_dataset_fingerprint(tgt_test_sub),
    }

    return _execute_core_protocol(
        config=config,
        client_partitions=parts,
        client_domain_indices=[0 for _ in range(config.num_clients)],
        domain_names=[config.source_domain],
        val_datasets=[val_sub],
        test_datasets=[src_test_sub, tgt_test_sub],
        probe_train_dataset=TransformedSubset(train_sub.subset, transform=src_tfs["eval"], split_role="train")
        if hasattr(train_sub, "subset")
        else train_sub,
        proxy_sub=proxy_sub,
        proxy_cfg=proxy_cfg,
        in_channels=channels,
        image_size=image_size,
        num_classes=src_train_ad.metadata.num_classes,
        data_protocols=[protocol],
        proxy_normalization=proxy_norm_meta,
        extra_metadata={"compatibility_report": compat},
    )


def _run_multi_domain_collaboration(config: Real2DExperimentConfig) -> Dict[str, Any]:
    assert config.domain_datasets is not None
    domains = list(config.domain_datasets)
    k_domains = len(domains)
    clients_per_domain = config.num_clients // k_domains

    domain_adapters = [
        _load_adapter_pair(d, config.resolved_train_root(), config.resolved_test_root(), config.download)
        for d in domains
    ]
    ext_proxy_ad = _load_external_proxy_adapter(config)

    # Resolve shared geometry across all participating domains cleanly
    channels = config.target_channels or (
        3 if any(tr.metadata.channels == 3 for tr, _ in domain_adapters) else 1
    )
    max_h = max(tr.metadata.image_size[0] for tr, _ in domain_adapters)
    max_w = max(tr.metadata.image_size[1] for tr, _ in domain_adapters)
    image_size = config.target_size or (max_h, max_w)

    client_partitions: List[Dataset] = []
    client_domain_indices: List[int] = []
    val_datasets: List[Dataset] = []
    test_datasets: List[Dataset] = []
    eval_train_subsets: List[Dataset] = []
    proxy_pieces: List[Any] = []
    protocols: List[Dict[str, Any]] = []
    domain_split_records: List[Dict[str, Any]] = []

    uses_proxy = config.method in ("FCCL", "FCCL+", "FedHARM")
    ext_proxy_cfg: Optional[TransformConfig] = None
    ext_proxy_norm_meta: Optional[Dict[str, Any]] = None
    extra_forbidden_hashes: set[str] = set()
    if ext_proxy_ad is not None:
        ext_proxy_cfg, ext_proxy_norm_meta = _resolve_proxy_transform_config(
            config,
            ext_proxy_ad.metadata,
            channels,
            image_size,
            is_external_proxy=True,
        )
        if config.dedup_by_content_hash:
            for tr_other, te_other in domain_adapters[1:]:
                extra_forbidden_hashes.update(_extract_image_sha256(tr_other, i) for i in range(len(tr_other)))
                extra_forbidden_hashes.update(_extract_image_sha256(te_other, i) for i in range(len(te_other)))

    shared_proxy_cfg: Optional[TransformConfig] = ext_proxy_cfg
    proxy_norm_summary: Optional[Dict[str, Any]] = ext_proxy_norm_meta

    anchor_stats = domain_adapters[0][0].metadata.normalization_stats
    per_domain_cap = (
        max(2, int(config.max_proxy_samples) // k_domains)
        if (config.max_proxy_samples is not None and ext_proxy_ad is None)
        else config.max_proxy_samples
    )
    per_domain_mem_mb = (
        float(config.max_proxy_memory_mb) / float(k_domains)
        if ext_proxy_ad is None
        else float(config.max_proxy_memory_mb)
    )

    for d_idx, (d_name, (tr_ad, te_ad)) in enumerate(zip(domains, domain_adapters)):
        if d_idx > 0:
            check_cross_domain_compatibility(
                domain_adapters[0][0].metadata,
                tr_ad.metadata,
                target_channels=channels,
                target_size=image_size,
                normalization_policy=config.normalization_policy,
            )
        tfs = _build_domain_transforms(
            tr_ad.metadata,
            channels,
            image_size,
            config.normalization_policy,
            config.method,
            config.seed + d_idx * 37,
            stats_override=anchor_stats,
        )
        if ext_proxy_ad is not None and ext_proxy_cfg is not None:
            domain_proxy_tf: Any = EvaluationTransform(config=ext_proxy_cfg)
        elif uses_proxy:
            d_proxy_cfg, d_norm_meta = _resolve_proxy_transform_config(
                config,
                tr_ad.metadata,
                channels,
                image_size,
                is_external_proxy=False,
            )
            if shared_proxy_cfg is None:
                shared_proxy_cfg = d_proxy_cfg
                proxy_norm_summary = d_norm_meta
            domain_proxy_tf = (
                WeakTransform(config=d_proxy_cfg, seed=config.seed + 202 + d_idx * 37)
                if config.method == "FedHARM"
                else EvaluationTransform(config=d_proxy_cfg)
            )
        else:
            if shared_proxy_cfg is None:
                shared_proxy_cfg = tfs["config"]
            domain_proxy_tf = tfs["proxy"]

        tr_sub, px_sub, val_sub, te_sub, proto = load_real_four_way_splits(
            tr_ad,
            te_ad,
            val_ratio=config.val_ratio,
            proxy_ratio=config.proxy_ratio,
            seed=config.seed + d_idx * 100,
            method=config.method,
            external_proxy_adapter=ext_proxy_ad,
            train_transform=tfs["train"],
            proxy_transform=domain_proxy_tf,
            eval_transform=tfs["eval"],
            dedup_by_content_hash=config.dedup_by_content_hash,
            max_proxy_samples=config.max_proxy_samples if ext_proxy_ad is not None else per_domain_cap,
            max_proxy_memory_mb=per_domain_mem_mb,
            proxy_selection_seed=config.resolved_proxy_selection_seed() + (0 if ext_proxy_ad is not None else d_idx * 100),
            proxy_batch_size=config.resolved_proxy_batch_size(),
            proxy_target_channels=channels,
            proxy_target_size=image_size,
            proxy_dual_views=(config.method == "FCCL+"),
            extra_forbidden_hashes=extra_forbidden_hashes if (ext_proxy_ad is not None and d_idx == 0) else None,
            skip_external_proxy_materialization=(ext_proxy_ad is not None and d_idx > 0),
        )
        proto["proxy_normalization"] = proxy_norm_summary if uses_proxy else None
        _validate_four_way_isolation(
            tr_sub, px_sub, val_sub, te_sub, has_external_proxy=ext_proxy_ad is not None
        )
        domain_split_records.append({"tr": tr_sub, "px": px_sub, "val": val_sub, "te": te_sub})

        if clients_per_domain == 1:
            d_parts: List[Dataset] = [tr_sub]
        else:
            d_parts = build_federated_partitions(
                tr_sub,
                num_clients=clients_per_domain,
                partition=config.partition,
                alpha=config.alpha,
                beta=config.beta,
                seed=config.seed + d_idx * 100,
                min_samples=config.min_client_samples,
            )
            validate_partition_coverage(d_parts, len(tr_sub))

        client_partitions.extend(d_parts)
        client_domain_indices.extend([d_idx] * len(d_parts))
        val_datasets.append(val_sub)
        test_datasets.append(te_sub)
        eval_train_subsets.append(
            TransformedSubset(tr_sub.subset, transform=tfs["eval"], split_role="train")
            if hasattr(tr_sub, "subset")
            else tr_sub
        )
        if px_sub is not None and (ext_proxy_ad is None or len(proxy_pieces) == 0):
            proxy_pieces.append(px_sub)
        protocols.append(proto)

    has_ext_proxy = ext_proxy_ad is not None
    num_classes_first = domain_adapters[0][0].metadata.num_classes
    ext_proxy_ad = None
    domain_adapters.clear()

    combined_proxy: Any = None
    if proxy_pieces:
        combined_proxy = proxy_pieces[0] if len(proxy_pieces) == 1 else ConcatDataset(proxy_pieces)
    _validate_multi_domain_cross_isolation(
        domain_split_records,
        external_proxy=proxy_pieces[0] if (has_ext_proxy and proxy_pieces) else None,
    )

    assert shared_proxy_cfg is not None
    return _execute_core_protocol(
        config=config,
        client_partitions=client_partitions,
        client_domain_indices=client_domain_indices,
        domain_names=domains,
        val_datasets=val_datasets,
        test_datasets=test_datasets,
        probe_train_dataset=ConcatDataset(eval_train_subsets),
        proxy_sub=combined_proxy,
        proxy_cfg=shared_proxy_cfg,
        in_channels=channels,
        image_size=image_size,
        num_classes=num_classes_first,
        data_protocols=protocols,
        proxy_normalization=proxy_norm_summary if uses_proxy else None,
        extra_metadata={
            "domains": domains,
            "aligned_channels": channels,
            "aligned_image_size": image_size,
            "clients_per_domain": clients_per_domain,
        },
    )


def run_real_2d_experiment(config: Real2DExperimentConfig) -> Dict[str, Any]:
    """Validate and execute a single-seed real-2D experiment cleanly."""
    config.validate()
    mode = config.execution_mode()
    if mode == "single_domain":
        return _run_single_domain(config)
    if mode == "cross_domain_transfer":
        return _run_cross_domain_transfer(config)
    return _run_multi_domain_collaboration(config)


def run_real_2d_multi_seed(
    base_config: Real2DExperimentConfig,
    seeds: Sequence[int] = (42, 123, 456, 789, 2024),
) -> Dict[str, Any]:
    """Execute validated real-2D configs across >=1 independent seeds and report Student-t stats."""
    if not seeds:
        raise ValueError("At least one seed is required.")
    seed_results: List[Dict[str, Any]] = []
    for s in seeds:
        cfg_dict = {
            k: v
            for k, v in base_config.__dict__.items()
        }
        cfg_dict["seed"] = int(s)
        run_cfg = Real2DExperimentConfig(**cfg_dict)
        seed_results.append(run_real_2d_experiment(run_cfg))

    return {
        "method": base_config.method,
        "execution_mode": base_config.execution_mode(),
        "supervision_group": METHOD_SUPERVISION_GROUP[base_config.method],
        "statistical_summary": aggregate_real_2d_seed_results(seed_results),
        "seed_results": seed_results,
    }
