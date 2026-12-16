"""Cross-domain dataset compatibility verification and preprocessing alignment."""

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple

import torch
from torch.utils.data import Dataset

from src.datasets.adapters import BaseReal2DAdapter, DatasetMetadata
from src.datasets.augmentations import EvaluationTransform, TransformConfig, ensure_eval_transform_only


@dataclass(frozen=True)
class CrossDomainSpec:
    """Documented cross-domain adaptation specification between two 2D datasets."""

    source_name: str
    target_name: str
    target_channels: int
    target_size: Tuple[int, int]
    normalization_policy: str
    domain_gap_notes: str


CROSS_DOMAIN_PRESETS: Dict[Tuple[str, str], CrossDomainSpec] = {
    ("MNIST", "USPS"): CrossDomainSpec(
        "MNIST", "USPS", target_channels=1, target_size=(28, 28),
        normalization_policy="preserve_native",
        domain_gap_notes="Both 1ch digits 0..9; USPS upsampled 16x16->28x28 bilinear; handwritten stroke & stroke-width shift.",
    ),
    ("USPS", "MNIST"): CrossDomainSpec(
        "USPS", "MNIST", target_channels=1, target_size=(28, 28),
        normalization_policy="preserve_native",
        domain_gap_notes="Both 1ch digits 0..9; USPS upsampled 16x16->28x28 bilinear to preserve 28x28 spatial structure.",
    ),
    ("MNIST", "SVHN"): CrossDomainSpec(
        "MNIST", "SVHN", target_channels=3, target_size=(32, 32),
        normalization_policy="preserve_native",
        domain_gap_notes="Significant domain shift: 1ch binary-like centered digits -> 3ch RGB street house numbers with clutter & brightness variation.",
    ),
    ("SVHN", "MNIST"): CrossDomainSpec(
        "SVHN", "MNIST", target_channels=3, target_size=(32, 32),
        normalization_policy="preserve_native",
        domain_gap_notes="Significant domain shift: 3ch street digits -> 1ch MNIST expanded 3ch and resized 28x28->32x32.",
    ),
}


def check_cross_domain_compatibility(
    source_meta: DatasetMetadata,
    target_meta: DatasetMetadata,
    *,
    target_channels: int | None = None,
    target_size: Tuple[int, int] | None = None,
    normalization_policy: str = "preserve_native",
    strict_class_mapping: bool = True,
) -> Dict[str, Any]:
    """Verify channel, resolution, dtype, normalization, and label-space compatibility across two datasets."""
    if source_meta.num_classes != target_meta.num_classes:
        raise ValueError(
            f"Incompatible class counts between {source_meta.dataset_name} ({source_meta.num_classes}) "
            f"and {target_meta.dataset_name} ({target_meta.num_classes})."
        )
    if strict_class_mapping and source_meta.label_mapping != target_meta.label_mapping:
        raise ValueError(
            f"Incompatible semantic label mappings between {source_meta.dataset_name} and {target_meta.dataset_name}: "
            f"{source_meta.label_mapping} != {target_meta.label_mapping}."
        )
    if normalization_policy not in ("preserve_native", "explicit_01_range", "shared_source_stats"):
        raise ValueError(f"Unsupported normalization_policy '{normalization_policy}'.")

    preset = CROSS_DOMAIN_PRESETS.get((source_meta.dataset_name, target_meta.dataset_name))
    eff_channels = target_channels or (preset.target_channels if preset else max(source_meta.channels, target_meta.channels))
    if eff_channels not in (1, 3):
        raise ValueError(f"target_channels must be 1 or 3, got {eff_channels}.")
    eff_size = tuple(target_size) if target_size is not None else (
        preset.target_size if preset else (max(source_meta.image_size[0], target_meta.image_size[0]), max(source_meta.image_size[1], target_meta.image_size[1]))
    )

    return {
        "compatible": True,
        "source_name": source_meta.dataset_name,
        "target_name": target_meta.dataset_name,
        "num_classes": source_meta.num_classes,
        "target_channels": eff_channels,
        "target_size": eff_size,
        "dtype": "torch.float32",
        "pixel_range_before_norm": "[0.0, 1.0]",
        "normalization_policy": normalization_policy,
        "source_normalization_stats": source_meta.normalization_stats,
        "target_normalization_stats": target_meta.normalization_stats,
        "domain_gap_notes": preset.domain_gap_notes if preset else "Custom cross-domain pair; verify acquisition differences.",
    }


class AlignedDomainViewDataset(Dataset):
    """Non-mutating view over a BaseReal2DAdapter applying domain-aligned preprocessing and transform."""

    def __init__(
        self,
        adapter: BaseReal2DAdapter,
        transform: Callable[[torch.Tensor], torch.Tensor],
        split_role: str = "eval",
    ) -> None:
        ensure_eval_transform_only(split_role, transform)
        self._adapter = adapter
        self._transform = transform
        self.split_role = split_role
        self.source_metadata = copy.deepcopy(adapter.metadata)

    def __len__(self) -> int:
        return len(self._adapter)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_u8 = self._adapter.raw_images[idx]
        lbl = self._adapter.labels[idx]
        return self._transform(img_u8), lbl


def _expand_stats(stats: Dict[str, Tuple[float, ...]], channels: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    mean = stats["mean"]
    std = stats["std"]
    if len(mean) == channels and len(std) == channels:
        return mean, std
    if len(mean) == 1 and channels == 3:
        return mean * 3, std * 3
    if len(mean) == 3 and channels == 1:
        return (float(sum(mean) / 3.0),), (float(sum(std) / 3.0),)
    raise ValueError(f"Cannot adapt normalization stats {stats} to {channels} channels.")


def prepare_cross_domain_pair(
    source_adapter: BaseReal2DAdapter,
    target_adapter: BaseReal2DAdapter,
    *,
    target_channels: int | None = None,
    target_size: Tuple[int, int] | None = None,
    normalization_policy: str = "preserve_native",
    strict_class_mapping: bool = True,
) -> Dict[str, Any]:
    """Build aligned non-mutating source/target views without overwriting original datasets or metadata."""
    report = check_cross_domain_compatibility(
        source_adapter.metadata,
        target_adapter.metadata,
        target_channels=target_channels,
        target_size=target_size,
        normalization_policy=normalization_policy,
        strict_class_mapping=strict_class_mapping,
    )
    c = report["target_channels"]
    sz = report["target_size"]

    if normalization_policy == "explicit_01_range":
        s_mean, s_std, norm_flag = None, None, False
        t_mean, t_std = None, None
    elif normalization_policy == "shared_source_stats":
        s_mean, s_std = _expand_stats(source_adapter.metadata.normalization_stats, c)
        t_mean, t_std = s_mean, s_std
        norm_flag = True
    else:
        s_mean, s_std = _expand_stats(source_adapter.metadata.normalization_stats, c)
        t_mean, t_std = _expand_stats(target_adapter.metadata.normalization_stats, c)
        norm_flag = True

    src_tf = EvaluationTransform(TransformConfig(channels=c, image_size=sz, mean=s_mean, std=s_std, normalize=norm_flag))
    tgt_tf = EvaluationTransform(TransformConfig(channels=c, image_size=sz, mean=t_mean, std=t_std, normalize=norm_flag))

    return {
        "compatibility_report": report,
        "source_view": AlignedDomainViewDataset(source_adapter, src_tf, split_role="eval"),
        "target_view": AlignedDomainViewDataset(target_adapter, tgt_tf, split_role="eval"),
    }
