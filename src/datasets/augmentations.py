"""Reusable weak, strong, and deterministic evaluation augmentation pipelines."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformConfig:
    """Configuration for deterministic evaluation and seeded stochastic image transforms."""

    channels: int = 3
    image_size: Tuple[int, int] | None = None
    mean: Tuple[float, ...] | None = None
    std: Tuple[float, ...] | None = None
    normalize: bool = True
    allow_horizontal_flip: bool = False
    crop_padding: int = 2
    noise_std: float = 0.05
    contrast_range: Tuple[float, float] = (0.75, 1.25)
    brightness_delta: float = 0.15


def _align_image_tensor(
    img: torch.Tensor,
    target_channels: int,
    image_size: Tuple[int, int] | None,
) -> torch.Tensor:
    """Convert raw image tensor to float32 in [0, 1] with aligned channel count and spatial shape."""
    if img.ndim == 2:
        out = img.unsqueeze(0)
    elif img.ndim == 3:
        out = img
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image tensor, got {tuple(img.shape)}.")

    if out.dtype == torch.uint8:
        out = out.to(dtype=torch.float32) / 255.0
    else:
        out = out.to(dtype=torch.float32)
        if float(out.max().item()) > 1.5 or float(out.min().item()) < -1.5:
            out = out.clamp(0.0, 255.0) / 255.0

    c = int(out.shape[0])
    if c != target_channels:
        if c == 1 and target_channels == 3:
            out = out.repeat(3, 1, 1)
        elif c == 3 and target_channels == 1:
            out = out.mean(dim=0, keepdim=True)
        else:
            raise ValueError(f"Cannot convert image with {c} channels to target_channels={target_channels}.")

    if image_size is not None and tuple(out.shape[1:]) != tuple(image_size):
        out = F.interpolate(
            out.unsqueeze(0), size=tuple(image_size), mode="bilinear", align_corners=False
        ).squeeze(0)
    return out


def _normalize_tensor(
    img: torch.Tensor,
    mean: Tuple[float, ...] | None,
    std: Tuple[float, ...] | None,
    normalize: bool,
) -> torch.Tensor:
    if not normalize or mean is None or std is None:
        return img
    if len(mean) != img.shape[0] or len(std) != img.shape[0]:
        raise ValueError(
            f"Normalization stats length (mean={len(mean)}, std={len(std)}) != channels ({img.shape[0]})."
        )
    mean_t = torch.tensor(mean, dtype=img.dtype, device=img.device).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype, device=img.device).view(-1, 1, 1)
    return (img - mean_t) / std_t


def _random_pad_crop(img: torch.Tensor, pad: int, gen: torch.Generator) -> torch.Tensor:
    if pad <= 0:
        return img
    _, h, w = img.shape
    padded = F.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect").squeeze(0)
    top = int(torch.randint(0, 2 * pad + 1, (1,), generator=gen).item())
    left = int(torch.randint(0, 2 * pad + 1, (1,), generator=gen).item())
    return padded[:, top : top + h, left : left + w]


class EvaluationTransform:
    """Strictly deterministic preprocessing pipeline reserved for evaluation, val, and test splits."""

    is_stochastic: bool = False

    def __init__(self, config: TransformConfig | None = None, **kwargs: Any) -> None:
        self.config = config if config is not None else TransformConfig(**kwargs)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        out = _align_image_tensor(img, self.config.channels, self.config.image_size)
        return _normalize_tensor(out, self.config.mean, self.config.std, self.config.normalize)


class WeakTransform:
    """Seeded weak geometric transform (pad/crop and optional horizontal flip) for training/proxy views."""

    is_stochastic: bool = True

    def __init__(self, config: TransformConfig | None = None, seed: int = 42, **kwargs: Any) -> None:
        self.config = config if config is not None else TransformConfig(**kwargs)
        self.seed = int(seed)
        self._gen = torch.Generator()
        self._gen.manual_seed(self.seed)

    def reset_seed(self, seed: int | None = None) -> None:
        """Reset internal RNG state deterministically."""
        self._gen.manual_seed(self.seed if seed is None else int(seed))

    def clone(self, seed: int | None = None) -> "WeakTransform":
        """Create an independent WeakTransform copy with its own isolated torch.Generator."""
        return WeakTransform(config=self.config, seed=self.seed if seed is None else int(seed))

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        out = _align_image_tensor(img, self.config.channels, self.config.image_size)
        out = _random_pad_crop(out, self.config.crop_padding, self._gen)
        if self.config.allow_horizontal_flip:
            if float(torch.rand((), generator=self._gen).item()) < 0.5:
                out = torch.flip(out, dims=[-1])
        return _normalize_tensor(out, self.config.mean, self.config.std, self.config.normalize)


class StrongTransform:
    """Seeded strong augmentation combining geometric shift, brightness/contrast jitter, and Gaussian noise."""

    is_stochastic: bool = True

    def __init__(self, config: TransformConfig | None = None, seed: int = 42, **kwargs: Any) -> None:
        self.config = config if config is not None else TransformConfig(**kwargs)
        self.seed = int(seed)
        self._gen = torch.Generator()
        self._gen.manual_seed(self.seed)

    def reset_seed(self, seed: int | None = None) -> None:
        """Reset internal RNG state deterministically."""
        self._gen.manual_seed(self.seed if seed is None else int(seed))

    def clone(self, seed: int | None = None) -> "StrongTransform":
        """Create an independent StrongTransform copy with its own isolated torch.Generator."""
        return StrongTransform(config=self.config, seed=self.seed if seed is None else int(seed))

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        out = _align_image_tensor(img, self.config.channels, self.config.image_size)
        out = _random_pad_crop(out, max(2, self.config.crop_padding), self._gen)
        if self.config.allow_horizontal_flip:
            if float(torch.rand((), generator=self._gen).item()) < 0.5:
                out = torch.flip(out, dims=[-1])

        lo, hi = self.config.contrast_range
        contrast = lo + (hi - lo) * float(torch.rand((), generator=self._gen).item())
        brightness = (2.0 * float(torch.rand((), generator=self._gen).item()) - 1.0) * self.config.brightness_delta
        mean_val = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean_val) * contrast + mean_val + brightness
        if self.config.noise_std > 0.0:
            noise = torch.randn(out.shape, dtype=out.dtype, device=out.device, generator=self._gen) * self.config.noise_std
            out = out + noise
        out = out.clamp(0.0, 1.0)
        return _normalize_tensor(out, self.config.mean, self.config.std, self.config.normalize)


def evaluation_transform(**kwargs: Any) -> EvaluationTransform:
    """Factory returning a strictly deterministic evaluation transform."""
    return EvaluationTransform(**kwargs)


def weak_transform(seed: int = 42, **kwargs: Any) -> WeakTransform:
    """Factory returning a seeded weak augmentation transform."""
    return WeakTransform(seed=seed, **kwargs)


def strong_transform(seed: int = 42, **kwargs: Any) -> StrongTransform:
    """Factory returning a seeded strong augmentation transform."""
    return StrongTransform(seed=seed, **kwargs)


def ensure_eval_transform_only(split_role: str, transform: Callable[[torch.Tensor], torch.Tensor] | None) -> None:
    """Reject stochastic training transforms whenever applied to validation or held-out test splits."""
    if split_role in ("val", "test") and transform is not None:
        if getattr(transform, "is_stochastic", False):
            raise ValueError(
                f"Stochastic transform {type(transform).__name__} is forbidden on '{split_role}' split; "
                "use EvaluationTransform (evaluation_transform) only."
            )


METHOD_AUGMENTATION_POLICY: Dict[str, Dict[str, str]] = {
    "FedAvg": {
        "train": "weak_transform or evaluation_transform",
        "proxy": "none",
        "val_and_test": "evaluation_transform (strictly deterministic)",
    },
    "FCCL": {
        "train": "weak_transform (intra/local continual training)",
        "proxy": "evaluation_transform (unlabeled public logit alignment; no labels)",
        "val_and_test": "evaluation_transform (strictly deterministic)",
    },
    "FCCL+": {
        "train": "weak_transform (local CE + FNTD)",
        "proxy": "weak_transform and strong_transform views on unlabeled X_0 for FCCM/FISL (TPAMI 2024)",
        "val_and_test": "evaluation_transform (strictly deterministic)",
    },
    "FedHARM": {
        "train": "weak_transform (private training)",
        "proxy": "weak_transform on labeled shared subset C (ECCV 2024)",
        "val_and_test": "evaluation_transform (strictly deterministic)",
    },
    "FedFoA": {
        "train": "retains existing FedFoAClient._augment NT-Xent variant (Gaussian noise + flip; BYOL not silently substituted)",
        "proxy": "none (public-data-free)",
        "val_and_test": "evaluation_transform (strictly deterministic)",
    },
}
