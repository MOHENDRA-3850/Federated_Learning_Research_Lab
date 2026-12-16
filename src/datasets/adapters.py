"""Offline-first 2D real-dataset adapters for MNIST, USPS, SVHN, and CIFAR-10."""

import bz2
import gzip
import pickle
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.datasets.augmentations import ensure_eval_transform_only
from src.datasets.catalog import DATASET_CATALOG


@dataclass(frozen=True)
class DatasetMetadata:
    """Explicit metadata exposed by every real 2D dataset adapter."""

    dataset_name: str
    split: str
    num_classes: int
    channels: int
    image_size: Tuple[int, int]
    native_image_size: Tuple[int, int]
    label_mapping: Dict[int, str]
    label_convention_notes: str
    normalization_stats: Dict[str, Tuple[float, ...]]
    sample_ids: Tuple[str, ...]
    downloaded: bool
    dataset_version: str
    source: str
    license_info: str
    preprocessing_config: Dict[str, Any] = field(default_factory=dict)


def convert_svhn_labels(raw_labels: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert raw SVHN labels where digit '0' is encoded as integer 10 -> canonical [0..9]."""
    arr = np.asarray(raw_labels, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        raise ValueError("SVHN raw_labels array cannot be empty.")
    invalid = arr[(arr < 1) | (arr > 10)]
    if invalid.size > 0:
        raise ValueError(f"Unexpected raw SVHN label(s) outside [1, 10]: {invalid[:5].tolist()}")
    converted = arr.copy()
    converted[converted == 10] = 0
    return converted


def _resolve_open(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def _find_first_existing(candidates: Sequence[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _parse_idx_images(path: Path) -> np.ndarray:
    with _resolve_open(path) as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid MNIST IDX image magic {magic} in {path}; expected 2051.")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        if buf.size != n * rows * cols:
            raise ValueError(f"Corrupt MNIST image buffer in {path}: got {buf.size} bytes for {(n, rows, cols)}.")
        return buf.reshape(n, 1, rows, cols).copy()


def _parse_idx_labels(path: Path) -> np.ndarray:
    with _resolve_open(path) as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid MNIST IDX label magic {magic} in {path}; expected 2049.")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        if buf.size != n:
            raise ValueError(f"Corrupt MNIST label buffer in {path}: got {buf.size} bytes, expected {n}.")
        return buf.astype(np.int64).copy()


class BaseReal2DAdapter(Dataset):
    """Base offline-first real-dataset adapter storing raw uint8 tensors safely."""

    dataset_name: str = ""
    num_classes: int = 10
    native_channels: int = 3
    native_image_size: Tuple[int, int] = (32, 32)
    normalization_stats: Dict[str, Tuple[float, ...]] = {}
    label_mapping: Dict[int, str] = {}
    label_convention_notes: str = ""
    dataset_version: str = "torchvision_standard"

    def __init__(
        self,
        *,
        images_uint8: torch.Tensor,
        labels: torch.Tensor,
        split: str,
        split_role: str = "train",
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        resize_to: Tuple[int, int] | None = None,
        target_channels: int | None = None,
        local_root: Path,
    ) -> None:
        if images_uint8.dtype != torch.uint8 or images_uint8.ndim != 4:
            raise ValueError(f"Expected uint8 (N, C, H, W) tensor, got {images_uint8.dtype} {tuple(images_uint8.shape)}")
        if len(images_uint8) != len(labels):
            raise ValueError(f"Image count {len(images_uint8)} != label count {len(labels)}")
        ensure_eval_transform_only(split_role, transform)

        self.raw_images = images_uint8.contiguous()
        self.labels = labels.to(dtype=torch.long).contiguous()
        self.split = split
        self.split_role = split_role
        self.transform = transform
        self.resize_to = tuple(resize_to) if resize_to is not None else None
        self.target_channels = int(target_channels) if target_channels is not None else int(images_uint8.shape[1])
        self.local_root = Path(local_root)
        self.sample_ids = tuple(f"{self.dataset_name}:{split}:{i}" for i in range(len(self.labels)))

        spec = DATASET_CATALOG[self.dataset_name]
        eff_size = self.resize_to if self.resize_to is not None else self.native_image_size
        self.metadata = DatasetMetadata(
            dataset_name=self.dataset_name,
            split=split,
            num_classes=self.num_classes,
            channels=self.target_channels,
            image_size=eff_size,
            native_image_size=self.native_image_size,
            label_mapping=dict(self.label_mapping),
            label_convention_notes=self.label_convention_notes,
            normalization_stats=dict(self.normalization_stats),
            sample_ids=self.sample_ids,
            downloaded=True,
            dataset_version=self.dataset_version,
            source=spec.source,
            license_info=spec.license_info,
            preprocessing_config={
                "resize_to": self.resize_to,
                "resize_mode": "bilinear" if self.resize_to is not None else "native_unresized",
                "target_channels": self.target_channels,
                "transform": type(transform).__name__ if transform is not None else "raw_float01",
                "local_root": str(self.local_root),
            },
        )

    @staticmethod
    def _guard_offline(name: str, download: bool, confirm_download: bool, expected_paths: Sequence[Path]) -> None:
        if download and not confirm_download:
            raise RuntimeError(
                f"Automatic download of '{name}' is blocked by offline-first policy. "
                "Pass confirm_download=True to download_benchmark_dataset() explicitly, "
                f"or place files locally under {[str(p) for p in expected_paths]}."
            )

    @classmethod
    def _missing_error(cls, name: str, root: Path, checked: Sequence[Path]) -> FileNotFoundError:
        checked_str = ", ".join(str(p) for p in checked)
        return FileNotFoundError(
            f"Real dataset '{name}' is not available locally under root '{root}' "
            f"(checked: {checked_str}). Automatic internet download is disabled (`download=False`). "
            f"Follow docs/DATASETS_AND_PROTOCOLS.md or run `download_benchmark_dataset('{name}', data_root='{root}', confirm_download=True)` "
            "with explicit user authorization."
        )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def _prepare_base_tensor(self, img_u8: torch.Tensor) -> torch.Tensor:
        out = img_u8.to(dtype=torch.float32) / 255.0
        if self.target_channels != out.shape[0]:
            if out.shape[0] == 1 and self.target_channels == 3:
                out = out.repeat(3, 1, 1)
            elif out.shape[0] == 3 and self.target_channels == 1:
                out = out.mean(dim=0, keepdim=True)
            else:
                raise ValueError(f"Unsupported channel conversion {out.shape[0]} -> {self.target_channels}.")
        if self.resize_to is not None and tuple(out.shape[1:]) != self.resize_to:
            out = F.interpolate(
                out.unsqueeze(0), size=self.resize_to, mode="bilinear", align_corners=False
            ).squeeze(0)
        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_u8 = self.raw_images[idx]
        lbl = self.labels[idx]
        if self.transform is not None:
            return self.transform(img_u8), lbl
        return self._prepare_base_tensor(img_u8), lbl


class MNISTAdapter(BaseReal2DAdapter):
    """Offline-first adapter for MNIST (1x28x28 grayscale digits 0..9)."""

    dataset_name = "MNIST"
    num_classes = 10
    native_channels = 1
    native_image_size = (28, 28)
    normalization_stats = {"mean": (0.1307,), "std": (0.3081,)}
    label_mapping = {i: str(i) for i in range(10)}
    label_convention_notes = "Canonical digits 0..9 preserved directly from IDX labels."

    def __init__(
        self,
        root: str | Path = "data",
        split: str = "train",
        *,
        download: bool = False,
        confirm_download: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        split_role: str | None = None,
        resize_to: Tuple[int, int] | None = None,
        target_channels: int | None = None,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"MNIST split must be 'train' or 'test', got '{split}'.")
        root_p = Path(root)
        base_dirs = [root_p / "MNIST" / "raw", root_p / "raw", root_p]
        self._guard_offline(self.dataset_name, download, confirm_download, base_dirs)
        prefix = "train" if split == "train" else "t10k"
        img_candidates = [d / fn for d in base_dirs for fn in (f"{prefix}-images-idx3-ubyte.gz", f"{prefix}-images-idx3-ubyte")]
        lbl_candidates = [d / fn for d in base_dirs for fn in (f"{prefix}-labels-idx1-ubyte.gz", f"{prefix}-labels-idx1-ubyte")]
        img_path = _find_first_existing(img_candidates)
        lbl_path = _find_first_existing(lbl_candidates)
        if img_path is None or lbl_path is None:
            raise self._missing_error(self.dataset_name, root_p, img_candidates[:3])

        imgs = torch.from_numpy(_parse_idx_images(img_path))
        lbls = torch.from_numpy(_parse_idx_labels(lbl_path))
        role = split_role if split_role is not None else ("test" if split == "test" else "train")
        super().__init__(
            images_uint8=imgs,
            labels=lbls,
            split=split,
            split_role=role,
            transform=transform,
            resize_to=resize_to,
            target_channels=target_channels,
            local_root=img_path.parent,
        )


class USPSAdapter(BaseReal2DAdapter):
    """Offline-first adapter for USPS (native 1x16x16 grayscale digits 0..9)."""

    dataset_name = "USPS"
    num_classes = 10
    native_channels = 1
    native_image_size = (16, 16)
    normalization_stats = {"mean": (0.5,), "std": (0.5,)}
    label_mapping = {i: str(i) for i in range(10)}
    label_convention_notes = (
        "USPS libsvm raw files encode digits as 1..10 (1='0', 2='1', ..., 10='9' in libsvm class-ID shift raw-1); "
        "converted deterministically to [0..9] matching torchvision.datasets.USPS (int(token) - 1)."
    )

    def __init__(
        self,
        root: str | Path = "data",
        split: str = "train",
        *,
        download: bool = False,
        confirm_download: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        split_role: str | None = None,
        resize_to: Tuple[int, int] | None = None,
        target_channels: int | None = None,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"USPS split must be 'train' or 'test', got '{split}'.")
        root_p = Path(root)
        fname = "usps.bz2" if split == "train" else "usps.t.bz2"
        candidates = [root_p / "USPS" / fname, root_p / fname]
        self._guard_offline(self.dataset_name, download, confirm_download, candidates)
        data_path = _find_first_existing(candidates)
        if data_path is None:
            raise self._missing_error(self.dataset_name, root_p, candidates)

        with bz2.open(data_path, "rb") as fp:
            raw_lines = [line.decode("utf-8").split() for line in fp.readlines() if line.strip()]
        if not raw_lines:
            raise ValueError(f"USPS file {data_path} is empty.")
        pixel_rows = [[float(tok.split(":")[-1]) for tok in row[1:]] for row in raw_lines]
        if any(len(r) != 256 for r in pixel_rows):
            raise ValueError(
                f"USPS file {data_path} contains malformed or sparse rows; expected 256 dense features per sample."
            )
        imgs_f = np.asarray(pixel_rows, dtype=np.float32).reshape((-1, 1, 16, 16))
        imgs_u8 = np.clip((imgs_f + 1.0) / 2.0 * 255.0, 0.0, 255.0).astype(np.uint8)
        raw_cls = [int(float(row[0])) for row in raw_lines]
        if any(c < 1 or c > 10 for c in raw_cls):
            raise ValueError(f"Unexpected USPS libsvm class token outside [1, 10] in {data_path}.")
        lbls = torch.tensor([c - 1 for c in raw_cls], dtype=torch.long)
        role = split_role if split_role is not None else ("test" if split == "test" else "train")
        super().__init__(
            images_uint8=torch.from_numpy(imgs_u8),
            labels=lbls,
            split=split,
            split_role=role,
            transform=transform,
            resize_to=resize_to,
            target_channels=target_channels,
            local_root=data_path.parent,
        )


class SVHNAdapter(BaseReal2DAdapter):
    """Offline-first adapter for SVHN (3x32x32 RGB street digits; raw label 10 converted to digit 0)."""

    dataset_name = "SVHN"
    num_classes = 10
    native_channels = 3
    native_image_size = (32, 32)
    normalization_stats = {"mean": (0.4377, 0.4438, 0.4728), "std": (0.1980, 0.2010, 0.1970)}
    label_mapping = {i: str(i) for i in range(10)}
    label_convention_notes = (
        "Original SVHN .mat files encode digit '0' as label 10 (labels 1..10); "
        "convert_svhn_labels() maps 10 -> 0 while preserving digits 1..9."
    )

    def __init__(
        self,
        root: str | Path = "data",
        split: str = "train",
        *,
        download: bool = False,
        confirm_download: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        split_role: str | None = None,
        resize_to: Tuple[int, int] | None = None,
        target_channels: int | None = None,
    ) -> None:
        if split not in ("train", "test", "extra"):
            raise ValueError(f"SVHN split must be 'train', 'test', or 'extra', got '{split}'.")
        root_p = Path(root)
        fname = f"{split}_32x32.mat"
        candidates = [root_p / "SVHN" / fname, root_p / fname]
        self._guard_offline(self.dataset_name, download, confirm_download, candidates)
        mat_path = _find_first_existing(candidates)
        if mat_path is None:
            raise self._missing_error(self.dataset_name, root_p, candidates)

        loaded = sio.loadmat(str(mat_path))
        if "X" not in loaded or "y" not in loaded:
            raise ValueError(f"SVHN .mat file {mat_path} missing required 'X' or 'y' arrays.")
        x_hwcn = np.asarray(loaded["X"], dtype=np.uint8)
        if x_hwcn.ndim != 4 or x_hwcn.shape[:3] != (32, 32, 3):
            raise ValueError(f"Unexpected SVHN X shape {x_hwcn.shape}; expected (32, 32, 3, N).")
        imgs_nchw = np.transpose(x_hwcn, (3, 2, 0, 1)).copy()
        lbls_arr = convert_svhn_labels(loaded["y"])
        role = split_role if split_role is not None else ("test" if split == "test" else "train")
        super().__init__(
            images_uint8=torch.from_numpy(imgs_nchw),
            labels=torch.from_numpy(lbls_arr),
            split=split,
            split_role=role,
            transform=transform,
            resize_to=resize_to,
            target_channels=target_channels,
            local_root=mat_path.parent,
        )


class CIFAR10Adapter(BaseReal2DAdapter):
    """Offline-first adapter for CIFAR-10 (3x32x32 RGB natural images across 10 object classes)."""

    dataset_name = "CIFAR10"
    num_classes = 10
    native_channels = 3
    native_image_size = (32, 32)
    normalization_stats = {"mean": (0.4914, 0.4822, 0.4465), "std": (0.2470, 0.2435, 0.2616)}
    CIFAR10_CLASSES = (
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    )
    label_mapping = {i: name for i, name in enumerate(CIFAR10_CLASSES)}
    label_convention_notes = "Official CIFAR-10 integer labels 0..9 preserved without modification."

    def __init__(
        self,
        root: str | Path = "data",
        split: str = "train",
        *,
        download: bool = False,
        confirm_download: bool = False,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        split_role: str | None = None,
        resize_to: Tuple[int, int] | None = None,
        target_channels: int | None = None,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"CIFAR10 split must be 'train' or 'test', got '{split}'.")
        root_p = Path(root)
        base_dirs = [root_p / "CIFAR10" / "cifar-10-batches-py", root_p / "cifar-10-batches-py", root_p]
        self._guard_offline(self.dataset_name, download, confirm_download, base_dirs)
        batch_dir = _find_first_existing(
            [d for d in base_dirs if (d / ("data_batch_1" if split == "train" else "test_batch")).exists()]
        )
        if batch_dir is None:
            raise self._missing_error(self.dataset_name, root_p, base_dirs[:2])

        file_names = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
        missing_batches = [batch_dir / fn for fn in file_names if not (batch_dir / fn).exists()]
        if missing_batches:
            raise self._missing_error(self.dataset_name, root_p, missing_batches)
        existing_batches = [batch_dir / fn for fn in file_names]

        imgs_parts: List[np.ndarray] = []
        lbls_parts: List[int] = []
        for bp in existing_batches:
            with open(bp, "rb") as f:
                entry = pickle.load(f, encoding="bytes")
            data_arr = np.asarray(entry.get(b"data", entry.get("data")), dtype=np.uint8)
            labels_raw = entry.get(b"labels", entry.get("labels", entry.get(b"fine_labels")))
            imgs_parts.append(data_arr.reshape(-1, 3, 32, 32))
            lbls_parts.extend(int(v) for v in labels_raw)

        imgs_all = np.concatenate(imgs_parts, axis=0).copy()
        lbls_all = np.asarray(lbls_parts, dtype=np.int64)
        role = split_role if split_role is not None else ("test" if split == "test" else "train")
        super().__init__(
            images_uint8=torch.from_numpy(imgs_all),
            labels=torch.from_numpy(lbls_all),
            split=split,
            split_role=role,
            transform=transform,
            resize_to=resize_to,
            target_channels=target_channels,
            local_root=batch_dir,
        )


ADAPTER_REGISTRY = {
    "MNIST": MNISTAdapter,
    "USPS": USPSAdapter,
    "SVHN": SVHNAdapter,
    "CIFAR10": CIFAR10Adapter,
}


def load_real_2d_adapter(
    name: str,
    root: str | Path = "data",
    split: str = "train",
    *,
    download: bool = False,
    confirm_download: bool = False,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    split_role: str | None = None,
    resize_to: Tuple[int, int] | None = None,
    target_channels: int | None = None,
) -> BaseReal2DAdapter:
    """Load an offline-first 2D dataset adapter without automatic internet downloads."""
    if name not in ADAPTER_REGISTRY:
        raise ValueError(f"Unsupported 2D dataset adapter '{name}'. Supported: {sorted(ADAPTER_REGISTRY.keys())}")
    cls = ADAPTER_REGISTRY[name]
    return cls(
        root=root,
        split=split,
        download=download,
        confirm_download=confirm_download,
        transform=transform,
        split_role=split_role,
        resize_to=resize_to,
        target_channels=target_channels,
    )
