"""Part 6: Benchmark Dataset Catalog & Safe Download Manager (no unconfirmed large downloads)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata specification for a supported or cataloged benchmark dataset."""

    name: str
    task: str
    num_classes: int
    approx_size_mb: float
    license_info: str
    source: str
    auto_downloadable: bool


DATASET_CATALOG: Dict[str, DatasetSpec] = {
    "SyntheticDomainDataset": DatasetSpec("SyntheticDomainDataset", "2D Debug Classification", 10, 1.0, "MIT (Generated)", "src/implementation/common/data.py", True),
    "MNIST": DatasetSpec("MNIST", "2D Digits Classification", 10, 55.0, "No formal SPDX license on canonical site (LeCun/Cortes copyright; commercial unclear)", "torchvision.datasets.MNIST", True),
    "FashionMNIST": DatasetSpec("FashionMNIST", "2D Public/Classification", 10, 55.0, "MIT", "torchvision.datasets.FashionMNIST", True),
    "USPS": DatasetSpec("USPS", "2D Digits Domain", 10, 10.0, "Academic / Non-Commercial Unverified (no explicit SPDX license)", "torchvision.datasets.USPS", True),
    "SVHN": DatasetSpec("SVHN", "2D Digits Domain", 10, 180.0, "Non-Commercial Research Only (Stanford UFLDL)", "torchvision.datasets.SVHN", True),
    "CIFAR10": DatasetSpec("CIFAR10", "2D Classification", 10, 170.0, "No formal SPDX license on canonical page (citation required; commercial unclear)", "torchvision.datasets.CIFAR10", True),
    "CIFAR100": DatasetSpec("CIFAR100", "2D Classification / Public", 100, 170.0, "No formal SPDX license on canonical page (citation required; commercial unclear)", "torchvision.datasets.CIFAR100", True),
    "Office31": DatasetSpec("Office31", "2D Domain Shift", 31, 80.0, "Academic Research", "Manual / Official Mirror", False),
    "OfficeHome": DatasetSpec("OfficeHome", "2D Domain Shift", 65, 1200.0, "Academic Research", "Manual / Official Mirror", False),
    "MMWHS_CT_MRI": DatasetSpec("MMWHS_CT_MRI", "3D Cardiac Segmentation", 5, 1500.0, "Challenge License Required", "MMWHS Challenge Portal", False),
}


def get_catalog_summary(data_root: str = "data") -> List[Dict[str, object]]:
    """Summarize all cataloged datasets and whether local data exists on disk."""
    root = Path(data_root)
    rows = []
    for key, spec in DATASET_CATALOG.items():
        local_dir = root / key
        downloaded = True if key == "SyntheticDomainDataset" else (local_dir.exists() and any(local_dir.iterdir()))
        rows.append(
            {
                "name": spec.name,
                "task": spec.task,
                "num_classes": spec.num_classes,
                "approx_size_mb": spec.approx_size_mb,
                "license": spec.license_info,
                "source": spec.source,
                "auto_downloadable": spec.auto_downloadable,
                "downloaded": downloaded,
            }
        )
    return rows


def download_benchmark_dataset(name: str, data_root: str = "data", confirm_download: bool = False) -> Path:
    """Download a torchvision benchmark ONLY when confirm_download=True is explicitly passed."""
    if name not in DATASET_CATALOG:
        raise ValueError(f"Unknown dataset '{name}'.")
    spec = DATASET_CATALOG[name]
    if not spec.auto_downloadable:
        raise PermissionError(f"'{name}' requires manual download / licensing agreement ({spec.license_info}).")
    if not confirm_download:
        raise RuntimeError(
            f"Download of '{name}' (~{spec.approx_size_mb} MB) blocked: pass confirm_download=True to proceed."
        )
    import torchvision.datasets as tvd

    target = Path(data_root) / name
    target.mkdir(parents=True, exist_ok=True)
    loaders = {
        "MNIST": tvd.MNIST,
        "FashionMNIST": tvd.FashionMNIST,
        "USPS": tvd.USPS,
        "CIFAR10": tvd.CIFAR10,
        "CIFAR100": tvd.CIFAR100,
    }
    if name == "SVHN":
        tvd.SVHN(root=str(target), split="train", download=True)
        tvd.SVHN(root=str(target), split="test", download=True)
    elif name in loaders:
        loaders[name](root=str(target), train=True, download=True)
        loaders[name](root=str(target), train=False, download=True)
    return target
