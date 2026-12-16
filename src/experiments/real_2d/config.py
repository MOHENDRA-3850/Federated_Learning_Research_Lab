"""Typed configuration, validation, and exploratory real-2D templates (offline-first)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

SUPPORTED_REAL_2D_DATASETS: Tuple[str, ...] = ("MNIST", "USPS", "SVHN", "CIFAR10")
SUPPORTED_REAL_2D_METHODS: Tuple[str, ...] = ("FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA")
SUPPORTED_PARTITIONS: Tuple[str, ...] = ("iid", "dirichlet", "label_skew", "quantity_skew")
SUPPORTED_PROXY_NORMALIZATION_POLICIES: Tuple[str, ...] = (
    "native_proxy_normalization",
    "unit_interval_normalization",
    "explicit_shared_normalization",
)

METHOD_SUPERVISION_GROUP: Dict[str, str] = {
    "FedAvg": "homogeneous_supervised_no_proxy",
    "FCCL": "heterogeneous_unlabeled_public_proxy",
    "FCCL+": "heterogeneous_unlabeled_public_proxy",
    "FedHARM": "heterogeneous_labeled_shared_subset_reduced_variant",
    "FedFoA": "heterogeneous_public_data_free_ssl",
}

DEFAULT_METHOD_LR: Dict[str, float] = {
    "FedAvg": 0.01,
    "FCCL": 0.001,
    "FCCL+": 0.001,
    "FedHARM": 0.001,
    "FedFoA": 0.032,
}


@dataclass(frozen=True)
class Real2DExperimentConfig:
    """Validated experiment specification for real-2D federated learning pipelines."""

    dataset_name: str = "MNIST"
    data_root: str = "data"
    train_root: Optional[str] = None
    test_root: Optional[str] = None
    source_domain: Optional[str] = None
    target_domain: Optional[str] = None
    domain_datasets: Optional[Tuple[str, ...]] = None

    method: str = "FedAvg"
    num_clients: int = 4
    partition: str = "dirichlet"
    alpha: float = 0.5
    beta: float = 0.5
    seed: int = 42
    rounds: int = 3
    local_epochs: int = 1
    batch_size: int = 32
    lr: Optional[float] = None
    optimizer: Optional[str] = None

    model_name: str = "SimpleCNN"
    client_models: Optional[Tuple[str, ...]] = None
    proj_dim: int = 16

    val_ratio: float = 0.2
    proxy_ratio: float = 0.1
    external_proxy_dataset: Optional[str] = None
    external_proxy_split: str = "train"
    proxy_batch_size: Optional[int] = None
    min_client_samples: int = 8

    target_channels: Optional[int] = None
    target_size: Optional[Tuple[int, int]] = None
    normalization_policy: str = "preserve_native"
    proxy_normalization_policy: str = "native_proxy_normalization"
    explicit_proxy_mean: Optional[Tuple[float, ...]] = None
    explicit_proxy_std: Optional[Tuple[float, ...]] = None
    max_proxy_samples: Optional[int] = 5000
    max_proxy_memory_mb: float = 128.0
    proxy_selection_seed: Optional[int] = None
    dedup_by_content_hash: bool = True

    num_workers: int = 0
    download: bool = False
    device: str = "cpu"

    def resolved_train_root(self) -> str:
        return self.train_root if self.train_root is not None else self.data_root

    def resolved_test_root(self) -> str:
        return self.test_root if self.test_root is not None else self.data_root

    def resolved_lr(self) -> float:
        return float(self.lr) if self.lr is not None else DEFAULT_METHOD_LR[self.method]

    def resolved_proxy_batch_size(self) -> int:
        return int(self.proxy_batch_size) if self.proxy_batch_size is not None else int(self.batch_size)

    def resolved_proxy_selection_seed(self) -> int:
        return int(self.seed) if self.proxy_selection_seed is None else int(self.proxy_selection_seed)

    def resolved_client_models(self) -> Tuple[str, ...]:
        if self.client_models is not None:
            return tuple(self.client_models)
        if self.method == "FedAvg":
            return tuple(self.model_name for _ in range(self.num_clients))
        defaults = ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini")
        return tuple(defaults[i % len(defaults)] for i in range(self.num_clients))

    def execution_mode(self) -> str:
        if self.domain_datasets is not None:
            return "multi_domain_collaboration"
        if self.source_domain is not None and self.target_domain is not None:
            return "cross_domain_transfer"
        return "single_domain"

    def validate(self) -> "Real2DExperimentConfig":
        """Enforce strict architectural, RNG-isolation, offline-first, and split contracts."""
        if self.download:
            raise ValueError(
                "Real2DExperimentConfig requires download=False. Never silently download datasets during "
                "experiment runs; stage verified datasets beforehand."
            )
        if int(self.num_workers) != 0:
            raise ValueError(
                f"Real2DExperimentConfig requires num_workers=0 for deterministic client-isolated RNG, "
                f"got num_workers={self.num_workers}."
            )
        if self.method not in SUPPORTED_REAL_2D_METHODS:
            raise ValueError(
                f"Unsupported method '{self.method}'. Expected one of {SUPPORTED_REAL_2D_METHODS}."
            )
        if self.partition not in SUPPORTED_PARTITIONS:
            raise ValueError(
                f"Unsupported partition '{self.partition}'. Expected one of {SUPPORTED_PARTITIONS}."
            )
        if self.num_clients < 2:
            raise ValueError(f"num_clients must be >= 2 for federated learning, got {self.num_clients}.")
        if self.rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {self.rounds}.")
        if self.local_epochs < 1:
            raise ValueError(f"local_epochs must be >= 1, got {self.local_epochs}.")
        if self.batch_size < 2:
            raise ValueError(f"batch_size must be >= 2, got {self.batch_size}.")
        if self.min_client_samples < 2:
            raise ValueError(f"min_client_samples must be >= 2, got {self.min_client_samples}.")
        if self.proj_dim < 2:
            raise ValueError(f"proj_dim must be >= 2, got {self.proj_dim}.")
        if not (0.0 < self.val_ratio < 1.0):
            raise ValueError(f"val_ratio must be in (0, 1), got {self.val_ratio}.")
        if not (0.0 <= self.proxy_ratio < 1.0):
            raise ValueError(f"proxy_ratio must be in [0, 1), got {self.proxy_ratio}.")
        if self.val_ratio + self.proxy_ratio >= 1.0:
            raise ValueError(
                f"val_ratio + proxy_ratio must be strictly < 1.0, got {self.val_ratio + self.proxy_ratio}."
            )
        if self.alpha <= 0.0:
            raise ValueError(f"Dirichlet alpha must be > 0, got {self.alpha}.")
        if self.beta <= 0.0:
            raise ValueError(f"Quantity-skew beta must be > 0, got {self.beta}.")
        if isinstance(self.seed, bool) or int(self.seed) < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}.")
        if self.proxy_selection_seed is not None:
            if isinstance(self.proxy_selection_seed, bool) or int(self.proxy_selection_seed) < 0:
                raise ValueError(
                    f"proxy_selection_seed must be a non-negative integer, got {self.proxy_selection_seed!r}."
                )
        if self.max_proxy_samples is not None:
            if isinstance(self.max_proxy_samples, bool) or int(self.max_proxy_samples) < 2:
                raise ValueError(
                    f"max_proxy_samples must be an integer >= 2 when specified, got {self.max_proxy_samples!r}."
                )
        if not isinstance(self.max_proxy_memory_mb, (int, float)) or isinstance(self.max_proxy_memory_mb, bool) or not math.isfinite(float(self.max_proxy_memory_mb)) or float(self.max_proxy_memory_mb) <= 0.0:
            raise ValueError(
                f"max_proxy_memory_mb must be a finite positive float, got {self.max_proxy_memory_mb!r}."
            )
        if self.normalization_policy not in ("preserve_native", "explicit_01_range", "shared_source_stats"):
            raise ValueError(f"Unsupported normalization_policy '{self.normalization_policy}'.")
        if not self.proxy_normalization_policy or self.proxy_normalization_policy not in SUPPORTED_PROXY_NORMALIZATION_POLICIES:
            raise ValueError(
                f"Missing or unsupported proxy_normalization_policy {self.proxy_normalization_policy!r}. "
                f"Expected one of {SUPPORTED_PROXY_NORMALIZATION_POLICIES}."
            )
        if self.target_channels is not None and self.target_channels not in (1, 3):
            raise ValueError(f"target_channels must be 1 or 3, got {self.target_channels}.")
        if self.target_size is not None and (len(self.target_size) != 2 or min(self.target_size) <= 0):
            raise ValueError(f"target_size must be a positive (H, W) tuple, got {self.target_size}.")

        if self.method in ("FedAvg", "FedFoA"):
            if self.explicit_proxy_mean is not None or self.explicit_proxy_std is not None or self.proxy_normalization_policy == "explicit_shared_normalization":
                raise ValueError(f"Method '{self.method}' is proxy-free and cannot receive proxy normalization parameters.")
        if self.method in ("FCCL", "FCCL+") and self.external_proxy_dataset is None and self.proxy_ratio <= 0.0:
            raise ValueError(
                f"Method '{self.method}' requires either external_proxy_dataset or proxy_ratio > 0.0."
            )
        if self.method == "FedHARM" and self.proxy_ratio <= 0.0:
            raise ValueError("Method 'FedHARM' requires labeled shared subset proxy_ratio > 0.0.")

        if self.proxy_normalization_policy == "explicit_shared_normalization":
            if self.explicit_proxy_mean is None or self.explicit_proxy_std is None:
                raise ValueError(
                    "proxy_normalization_policy='explicit_shared_normalization' requires both "
                    "explicit_proxy_mean and explicit_proxy_std."
                )
            if len(self.explicit_proxy_mean) not in (1, 3) or len(self.explicit_proxy_mean) != len(self.explicit_proxy_std):
                raise ValueError(
                    f"explicit_proxy_mean {self.explicit_proxy_mean} and explicit_proxy_std {self.explicit_proxy_std} "
                    "must have matching lengths of 1 or 3 channels."
                )
            if self.target_channels is not None and len(self.explicit_proxy_mean) != self.target_channels:
                raise ValueError(
                    f"explicit_proxy_mean/std length ({len(self.explicit_proxy_mean)}) != target_channels ({self.target_channels})."
                )
            for m_val in self.explicit_proxy_mean:
                if not math.isfinite(float(m_val)):
                    raise ValueError(f"Non-finite value in explicit_proxy_mean: {m_val!r}.")
            for s_val in self.explicit_proxy_std:
                if not math.isfinite(float(s_val)) or float(s_val) <= 0.0:
                    raise ValueError(f"Invalid std value in explicit_proxy_std (must be finite and > 0): {s_val!r}.")
        elif self.explicit_proxy_mean is not None or self.explicit_proxy_std is not None:
            raise ValueError(
                "explicit_proxy_mean/std may only be provided when proxy_normalization_policy='explicit_shared_normalization'."
            )

        mode = self.execution_mode()
        if mode == "single_domain":
            if self.dataset_name not in SUPPORTED_REAL_2D_DATASETS:
                raise ValueError(
                    f"Unsupported dataset_name '{self.dataset_name}'. Expected one of {SUPPORTED_REAL_2D_DATASETS}."
                )
        elif mode == "cross_domain_transfer":
            assert self.source_domain is not None and self.target_domain is not None
            for d in (self.source_domain, self.target_domain):
                if d not in SUPPORTED_REAL_2D_DATASETS:
                    raise ValueError(f"Unsupported domain dataset '{d}'.")
            if self.source_domain == self.target_domain:
                raise ValueError(
                    f"Cross-domain mode requires distinct source_domain and target_domain; got both '{self.source_domain}'."
                )
        else:
            assert self.domain_datasets is not None
            if len(self.domain_datasets) < 2:
                raise ValueError("Multi-domain collaboration requires at least 2 domain datasets.")
            if len(set(self.domain_datasets)) != len(self.domain_datasets):
                raise ValueError(f"domain_datasets must be distinct domains, got {self.domain_datasets}.")
            for d in self.domain_datasets:
                if d not in SUPPORTED_REAL_2D_DATASETS:
                    raise ValueError(f"Unsupported domain dataset '{d}'.")
            if self.num_clients % len(self.domain_datasets) != 0:
                raise ValueError(
                    f"num_clients ({self.num_clients}) must be a multiple of len(domain_datasets) "
                    f"({len(self.domain_datasets)}) for balanced multi-domain assignment."
                )

        if self.external_proxy_dataset is not None:
            if self.external_proxy_dataset not in SUPPORTED_REAL_2D_DATASETS:
                raise ValueError(f"Unsupported external_proxy_dataset '{self.external_proxy_dataset}'.")
            if self.method == "FedHARM":
                raise ValueError(
                    "FedHARM uses a labeled shared subset aligned with the task domain rather than an unlabeled external proxy."
                )
            if self.method in ("FedAvg", "FedFoA"):
                raise ValueError(f"Method '{self.method}' is proxy-free and cannot receive external_proxy_dataset.")

        models = self.resolved_client_models()
        if len(models) != self.num_clients:
            raise ValueError(f"len(client_models)={len(models)} != num_clients={self.num_clients}.")
        if self.method == "FedAvg" and len(set(models)) != 1:
            raise ValueError(
                f"Homogeneous FedAvg cannot aggregate heterogeneous architectures {models}. "
                "Use FCCL, FCCL+, FedHARM, or FedFoA for heterogeneous client models."
            )

        return self

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["resolved_lr"] = self.resolved_lr()
        d["resolved_proxy_selection_seed"] = self.resolved_proxy_selection_seed()
        d["resolved_client_models"] = list(self.resolved_client_models())
        d["execution_mode"] = self.execution_mode()
        d["supervision_group"] = METHOD_SUPERVISION_GROUP[self.method]
        return d

    def config_fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def get_real_2d_confirmatory_templates(data_root: str = "data") -> Dict[str, Dict[str, Any]]:
    """Return unexecuted 5-seed configuration templates for future real-dataset benchmarks."""
    seeds = (42, 123, 456, 789, 2024)
    return {
        "same_domain_mnist_fccL_plus": {
            "seeds": seeds,
            "config": Real2DExperimentConfig(
                dataset_name="MNIST",
                data_root=data_root,
                method="FCCL+",
                num_clients=4,
                partition="dirichlet",
                alpha=0.5,
                rounds=10,
                local_epochs=2,
                batch_size=32,
                external_proxy_dataset="CIFAR10",
            ).to_dict(),
        },
        "cross_domain_mnist_to_usps_fedavg": {
            "seeds": seeds,
            "config": Real2DExperimentConfig(
                source_domain="MNIST",
                target_domain="USPS",
                data_root=data_root,
                method="FedAvg",
                num_clients=4,
                partition="dirichlet",
                alpha=0.5,
                rounds=10,
                local_epochs=2,
                batch_size=32,
            ).to_dict(),
        },
        "cross_domain_mnist_to_svhn_fccl_plus": {
            "seeds": seeds,
            "config": Real2DExperimentConfig(
                source_domain="MNIST",
                target_domain="SVHN",
                data_root=data_root,
                method="FCCL+",
                num_clients=4,
                partition="dirichlet",
                alpha=0.5,
                rounds=10,
                local_epochs=2,
                batch_size=32,
                external_proxy_dataset="CIFAR10",
            ).to_dict(),
        },
        "multi_domain_digits_fccl_plus": {
            "seeds": seeds,
            "config": Real2DExperimentConfig(
                domain_datasets=("MNIST", "USPS", "SVHN"),
                data_root=data_root,
                method="FCCL+",
                num_clients=3,
                partition="iid",
                rounds=10,
                local_epochs=2,
                batch_size=32,
                client_models=("SimpleCNN", "ResNetMini", "MobileNetMini"),
                external_proxy_dataset="CIFAR10",
            ).to_dict(),
        },
    }
