"""Real PyTorch model introspection, algorithm registry, dataset catalog, and system telemetry."""

import hashlib
import os
import platform
import sys
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from src.datasets.catalog import DATASET_CATALOG
from src.implementation.common.data import SyntheticDomainDataset
from src.implementation.common.model_registry import estimate_macs
from src.implementation.common.models import build_model
from web.backend.config import BASE_DIR

REGISTERED_MODELS = ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini")


def inspect_pytorch_model(model_id: str) -> Dict[str, Any]:
    """Inspect a real PyTorch model via forward hooks (params, shapes, estimated MACs)."""
    model = build_model(model_id, in_channels=3, num_classes=10)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    buffers_count = sum(b.numel() for b in model.buffers())

    layers: List[Dict[str, Any]] = []
    hooks = []

    def make_hook(name: str, mod: nn.Module):
        def hook(_module, inp, out):
            in_shape = list(inp[0].shape) if isinstance(inp, tuple) and len(inp) > 0 and hasattr(inp[0], "shape") else []
            if isinstance(out, torch.Tensor):
                out_shape = list(out.shape)
            elif isinstance(out, (tuple, list)) and len(out) > 0 and hasattr(out[0], "shape"):
                out_shape = list(out[0].shape)
            else:
                out_shape = []
            m_params = sum(p.numel() for p in mod.parameters(recurse=False))
            layers.append(
                {
                    "name": name,
                    "type": mod.__class__.__name__,
                    "input_shape": in_shape,
                    "output_shape": out_shape,
                    "params": m_params,
                    "trainable": any(p.requires_grad for p in mod.parameters(recurse=False)),
                    "details": repr(mod).split("\n")[0],
                }
            )
        return hook

    for name, mod in model.named_modules():
        if name == "" or len(list(mod.children())) > 0:
            continue
        hooks.append(mod.register_forward_hook(make_hook(name, mod)))

    with torch.no_grad():
        dummy = torch.zeros(1, 3, 32, 32)
        feat, logits = model.forward_features(dummy)

    for h in hooks:
        h.remove()

    return {
        "model_id": model_id,
        "source_file": "src/implementation/common/models.py",
        "input_shape": [1, 3, 32, 32],
        "feature_shape": list(feat.shape),
        "feature_dim": int(feat.shape[-1]),
        "output_shape": list(logits.shape),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "buffer_elements": buffers_count,
        "estimated_macs": int(estimate_macs(model, (1, 3, 32, 32))),
        "memory_mb": round(total_params * 4 / (1024 * 1024), 4),
        "num_leaf_layers": len(layers),
        "layers": layers,
    }


def list_models_info() -> List[Dict[str, Any]]:
    """Return architecture summaries for all registered heterogeneous CNN backbones."""
    models = []
    for mid in REGISTERED_MODELS:
        info = inspect_pytorch_model(mid)
        models.append(
            {
                "model_id": mid,
                "source_file": info["source_file"],
                "total_params": info["total_params"],
                "trainable_params": info["trainable_params"],
                "feature_dim": info["feature_dim"],
                "estimated_macs": info["estimated_macs"],
                "memory_mb": info["memory_mb"],
                "num_leaf_layers": info["num_leaf_layers"],
                "input_shape": info["input_shape"],
                "output_shape": info["output_shape"],
            }
        )
    return models


def list_research_methods() -> List[Dict[str, Any]]:
    """Return all 6 algorithms with truthful implementation statuses and paper metadata."""
    return [
        {
            "id": "fedavg",
            "name": "FedAvg",
            "full_title": "Communication-Efficient Learning of Deep Networks from Decentralized Data",
            "authors": "McMahan, Moore, Ramage, Hampson, Arcas",
            "venue": "AISTATS",
            "year": 2017,
            "status": "EXPERIMENTALLY_TESTED",
            "implemented": True,
            "source_file": "src/simulation/simulator.py",
            "source_pdf": "Baseline Reference",
            "objective": "Train a shared global model across decentralized clients via sample-weighted parameter averaging.",
            "methodology": "Clients perform E local SGD epochs and upload weights; server averages float parameters weighted by sample count.",
            "equation": r"w^{(t+1)} = \sum_{k=1}^K \frac{n_k}{N} w_k^{(t+1)}",
            "architecture": "Homogeneous: SimpleCNN, ResNetMini, MobileNetMini, or EfficientNetMini.",
            "advantages": "Low communication overhead per round, simple baseline.",
            "limitations": "Fails under heterogeneous model architectures and degrades under severe Non-IID / domain shift.",
            "supported_datasets": ["SyntheticDomainDataset"],
            "evaluation_protocol": "Train/Val/Test split; best validation checkpoint evaluated on held-out test set.",
            "paper_results": "SyntheticDomainDataset: ~23-59% (no shift, regime-dependent) / ~7.5% (channel-permuted domain shift + Dirichlet).",
        },
        {
            "id": "fccl",
            "name": "FCCL",
            "full_title": "Learn from Others and Be Yourself in Heterogeneous Federated Learning",
            "authors": "Huang, Ye, Du",
            "venue": "CVPR",
            "year": 2022,
            "status": "UNIT_TESTED",
            "implemented": True,
            "source_file": "src/implementation/fccl/fccl.py",
            "source_pdf": "papers/01_FCCL_CVPR_2022.pdf",
            "objective": "Bridge heterogeneous client models under domain shift via unlabeled public data while mitigating catastrophic forgetting.",
            "methodology": "Constructs C x C logit cross-correlation matrix on public data (Eqs. 1-2) and applies Dual-Domain KD (Eqs. 4-6).",
            "equation": r"\mathcal{L}_i^{Col} = \sum_u (1 - \mathcal{M}_i^{uu})^2 + \lambda_{Col}\sum_{u}\sum_{v\neq u}(1+\mathcal{M}_i^{uv})^2",
            "architecture": "Model-agnostic heterogeneous CNNs (ResNet, EfficientNet, MobileNet, SimpleCNN).",
            "advantages": "Supports heterogeneous architectures without sharing model weights.",
            "limitations": "Requires shared unlabeled public dataset; benchmark multi-seed reproduction pending.",
            "supported_datasets": ["Digits", "Office-Home", "SyntheticDomainDataset"],
            "evaluation_protocol": "Intra-domain and inter-domain test accuracy across heterogeneous clients.",
            "paper_results": "Published (CVPR 2022): Digits inter-domain avg 33.51%. Local unit tests pass; benchmark pending.",
        },
        {
            "id": "fccl_plus",
            "name": "FCCL+",
            "full_title": "Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning",
            "authors": "Huang, Ye, Shi, Li, Du",
            "venue": "IEEE TPAMI",
            "year": 2024,
            "status": "UNIT_TESTED",
            "implemented": True,
            "source_file": "src/implementation/fccl_plus/fccl_plus.py",
            "source_pdf": "papers/02_FCCL+_TPAMI_2024.pdf",
            "objective": "Extend FCCL with feature-level instance similarity learning (FISL) and non-target distillation (FNTD).",
            "methodology": "Combines FCCM + FISL (diagonal-removed instance similarity KL) + FNTD (non-target logits distillation).",
            "equation": r"\mathcal{L}_{colla} = \mathcal{L}_{FCCM} + \omega \mathcal{L}_{FISL}, \quad \mathcal{L}_{FNTD} = \sum_{u \neq t}^C p_{\mathcal{T}}^u \log(p_{\mathcal{T}}^u / p_{\mathcal{S}}^u)",
            "architecture": "Decomposed theta_i = (f_i, phi_i): heterogeneous feature extractor + classifier head.",
            "advantages": "Resolves local KD target-class conflict and captures structural instance relations.",
            "limitations": "Requires shared unlabeled public probe data; benchmark multi-seed reproduction pending.",
            "supported_datasets": ["Digits", "Office31", "Office-Home", "SyntheticDomainDataset"],
            "evaluation_protocol": "Intra-domain and inter-domain test accuracy across heterogeneous clients.",
            "paper_results": "Published (TPAMI 2024): Digits inter-domain avg 50.49%. Local unit tests pass; benchmark pending.",
        },
        {
            "id": "fedharm",
            "name": "FedHARM",
            "full_title": "FedHARM: Harmonizing Model Architectural Diversity in Federated Learning",
            "authors": "Kastellos et al.",
            "venue": "ECCV",
            "year": 2024,
            "status": "UNIT_TESTED",
            "implemented": True,
            "source_file": "src/implementation/fedharm/fedharm.py",
            "source_pdf": "papers/03_FedHARM_ECCV_2024.pdf",
            "objective": "Harmonize diverse CNN architectures across clients without weight averaging or modifying network structures.",
            "methodology": "Aligns block feature maps to 4 stages and extracts Top-k gradient-salient descriptors (1920-D) on shared probe data.",
            "equation": r"\text{grad}_j^b = \text{Top}k\left(\left|\frac{\partial p_j^c}{\partial F_j^b}\right|\right), \quad L = \alpha L_{CE} + (1-\alpha) L_{COS}",
            "architecture": "ResNetMini, EfficientNetMini, MobileNetMini, SimpleCNN with 4-block alignment.",
            "advantages": "Transfers intermediate saliency representations across heterogeneous depths/widths.",
            "limitations": "Gradient extraction adds local compute overhead; benchmark multi-seed reproduction pending.",
            "supported_datasets": ["CIFAR-10", "CIFAR-100", "MNIST", "SyntheticDomainDataset"],
            "evaluation_protocol": "Global/personalized test accuracy across heterogeneous client architectures.",
            "paper_results": "Published (ECCV 2024): CIFAR-10 83.87% (5 clients IID). Local unit tests pass; benchmark pending.",
        },
        {
            "id": "fedfoa",
            "name": "FedFoA",
            "full_title": "Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning",
            "authors": "Liu et al.",
            "venue": "IEEE TNNLS",
            "year": 2025,
            "status": "UNIT_TESTED",
            "implemented": True,
            "source_file": "src/implementation/fedfoa/fedfoa.py",
            "source_pdf": "papers/04_FedFoA_TNNLS_2025.pdf",
            "objective": "Enable public-data-free, label-free knowledge transfer across heterogeneous FedSSL clients.",
            "methodology": "QR factorizes features (Z = QR), filters R by trace Tr(R), and solves optimal orthogonal basis Q* = V U^T via SVD.",
            "equation": r"Q^* = \arg\min_{Q^\top Q=I} \|Z^i - Q\hat{R}^i\|_2 = V U^\top",
            "architecture": "Heterogeneous backbones projecting to a shared correlation dimension.",
            "advantages": "No public dataset or labels required; mathematically exact Procrustes/SVD calibration.",
            "limitations": "Requires matching projection dimension; benchmark multi-seed reproduction pending.",
            "supported_datasets": ["CIFAR-10", "CIFAR-100", "SyntheticDomainDataset"],
            "evaluation_protocol": "Linear probing / k-NN accuracy on learned representations.",
            "paper_results": "Published (TNNLS 2025): Heterogeneous CIFAR-10 77.35%. Local unit tests pass; benchmark pending.",
        },
        {
            "id": "mapseg",
            "name": "MAPSeg",
            "full_title": "Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation",
            "authors": "Zhang et al.",
            "venue": "CVPR",
            "year": 2024,
            "status": "UNIT_TESTED",
            "implemented": True,
            "source_file": "src/implementation/mapseg/mapseg.py",
            "source_pdf": "papers/05_MAPSeg_CVPR_2024.pdf",
            "objective": "Unified 3D UDA for volumetric medical segmentation across centralized, federated, and test-time regimes.",
            "methodology": "3D Multi-Scale MAE pretraining + 3D Masked Pseudo-Labeling (EMA teacher) + 3D Global-Local Collaboration (GLC).",
            "equation": r"\mathcal{L} = \mathcal{L}_{FSS} + \mathcal{L}_{MPL} + \mathcal{L}_{GLC}",
            "architecture": "Encoder3D + MAEDecoder3D + SegmentationDecoder3D.",
            "advantages": "Task-appropriate 3D volumetric pipeline with Dice + CE + cosine GLC losses.",
            "limitations": "3D volumetric training is compute-intensive; real MMWHS benchmark pending.",
            "supported_datasets": ["SyntheticVolumetricSegDataset", "MMWHS_CT_MRI"],
            "evaluation_protocol": "3D Volumetric Dice score across target domains.",
            "paper_results": "Published (CVPR 2024): Federated Brain MRI Dice 69.9%-73.6%. Local 3D unit tests pass; benchmark pending.",
        },
    ]


def list_datasets_info() -> List[Dict[str, Any]]:
    """Return SyntheticDomainDataset stats plus the safe DATASET_CATALOG."""
    ds_train = SyntheticDomainDataset(num_samples=800, num_classes=10, in_channels=3, image_size=32, seed=42)
    labels = ds_train.labels.numpy()
    class_dist = [int((labels == c).sum()) for c in range(10)]
    fp = hashlib.sha256(ds_train.images[:16].numpy().tobytes()).hexdigest()[:12]

    items: List[Dict[str, Any]] = [
        {
            "id": "SyntheticDomainDataset",
            "name": "SyntheticDomainDataset",
            "category": "Synthetic Debug Dataset",
            "source": "src/implementation/common/data.py",
            "num_samples": 800,
            "test_samples": 200,
            "num_classes": 10,
            "input_dimensions": [3, 32, 32],
            "data_format": "torch.FloatTensor (N, 3, 32, 32)",
            "preprocessing": "Gaussian noise (scale=1.0), spatial jitter (+-2px), 5% label noise, optional domain shift (contrast, bias, channel perm).",
            "partition_options": ["dirichlet (label-skew Non-IID)", "iid", "quantity_skew"],
            "fingerprint": fp,
            "class_distribution": class_dist,
            "available": True,
            "downloaded": True,
        }
    ]
    for ds_id, meta in DATASET_CATALOG.items():
        if ds_id == "SyntheticDomainDataset":
            continue
        from dataclasses import asdict
        items.append({"id": ds_id, **asdict(meta)})
    return items


def get_system_compute_info() -> Dict[str, Any]:
    """Inspect host OS, CPU, RAM, Python, PyTorch, and accelerator availability."""
    cuda_ok = bool(torch.cuda.is_available())
    xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    selected = "cuda" if cuda_ok else ("xpu" if xpu_ok else "cpu")
    ram_gb: Optional[float] = None
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
    except Exception:
        ram_gb = None

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "xpu_available": xpu_ok,
        "selected_device": selected,
    }


def get_system_architecture_map() -> List[Dict[str, str]]:
    """Map core system components to repository file paths and implementation status."""
    components = [
        ("Frontend UI", "web/legacy_frontend/website/index.html", "Scientific Research Platform SPA", "HTTP /static/"),
        ("Backend API", "web/backend/app.py", "Modular FastAPI routes & service layer", "Uvicorn ASGI :8000"),
        ("Experiment Database", "results/experiments.db", "SQLite provenance, configs, and logs", "sqlite3"),
        ("FL Simulation Engine", "src/simulation/simulator.py", "Unified train/val/test FL simulator", "run_simulation()"),
        ("Model Registry", "src/implementation/common/model_registry.py", "Heterogeneous profiles & compatibility checks", "create_client_profile()"),
        ("Model Definitions", "src/implementation/common/models.py", "SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini", "build_model()"),
        ("Dataset Catalog", "src/datasets/catalog.py", "Benchmark metadata & safe download guard", "DATASET_CATALOG"),
        ("Scientific Matrices", "src/visualization/matrices.py", "Linear CKA, Pearson, Cosine, Cross-Corr with masks", "compute_scientific_matrices()"),
        ("Visualization Engine", "src/visualization/scientific_plots.py", "300-DPI PNG, SVG, PDF scientific figures", "plot_multi_seed_curves()"),
        ("FCCL Module", "src/implementation/fccl/fccl.py", "Cross-Correlation Matrix + Dual-Domain KD", "UNIT_TESTED"),
        ("FCCL+ Module", "src/implementation/fccl_plus/fccl_plus.py", "FCCM + FISL + FNTD", "UNIT_TESTED"),
        ("FedHARM Module", "src/implementation/fedharm/fedharm.py", "Top-k Grad Feature Extraction + Block Alignment", "UNIT_TESTED"),
        ("FedFoA Module", "src/implementation/fedfoa/fedfoa.py", "QR + Trace Filter + SVD Calibration", "UNIT_TESTED"),
        ("MAPSeg Module", "src/implementation/mapseg/mapseg.py", "3D MAE + MPL + GLC", "UNIT_TESTED"),
    ]
    nodes = []
    for name, rel_path, resp, iface in components:
        full = BASE_DIR / rel_path
        exists = full.exists() and (not full.is_dir() or any(full.iterdir()))
        nodes.append(
            {
                "name": name,
                "path": rel_path,
                "responsibility": resp,
                "interface": iface,
                "status": "Implemented" if exists else "Not Implemented",
            }
        )
    return nodes
