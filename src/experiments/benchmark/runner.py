"""Fair baseline comparison and controlled Non-IID benchmark runner (Parts A, C, D, E)."""

import hashlib
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.experiments.reliability.runner import summarize_metric_series
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, save_json, set_seed
from src.implementation.fccl.fccl import FCCLClient, FCCLServer
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient, FCCLPlusServer
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier
from src.simulation.server import FedAvgServer

METHOD_COMPATIBILITY: Dict[str, Dict[str, Any]] = {
    "FedAvg": {"homogeneous_only": True, "supervision": "supervised", "modality": "2d_image"},
    "FCCL": {"homogeneous_only": False, "supervision": "supervised+public_unlabeled", "modality": "2d_image"},
    "FCCL+": {"homogeneous_only": False, "supervision": "supervised+public_unlabeled", "modality": "2d_image"},
    "FedHARM": {"homogeneous_only": False, "supervision": "supervised+shared_labeled", "modality": "2d_image"},
    "FedFoA": {"homogeneous_only": False, "supervision": "self_supervised_linear_probe", "modality": "2d_image"},
    "MAPSeg": {"homogeneous_only": True, "supervision": "3d_federated_uda", "modality": "3d_volumetric"},
}


def get_git_commit_hash() -> str:
    """Return short Git commit hash or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def compute_dataset_fingerprint(dataset: Any, max_items: int = 32) -> str:
    """Compute deterministic SHA-256 fingerprint over sample tensors and labels."""
    h = hashlib.sha256()
    n = min(max_items, len(dataset))
    for i in range(n):
        x, y = dataset[i]
        h.update(x.detach().cpu().numpy().tobytes())
        y_arr = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y, dtype=np.int64)
        h.update(y_arr.tobytes())
    h.update(str(len(dataset)).encode("utf-8"))
    return h.hexdigest()[:12]


def _eval_client_list(clients: List[Any], test_loader: DataLoader, device: torch.device, num_classes: int = 10) -> Dict[str, Any]:
    per_client = []
    for cid, c in enumerate(clients):
        m = evaluate_classifier(c.model, test_loader, device, num_classes=num_classes)
        per_client.append({"client_id": cid, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "loss": m["loss"]})
    accs = [p["accuracy"] for p in per_client]
    return {
        "mean_client_accuracy": round(float(np.mean(accs)), 6),
        "std_client_accuracy": round(float(np.std(accs)), 6),
        "per_client": per_client,
    }


def _linear_probe_accuracy(model: torch.nn.Module, train_ds: Subset, test_loader: DataLoader, device: torch.device, num_classes: int = 10) -> float:
    """Evaluate frozen self-supervised encoder via a linear classifier head."""
    model.eval()
    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    probe = None
    opt = None
    for _ in range(3):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                h, _ = model.forward_features(x)
            if probe is None:
                probe = torch.nn.Linear(h.shape[1], num_classes).to(device)
                opt = torch.optim.Adam(probe.parameters(), lr=0.01)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(probe(h), y)
            loss.backward()
            opt.step()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            h, _ = model.forward_features(x.to(device))
            preds = probe(h).argmax(dim=1).cpu()
            correct += int((preds == y).sum().item())
            total += len(y)
    return round(correct / max(1, total), 6)


def _run_single_method_seed(
    method: str,
    seed: int,
    partition: str,
    use_domain_shift: bool,
    rounds: int,
    num_clients: int,
    samples_per_client: int,
    dirichlet_alpha: float,
    heterogeneous: bool,
    local_epochs: int = 1,
    batch_size: int = 32,
) -> Dict[str, Any]:
    set_seed(seed, single_thread=False)
    device = get_device(prefer_gpu=False)
    exp_id = f"bench_{method.lower().replace('+', 'plus')}_{partition}_s{seed}_{uuid.uuid4().hex[:6]}"
    t0 = time.perf_counter()

    if method == "FedAvg" and heterogeneous:
        return {
            "experiment_id": exp_id,
            "method": method,
            "seed": seed,
            "status": "skipped_incompatible",
            "reason": "FedAvg requires homogeneous state_dict structures and cannot aggregate heterogeneous models.",
            "metrics": None,
        }

    if method == "MAPSeg":
        return {
            "experiment_id": exp_id,
            "method": method,
            "seed": seed,
            "status": "skipped_incompatible",
            "reason": "MAPSeg is a 3D volumetric segmentation UDA method, not compatible with 2D classification benchmarks.",
            "metrics": None,
        }

    total_pool = int(round((num_clients * samples_per_client) / 0.8))
    train_sub, val_sub, test_ds = load_synthetic_splits(
        num_train_pool=total_pool, num_test=80, val_ratio=0.2, num_classes=10, in_channels=3, image_size=32, seed=seed
    )
    fp = compute_dataset_fingerprint(train_sub)
    parts = build_federated_partitions(
        train_sub, num_clients=num_clients, partition=partition,
        alpha=dirichlet_alpha, use_domain_shift=use_domain_shift, seed=seed,
    )
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    hetero_names = ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
    model_list = [hetero_names[i % len(hetero_names)] if heterogeneous else "SimpleCNN" for i in range(num_clients)]

    # Extract shared public/probe batch from validation split (never test split!)
    x_pub, y_pub = next(iter(val_loader))
    bytes_transferred = 0
    curve: List[float] = []

    if method == "FedAvg":
        srv = FedAvgServer(build_model("SimpleCNN"), device=device)
        clients = [FedAvgClient(i, build_model("SimpleCNN"), parts[i], batch_size=batch_size, lr=0.01, seed=seed, device=device) for i in range(num_clients)]
        for _ in range(rounds):
            gw = srv.global_model.state_dict()
            payloads = []
            for c in clients:
                c.set_weights(gw)
                p = c.local_train(local_epochs=local_epochs)
                bytes_transferred += p["bytes_sent"]
                payloads.append(p)
            agg = srv.aggregate(payloads)
            bytes_transferred += agg["bytes_broadcast"]
            curve.append(evaluate_classifier(srv.global_model, val_loader, device)["accuracy"])
        test_m = evaluate_classifier(srv.global_model, test_loader, device)
        final_acc = test_m["accuracy"]
        macro_f1 = test_m["macro_f1"]
        per_client = _eval_client_list(clients, test_loader, device)

    elif method == "FCCL":
        srv = FCCLServer(num_classes=10)
        clients = [FCCLClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        for c in clients:
            c.pretrain_intra_teacher(epochs=1)
        for _ in range(rounds):
            sigs = [c.compute_public_logits(x_pub) for c in clients]
            bytes_transferred += sum(int(s.numel() * s.element_size()) for s in sigs)
            z_bar = srv.aggregate_logits(sigs)
            bytes_transferred += int(z_bar.numel() * z_bar.element_size()) * num_clients
            for c in clients:
                c.collaborative_step(x_pub, z_bar)
                c.local_continual_step(epochs=local_epochs)
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
        per_client = _eval_client_list(clients, test_loader, device)
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = float(np.mean([p["macro_f1"] for p in per_client["per_client"]]))

    elif method == "FCCL+":
        srv = FCCLPlusServer(num_classes=10)
        clients = [FCCLPlusClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        for _ in range(rounds):
            sigs = [c.compute_public_signals(x_pub) for c in clients]
            logits_list = [s[0] for s in sigs]
            sims_list = [s[1] for s in sigs]
            bytes_transferred += sum(int(l.numel() * 4 + s.numel() * 4) for l, s in sigs)
            z_bar, s_bar = srv.aggregate_signals(logits_list, sims_list)
            bytes_transferred += int(z_bar.numel() * 4 + s_bar.numel() * 4) * num_clients
            for c in clients:
                c.collaborative_step(x_pub, z_bar, s_bar)
                c.local_fntd_step(epochs=local_epochs)
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
        per_client = _eval_client_list(clients, test_loader, device)
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = float(np.mean([p["macro_f1"] for p in per_client["per_client"]]))

    elif method == "FedHARM":
        srv = FedHARMServer()
        clients = [FedHARMClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        for _ in range(rounds):
            for c in clients:
                c.local_train_private(epochs=local_epochs)
            descs = [c.extract_shared_descriptors(x_pub, y_pub) for c in clients]
            bytes_transferred += sum(int(d.numel() * d.element_size()) for d in descs)
            g_desc = srv.aggregate_descriptors(descs)
            bytes_transferred += int(g_desc.numel() * g_desc.element_size()) * num_clients
            for c in clients:
                c.align_on_shared(x_pub, y_pub, g_desc)
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
        per_client = _eval_client_list(clients, test_loader, device)
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = float(np.mean([p["macro_f1"] for p in per_client["per_client"]]))

    elif method == "FedFoA":
        proj_dim = 32
        ssl_bs = max(batch_size, proj_dim)
        srv = FedFoAServer(proj_dim=proj_dim)
        clients = [FedFoAClient(i, create_client_profile(model_list[i], feat_dim=proj_dim), parts[i], batch_size=ssl_bs, device=device) for i in range(num_clients)]
        pool = None
        for r_idx in range(rounds):
            r_mats = []
            for c in clients:
                out = c.local_ssl_epoch(server_r_pool=pool, warmup=(r_idx == 0))
                bytes_transferred += out["bytes_uploaded"] + out["bytes_downloaded"]
                r_mats.append(out["r_bar"])
            pool = srv.update_pool(r_mats)
        probe_accs = [_linear_probe_accuracy(c.model, train_sub, test_loader, device) for c in clients]
        final_acc = round(float(np.mean(probe_accs)), 6)
        macro_f1 = None
        per_client = {"mean_client_accuracy": final_acc, "std_client_accuracy": round(float(np.std(probe_accs)), 6), "per_client": [{"client_id": i, "linear_probe_accuracy": probe_accs[i]} for i in range(num_clients)]}
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "experiment_id": exp_id,
        "method": method,
        "seed": seed,
        "status": "completed",
        "git_commit": get_git_commit_hash(),
        "dataset_fingerprint": fp,
        "config": {
            "partition": partition,
            "use_domain_shift": use_domain_shift,
            "rounds": rounds,
            "num_clients": num_clients,
            "samples_per_client": samples_per_client,
            "heterogeneous": heterogeneous,
            "models": model_list,
        },
        "metrics": {
            "final_accuracy": round(float(final_acc), 6),
            "macro_f1": round(float(macro_f1), 6) if macro_f1 is not None else None,
            "comm_mb": round(bytes_transferred / (1024 * 1024), 6),
            "runtime_sec": round(time.perf_counter() - t0, 4),
            "val_curve": [round(float(v), 4) for v in curve],
            "per_client": per_client,
        },
    }


def run_benchmark_suite(
    methods: Sequence[str] = ("FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA"),
    seeds: Sequence[int] = (42, 123, 456),
    partition: str = "dirichlet",
    use_domain_shift: bool = False,
    rounds: int = 2,
    num_clients: int = 4,
    samples_per_client: int = 48,
    heterogeneous: bool = True,
    output_path: str | None = None,
) -> Dict[str, Any]:
    """Run fair multi-seed comparison across compatible methods."""
    records: List[Dict[str, Any]] = []
    summary_by_method: Dict[str, Any] = {}
    for method in methods:
        m_runs = [
            _run_single_method_seed(
                method=method, seed=s, partition=partition, use_domain_shift=use_domain_shift,
                rounds=rounds, num_clients=num_clients, samples_per_client=samples_per_client,
                dirichlet_alpha=0.5, heterogeneous=heterogeneous,
            )
            for s in seeds
        ]
        records.extend(m_runs)
        completed = [r for r in m_runs if r["status"] == "completed"]
        if completed:
            summary_by_method[method] = {
                "status": "completed",
                "accuracy": summarize_metric_series([r["metrics"]["final_accuracy"] for r in completed]),
                "comm_mb": summarize_metric_series([r["metrics"]["comm_mb"] for r in completed]),
                "runtime_sec": summarize_metric_series([r["metrics"]["runtime_sec"] for r in completed]),
            }
        else:
            summary_by_method[method] = {"status": m_runs[0]["status"], "reason": m_runs[0].get("reason", "")}

    payload = {
        "suite": "fair_baseline_comparison",
        "git_commit": get_git_commit_hash(),
        "seeds": list(seeds),
        "summary_by_method": summary_by_method,
        "runs": records,
    }
    if output_path:
        save_json(payload, output_path)
    return payload


def run_non_iid_suite(
    method: str = "FCCL+",
    seeds: Sequence[int] = (42, 123),
    rounds: int = 2,
    num_clients: int = 4,
    samples_per_client: int = 48,
    output_path: str | None = None,
) -> Dict[str, Any]:
    """Run controlled IID, label_skew, quantity_skew, and domain_shift regimes (never conflating them)."""
    regimes = [
        ("iid", "iid", False),
        ("label_skew", "dirichlet", False),
        ("quantity_skew", "quantity_skew", False),
        ("domain_shift", "iid", True),
    ]
    results: Dict[str, Any] = {}
    for label, part, d_shift in regimes:
        runs = [
            _run_single_method_seed(
                method=method, seed=s, partition=part, use_domain_shift=d_shift,
                rounds=rounds, num_clients=num_clients, samples_per_client=samples_per_client,
                dirichlet_alpha=0.5, heterogeneous=True,
            )
            for s in seeds
        ]
        results[label] = {
            "partition": part,
            "use_domain_shift": d_shift,
            "accuracy": summarize_metric_series([r["metrics"]["final_accuracy"] for r in runs]),
            "runs": runs,
        }
    payload = {"suite": "controlled_non_iid", "method": method, "git_commit": get_git_commit_hash(), "regimes": results}
    if output_path:
        save_json(payload, output_path)
    return payload
