"""Unified FederatedSimulator with strict train/val/test separation and full provenance."""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions, compute_class_histogram
from src.implementation.common.data import SyntheticDomainDataset
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, save_json, set_seed
from src.simulation.client import FedAvgClient
from src.simulation.communication import CommunicationTracker
from src.simulation.evaluation import evaluate_classifier
from src.simulation.server import FedAvgServer
from src.visualization.matrices import (
    compute_scientific_matrices as _compute_matrix_bundle,
    linear_cka,
)


@torch.no_grad()
def extract_client_representations(
    clients: List[FedAvgClient],
    probe_loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Extract stacked `(K, N, D)` latent features across clients on a probe loader."""
    all_client_feats = []
    for client in clients:
        client.model.eval()
        feats_list = []
        for x, _ in probe_loader:
            h, _ = client.model.forward_features(x.to(device))
            feats_list.append(h.cpu().numpy())
        all_client_feats.append(np.concatenate(feats_list, axis=0))
    return np.stack(all_client_feats, axis=0)


def compute_scientific_matrices(client_feats: np.ndarray) -> Dict[str, np.ndarray]:
    """Return raw scientific matrices (NaN for undefined entries; use _compute_matrix_bundle for masks/metadata)."""
    return _compute_matrix_bundle(client_feats)["matrices"]


def run_simulation(config: Dict[str, Any], instrument: bool = False) -> Dict[str, Any]:
    """Execute a reproducible FL simulation with train/val/test split and full metrics."""
    seed = int(config.get("seed", 42))
    set_seed(seed, single_thread=True)
    device = get_device(config.get("prefer_gpu", True))

    num_clients = int(config.get("num_clients", 4))
    num_classes = int(config.get("num_classes", 10))
    in_channels = int(config.get("input_channels", 3))
    image_size = int(config.get("image_size", 32))
    samples_per_client = int(config.get("samples_per_client", 200))
    val_ratio = float(config.get("val_ratio", 0.2))
    batch_size = int(config.get("batch_size", 32))
    rounds = int(config.get("rounds", 5))
    local_epochs = int(config.get("local_epochs", 2))
    lr = float(config.get("lr", 0.01))
    optimizer_name = str(config.get("optimizer", "SGD"))
    model_name = config.get("model_name", "SimpleCNN")
    partition = config.get("partition", "dirichlet")
    alpha = float(config.get("dirichlet_alpha", 0.5))
    beta = float(config.get("quantity_beta", 0.5))
    use_domain_shift = bool(config.get("use_domain_shift", False))
    participation_rate = float(config.get("participation_rate", 1.0))
    failure_rate = float(config.get("failure_rate", 0.0))

    total_pool = int(round((num_clients * samples_per_client) / (1.0 - val_ratio)))
    train_sub, val_sub, test_ds = load_synthetic_splits(
        num_train_pool=total_pool,
        num_test=int(config.get("test_samples", 200)),
        val_ratio=val_ratio,
        num_classes=num_classes,
        in_channels=in_channels,
        image_size=image_size,
        seed=seed,
    )
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    domain_test_loaders = []
    if use_domain_shift:
        for cid in range(num_clients):
            d_ds = SyntheticDomainDataset(
                num_samples=100, num_classes=num_classes, in_channels=in_channels,
                image_size=image_size, domain_id=cid, seed=seed + 2000 + cid,
            )
            domain_test_loaders.append(DataLoader(d_ds, batch_size=batch_size, shuffle=False))

    client_datasets = build_federated_partitions(
        train_sub, num_clients=num_clients, partition=partition,
        alpha=alpha, beta=beta, use_domain_shift=use_domain_shift, seed=seed,
    )
    class_histograms = {
        f"client_{cid}": compute_class_histogram(client_datasets[cid], num_classes)
        for cid in range(num_clients)
    }

    hetero_models = config.get("client_models")
    hetero_cycle = ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
    client_model_names = []
    for cid in range(num_clients):
        if isinstance(hetero_models, list) and cid < len(hetero_models):
            m_name = str(hetero_models[cid])
        elif model_name == "HeterogeneousMix":
            m_name = hetero_cycle[cid % len(hetero_cycle)]
        else:
            m_name = str(model_name)
        client_model_names.append(m_name)

    if model_name == "HeterogeneousMix" or len(set(client_model_names)) > 1:
        raise ValueError(
            "Heterogeneous client architectures are unsupported in the homogeneous FedAvg "
            f"simulator (requested client models: {client_model_names}). Use a heterogeneous "
            "method orchestrator (FCCL, FCCL+, FedHARM, or FedFoA) instead."
        )

    global_model = build_model(client_model_names[0], in_channels=in_channels, num_classes=num_classes)
    server = FedAvgServer(global_model, device=device)
    clients = [
        FedAvgClient(
            client_id=cid,
            model=build_model(client_model_names[cid], in_channels=in_channels, num_classes=num_classes),
            train_dataset=client_datasets[cid],
            batch_size=batch_size, lr=lr, optimizer_name=optimizer_name,
            num_classes=num_classes, seed=seed, device=device,
        )
        for cid in range(num_clients)
    ]

    comm = CommunicationTracker()
    rng = np.random.default_rng(seed)
    history: List[Dict[str, Any]] = []
    client_history: List[Dict[str, Any]] = []
    client_selection_history: List[Dict[str, Any]] = []
    matrices: Dict[str, np.ndarray] = {}
    best_val_acc = -1.0
    best_state_dict = None
    best_round = 0
    start_time = time.perf_counter()

    for r in range(1, rounds + 1):
        round_start = time.perf_counter()
        selected = server.select_clients(clients, participation_rate=participation_rate, rng=rng)
        client_selection_history.append({"round": r, "selected_clients": [c.client_id for c in selected]})
        global_weights = server.global_model.state_dict()
        payloads = []

        for client in selected:
            client.set_weights(global_weights)
            failed = bool(failure_rate > 0.0 and rng.random() < failure_rate)
            p = client.local_train(local_epochs=local_epochs, simulate_failure=failed)
            if instrument and not p["failed"]:
                c_val = client.evaluate(val_loader)
                c_row: Dict[str, Any] = {
                    "round": r,
                    "client_id": client.client_id,
                    "num_samples": client.num_samples,
                    "train_loss": round(p["train_loss"], 4),
                    "train_accuracy": round(p["train_accuracy"], 4),
                    "local_val_accuracy": round(c_val["accuracy"], 4),
                    "local_val_loss": round(c_val["loss"], 4),
                    "local_test_accuracy": None,
                    "compute_time_sec": p["compute_time_sec"],
                }
                if use_domain_shift and domain_test_loaders:
                    intra = client.evaluate(domain_test_loaders[client.client_id])["accuracy"]
                    inter = [
                        client.evaluate(domain_test_loaders[j])["accuracy"]
                        for j in range(num_clients) if j != client.client_id
                    ]
                    c_row["intra_domain_accuracy"] = round(intra, 4)
                    c_row["inter_domain_accuracy"] = round(float(np.mean(inter)), 4)
                client_history.append(c_row)
            payloads.append(p)

        if instrument and r == rounds:
            client_feats = extract_client_representations(clients, val_loader, device)
            matrix_bundle = _compute_matrix_bundle(client_feats)
            matrices = matrix_bundle["matrices"]

        agg_start = time.perf_counter()
        agg = server.aggregate(payloads)
        down_bytes = agg["bytes_broadcast"]
        server_agg_sec = round(time.perf_counter() - agg_start, 6)
        up_bytes = sum(p["bytes_sent"] for p in payloads)
        comm_rec = comm.record_round(r, up_bytes, down_bytes)

        # Evaluate ONLY on validation set during training rounds (never copy val metrics into test fields!)
        val_metrics = evaluate_classifier(server.global_model, val_loader, device, num_classes=num_classes)
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state_dict = {k: v.clone() for k, v in server.global_model.state_dict().items()}
            best_round = r

        valid_payloads = [p for p in payloads if not p.get("failed", False)]
        avg_train_loss = sum(p["train_loss"] for p in valid_payloads) / max(1, len(valid_payloads))
        avg_train_acc = sum(p["train_accuracy"] for p in valid_payloads) / max(1, len(valid_payloads))
        client_compute_sec = round(sum(p.get("compute_time_sec", 0.0) for p in payloads), 6)
        history.append(
            {
                "round": r,
                "train_loss": round(avg_train_loss, 4),
                "train_accuracy": round(avg_train_acc, 4),
                "val_accuracy": round(val_metrics["accuracy"], 4),
                "val_loss": round(val_metrics["loss"], 4),
                "test_accuracy": None,
                "test_loss": None,
                "macro_f1": round(val_metrics["macro_f1"], 4),
                **{k: v for k, v in comm_rec.items() if k != "round"},
                "client_compute_sec": client_compute_sec,
                "server_agg_sec": server_agg_sec,
                "round_time_sec": round(time.perf_counter() - round_start, 4),
            }
        )

    # Restore best validation checkpoint for final held-out TEST evaluation
    if best_state_dict is not None:
        server.global_model.load_state_dict(best_state_dict)
    final_test_metrics = evaluate_classifier(server.global_model, test_loader, device, num_classes=num_classes)

    cfg_hash = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]
    fp_hash = hashlib.sha256()
    for i in range(min(32, len(train_sub))):
        x_i, y_i = train_sub[i]
        fp_hash.update(x_i.detach().cpu().numpy().tobytes())
        fp_hash.update(np.asarray(y_i, dtype=np.int64).tobytes())
    fp_hash.update(str(len(train_sub)).encode("utf-8"))
    results: Dict[str, Any] = {
        "experiment_name": config.get("experiment_name", "fedavg_experiment"),
        "device": str(device),
        "partition_type": "label_skew_non_iid" if partition in ("dirichlet", "label_skew") else partition,
        "metadata": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "config_hash": cfg_hash,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "data_protocol": {
            "dataset_name": str(config.get("dataset", "SyntheticDomainDataset")),
            "dataset_version": "1.0_synthetic",
            "split_proportions": {"train": round(1.0 - val_ratio, 4), "proxy": 0.0, "val": val_ratio},
            "split_seed": seed,
            "partition_method": partition,
            "public_proxy_protocol": "none_parameter_averaging",
            "proxy_labels_available": False,
            "sample_counts": {
                "train": len(train_sub),
                "proxy": 0,
                "val": len(val_sub),
                "test": len(test_ds),
            },
            "dataset_fingerprint": fp_hash.hexdigest()[:12],
            "data_access_assumptions": "Clients train supervised on private partitions; homogeneous weights averaged; val/test held strictly read-only.",
        },
        "config": config,
        "class_histograms": class_histograms,
        "best_val_round": best_round,
        "best_val_accuracy": round(best_val_acc, 4),
        "final_test_metrics": final_test_metrics,
        "final_accuracy": round(final_test_metrics["accuracy"], 4),
        "total_time_sec": round(time.perf_counter() - start_time, 4),
        "client_selection_history": client_selection_history,
        **comm.summary(),
        "history": history,
    }

    if instrument:
        results["client_history"] = client_history
        matrix_path = config.get("matrix_path", "results/matrices/prototype_instrumented_matrices.npz")
        Path(matrix_path).parent.mkdir(parents=True, exist_ok=True)
        save_dict = dict(matrices)
        for mk, mv in matrix_bundle.get("validity_masks", {}).items():
            save_dict[f"{mk}__valid"] = mv
        np.savez(matrix_path, **save_dict)
        results["matrix_file"] = matrix_path
        results["matrices"] = {
            k: [[None if np.isnan(x) else round(float(x), 4) for x in row] for row in v]
            for k, v in matrices.items()
        }
        results["matrix_validity_masks"] = {
            k: mv.tolist() for k, mv in matrix_bundle.get("validity_masks", {}).items()
        }
        results["matrix_metadata"] = matrix_bundle.get("metadata", {})

    if config.get("checkpoint_path"):
        server.save_state(config["checkpoint_path"], rounds, {"model_name": model_name, "config": config})
    if config.get("results_path"):
        save_json(results, config["results_path"])

    return results
