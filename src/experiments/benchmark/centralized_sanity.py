"""Controlled centralized supervised sanity baseline on SyntheticDomainDataset."""

import copy
import time
import uuid
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_four_way_splits
from src.experiments.benchmark.runner import (
    compute_dataset_fingerprint,
    get_git_commit_hash,
)
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, save_json, set_seed
from src.simulation.evaluation import evaluate_classifier


def run_centralized_synthetic_sanity(
    seed: int = 42,
    num_train_samples: int = 192,
    num_test: int = 80,
    val_ratio: float = 0.2,
    proxy_ratio: float = 0.1,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 0.003,
    model_name: str = "SimpleCNN",
    output_path: str | None = None,
) -> Dict[str, Any]:
    """Train centralized model using strict validation selection and single held-out test evaluation."""
    set_seed(seed, single_thread=False)
    device = get_device(prefer_gpu=False)
    t0 = time.perf_counter()

    total_pool = int(round(num_train_samples / (1.0 - val_ratio - proxy_ratio)))
    train_sub, proxy_sub, val_sub, test_ds = load_synthetic_four_way_splits(
        num_train_pool=total_pool,
        num_test=num_test,
        val_ratio=val_ratio,
        proxy_ratio=proxy_ratio,
        num_classes=10,
        in_channels=3,
        image_size=32,
        seed=seed,
        proxy_labeled=False,
    )

    fp = compute_dataset_fingerprint(train_sub)
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_name, in_channels=3, num_classes=10).to(device)
    optimizer_name = "Adam"
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_state: Dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    val_history: List[Dict[str, float]] = []

    train_t0 = time.perf_counter()
    val_eval_sec = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            steps += 1

        t_v0 = time.perf_counter()
        val_m = evaluate_classifier(model, val_loader, device, num_classes=10)
        val_eval_sec += time.perf_counter() - t_v0
        val_acc = float(val_m["accuracy"])
        val_loss = float(val_m["loss"])
        val_history.append(
            {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, steps), 6),
                "val_accuracy": val_acc,
                "val_macro_f1": val_m["macro_f1"],
                "val_loss": val_loss,
            }
        )
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

    train_time_sec = (time.perf_counter() - train_t0) - val_eval_sec
    assert best_state is not None
    model.load_state_dict(best_state)

    # Evaluate held-out test set strictly once after validation checkpoint selection
    t_test0 = time.perf_counter()
    test_metrics = evaluate_classifier(model, test_loader, device, num_classes=10)
    test_eval_sec = time.perf_counter() - t_test0

    payload: Dict[str, Any] = {
        "experiment_id": f"centralized_sanity_{model_name.lower()}_s{seed}_{uuid.uuid4().hex[:6]}",
        "method": "CentralizedSanityBaseline",
        "status": "completed",
        "git_commit": get_git_commit_hash(),
        "seed": seed,
        "dataset_fingerprint": fp,
        "data_protocol": {
            "dataset_name": "SyntheticDomainDataset",
            "dataset_version": "1.0_synthetic",
            "split_proportions": {"train": round(1.0 - val_ratio - proxy_ratio, 4), "proxy": proxy_ratio, "val": val_ratio},
            "split_seed": seed,
            "sample_counts": {
                "train": len(train_sub),
                "proxy_held_unused": len(proxy_sub),
                "val": len(val_sub),
                "test": len(test_ds),
            },
            "dataset_fingerprint": fp,
            "selection_protocol": "checkpoint_selected_on_validation_only_test_evaluated_once",
        },
        "training_config": {
            "model_name": model_name,
            "num_params": int(sum(p.numel() for p in model.parameters())),
            "optimizer": optimizer_name,
            "learning_rate": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "seed": seed,
            "selection_criterion": "best_val_accuracy_tiebreak_lowest_val_loss",
        },
        "selection_summary": {
            "selected_epoch": best_epoch,
            "best_val_accuracy": best_val_acc,
            "best_val_loss": best_val_loss,
            "test_evaluations_performed": 1,
            "val_history": val_history,
        },
        "test_metrics": test_metrics,
        "timings": {
            "train_time_sec": round(train_time_sec, 4),
            "val_eval_time_sec": round(val_eval_sec, 4),
            "test_eval_time_sec": round(test_eval_sec, 4),
            "runtime_sec": round(time.perf_counter() - t0, 4),
        },
    }
    if output_path:
        save_json(payload, output_path)
    return payload


if __name__ == "__main__":
    res = run_centralized_synthetic_sanity(
        output_path="results/rebaseline_proxy_v2/centralized_synthetic_sanity.json"
    )
    print(
        "Centralized sanity saved:",
        f"selected_epoch={res['selection_summary']['selected_epoch']}",
        f"best_val_acc={res['selection_summary']['best_val_accuracy']}",
        f"test_acc={res['test_metrics']['accuracy']}",
        f"test_macro_f1={res['test_metrics']['macro_f1']}",
    )
