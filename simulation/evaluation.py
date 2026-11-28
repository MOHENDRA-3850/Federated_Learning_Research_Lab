"""Comprehensive classification evaluation: accuracy, macro/weighted, F1, ROC-AUC, ECE, confusion."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted confidences."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Compute multi-class Brier score."""
    if len(labels) == 0:
        return 0.0
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Evaluate a classifier on a DataLoader without gradient tracking."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite (NaN/Inf) logits encountered during evaluation.")
        batch_loss = float(criterion(logits, y).item())
        if not np.isfinite(batch_loss):
            raise ValueError("Non-finite evaluation loss encountered.")
        total_loss += batch_loss
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.cpu().numpy())

    if not all_labels:
        raise ValueError("Cannot evaluate on an empty DataLoader.")

    probs_np = np.concatenate(all_probs, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    preds_np = probs_np.argmax(axis=1)
    n = len(labels_np)

    acc = float((preds_np == labels_np).mean())
    avg_loss = float(total_loss / n)
    bal_acc = float(balanced_accuracy_score(labels_np, preds_np))

    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        labels_np, preds_np, labels=list(range(num_classes)), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels_np, preds_np, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        labels_np, preds_np, average="weighted", zero_division=0
    )
    cm = confusion_matrix(labels_np, preds_np, labels=list(range(num_classes)))

    roc_auc: Optional[float] = None
    if len(np.unique(labels_np)) == num_classes:
        try:
            roc_auc = float(roc_auc_score(labels_np, probs_np, multi_class="ovr", average="macro"))
        except ValueError:
            roc_auc = None

    ece = compute_ece(probs_np, labels_np, n_bins=10)
    brier = compute_brier_score(probs_np, labels_np, num_classes=num_classes)

    return {
        "accuracy": round(acc, 6),
        "loss": round(avg_loss, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_accuracy": round(bal_acc, 6),
        "weighted_accuracy": round(acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "per_class_precision": [round(float(v), 6) for v in p_cls],
        "per_class_recall": [round(float(v), 6) for v in r_cls],
        "per_class_f1": [round(float(v), 6) for v in f1_cls],
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr": round(roc_auc, 6) if roc_auc is not None else None,
        "ece": round(ece, 6),
        "brier_score": round(brier, 6),
    }
