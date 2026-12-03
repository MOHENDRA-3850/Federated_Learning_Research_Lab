"""Comprehensive classification evaluation: accuracy, macro/weighted, F1, ROC-AUC, ECE, confusion."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _compute_ovr_roc_auc(labels: np.ndarray, probs: np.ndarray, num_classes: int) -> Optional[float]:
    """Compute macro One-vs-Rest ROC-AUC without importing scikit-learn."""
    if len(np.unique(labels)) != num_classes:
        return None
    aucs: List[float] = []
    for k in range(num_classes):
        y_true = labels == k
        n_pos = int(y_true.sum())
        n_neg = len(y_true) - n_pos
        if n_pos == 0 or n_neg == 0:
            return None
        scores = probs[:, k]
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        y_sorted = y_true[order]
        ranks = np.empty(len(scores), dtype=float)
        i = 0
        n = len(s_sorted)
        while i < n:
            j = i + 1
            while j < n and s_sorted[j] == s_sorted[i]:
                j += 1
            ranks[i:j] = 0.5 * (i + j - 1) + 1.0
            i = j
        aucs.append(float((ranks[y_sorted].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)))
    return float(np.mean(aucs)) if aucs else None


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

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels_np, preds_np), 1)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp
    support = cm.sum(axis=1).astype(float)

    p_cls = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r_cls = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_cls = np.divide(2.0 * p_cls * r_cls, p_cls + r_cls, out=np.zeros_like(tp), where=(p_cls + r_cls) > 0)

    present_true = support > 0
    present_union = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
    bal_acc = float(r_cls[present_true].mean()) if present_true.any() else 0.0
    macro_p = float(p_cls[present_union].mean()) if present_union.any() else 0.0
    macro_r = float(r_cls[present_union].mean()) if present_union.any() else 0.0
    macro_f1 = float(f1_cls[present_union].mean()) if present_union.any() else 0.0
    total_sup = float(support.sum())
    weighted_p = float(np.average(p_cls, weights=support)) if total_sup > 0 else 0.0
    weighted_r = float(np.average(r_cls, weights=support)) if total_sup > 0 else 0.0
    weighted_f1 = float(np.average(f1_cls, weights=support)) if total_sup > 0 else 0.0

    roc_auc = _compute_ovr_roc_auc(labels_np, probs_np, num_classes)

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
