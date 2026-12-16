"""Comprehensive classification evaluation: accuracy, macro/weighted, F1, ROC-AUC, ECE, confusion."""

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _compute_ovr_roc_auc(labels: np.ndarray, probs: np.ndarray, num_classes: int) -> Optional[float]:
    """Compute macro One-vs-Rest ROC-AUC without importing scikit-learn."""
    if num_classes < 2 or len(labels) == 0 or len(np.unique(labels)) != num_classes:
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


def compute_classification_metrics_from_arrays(
    probs_np: np.ndarray,
    labels_np: np.ndarray,
    avg_loss: float,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Compute complete classification, calibration, and confusion-matrix metrics from probabilities.

    Averaging policy (`present_union_zero_division_0`):
    - Per-class arrays preserve `None` when a denominator is 0 (`pred_count == 0` for precision,
      `support == 0` for recall, `support + pred_count == 0` for F1).
    - Macro and weighted averages operate strictly over `U = {c : support[c] + pred_count[c] > 0}`,
      excluding classes absent from both `y_true` and `y_pred`, while treating mathematically
      undefined precision/recall on any class in `U` as `0.0` (matching scikit-learn `zero_division=0.0`
      over `labels=U`) so supported zero-prediction classes are never silently dropped.
    - `balanced_accuracy` averages per-class recall strictly over classes with `support[c] > 0`.
    """
    preds_np = probs_np.argmax(axis=1)
    acc = float((preds_np == labels_np).mean())

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels_np, preds_np), 1)
    tp = np.diag(cm).astype(float)
    pred_count = cm.sum(axis=0).astype(float)
    fp = pred_count - tp
    support = cm.sum(axis=1).astype(float)
    fn = support - tp

    # Explicit None in per-class vectors when denominator is 0/0 rather than inventing 0.0
    per_class_p: List[Optional[float]] = [
        round(float(tp[c] / pred_count[c]), 6) if pred_count[c] > 0 else None
        for c in range(num_classes)
    ]
    per_class_r: List[Optional[float]] = [
        round(float(tp[c] / support[c]), 6) if support[c] > 0 else None
        for c in range(num_classes)
    ]
    per_class_f1: List[Optional[float]] = []
    for c in range(num_classes):
        denom = 2.0 * tp[c] + fp[c] + fn[c]
        per_class_f1.append(round(float((2.0 * tp[c]) / denom), 6) if denom > 0 else None)

    present_union = [c for c in range(num_classes) if (support[c] + pred_count[c]) > 0]
    p_eff = {c: (tp[c] / pred_count[c] if pred_count[c] > 0 else 0.0) for c in present_union}
    r_eff = {c: (tp[c] / support[c] if support[c] > 0 else 0.0) for c in present_union}
    f1_eff = {c: ((2.0 * tp[c]) / (support[c] + pred_count[c])) for c in present_union}

    valid_true_r = [tp[c] / support[c] for c in range(num_classes) if support[c] > 0]
    bal_acc: Optional[float] = float(np.mean(valid_true_r)) if valid_true_r else None
    macro_p: Optional[float] = float(np.mean([p_eff[c] for c in present_union])) if present_union else None
    macro_r: Optional[float] = float(np.mean([r_eff[c] for c in present_union])) if present_union else None
    macro_f1: Optional[float] = float(np.mean([f1_eff[c] for c in present_union])) if present_union else None

    total_sup = float(support.sum())
    weighted_p: Optional[float] = (
        float(sum(p_eff[c] * support[c] for c in present_union) / total_sup) if total_sup > 0 else None
    )
    weighted_r: Optional[float] = (
        float(sum(r_eff[c] * support[c] for c in present_union) / total_sup) if total_sup > 0 else None
    )
    weighted_f1: Optional[float] = (
        float(sum(f1_eff[c] * support[c] for c in present_union) / total_sup) if total_sup > 0 else None
    )

    roc_auc = _compute_ovr_roc_auc(labels_np, probs_np, num_classes)
    ece = compute_ece(probs_np, labels_np, n_bins=10)
    brier = compute_brier_score(probs_np, labels_np, num_classes=num_classes)

    return {
        "averaging_policy": "present_union_zero_division_0",
        "accuracy": round(acc, 6),
        "loss": round(float(avg_loss), 6),
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "macro_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "weighted_accuracy": round(acc, 6),
        "macro_precision": round(macro_p, 6) if macro_p is not None else None,
        "macro_recall": round(macro_r, 6) if macro_r is not None else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "weighted_precision": round(weighted_p, 6) if weighted_p is not None else None,
        "weighted_recall": round(weighted_r, 6) if weighted_r is not None else None,
        "weighted_f1": round(weighted_f1, 6) if weighted_f1 is not None else None,
        "per_class_precision": per_class_p,
        "per_class_recall": per_class_r,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        "pred_hist": pred_count.astype(int).tolist(),
        "true_hist": support.astype(int).tolist(),
        "roc_auc_ovr": round(roc_auc, 6) if roc_auc is not None else None,
        "ece": round(ece, 6),
        "brier_score": round(brier, 6),
    }


@torch.no_grad()
def _collect_classifier_outputs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Collect softmax probabilities, labels, and total Cross-Entropy loss for a classifier."""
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
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_labels.append(y.cpu().numpy())

    if not all_labels:
        raise ValueError("Cannot evaluate on an empty DataLoader.")
    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0), total_loss


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Evaluate a classifier on a DataLoader without gradient tracking."""
    probs_np, labels_np, total_loss = _collect_classifier_outputs(model, loader, device)
    return compute_classification_metrics_from_arrays(
        probs_np, labels_np, avg_loss=total_loss / len(labels_np), num_classes=num_classes
    )


@torch.no_grad()
def evaluate_pooled_classifiers(
    models: List[nn.Module],
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Evaluate heterogeneous client models both individually (per_client) and pooled."""
    if not models:
        raise ValueError("Cannot evaluate empty model list.")
    per_client_metrics: List[Dict[str, Any]] = []
    pooled_probs: List[np.ndarray] = []
    pooled_labels: List[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    for cid, m in enumerate(models):
        probs_np, labels_np, loss_sum = _collect_classifier_outputs(m, loader, device)
        cm_metrics = compute_classification_metrics_from_arrays(
            probs_np, labels_np, avg_loss=loss_sum / len(labels_np), num_classes=num_classes
        )
        per_client_metrics.append({"client_id": cid, **cm_metrics})
        pooled_probs.append(probs_np)
        pooled_labels.append(labels_np)
        total_loss += loss_sum
        total_samples += len(labels_np)

    pooled_metrics = compute_classification_metrics_from_arrays(
        np.concatenate(pooled_probs, axis=0),
        np.concatenate(pooled_labels, axis=0),
        avg_loss=total_loss / total_samples,
        num_classes=num_classes,
    )
    pooled_metrics["total_predictions"] = int(total_samples)
    accs = [p["accuracy"] for p in per_client_metrics]
    f1s = [p["macro_f1"] for p in per_client_metrics]
    return {
        "mean_client_accuracy": round(float(np.mean(accs)), 6),
        "std_client_accuracy": round(float(np.std(accs)), 6),
        "mean_client_macro_f1": round(float(np.mean(f1s)), 6),
        "per_client": per_client_metrics,
        "pooled_metrics": pooled_metrics,
    }
