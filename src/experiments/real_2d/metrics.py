"""Exact cross-domain A_Intra/A_Inter metrics and Student-t multi-seed aggregation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.experiments.reliability.runner import summarize_metric_series
from src.simulation.evaluation import evaluate_classifier


def compute_a_intra_and_a_inter(
    accuracy_matrix: Sequence[Sequence[float]],
    domain_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute FCCL (Eqs. 8-9) / FCCL+ (Eqs. 21-22) Intra-Domain and Inter-Domain accuracy.

    Given K source domain models i in {0..K-1} evaluated across K domain held-out test sets
    j in {0..K-1}, entry accuracy_matrix[i][j] = Top-1 accuracy of model i on domain j:
      - A_i^Intra = accuracy_matrix[i][i]
      - A_i^Inter = (1 / (K - 1)) * sum_{j != i} accuracy_matrix[i][j]   (for K >= 2)
      - Single domain (K < 2): A_Inter is mathematically undefined and returned as None.
    """
    k = len(accuracy_matrix)
    if k == 0:
        raise ValueError("accuracy_matrix cannot be empty.")
    for idx, row in enumerate(accuracy_matrix):
        if len(row) != k:
            raise ValueError(
                f"Expected square K x K accuracy_matrix (K={k}), but row {idx} has length {len(row)}."
            )

    names = list(domain_names) if domain_names is not None else [f"domain_{i}" for i in range(k)]
    if len(names) != k:
        raise ValueError(f"domain_names length ({len(names)}) != K ({k}).")

    per_domain_a_intra: List[float] = []
    per_domain_a_inter: List[Optional[float]] = []

    for i in range(k):
        intra_i = round(float(accuracy_matrix[i][i]), 6)
        per_domain_a_intra.append(intra_i)
        if k >= 2:
            off_diag = [float(accuracy_matrix[i][j]) for j in range(k) if j != i]
            per_domain_a_inter.append(round(sum(off_diag) / float(k - 1), 6))
        else:
            per_domain_a_inter.append(None)

    a_intra_avg = round(sum(per_domain_a_intra) / float(k), 6)
    if k >= 2:
        inter_vals = [float(v) for v in per_domain_a_inter if v is not None]
        a_inter_avg: Optional[float] = round(sum(inter_vals) / float(k), 6)
        inter_defined = True
    else:
        a_inter_avg = None
        inter_defined = False

    return {
        "num_domains": k,
        "domain_names": names,
        "accuracy_matrix": [[round(float(v), 6) for v in row] for row in accuracy_matrix],
        "per_domain_a_intra": per_domain_a_intra,
        "per_domain_a_inter": per_domain_a_inter,
        "a_intra_avg": a_intra_avg,
        "a_inter_avg": a_inter_avg,
        "a_inter_defined": inter_defined,
        "definition": {
            "a_intra": "Eq. 8 (FCCL CVPR 2022) / Eq. 21 (FCCL+ TPAMI 2024): diagonal Acc(theta_i, D_i^test)",
            "a_inter": "Eq. 9 (FCCL CVPR 2022) / Eq. 22 (FCCL+ TPAMI 2024): unweighted mean over j != i of Acc(theta_i, D_j^test)",
        },
    }


def evaluate_cross_domain_matrix(
    domain_models: Sequence[Sequence[torch.nn.Module]],
    domain_test_loaders: Sequence[DataLoader | Any],
    domain_names: Sequence[str],
    device: torch.device,
    num_classes: int = 10,
) -> Dict[str, Any]:
    """Evaluate K domain model groups across K domain held-out test loaders once each.

    domain_models[i] is the list of trained client classifiers belonging to domain i.
    Cell (i, j) averages Top-1 accuracy across clients in domain i evaluated on domain j's test loader.
    """
    k = len(domain_models)
    if k != len(domain_test_loaders) or k != len(domain_names):
        raise ValueError("Mismatched counts among domain_models, domain_test_loaders, and domain_names.")

    matrix: List[List[float]] = [[0.0 for _ in range(k)] for _ in range(k)]
    cell_details: List[List[Dict[str, Any]]] = [[{} for _ in range(k)] for _ in range(k)]
    client_rows: List[Dict[str, Any]] = []

    # Cache test batches once per domain loader OR pass over loader cleanly once per model.
    # For _TrackedTestDataLoader with max_loader_passes = total model evaluations across matrix,
    # each evaluate_classifier call triggers exactly 1 pass over domain_test_loaders[j].
    global_cid = 0
    for i, models_i in enumerate(domain_models):
        if not models_i:
            raise ValueError(f"Domain '{domain_names[i]}' has 0 models.")
        per_model_accs_j: List[List[float]] = []
        for m in models_i:
            row_accs: List[float] = []
            for j, loader_j in enumerate(domain_test_loaders):
                metrics_ij = evaluate_classifier(m, loader_j, device, num_classes=num_classes)
                acc_ij = float(metrics_ij["accuracy"])
                row_accs.append(acc_ij)
                if i == j:
                    intra_acc = acc_ij
                cell_details[i][j].setdefault("client_accuracies", []).append(round(acc_ij, 6))
                cell_details[i][j].setdefault("client_macro_f1", []).append(
                    round(float(metrics_ij["macro_f1"]), 6) if metrics_ij.get("macro_f1") is not None else None
                )
            inter_acc = (
                round(sum(row_accs[j] for j in range(k) if j != i) / float(k - 1), 6) if k >= 2 else None
            )
            client_rows.append(
                {
                    "client_id": global_cid,
                    "source_domain": domain_names[i],
                    "per_target_domain_accuracy": {domain_names[j]: round(row_accs[j], 6) for j in range(k)},
                    "a_intra": round(intra_acc, 6),
                    "a_inter": inter_acc,
                }
            )
            per_model_accs_j.append(row_accs)
            global_cid += 1

        for j in range(k):
            mean_ij = float(np.mean([r[j] for r in per_model_accs_j]))
            matrix[i][j] = round(mean_ij, 6)
            cell_details[i][j]["mean_accuracy"] = round(mean_ij, 6)

    summary = compute_a_intra_and_a_inter(matrix, domain_names=domain_names)
    summary["cell_details"] = cell_details
    summary["per_client_cross_domain"] = client_rows
    return summary


def aggregate_real_2d_seed_results(seed_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate independent-seed run dicts using Student-t 95% CIs (n=1 -> None)."""
    if not seed_results:
        raise ValueError("Cannot aggregate empty seed_results.")

    def _safe_series(extractor) -> Optional[Dict[str, Any]]:
        vals: List[float] = []
        for r in seed_results:
            v = extractor(r)
            if v is None:
                return None
            vals.append(float(v))
        return summarize_metric_series(vals)

    summary: Dict[str, Any] = {
        "num_seeds": len(seed_results),
        "seeds": [int(r["seed"]) for r in seed_results],
        "statistical_unit": "independent_experiment_seeds_only",
        "test_accuracy": _safe_series(lambda r: r.get("final_test_accuracy")),
        "test_macro_f1": _safe_series(lambda r: r.get("final_macro_f1")),
        "test_balanced_accuracy": _safe_series(
            lambda r: (r.get("primary_metrics") or {}).get("balanced_accuracy")
        ),
        "best_val_accuracy": _safe_series(lambda r: r.get("best_val_accuracy")),
        "a_intra_avg": _safe_series(
            lambda r: (r.get("cross_domain_metrics") or {}).get("a_intra_avg")
        ),
        "a_inter_avg": _safe_series(
            lambda r: (r.get("cross_domain_metrics") or {}).get("a_inter_avg")
        ),
        "cross_domain_target_accuracy": _safe_series(
            lambda r: (r.get("cross_domain_transfer") or {}).get("target_test_accuracy")
        ),
        "algo_total_bytes": _safe_series(
            lambda r: (r.get("communication") or {}).get("algo_total_bytes")
        ),
        "total_time_sec": _safe_series(
            lambda r: (r.get("timing") or {}).get("total_time_sec")
        ),
    }
    return summary
