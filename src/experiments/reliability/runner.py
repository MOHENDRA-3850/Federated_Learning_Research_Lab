"""Multi-seed Federated Learning experiment runner with mean, std, and 95% CI reporting."""

import copy
import math
from typing import Any, Dict, List, Sequence

import numpy as np

from src.implementation.common.utils import save_json
from src.simulation.simulator import run_simulation

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2024)


def summarize_metric_series(values: Sequence[float]) -> Dict[str, float]:
    """Compute sample mean, standard deviation (ddof=1), and 95% confidence interval half-width."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty metric series.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Metric series contains NaN or Inf.")
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95": round(ci95, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def run_multi_seed_experiment(
    base_config: Dict[str, Any],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    instrument: bool = False,
    output_path: str | None = None,
) -> Dict[str, Any]:
    """Execute an FL experiment across >= 5 independent seeds and aggregate statistical summaries."""
    if len(seeds) < 1:
        raise ValueError("At least one seed is required.")

    runs: List[Dict[str, Any]] = []
    for seed in seeds:
        cfg = copy.deepcopy(base_config)
        cfg["seed"] = int(seed)
        cfg.pop("results_path", None)
        cfg.pop("checkpoint_path", None)
        res = run_simulation(cfg, instrument=instrument)
        runs.append(
            {
                "seed": int(seed),
                "config": res["config"],
                "final_test_metrics": res["final_test_metrics"],
                "best_val_round": res["best_val_round"],
                "best_val_accuracy": res["best_val_accuracy"],
                "history": res["history"],
                "client_selection_history": res.get("client_selection_history", []),
                "total_comm_mb": res["total_comm_mb"],
                "total_time_sec": res["total_time_sec"],
            }
        )

    summary = {
        "final_test_accuracy": summarize_metric_series([r["final_test_metrics"]["accuracy"] for r in runs]),
        "final_macro_f1": summarize_metric_series([r["final_test_metrics"]["macro_f1"] for r in runs]),
        "final_test_loss": summarize_metric_series([r["final_test_metrics"]["loss"] for r in runs]),
        "total_comm_mb": summarize_metric_series([r["total_comm_mb"] for r in runs]),
        "total_time_sec": summarize_metric_series([r["total_time_sec"] for r in runs]),
    }

    payload: Dict[str, Any] = {
        "experiment_name": base_config.get("experiment_name", "multi_seed_experiment"),
        "seeds": [int(s) for s in seeds],
        "base_config": base_config,
        "summary": summary,
        "runs": runs,
    }
    if output_path:
        save_json(payload, output_path)
    return payload
