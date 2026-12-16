"""Multi-seed Federated Learning experiment runner with mean, std, and 95% CI reporting."""

import copy
import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import t as student_t

from src.implementation.common.utils import save_json
from src.simulation.simulator import run_simulation

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 456, 789, 2024)


def summarize_metric_series(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, sample SD (ddof=1), SE, df, Student-t critical value, and two-sided 95% CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty metric series.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Metric series contains NaN or Inf.")
    n = int(arr.size)
    mean = float(np.mean(arr))
    df = max(0, n - 1)
    if n > 1:
        std_val = float(np.std(arr, ddof=1))
        se_val = float(std_val / math.sqrt(n))
        t_val = float(student_t.ppf(0.975, df=df))
        ci_val = float(t_val * se_val)
        std_out: float | None = round(std_val, 6)
        se_out: float | None = round(se_val, 6)
        t_out: float | None = round(t_val, 6)
        ci_out: float | None = round(ci_val, 6)
        ci_low: float | None = round(mean - ci_val, 6)
        ci_high: float | None = round(mean + ci_val, 6)
        ci_method = "student_t_95"
    else:
        std_out = None
        se_out = None
        t_out = None
        ci_out = None
        ci_low = None
        ci_high = None
        ci_method = "undefined_n1"
    return {
        "n": n,
        "df": df,
        "mean": round(mean, 6),
        "std": std_out,
        "se": se_out,
        "t_crit": t_out,
        "ci95": ci_out,
        "ci95_lower": ci_low,
        "ci95_upper": ci_high,
        "ci_method": ci_method,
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
