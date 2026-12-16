"""Instrumented FL prototype runner using the unified simulation engine and shared config."""

import json

from src.simulation.prototype_fedavg import run_prototype_simulation


def run_instrumented_experiment(config_path: str = "configs/prototype_config.json"):
    """Run the instrumented channel-permuted domain-shift FedAvg diagnostic simulation."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["experiment_name"] = "prototype_fedavg_non_iid_instrumented"
    cfg["use_domain_shift"] = True
    cfg["checkpoint_path"] = "results/checkpoints/prototype_instrumented_checkpoint.pt"
    cfg["results_path"] = "results/prototype_instrumented_run.json"
    cfg["matrix_path"] = "results/matrices/prototype_instrumented_matrices.npz"
    return run_prototype_simulation(cfg, instrument=True)


if __name__ == "__main__":
    out = run_instrumented_experiment()
    print(
        f"Instrumented experiment complete: final_acc={out['final_accuracy']}, "
        f"time={out['total_time_sec']}s, comm={out['total_comm_mb']} MB"
    )
