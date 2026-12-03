"""CLI experiment runner for Federated Learning simulations."""

import argparse
import json

from src.simulation.simulator import run_simulation


def main() -> None:
    """Parse CLI arguments and run a configured FedAvg simulation."""
    parser = argparse.ArgumentParser(description="Run FL Experiment from JSON Config")
    parser.add_argument("--config", type=str, default="configs/prototype_config.json")
    parser.add_argument("--instrument", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    res = run_simulation(cfg, instrument=args.instrument)
    m = res["final_test_metrics"]
    print(
        f"Completed {res['experiment_name']}: test_acc={m['accuracy']:.4f}, "
        f"macro_f1={m['macro_f1']:.4f}, ece={m['ece']:.4f}, comm={res['total_comm_mb']} MB"
    )


if __name__ == "__main__":
    main()
