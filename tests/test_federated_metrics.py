"""Step 4 & Step 5 tests: rich classification/FL metrics and 5-seed reliability runner."""

import tempfile
import unittest
from pathlib import Path

from src.experiments.reliability import DEFAULT_SEEDS, run_multi_seed_experiment, summarize_metric_series
from src.simulation.simulator import run_simulation


class TestFederatedMetricsAndMultiSeed(unittest.TestCase):
    def test_classification_and_federated_metrics_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "experiment_name": "fl_metrics_check",
                "seed": 42,
                "prefer_gpu": False,
                "num_clients": 4,
                "num_classes": 10,
                "samples_per_client": 25,
                "test_samples": 30,
                "rounds": 2,
                "local_epochs": 1,
                "batch_size": 16,
                "participation_rate": 0.5,
                "partition": "dirichlet",
                "dirichlet_alpha": 0.5,
                "model_name": "SimpleCNN",
                "matrix_path": str(Path(tmp) / "fl_metrics_matrices.npz"),
            }
            res = run_simulation(cfg, instrument=True)
            ft = res["final_test_metrics"]
            for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "confusion_matrix"):
                self.assertIn(key, ft)
            self.assertEqual(len(res["client_selection_history"]), 2)
            self.assertEqual(len(res["client_selection_history"][0]["selected_clients"]), 2)
            for h in res["history"]:
                for key in ("upload_mb", "broadcast_mb", "round_comm_mb", "client_compute_sec", "server_agg_sec", "train_accuracy"):
                    self.assertIn(key, h)

    def test_five_seed_reliability_runner_and_ci95_math(self):
        stats = summarize_metric_series([0.4, 0.5, 0.6, 0.5, 0.5])
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 0.5, places=6)
        self.assertGreater(stats["ci95"], 0.0)

        self.assertEqual(len(DEFAULT_SEEDS), 5)
        cfg = {
            "experiment_name": "five_seed_smoke",
            "prefer_gpu": False,
            "num_clients": 2,
            "num_classes": 10,
            "samples_per_client": 20,
            "test_samples": 20,
            "rounds": 1,
            "local_epochs": 1,
            "batch_size": 16,
            "partition": "iid",
            "model_name": "SimpleCNN",
        }
        out = run_multi_seed_experiment(cfg, seeds=DEFAULT_SEEDS)
        self.assertEqual(len(out["runs"]), 5)
        self.assertEqual(out["summary"]["final_test_accuracy"]["n"], 5)
        self.assertIn("ci95", out["summary"]["final_test_accuracy"])


if __name__ == "__main__":
    unittest.main()
