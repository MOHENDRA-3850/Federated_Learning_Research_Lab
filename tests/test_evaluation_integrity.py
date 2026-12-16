"""Step 2 & Step 6 tests: metric contamination prevention, non-finite losses, and invalid aggregation weights."""

import tempfile
import unittest
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.implementation.common.models import build_model
from src.simulation.aggregation import fedavg_aggregate
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier
from src.simulation.simulator import run_simulation


class TestEvaluationIntegrity(unittest.TestCase):
    def test_no_val_to_test_metric_contamination_during_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "experiment_name": "integrity_check",
                "seed": 42,
                "prefer_gpu": False,
                "num_clients": 2,
                "num_classes": 10,
                "input_channels": 3,
                "image_size": 32,
                "samples_per_client": 30,
                "test_samples": 30,
                "rounds": 2,
                "local_epochs": 1,
                "batch_size": 16,
                "lr": 0.01,
                "optimizer": "Adam",
                "partition": "iid",
                "model_name": "SimpleCNN",
                "matrix_path": str(Path(tmp) / "integrity_matrices.npz"),
            }
            res = run_simulation(cfg, instrument=True)
            for row in res["history"]:
                self.assertIsNotNone(row["val_accuracy"])
                self.assertIsNotNone(row["val_loss"])
                self.assertIsNone(row["test_accuracy"])
                self.assertIsNone(row["test_loss"])
            for crow in res["client_history"]:
                self.assertIsNotNone(crow["local_val_accuracy"])
                self.assertIsNone(crow["local_test_accuracy"])
            self.assertIsNotNone(res["final_test_metrics"]["accuracy"])

    def test_heterogeneous_config_rejected_safely_by_fedavg_simulator(self):
        base_cfg = {
            "experiment_name": "hetero_reject_check",
            "seed": 42,
            "prefer_gpu": False,
            "num_clients": 2,
            "num_classes": 10,
            "input_channels": 3,
            "image_size": 32,
            "samples_per_client": 20,
            "test_samples": 20,
            "rounds": 1,
            "local_epochs": 1,
            "batch_size": 10,
            "lr": 0.01,
            "partition": "iid",
        }
        with self.assertRaises(ValueError):
            run_simulation({**base_cfg, "model_name": "HeterogeneousMix"}, instrument=False)
        with self.assertRaises(ValueError):
            run_simulation({**base_cfg, "model_name": "SimpleCNN", "client_models": ["SimpleCNN", "ResNetMini"]}, instrument=False)

    def test_invalid_aggregation_weights_and_nan_params_rejected(self):
        m = nn.Linear(4, 2)
        sd = m.state_dict()
        with self.assertRaises(ValueError):
            fedavg_aggregate([{"num_samples": -5, "state_dict": sd}])
        with self.assertRaises(ValueError):
            fedavg_aggregate([{"num_samples": 0, "state_dict": sd}])

        nan_sd = {k: v.clone() for k, v in sd.items()}
        nan_sd["weight"].fill_(float("nan"))
        with self.assertRaises(ValueError):
            fedavg_aggregate([{"num_samples": 10, "state_dict": nan_sd}])

    def test_non_finite_loss_and_empty_loader_raise_value_error(self):
        # Empty loader
        empty_loader = DataLoader(TensorDataset(torch.zeros(0, 3, 32, 32), torch.zeros(0, dtype=torch.long)), batch_size=4)
        with self.assertRaises(ValueError):
            evaluate_classifier(build_model("SimpleCNN"), empty_loader, torch.device("cpu"))

        # NaN input triggers non-finite logits/loss error
        nan_ds = TensorDataset(torch.full((4, 3, 32, 32), float("nan")), torch.zeros(4, dtype=torch.long))
        client = FedAvgClient(0, build_model("SimpleCNN"), nan_ds, batch_size=4)
        with self.assertRaises(ValueError):
            client.local_train(local_epochs=1)


if __name__ == "__main__":
    unittest.main()
