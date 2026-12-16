"""Unit and integration tests for FL prototype (isolated via tempfile)."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.implementation.common.data import (
    SyntheticDomainDataset,
    partition_data_dirichlet,
    partition_data_iid,
)
from src.implementation.common.models import build_model
from src.implementation.common.utils import count_model_bytes, set_seed
from src.simulation.prototype_fedavg import PrototypeServer, run_prototype_simulation


class TestPrototypeFL(unittest.TestCase):
    def test_seed_reproducibility(self):
        set_seed(123)
        a = torch.randn(4, 4)
        set_seed(123)
        b = torch.randn(4, 4)
        self.assertTrue(torch.allclose(a, b))

    def test_heterogeneous_models_forward_shapes(self):
        x = torch.randn(2, 3, 32, 32)
        for name in ["SimpleCNN", "ResNetMini", "MobileNetMini"]:
            model = build_model(name, in_channels=3, num_classes=10, feat_dim=128)
            feat, logits = model.forward_features(x)
            self.assertEqual(feat.shape, (2, 128))
            self.assertEqual(logits.shape, (2, 10))

    def test_count_model_bytes_includes_buffers(self):
        model = build_model("SimpleCNN", in_channels=3, num_classes=10)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        total_bytes = count_model_bytes(model)
        # SimpleCNN has BatchNorm2d buffers, so state_dict bytes must exceed parameters-only bytes
        self.assertGreater(total_bytes, param_bytes)

    def test_weighted_fedavg_math(self):
        m = nn.Sequential(nn.Linear(2, 1, bias=False), nn.BatchNorm1d(1))
        server = PrototypeServer(m, device=torch.device("cpu"))

        sd0 = {k: v.clone() for k, v in m.state_dict().items()}
        sd1 = {k: v.clone() for k, v in m.state_dict().items()}
        sd0["0.weight"].fill_(1.0)
        sd1["0.weight"].fill_(5.0)
        sd0["1.num_batches_tracked"].fill_(3)
        sd1["1.num_batches_tracked"].fill_(7)

        # Weighted average: 0.25 * 1.0 + 0.75 * 5.0 = 4.0; max(3, 7) = 7
        res = server.aggregate([
            {"num_samples": 10, "state_dict": sd0},
            {"num_samples": 30, "state_dict": sd1},
        ])
        self.assertAlmostEqual(float(res["state_dict"]["0.weight"].mean().item()), 4.0, places=5)
        self.assertEqual(int(res["state_dict"]["1.num_batches_tracked"].item()), 7)

    def test_iid_and_dirichlet_partitions_and_fallback_warning(self):
        labels = np.repeat(np.arange(10), 20)
        iid = partition_data_iid(labels, num_clients=4, seed=42)
        self.assertEqual(sum(len(v) for v in iid.values()), 200)

        non_iid = partition_data_dirichlet(labels, num_clients=4, alpha=0.5, seed=42)
        self.assertEqual(sum(len(v) for v in non_iid.values()), 200)

        # Impossible min_samples triggers explicit RuntimeWarning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            partition_data_dirichlet(labels, num_clients=4, alpha=0.5, seed=42, min_samples=150)
            self.assertTrue(any(issubclass(x.category, RuntimeWarning) for x in w))

    def test_dataset_is_nontrivial_and_reproducible(self):
        with open("configs/prototype_config.json", "r", encoding="utf-8") as f:
            base_cfg = json.load(f)

        with tempfile.TemporaryDirectory() as tmp:
            cfg1 = dict(base_cfg)
            cfg1["rounds"] = 2
            cfg1["local_epochs"] = 1
            cfg1["checkpoint_path"] = str(Path(tmp) / "c1.pt")
            cfg1["results_path"] = str(Path(tmp) / "r1.json")
            cfg1["matrix_path"] = str(Path(tmp) / "m1.npz")
            res1 = run_prototype_simulation(cfg1, instrument=True)

            cfg2 = dict(cfg1)
            cfg2["checkpoint_path"] = str(Path(tmp) / "c2.pt")
            cfg2["results_path"] = str(Path(tmp) / "r2.json")
            cfg2["matrix_path"] = str(Path(tmp) / "m2.npz")
            res2 = run_prototype_simulation(cfg2, instrument=True)

            # Exact reproducibility across runs with same seed
            self.assertEqual(res1["history"][0]["train_loss"], res2["history"][0]["train_loss"])
            # Non-triviality: after 1 round, val_accuracy must be strictly < 100% and test_accuracy is None during training
            self.assertIsNone(res1["history"][0]["test_accuracy"])
            self.assertLess(res1["history"][0]["val_accuracy"], 1.0)
            self.assertIn("class_histograms", res1)
            self.assertIn("client_linear_cka", res1["matrices"])


if __name__ == "__main__":
    unittest.main()
