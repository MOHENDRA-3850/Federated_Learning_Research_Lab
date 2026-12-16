"""Step 6 validity tests: train/val/test separation, duplicate detection, client overlap, empty clients, label checks."""

import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.datasets.validation import (
    validate_dataset_integrity,
    validate_disjoint_splits,
    validate_partition_coverage,
)
from src.implementation.common.models import build_model
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier


class TestDataLeakageAndValidity(unittest.TestCase):
    def test_train_val_test_splits_have_zero_overlap_and_no_duplicates(self):
        train_sub, val_sub, test_ds = load_synthetic_splits(num_train_pool=400, num_test=100, val_ratio=0.2, seed=42)
        validate_disjoint_splits(train_sub, val_sub)
        validate_dataset_integrity(test_ds, expected_shape=(3, 32, 32), num_classes=10)

        # Verify no duplicate images between train/val and test_ds
        train_hashes = {train_sub[i][0].numpy().tobytes() for i in range(len(train_sub))}
        val_hashes = {val_sub[i][0].numpy().tobytes() for i in range(len(val_sub))}
        test_hashes = {test_ds[i][0].numpy().tobytes() for i in range(len(test_ds))}
        self.assertEqual(train_hashes & val_hashes, set())
        self.assertEqual(train_hashes & test_hashes, set())
        self.assertEqual(val_hashes & test_hashes, set())

    def test_client_partition_disjointness_and_empty_client_rejection(self):
        train_sub, _, _ = load_synthetic_splits(num_train_pool=300, num_test=60, val_ratio=0.2, seed=7)
        for mode in ("iid", "dirichlet", "quantity_skew"):
            parts = build_federated_partitions(train_sub, num_clients=4, partition=mode, seed=7)
            validate_partition_coverage(parts, total_expected=len(train_sub))

        # Empty client must raise ValueError
        empty_ds = TensorDataset(torch.zeros(0, 3, 32, 32), torch.zeros(0, dtype=torch.long))
        with self.assertRaises(ValueError):
            FedAvgClient(0, build_model("SimpleCNN"), empty_ds)

    def test_incorrect_label_mapping_and_zero_test_gradient_updates(self):
        # Out-of-range label must raise AssertionError in validate_dataset_integrity
        bad_ds = TensorDataset(torch.randn(10, 3, 32, 32), torch.full((10,), 99, dtype=torch.long))
        good_ds = TensorDataset(torch.randn(10, 3, 32, 32), torch.zeros(10, dtype=torch.long))
        with self.assertRaises(AssertionError):
            validate_dataset_integrity(bad_ds, expected_shape=(3, 32, 32), num_classes=10)

        # Evaluation on test_loader must never modify model parameters or leave gradients
        model = build_model("SimpleCNN", in_channels=3, num_classes=10)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        loader = DataLoader(good_ds, batch_size=5)
        evaluate_classifier(model, loader, torch.device("cpu"), num_classes=10)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))
        for p in model.parameters():
            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
