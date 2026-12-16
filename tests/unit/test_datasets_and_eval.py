"""Unit tests for datasets, partitioning modes, integrity validators, and evaluation metrics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import (
    build_federated_partitions,
    compute_class_histogram,
    partition_label_skew,
    partition_quantity_skew,
)
from src.datasets.validation import (
    save_sample_grid,
    validate_dataset_integrity,
    validate_disjoint_splits,
    validate_partition_coverage,
)
from src.implementation.common.models import build_model
from src.simulation.evaluation import evaluate_classifier


class TestDatasetsAndEvaluation(unittest.TestCase):
    def test_splits_disjoint_and_valid_shapes(self):
        train_sub, val_sub, test_ds = load_synthetic_splits(num_train_pool=400, num_test=100, val_ratio=0.2, seed=42)
        validate_disjoint_splits(train_sub, val_sub)
        validate_dataset_integrity(train_sub, expected_shape=(3, 32, 32), num_classes=10)
        validate_dataset_integrity(val_sub, expected_shape=(3, 32, 32), num_classes=10)
        validate_dataset_integrity(test_ds, expected_shape=(3, 32, 32), num_classes=10)

    def test_all_partition_modes_and_strict_no_silent_fallback(self):
        train_sub, _, _ = load_synthetic_splits(num_train_pool=500, num_test=50, val_ratio=0.2, seed=7)
        for mode in ["iid", "dirichlet", "quantity_skew", "domain_shift"]:
            clients = build_federated_partitions(train_sub, num_clients=4, partition=mode, alpha=0.5, beta=0.5, seed=7)
            validate_partition_coverage(clients, len(train_sub))

        # Strict mode must raise ValueError instead of silently falling back to IID
        labels = np.repeat(np.arange(10), 20)
        with self.assertRaises(ValueError):
            partition_label_skew(labels, num_clients=4, alpha=0.5, seed=42, min_samples=150, allow_fallback=False)

        # Quantity skew produces unequal client sizes summing to total
        q_map = partition_quantity_skew(labels, num_clients=4, beta=0.3, seed=42, min_samples=5)
        self.assertEqual(sum(len(v) for v in q_map.values()), 200)

    def test_sample_grid_export_and_rich_evaluation_metrics(self):
        _, val_sub, _ = load_synthetic_splits(num_train_pool=250, num_test=50, val_ratio=0.2, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            grid_path = save_sample_grid(val_sub, out_path=str(Path(tmp) / "grid.png"), num_samples=6)
            self.assertTrue(grid_path.exists())

        model = build_model("SimpleCNN", in_channels=3, num_classes=10)
        metrics = evaluate_classifier(model, DataLoader(val_sub, batch_size=32), torch.device("cpu"), num_classes=10)
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall", "ece", "brier_score", "confusion_matrix"]:
            self.assertIn(key, metrics)
        self.assertEqual(len(metrics["confusion_matrix"]), 10)


if __name__ == "__main__":
    unittest.main()
