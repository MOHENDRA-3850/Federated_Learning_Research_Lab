"""Mathematical correctness tests for FedAvg aggregation, partial participation, and Linear CKA."""

import unittest

import numpy as np
import torch
import torch.nn as nn

from src.simulation.aggregation import fedavg_aggregate
from src.simulation.server import FedAvgServer
from src.simulation.simulator import compute_scientific_matrices, linear_cka


class TestFedAvgAndCKAMath(unittest.TestCase):
    def test_fedavg_weighted_parameters_and_integer_buffer_policy(self):
        m = nn.Sequential(nn.Linear(2, 1, bias=False), nn.BatchNorm1d(1))
        sd0 = {k: v.clone() for k, v in m.state_dict().items()}
        sd1 = {k: v.clone() for k, v in m.state_dict().items()}
        sd0["0.weight"].fill_(2.0)
        sd1["0.weight"].fill_(6.0)
        sd0["1.num_batches_tracked"].fill_(4)
        sd1["1.num_batches_tracked"].fill_(9)

        agg = fedavg_aggregate([
            {"num_samples": 10, "state_dict": sd0},
            {"num_samples": 30, "state_dict": sd1},
        ])
        # 0.25*2 + 0.75*6 = 5.0; integer buffer takes max(4, 9) = 9
        self.assertAlmostEqual(float(agg["0.weight"].mean().item()), 5.0, places=5)
        self.assertEqual(int(agg["1.num_batches_tracked"].item()), 9)

    def test_heterogeneous_shape_mismatch_raises_value_error(self):
        m0 = nn.Linear(4, 2)
        m1 = nn.Linear(8, 2)
        with self.assertRaises(ValueError):
            fedavg_aggregate([
                {"num_samples": 10, "state_dict": m0.state_dict()},
                {"num_samples": 10, "state_dict": m1.state_dict()},
            ])

    def test_all_clients_failed_raises_runtime_error(self):
        server = FedAvgServer(nn.Linear(4, 2), device=torch.device("cpu"))
        with self.assertRaises(RuntimeError):
            server.aggregate([{"failed": True, "num_samples": 10}])

    def test_linear_cka_invariances_and_no_corrcoef_warnings(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 16))
        # Self-similarity = 1.0
        self.assertAlmostEqual(linear_cka(X, X), 1.0, places=5)
        # Isotropic scaling invariance
        self.assertAlmostEqual(linear_cka(X, 7.5 * X), 1.0, places=5)
        # Orthogonal transform invariance
        Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        self.assertAlmostEqual(linear_cka(X, X @ Q), 1.0, places=5)

        # Dead ReLU (zero-variance columns) must not raise RuntimeWarning and must mask undefined entries as NaN
        feats = np.zeros((4, 20, 32), dtype=np.float32)
        feats[:, :, :5] = rng.normal(size=(4, 20, 5)).astype(np.float32)
        mats = compute_scientific_matrices(feats)
        self.assertEqual(mats["client_linear_cka"].shape, (4, 4))
        self.assertFalse(np.isnan(mats["feature_dimension_correlation"][:5, :5]).any())
        self.assertTrue(np.isnan(mats["feature_dimension_correlation"][5:, :]).all())


if __name__ == "__main__":
    unittest.main()
