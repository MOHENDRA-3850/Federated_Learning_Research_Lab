"""Independent FedFoA (IEEE TNNLS 2025) mathematical, stability, and accounting tests."""

import unittest
import torch

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fedfoa.fedfoa import (
    FedFoAClient,
    FedFoAServer,
    feature_calibration_loss,
    nt_xent_contrastive_loss,
    optimal_orthogonal_basis_svd,
    qr_factorize_features,
)


class TestFedFoAAudit(unittest.TestCase):
    def test_qr_reconstruction_orthogonality_triangularity_and_rank_deficiency(self):
        # Full-rank (64 x 16)
        z = torch.randn(64, 16)
        q, r = qr_factorize_features(z)
        self.assertEqual(q.shape, (64, 16))
        self.assertEqual(r.shape, (16, 16))
        self.assertTrue(torch.allclose(z, q @ r, atol=1e-5))
        self.assertTrue(torch.allclose(q.T @ q, torch.eye(16), atol=1e-5))
        self.assertTrue(torch.allclose(r, torch.triu(r), atol=1e-6))

        # Rank-deficient input (rank = 4 inside 32 x 16)
        low_rank = torch.randn(32, 4) @ torch.randn(4, 16)
        q_lr, r_lr = qr_factorize_features(low_rank)
        self.assertTrue(torch.isfinite(q_lr).all() and torch.isfinite(r_lr).all())
        self.assertTrue(torch.allclose(low_rank, q_lr @ r_lr, atol=1e-5))
        self.assertTrue(torch.allclose(q_lr.T @ q_lr, torch.eye(16), atol=1e-5))

        # m < n must raise ValueError
        with self.assertRaises(ValueError):
            qr_factorize_features(torch.randn(8, 16))

    def test_svd_optimality_and_calibration_gradient_correctness(self):
        z = torch.randn(40, 12, requires_grad=True)
        r_hat = torch.triu(torch.randn(12, 12))
        q_star = optimal_orthogonal_basis_svd(z.detach(), r_hat)
        self.assertTrue(torch.allclose(q_star.T @ q_star, torch.eye(12), atol=1e-5))

        # Q* must achieve <= Frobenius residual of any random orthogonal Q_rand
        q_rand, _ = torch.linalg.qr(torch.randn(40, 12), mode="reduced")
        err_star = torch.linalg.matrix_norm(z.detach() - q_star @ r_hat, ord="fro")
        err_rand = torch.linalg.matrix_norm(z.detach() - q_rand @ r_hat, ord="fro")
        self.assertLessEqual(float(err_star.item()), float(err_rand.item()) + 1e-5)

        l_a = feature_calibration_loss(z, r_hat)
        l_a.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_trace_selection_independent_losses_lambda_and_comm_accounting(self):
        r_low = torch.eye(8) * 0.5
        r_mid = torch.eye(8) * 2.0
        r_high = torch.eye(8) * 5.0
        srv = FedFoAServer(proj_dim=8)
        sorted_pool = srv.update_pool([r_low, r_high, r_mid])
        traces = [float(torch.trace(r.abs()).item()) for r in sorted_pool]
        self.assertEqual(traces, sorted(traces, reverse=True))

        train_sub, _, _ = load_synthetic_splits(num_train_pool=160, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="iid", seed=42)
        p0 = create_client_profile("SimpleCNN", feat_dim=32)
        p1 = create_client_profile("MobileNetMini", feat_dim=32)
        c0 = FedFoAClient(0, p0, parts[0], batch_size=40, lam=0.05)
        c1 = FedFoAClient(1, p1, parts[1], batch_size=40, lam=0.05)

        w0 = c0.local_ssl_epoch(warmup=True)
        w1 = c1.local_ssl_epoch(warmup=True)
        self.assertEqual(w0["l_a"], 0.0)
        self.assertGreater(w0["l_c"], 0.0)
        self.assertEqual(w0["bytes_uploaded"], 32 * 32 * 4)

        srv_pool = FedFoAServer(proj_dim=32).update_pool([w0["r_bar"], w1["r_bar"]])
        cal0 = c0.local_ssl_epoch(server_r_pool=srv_pool, warmup=False)
        self.assertIn("l_c", cal0)
        self.assertIn("l_a", cal0)
        self.assertAlmostEqual(cal0["train_loss"], cal0["l_c"] + 0.05 * cal0["l_a"], places=5)


if __name__ == "__main__":
    unittest.main()
