"""Mathematical & integration tests for FedHARM (ECCV 2024) and FedFoA (TNNLS 2025)."""

import unittest

import torch

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fedfoa.fedfoa import (
    FedFoAClient,
    FedFoAServer,
    feature_calibration_loss,
    optimal_orthogonal_basis_svd,
    qr_factorize_features,
)
from src.implementation.fedharm.fedharm import (
    FedHARMClient,
    FedHARMServer,
    extract_grad_topk_descriptor,
)


class TestFedHARMAndFedFoA(unittest.TestCase):
    def test_fedharm_topk_descriptor_shape_and_heterogeneous_alignment(self):
        p_res = create_client_profile("ResNetMini", in_channels=3, num_classes=10)
        p_eff = create_client_profile("EfficientNetMini", in_channels=3, num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 1, 2, 3])

        d_res, logits_res = extract_grad_topk_descriptor(p_res.model, x, y)
        d_eff, logits_eff = extract_grad_topk_descriptor(p_eff.model, x, y)
        self.assertEqual(d_res.shape, (4, 1920))
        self.assertEqual(d_eff.shape, (4, 1920))
        self.assertEqual(logits_res.shape, (4, 10))
        self.assertEqual(logits_eff.shape, (4, 10))

        train_sub, _, _ = load_synthetic_splits(num_train_pool=160, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="dirichlet", seed=42)
        c0 = FedHARMClient(0, p_res, parts[0])
        c1 = FedHARMClient(1, p_eff, parts[1])
        c0.local_train_private(epochs=1)
        c1.local_train_private(epochs=1)

        srv = FedHARMServer()
        g_desc = srv.aggregate_descriptors([
            c0.extract_shared_descriptors(x, y),
            c1.extract_shared_descriptors(x, y),
        ])
        self.assertEqual(g_desc.shape, (4, 1920))
        loss_align = c0.align_on_shared(x, y, g_desc)
        self.assertGreater(loss_align, 0.0)

    def test_fedfoa_qr_roundtrip_and_lemma1_orthogonality(self):
        # m = 64, n = 16 (m >= n)
        z = torch.randn(64, 16, requires_grad=True)
        q, r = qr_factorize_features(z.detach())
        self.assertEqual(q.shape, (64, 16))
        self.assertEqual(r.shape, (16, 16))
        # Z = Q R round-trip
        self.assertTrue(torch.allclose(z.detach(), q @ r, atol=1e-5))
        # R is upper-triangular
        self.assertTrue(torch.allclose(r, torch.triu(r), atol=1e-6))

        r_hat = torch.triu(torch.randn(16, 16))
        q_star = optimal_orthogonal_basis_svd(z.detach(), r_hat)
        self.assertEqual(q_star.shape, (64, 16))
        # Q*^T Q* = I_16 orthogonality check
        ident = torch.eye(16)
        self.assertTrue(torch.allclose(q_star.T @ q_star, ident, atol=1e-5))

        l_a = feature_calibration_loss(z, r_hat)
        l_a.backward()
        self.assertIsNotNone(z.grad)

        # Heterogeneous FedFoA clients sharing proj_dim=64
        p0 = create_client_profile("ResNetMini", in_channels=3, num_classes=10, feat_dim=64)
        p1 = create_client_profile("MobileNetMini", in_channels=3, num_classes=10, feat_dim=64)
        train_sub, _, _ = load_synthetic_splits(num_train_pool=200, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="iid", seed=42)

        c0 = FedFoAClient(0, p0, parts[0], batch_size=64)
        c1 = FedFoAClient(1, p1, parts[1], batch_size=64)
        out0 = c0.local_ssl_epoch(warmup=True)
        out1 = c1.local_ssl_epoch(warmup=True)

        srv = FedFoAServer(proj_dim=64)
        pool = srv.update_pool([out0["r_bar"], out1["r_bar"]])
        self.assertEqual(len(pool), 2)
        out0_cal = c0.local_ssl_epoch(server_r_pool=pool, warmup=False)
        self.assertGreater(out0_cal["train_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
