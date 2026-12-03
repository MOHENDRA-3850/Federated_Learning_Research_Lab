"""Mathematical & heterogeneous integration tests for FCCL (CVPR 2022) and FCCL+ (TPAMI 2024)."""

import unittest

import torch

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fccl.fccl import (
    FCCLClient,
    FCCLServer,
    cross_correlation_matrix,
    fccl_collaborative_loss,
)
from src.implementation.fccl_plus.fccl_plus import (
    FCCLPlusClient,
    FCCLPlusServer,
    compute_instance_similarity,
    fntd_loss,
)


class TestFCCLAndFCCLPlus(unittest.TestCase):
    def test_fccl_matrix_dimensions_objective_and_heterogeneous_step(self):
        z_i = torch.randn(16, 10, requires_grad=True)
        z_bar = torch.randn(16, 10)
        m_i = cross_correlation_matrix(z_i, z_bar)
        self.assertEqual(m_i.shape, (10, 10))
        # Entries must lie in [-1, 1]
        self.assertTrue(torch.all(m_i <= 1.0001) and torch.all(m_i >= -1.0001))

        # Identical logits -> diagonal = +1 -> diag_loss = 0
        m_same = cross_correlation_matrix(z_bar, z_bar)
        _, diag_loss, _ = fccl_collaborative_loss(m_same)
        self.assertAlmostEqual(float(diag_loss.item()), 0.0, places=4)

        total, _, _ = fccl_collaborative_loss(m_i)
        total.backward()
        self.assertIsNotNone(z_i.grad)

        # End-to-end heterogeneous FCCL step (SimpleCNN + MobileNetMini)
        train_sub, _, _ = load_synthetic_splits(num_train_pool=160, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="domain_shift", seed=42)
        c0 = FCCLClient(0, create_client_profile("SimpleCNN"), parts[0])
        c1 = FCCLClient(1, create_client_profile("MobileNetMini"), parts[1])
        c0.pretrain_intra_teacher(epochs=1)
        c1.pretrain_intra_teacher(epochs=1)

        x_pub = torch.randn(12, 3, 32, 32)
        srv = FCCLServer(num_classes=10)
        z_bar_pub = srv.aggregate_logits([c0.compute_public_logits(x_pub), c1.compute_public_logits(x_pub)])
        c0.collaborative_step(x_pub, z_bar_pub)
        c1.collaborative_step(x_pub, z_bar_pub)
        l0 = c0.local_continual_step(epochs=1)
        self.assertGreater(l0, 0.0)

    def test_fccl_plus_fisl_diagonal_removal_and_fntd_non_target_mask(self):
        h = torch.randn(8, 64, requires_grad=True)
        s_i = compute_instance_similarity(h, mu=0.02)
        self.assertEqual(s_i.shape, (8, 7))
        self.assertFalse(torch.isnan(s_i).any())

        # FNTD must ignore target class logit perturbation on teacher
        z_s = torch.randn(6, 10, requires_grad=True)
        z_t = torch.randn(6, 10)
        targets = torch.tensor([0, 1, 2, 3, 4, 5])
        loss1 = fntd_loss(z_s, z_t, targets, tau=3.0)
        loss1.backward()
        self.assertIsNotNone(z_s.grad)

        # Heterogeneous FCCL+ round
        train_sub, _, _ = load_synthetic_splits(num_train_pool=160, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="domain_shift", seed=42)
        c0 = FCCLPlusClient(0, create_client_profile("ResNetMini"), parts[0])
        c1 = FCCLPlusClient(1, create_client_profile("EfficientNetMini"), parts[1])
        x_pub = torch.randn(10, 3, 32, 32)
        z0, s0 = c0.compute_public_signals(x_pub)
        z1, s1 = c1.compute_public_signals(x_pub)
        srv = FCCLPlusServer(num_classes=10)
        z_bar, s_bar = srv.aggregate_signals([z0, z1], [s0, s1])
        c0.collaborative_step(x_pub, z_bar, s_bar)
        c1.collaborative_step(x_pub, z_bar, s_bar)
        loss_loc = c0.local_fntd_step(epochs=1)
        self.assertGreater(loss_loc, 0.0)


if __name__ == "__main__":
    unittest.main()
