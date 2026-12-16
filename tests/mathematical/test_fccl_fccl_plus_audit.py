"""Independent Part D validation tests for FCCL (CVPR 2022) and FCCL+ (TPAMI 2024)."""

import unittest
import torch
import torch.nn.functional as F

from src.implementation.common.model_registry import create_client_profile
from src.implementation.fccl.fccl import cross_correlation_matrix, fccl_collaborative_loss
from src.implementation.fccl_plus.fccl_plus import (
    FCCLPlusClient,
    FCCLPlusServer,
    compute_instance_similarity,
    fccm_cross_correlation,
    fccm_loss,
    fisl_loss,
    fntd_loss,
)


class TestFCCLFCCLPlusAudit(unittest.TestCase):
    def test_fccm_matches_mt_target_matrix_formulation(self):
        z_i = torch.randn(16, 10, requires_grad=True)
        z_bar = torch.randn(16, 10)
        m_i = fccm_cross_correlation(z_i, z_bar)
        self.assertEqual(m_i.shape, (10, 10))

        # Explicit M_T = 2I - 11^T verification
        c = 10
        mt = 2.0 * torch.eye(c) - torch.ones((c, c))
        diag_mask = torch.eye(c, dtype=torch.bool)
        lam = 0.0051
        expected = torch.sum((m_i[diag_mask] - mt[diag_mask]) ** 2) + lam * torch.sum(
            (m_i[~diag_mask] - mt[~diag_mask]) ** 2
        )
        actual = fccm_loss(m_i, lam=lam)
        self.assertAlmostEqual(float(actual.item()), float(expected.item()), places=5)

        actual.backward()
        self.assertIsNotNone(z_i.grad)
        self.assertTrue(torch.isfinite(z_i.grad).all())

    def test_fccm_shift_and_scale_invariance_and_zero_column_stability(self):
        z_i = torch.randn(12, 6)
        z_bar = torch.randn(12, 6)
        m_base = fccm_cross_correlation(z_i, z_bar)
        # FCCM subtracts batch mean and L2-normalizes columns -> invariant to positive column scaling and constant shift
        m_shifted = fccm_cross_correlation(3.0 * z_i + 5.0, 2.0 * z_bar - 4.0)
        self.assertTrue(torch.allclose(m_base, m_shifted, atol=1e-5))

        # Constant column (zero variance) must remain finite (no NaN/Inf)
        z_const = torch.ones(8, 6)
        m_const = fccm_cross_correlation(z_const, z_const)
        self.assertTrue(torch.isfinite(m_const).all())

    def test_fisl_temperature_scaling_alignment_and_heterogeneous_dims(self):
        # Heterogeneous feature dimensions: 64-D (MobileNetMini) vs 256-D (ResNetMini)
        h_a = torch.randn(10, 64, requires_grad=True)
        h_b = torch.randn(10, 256)
        s_a = compute_instance_similarity(h_a, mu=0.02)
        s_b = compute_instance_similarity(h_b, mu=0.02)
        self.assertEqual(s_a.shape, (10, 9))
        self.assertEqual(s_b.shape, (10, 9))

        # Identical similarity distributions yield zero KL loss
        self.assertAlmostEqual(float(fisl_loss(s_b, s_b).item()), 0.0, places=5)

        # Temperature sensitivity check
        s_hot = compute_instance_similarity(h_a, mu=0.5)
        self.assertLess(float(s_hot.abs().max().item()), float(s_a.abs().max().item()))

        # Gradient flow through FISL
        loss = fisl_loss(s_a, s_b)
        loss.backward()
        self.assertIsNotNone(h_a.grad)
        self.assertTrue(torch.isfinite(h_a.grad).all())

    def test_fntd_non_target_separation_and_gradient_stability(self):
        z_s = torch.randn(8, 10, requires_grad=True)
        z_t = torch.randn(8, 10)
        targets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        l_fntd = fntd_loss(z_s, z_t, targets, tau=3.0)
        self.assertTrue(torch.isfinite(l_fntd))
        l_fntd.backward()
        self.assertIsNotNone(z_s.grad)
        self.assertTrue(torch.isfinite(z_s.grad).all())

        # Large logits numerical stability
        z_large = torch.randn(6, 10, requires_grad=True) * 50.0
        l_large = fntd_loss(z_large, z_t[:6], targets[:6], tau=3.0)
        self.assertTrue(torch.isfinite(l_large))


if __name__ == "__main__":
    unittest.main()
