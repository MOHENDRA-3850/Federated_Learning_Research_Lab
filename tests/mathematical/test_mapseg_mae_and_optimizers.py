"""Mathematical regression tests for MAPSeg masked-only MAE loss (CVPR 2024 Sec. 3.2)."""

import unittest
from unittest.mock import patch

import torch

from src.experiments.ablation.runner import run_mapseg_ablation
from src.implementation.mapseg.mapseg import (
    MAPSegModel,
    apply_3d_patch_mask,
    masked_mae_loss,
)


class TestMAPSegMaskedMAELoss(unittest.TestCase):
    def test_exact_match_with_manual_masked_mse_and_visible_invariance(self):
        torch.manual_seed(7)
        pred = torch.randn(2, 1, 8, 8, 8, requires_grad=True)
        target = torch.randn(2, 1, 8, 8, 8)
        mask = torch.zeros(2, 1, 8, 8, 8)
        mask[:, :, :4, :4, :4] = 1.0  # exactly 12.5% masked voxels per volume

        loss = masked_mae_loss(pred, target, mask)
        expected = ((pred.detach()[mask == 1] - target[mask == 1]) ** 2).mean()
        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=6)

        # Perturbing ONLY visible voxels (mask == 0) must not alter the loss at all
        pred_vis_perturbed = pred.detach().clone()
        pred_vis_perturbed[mask == 0] += 123.456
        loss_vis_perturbed = masked_mae_loss(pred_vis_perturbed, target, mask)
        self.assertAlmostEqual(float(loss.item()), float(loss_vis_perturbed.item()), places=6)

        # Perturbing masked voxels (mask == 1) MUST change the loss
        pred_masked_perturbed = pred.detach().clone()
        pred_masked_perturbed[mask == 1] += 2.0
        loss_masked_perturbed = masked_mae_loss(pred_masked_perturbed, target, mask)
        self.assertNotAlmostEqual(float(loss.item()), float(loss_masked_perturbed.item()), places=4)

    def test_gradients_are_zero_on_visible_voxels_and_nonzero_on_masked_voxels(self):
        torch.manual_seed(11)
        pred = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
        target = pred.detach() + 0.5  # strictly non-zero residual everywhere
        mask = torch.zeros(1, 1, 8, 8, 8)
        mask[:, :, 2:6, 2:6, 2:6] = 1.0

        loss = masked_mae_loss(pred, target, mask)
        loss.backward()

        self.assertIsNotNone(pred.grad)
        visible_grad = pred.grad[mask == 0]
        masked_grad = pred.grad[mask == 1]
        self.assertTrue(torch.all(visible_grad == 0.0))
        self.assertTrue(torch.all(masked_grad.abs() > 0.0))

    def test_empty_mask_invalid_shapes_and_invalid_values_raise(self):
        pred = torch.randn(2, 1, 8, 8, 8)
        target = torch.randn(2, 1, 8, 8, 8)

        # Empty mask (all visible = 0)
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, torch.zeros(2, 1, 8, 8, 8))

        # Lower-rank mask that could otherwise broadcast silently
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, torch.ones(8, 8, 8))

        # Shape mismatches
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, torch.randn(2, 1, 8, 8, 4), torch.ones(2, 1, 8, 8, 8))
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, torch.ones(1, 1, 8, 8, 8))

        # Multi-channel mask rejection when mask channels != 1 and != pred channels
        pred_mc = torch.randn(2, 3, 8, 8, 8)
        target_mc = torch.randn(2, 3, 8, 8, 8)
        with self.assertRaises(ValueError):
            masked_mae_loss(pred_mc, target_mc, torch.ones(2, 2, 8, 8, 8))
        # Valid single-channel spatial mask expanding cleanly to 3 channels
        loss_mc = masked_mae_loss(pred_mc, target_mc, torch.ones(2, 1, 8, 8, 8))
        self.assertGreater(float(loss_mc.item()), 0.0)

        # Invalid continuous, negative, or NaN mask values
        bad_continuous = torch.full((2, 1, 8, 8, 8), 0.5)
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, bad_continuous)
        bad_negative = torch.full((2, 1, 8, 8, 8), -1.0)
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, bad_negative)
        bad_nan = torch.ones(2, 1, 8, 8, 8)
        bad_nan[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            masked_mae_loss(pred, target, bad_nan)

    def test_mapseg_ablation_uses_masked_mae_loss_and_preserves_contracts(self):
        vols = torch.randn(2, 1, 32, 32, 32)
        masked, voxel_mask = apply_3d_patch_mask(vols, patch_size=8, mask_ratio=0.70)
        self.assertAlmostEqual(float(voxel_mask.mean().item()), 0.70, delta=0.05)
        model = MAPSegModel(in_channels=1, base_channels=8, num_classes=3)
        loss = masked_mae_loss(model.forward_mae(masked), vols, voxel_mask)
        self.assertGreater(float(loss.item()), 0.0)

        with patch(
            "src.experiments.ablation.runner.masked_mae_loss", wraps=masked_mae_loss
        ) as spy_masked_loss:
            records = run_mapseg_ablation(seed=42)
            # 3 variants enable MAE (without_mpl, without_glc, full_mapseg); without_mae skips it
            self.assertEqual(spy_masked_loss.call_count, 3)

        self.assertEqual(len(records), 4)
        for rec in records:
            self.assertIn("dice_mean", rec["metrics"])
            self.assertIn("ablation_config", rec["metrics"])


if __name__ == "__main__":
    unittest.main()
