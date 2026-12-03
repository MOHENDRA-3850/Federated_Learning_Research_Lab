"""Mathematical & 3D volumetric tests for MAPSeg (CVPR 2024) and Part 6 Dataset Catalog."""

import unittest

import torch

from src.datasets.catalog import download_benchmark_dataset, get_catalog_summary
from src.implementation.mapseg.mapseg import (
    FedMAPSegClient,
    FedMAPSegServer,
    MAPSegModel,
    SyntheticVolumetricSegDataset,
    apply_3d_patch_mask,
    dice_score_3d,
    glc_cosine_loss,
    hybrid_ce_dice_loss,
)


class TestMAPSeg3DAndCatalog(unittest.TestCase):
    def test_3d_mae_glc_shapes_losses_and_federated_step(self):
        ds = SyntheticVolumetricSegDataset(num_samples=4, volume_size=32, num_classes=3, seed=42)
        vols = torch.stack([ds[i][0] for i in range(2)], dim=0)  # (2, 1, 32, 32, 32)
        masks = torch.stack([ds[i][1] for i in range(2)], dim=0)  # (2, 32, 32, 32)

        masked, v_mask = apply_3d_patch_mask(vols, patch_size=8, mask_ratio=0.70)
        self.assertEqual(masked.shape, vols.shape)
        self.assertEqual(v_mask.shape, vols.shape)
        # Roughly 70% masked
        ratio = float(v_mask.mean().item())
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 0.9)

        model = MAPSegModel(in_channels=1, base_channels=8, num_classes=3)
        recon = model.forward_mae(masked)
        self.assertEqual(recon.shape, vols.shape)

        logits, chi_loc, chi_glo = model.forward_glc(vols, vols)
        self.assertEqual(logits.shape, (2, 3, 32, 32, 32))
        self.assertEqual(chi_loc.shape, chi_glo.shape)

        seg_loss = hybrid_ce_dice_loss(logits, masks)
        cos_loss = glc_cosine_loss(chi_loc, chi_glo)
        (seg_loss + cos_loss).backward()
        dice = dice_score_3d(logits.detach(), masks, num_classes=3)
        self.assertGreaterEqual(dice, 0.0)
        self.assertLessEqual(dice, 1.0)

        # Federated MAPSeg round
        srv = FedMAPSegServer(MAPSegModel(in_channels=1, base_channels=8, num_classes=3))
        c0 = FedMAPSegClient(0, MAPSegModel(in_channels=1, base_channels=8, num_classes=3))
        c1 = FedMAPSegClient(1, MAPSegModel(in_channels=1, base_channels=8, num_classes=3))
        c0.load_global_teacher(srv.model.state_dict())
        c1.load_global_teacher(srv.model.state_dict())
        p0 = c0.target_adapt_step(vols)
        p1 = c1.target_adapt_step(vols)
        agg = srv.aggregate_teachers([p0, p1])
        self.assertEqual(set(agg.keys()), set(srv.model.state_dict().keys()))

    def test_dataset_catalog_blocks_unconfirmed_downloads(self):
        summary = get_catalog_summary()
        self.assertGreaterEqual(len(summary), 10)
        with self.assertRaises(RuntimeError):
            download_benchmark_dataset("CIFAR10", confirm_download=False)
        with self.assertRaises(PermissionError):
            download_benchmark_dataset("MMWHS_CT_MRI", confirm_download=True)


if __name__ == "__main__":
    unittest.main()
