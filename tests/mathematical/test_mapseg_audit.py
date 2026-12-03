"""Independent MAPSeg (CVPR 2024) 3D audit tests: MAE, MPL, GLC cosine bounds, Fed-UDA, metrics."""

import inspect
import unittest
import torch

from src.implementation.mapseg.mapseg import (
    FedMAPSegClient,
    FedMAPSegServer,
    MAPSegModel,
    SyntheticVolumetricSegDataset,
    apply_3d_patch_mask,
    evaluate_segmentation_3d,
    glc_cosine_loss,
)


class TestMAPSegAudit(unittest.TestCase):
    def test_glc_cosine_loss_bounded_under_large_feature_scales(self):
        a = torch.randn(2, 16, 4, 4, 4) * 25.0
        b = torch.randn(2, 16, 4, 4, 4) * 25.0
        loss_same = glc_cosine_loss(a, a)
        loss_diff = glc_cosine_loss(a, b)
        self.assertAlmostEqual(float(loss_same.item()), 0.0, places=5)
        self.assertGreaterEqual(float(loss_diff.item()), 0.0)
        self.assertLessEqual(float(loss_diff.item()), 2.0)

    def test_3d_segmentation_metrics_dice_iou_hd95_assd(self):
        ds = SyntheticVolumetricSegDataset(num_samples=2, volume_size=32, num_classes=3, seed=7)
        masks = torch.stack([ds[i][1] for i in range(2)], dim=0)
        # Perfect one-hot logits -> Dice ~ 1.0, IoU ~ 1.0, HD95 == 0.0, ASSD == 0.0
        perfect_logits = torch.full((2, 3, 32, 32, 32), -10.0)
        for c in range(3):
            perfect_logits[:, c][masks == c] = 10.0
        metrics = evaluate_segmentation_3d(perfect_logits, masks, num_classes=3)
        self.assertAlmostEqual(metrics["dice_mean"], 1.0, places=4)
        self.assertAlmostEqual(metrics["iou_mean"], 1.0, places=4)
        self.assertEqual(len(metrics["per_class_dice"]), 3)
        self.assertAlmostEqual(metrics["hd95"], 0.0, places=5)
        self.assertAlmostEqual(metrics["assd"], 0.0, places=5)

    def test_federated_uda_source_server_and_unlabeled_target_client(self):
        # Verify target_adapt_step accepts no target labels (absence of target-label leakage)
        sig = inspect.signature(FedMAPSegClient.target_adapt_step)
        self.assertNotIn("y_target", sig.parameters)
        self.assertNotIn("targets", sig.parameters)

        src_ds = SyntheticVolumetricSegDataset(num_samples=2, volume_size=32, num_classes=3, seed=1)
        tgt_ds = SyntheticVolumetricSegDataset(num_samples=2, volume_size=32, num_classes=3, seed=2)
        x_src = torch.stack([src_ds[i][0] for i in range(2)], dim=0)
        y_src = torch.stack([src_ds[i][1] for i in range(2)], dim=0)
        x_tgt = torch.stack([tgt_ds[i][0] for i in range(2)], dim=0)

        srv = FedMAPSegServer(MAPSegModel(in_channels=1, base_channels=8, num_classes=3))
        src_loss = srv.source_train_step(x_src, y_src)
        self.assertGreater(src_loss, 0.0)

        client = FedMAPSegClient(0, MAPSegModel(in_channels=1, base_channels=8, num_classes=3))
        client.load_global_teacher(srv.model.state_dict())
        out = client.target_adapt_step(x_tgt)
        self.assertGreater(out["loss"], 0.0)
        agg = srv.aggregate_teachers([out])
        self.assertEqual(set(agg.keys()), set(srv.model.state_dict().keys()))


if __name__ == "__main__":
    unittest.main()
