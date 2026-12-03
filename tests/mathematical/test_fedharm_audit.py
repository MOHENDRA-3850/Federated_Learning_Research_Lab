"""Independent FedHARM (ECCV 2024) validation tests: extraction, aggregation, dual-loss, refinement."""

import unittest
import torch
import torch.nn.functional as F

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fedharm.fedharm import (
    FedHARMClient,
    FedHARMServer,
    align_blocks_to_four,
    extract_grad_topk_descriptor,
)


class TestFedHARMAudit(unittest.TestCase):
    def test_feature_extraction_and_dimension_consistency_across_heterogeneous_models(self):
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 1, 2, 3])
        for m_name in ("ResNetMini", "MobileNetMini", "EfficientNetMini"):
            prof = create_client_profile(m_name, in_channels=3, num_classes=10)
            desc, logits = extract_grad_topk_descriptor(prof.model, x, y)
            self.assertEqual(desc.shape, (4, 1920))
            self.assertEqual(logits.shape, (4, 10))
            self.assertTrue(torch.isfinite(desc).all())

        # align_blocks_to_four handles <4 and >4 blocks cleanly
        b2 = [torch.randn(2, 8, 4, 4), torch.randn(2, 16, 2, 2)]
        b6 = [torch.randn(2, 8, 4, 4) for _ in range(6)]
        self.assertEqual(len(align_blocks_to_four(b2)), 4)
        self.assertEqual(len(align_blocks_to_four(b6)), 4)

    def test_representation_aggregation_and_shape_guard(self):
        srv = FedHARMServer()
        d0 = torch.ones(4, 1920)
        d1 = torch.ones(4, 1920) * 3.0
        agg = srv.aggregate_descriptors([d0, d1])
        self.assertTrue(torch.allclose(agg, torch.ones(4, 1920) * 2.0))

        with self.assertRaises(ValueError):
            srv.aggregate_descriptors([d0, torch.ones(4, 512)])

    def test_cosine_similarity_dual_loss_and_iterative_refinement(self):
        train_sub, _, _ = load_synthetic_splits(num_train_pool=180, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=3, partition="dirichlet", seed=42)

        profiles = [
            create_client_profile("ResNetMini", in_channels=3, num_classes=10),
            create_client_profile("MobileNetMini", in_channels=3, num_classes=10),
            create_client_profile("EfficientNetMini", in_channels=3, num_classes=10),
        ]
        # Incompatible state_dicts -> FedHARM must never average parameters
        param_counts = {p.num_params for p in profiles}
        self.assertEqual(len(param_counts), 3)

        clients = [FedHARMClient(i, profiles[i], parts[i], alpha=0.5, lr=0.005) for i in range(3)]
        srv = FedHARMServer()
        x_shared = torch.randn(8, 3, 32, 32)
        y_shared = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])

        losses_r = []
        for _round in range(2):
            for c in clients:
                c.local_train_private(epochs=1)
            descs = [c.extract_shared_descriptors(x_shared, y_shared) for c in clients]
            g_desc = srv.aggregate_descriptors(descs)
            self.assertEqual(g_desc.shape, (8, 1920))
            round_align_losses = [c.align_on_shared(x_shared, y_shared, g_desc) for c in clients]
            losses_r.append(sum(round_align_losses) / len(round_align_losses))

        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses_r))


if __name__ == "__main__":
    unittest.main()
