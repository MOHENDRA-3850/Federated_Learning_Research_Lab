"""Negative tests for invalid inputs across FCCM, FISL, FNTD, FedFoA, FedHARM, and MAPSeg."""

import unittest
import torch

from src.implementation.common.knowledge_transfer import validate_logits_payload, validate_qr_payload
from src.implementation.fccl.fccl import FCCLClient, cross_correlation_matrix
from src.implementation.fccl_plus.fccl_plus import FCCLPlusServer, compute_instance_similarity, fntd_loss
from src.implementation.fedfoa.fedfoa import FedFoAServer, qr_factorize_features
from src.implementation.fedharm.fedharm import FedHARMServer
from src.implementation.mapseg.mapseg import FedMAPSegServer, MAPSegModel


class TestAlgorithmNegativeInputs(unittest.TestCase):
    def test_fccm_and_fisl_reject_invalid_shapes_and_small_batch(self):
        # Mismatched class count or batch size in FCCM
        with self.assertRaises(ValueError):
            cross_correlation_matrix(torch.randn(8, 10), torch.randn(8, 5))
        with self.assertRaises(ValueError):
            cross_correlation_matrix(torch.randn(8, 10), torch.randn(6, 10))

        # FISL requires batch >= 2 to remove diagonal
        with self.assertRaises(ValueError):
            compute_instance_similarity(torch.randn(1, 32), mu=0.02)

        # Logits payload validator rejects wrong class count
        with self.assertRaises(ValueError):
            validate_logits_payload([torch.randn(4, 10), torch.randn(4, 5)], expected_classes=10)

        # FCCL+ server rejects mismatched similarity matrix shape
        srv = FCCLPlusServer(num_classes=10)
        with self.assertRaises(ValueError):
            srv.aggregate_signals([torch.randn(4, 10), torch.randn(4, 10)], [torch.randn(4, 3), torch.randn(4, 9)])

    def test_fntd_rejects_out_of_range_target_indices(self):
        z_s = torch.randn(4, 10)
        z_t = torch.randn(4, 10)
        bad_targets = torch.tensor([0, 1, 2, 99])
        with self.assertRaises((IndexError, RuntimeError)):
            fntd_loss(z_s, z_t, bad_targets, tau=3.0)

    def test_fedfoa_rejects_1d_and_underdetermined_qr_and_bad_pool(self):
        with self.assertRaises(ValueError):
            qr_factorize_features(torch.randn(16))
        with self.assertRaises(ValueError):
            qr_factorize_features(torch.randn(4, 16))
        with self.assertRaises(ValueError):
            validate_qr_payload([torch.randn(8, 8), torch.randn(4, 4)], proj_dim=8)
        with self.assertRaises(ValueError):
            FedFoAServer(proj_dim=8).update_pool([torch.randn(8, 4)])

    def test_fedharm_and_mapseg_servers_reject_empty_or_mismatched_payloads(self):
        with self.assertRaises(ValueError):
            FedHARMServer().aggregate_descriptors([])
        with self.assertRaises(ValueError):
            FedHARMServer().aggregate_descriptors([torch.randn(4, 1920), torch.randn(4, 100)])

        srv = FedMAPSegServer(MAPSegModel(in_channels=1, base_channels=4, num_classes=3))
        with self.assertRaises(ValueError):
            srv.aggregate_teachers([])


if __name__ == "__main__":
    unittest.main()
