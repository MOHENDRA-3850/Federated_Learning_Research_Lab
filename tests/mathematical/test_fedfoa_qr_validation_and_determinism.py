"""Regression tests for FedFoA probe determinism, QR payload validation, calibration math, and FCCL+ hygiene."""

import copy
import unittest

import torch
from torch.utils.data import DataLoader

import src.implementation.fccl_plus.fccl_plus as fccl_plus_module
from src.datasets.download import load_synthetic_splits
from src.experiments.benchmark.runner import _fit_and_eval_linear_probe
from src.implementation.common.knowledge_transfer import validate_qr_payload
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fccl_plus.fccl_plus import FCCLPlusServer
from src.implementation.fedfoa.fedfoa import (
    FedFoAServer,
    feature_calibration_loss,
    optimal_orthogonal_basis_svd,
    qr_factorize_features,
)


class TestFedFoAQRValidationAndDeterminism(unittest.TestCase):
    def test_validate_qr_payload_accepts_valid_and_rank_deficient_qr(self):
        torch.manual_seed(10)
        z_full = torch.randn(40, 12, dtype=torch.float32)
        q_full, r_full = qr_factorize_features(z_full)

        # Valid rank-deficient matrix (rank = 4 < proj_dim = 12) must remain accepted
        z_rank_def = torch.randn(40, 4, dtype=torch.float32) @ torch.randn(4, 12, dtype=torch.float32)
        q_def, r_def = qr_factorize_features(z_rank_def)

        validate_qr_payload(
            [r_full, r_def],
            proj_dim=12,
            q_matrices=[q_full, q_def],
            z_matrices=[z_full, z_rank_def],
        )
        # Double precision tightens tolerance automatically and passes valid float64 QR
        z_f64 = z_full.double()
        q_f64, r_f64 = torch.linalg.qr(z_f64, mode="reduced")
        validate_qr_payload([r_f64], proj_dim=12, q_matrices=[q_f64], z_matrices=[z_f64])

    def test_validate_qr_payload_rejects_non_triu_nan_inf_shape_ortho_and_recon(self):
        torch.manual_seed(21)
        z = torch.randn(32, 8)
        q, r = qr_factorize_features(z)

        # Non-upper-triangular R (significant subdiagonal entry)
        r_non_triu = r.clone()
        r_non_triu[3, 0] = 0.25
        with self.assertRaises(ValueError):
            validate_qr_payload([r_non_triu], proj_dim=8)
        with self.assertRaises(ValueError):
            FedFoAServer(proj_dim=8).update_pool([r_non_triu])

        # NaN and Inf payloads in R
        r_nan = r.clone()
        r_nan[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            validate_qr_payload([r_nan], proj_dim=8)

        r_inf = r.clone()
        r_inf[0, 1] = float("inf")
        with self.assertRaises(ValueError):
            validate_qr_payload([r_inf], proj_dim=8)

        # Shape mismatches, invalid proj_dim, and integer dtype
        with self.assertRaises(ValueError):
            validate_qr_payload([r], proj_dim=0)
        with self.assertRaises(ValueError):
            validate_qr_payload([torch.triu(torch.randn(6, 6))], proj_dim=8)
        with self.assertRaises(ValueError):
            validate_qr_payload([torch.zeros((8, 8), dtype=torch.int64)], proj_dim=8)

        # Non-orthogonal Q rejection
        q_bad = q.clone()
        q_bad[:, 0] = q_bad[:, 0] + 0.5 * q_bad[:, 1]
        with self.assertRaises(ValueError):
            validate_qr_payload([r], proj_dim=8, q_matrices=[q_bad])

        # Reconstruction mismatch (Z != Q @ R) rejection
        z_bad = z.clone()
        z_bad[0, 0] += 0.5
        with self.assertRaises(ValueError):
            validate_qr_payload([r], proj_dim=8, q_matrices=[q], z_matrices=[z_bad])

        # z_matrices without q_matrices rejection
        with self.assertRaises(ValueError):
            validate_qr_payload([r], proj_dim=8, z_matrices=[z])

    def test_calibration_loss_matches_svd_procrustes_frobenius_norm(self):
        torch.manual_seed(33)
        z = torch.randn(48, 16, requires_grad=True)
        r_pool = [qr_factorize_features(torch.randn(48, 16))[1] for _ in range(3)]
        r_hat = torch.stack(r_pool, dim=0).mean(dim=0)

        # Verify r_hat stays upper-triangular after pool averaging
        validate_qr_payload([r_hat], proj_dim=16)

        q_star = optimal_orthogonal_basis_svd(z.detach(), r_hat)
        expected_fro = torch.sqrt(torch.sum((z.detach() - q_star @ r_hat) ** 2))
        actual = feature_calibration_loss(z, r_hat)
        self.assertAlmostEqual(float(actual.item()), float(expected_fro.item()), places=5)

    def test_fedfoa_linear_probe_determinism_under_perturbed_global_rng(self):
        train_sub, val_sub, _ = load_synthetic_splits(num_train_pool=120, num_test=20, val_ratio=0.2, seed=42)
        val_loader = DataLoader(val_sub, batch_size=32, shuffle=False)
        model = create_client_profile("SimpleCNN", feat_dim=32).model.eval()
        device = torch.device("cpu")

        # Run 1 vs Run 2 with identical probe seed even after dirtying global RNG state
        torch.manual_seed(111)
        out1 = _fit_and_eval_linear_probe(copy.deepcopy(model), train_sub, val_loader, None, device, seed=2024)

        # Advance global RNG arbitrarily before Run 2
        _ = torch.randn(500, 500)
        out2 = _fit_and_eval_linear_probe(copy.deepcopy(model), train_sub, val_loader, None, device, seed=2024)

        self.assertEqual(out1["probe_seed"], 2024)
        self.assertEqual(out1["val_accuracy"], out2["val_accuracy"])
        for p1, p2 in zip(out1["probed_model"].head.parameters(), out2["probed_model"].head.parameters()):
            self.assertTrue(torch.equal(p1, p2))

        # Verify DataLoader batch shuffle order reproduces deterministically from seed
        from src.implementation.common.utils import make_generator

        y_order_1 = [y.clone() for _, y in DataLoader(train_sub, batch_size=32, shuffle=True, generator=make_generator(2024))]
        _ = torch.randn(200)
        y_order_2 = [y.clone() for _, y in DataLoader(train_sub, batch_size=32, shuffle=True, generator=make_generator(2024))]
        y_order_diff = [y.clone() for _, y in DataLoader(train_sub, batch_size=32, shuffle=True, generator=make_generator(2025))]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(y_order_1, y_order_2)))
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(y_order_1, y_order_diff)))

        # Different probe seeds produce distinct probe weights
        out3 = _fit_and_eval_linear_probe(copy.deepcopy(model), train_sub, val_loader, None, device, seed=2025)
        w1 = next(iter(out1["probed_model"].head.parameters()))
        w3 = next(iter(out3["probed_model"].head.parameters()))
        self.assertFalse(torch.equal(w1, w3))

    def test_fccl_plus_hygiene_and_fisl_similarity_contract(self):
        self.assertFalse(hasattr(fccl_plus_module, "validate_similarity_payload"))
        srv = FCCLPlusServer(num_classes=10)
        z_bar, s_bar = srv.aggregate_signals(
            [torch.randn(6, 10), torch.randn(6, 10)],
            [torch.randn(6, 5), torch.randn(6, 5)],
        )
        self.assertEqual(z_bar.shape, (6, 10))
        self.assertEqual(s_bar.shape, (6, 5))
        with self.assertRaises(ValueError):
            srv.aggregate_signals([torch.randn(6, 10)], [torch.randn(6, 6)])


if __name__ == "__main__":
    unittest.main()
