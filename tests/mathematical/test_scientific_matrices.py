"""Dedicated mathematical test suite for scientific matrix computations (Part 9)."""

import unittest
import numpy as np

from src.visualization.matrices import (
    compute_scientific_matrices,
    cosine_similarity_matrix,
    cross_correlation_matrix,
    instance_similarity_matrix,
    linear_cka,
    pearson_correlation_matrix,
)


class TestScientificMatrices(unittest.TestCase):
    def test_nan_and_inf_detection_raises(self):
        bad_nan = np.array([[1.0, np.nan], [2.0, 3.0]])
        bad_inf = np.array([[1.0, np.inf], [2.0, 3.0]])
        with self.assertRaises(ValueError):
            pearson_correlation_matrix(bad_nan)
        with self.assertRaises(ValueError):
            cosine_similarity_matrix(bad_inf)
        with self.assertRaises(ValueError):
            linear_cka(bad_nan, np.ones((2, 2)))

    def test_constant_features_are_masked_not_zeroed(self):
        # Row 0: [1, 2, 3], Row 1: [2, 4, 6] (corr=1), Row 2: [5, 5, 5] (constant!)
        mat = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [5.0, 5.0, 5.0]])
        corr, valid, meta = pearson_correlation_matrix(mat)
        self.assertAlmostEqual(corr[0, 1], 1.0, places=6)
        self.assertAlmostEqual(corr[0, 0], 1.0, places=6)
        self.assertTrue(np.isnan(corr[2, 2]))
        self.assertTrue(np.isnan(corr[0, 2]))
        self.assertFalse(valid[2, 2])
        self.assertFalse(valid[0, 2])
        self.assertEqual(meta["constant_rows"], [2])
        self.assertEqual(meta["undefined_count"], 5)

    def test_zero_vectors_in_cosine_similarity_are_masked(self):
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        sim, valid, meta = cosine_similarity_matrix(vecs)
        self.assertAlmostEqual(sim[0, 0], 1.0, places=6)
        self.assertAlmostEqual(sim[0, 1], 0.0, places=6)
        self.assertTrue(np.isnan(sim[2, 0]))
        self.assertTrue(np.isnan(sim[2, 2]))
        self.assertFalse(valid[2, 2])
        self.assertEqual(meta["zero_vectors"], [2])

    def test_linear_cka_matches_hsic_and_invariances(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(30, 8))
        Y = rng.normal(size=(30, 12))
        # Independent Gram-matrix formulation: tr(K_c L_c) / sqrt(tr(K_c^2) tr(L_c^2))
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        expected = np.sum(Kx * Ky) / np.sqrt(np.sum(Kx * Kx) * np.sum(Ky * Ky))
        self.assertAlmostEqual(linear_cka(X, Y), float(expected), places=6)
        self.assertAlmostEqual(linear_cka(X, 3.5 * X), 1.0, places=6)
        Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        self.assertAlmostEqual(linear_cka(X, X @ Q), 1.0, places=6)
        # Constant matrix -> NaN (undefined)
        self.assertTrue(np.isnan(linear_cka(np.ones((10, 4)), rng.normal(size=(10, 4)))))

    def test_cross_correlation_and_instance_similarity_distinction(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        Y = np.array([[2.0, 0.0], [0.0, -3.0], [-2.0, 0.0], [0.0, 3.0]])
        cc, valid_cc, _ = cross_correlation_matrix(X, Y)
        self.assertAlmostEqual(cc[0, 0], 1.0, places=6)
        self.assertAlmostEqual(cc[1, 1], -1.0, places=6)
        self.assertTrue(np.all(valid_cc))

        isim, valid_isim, _ = instance_similarity_matrix(X)
        self.assertTrue(np.isnan(isim[0, 0]))
        self.assertFalse(valid_isim[0, 0])
        self.assertAlmostEqual(isim[0, 2], -1.0, places=6)

    def test_compute_scientific_matrices_bundle_with_dead_features(self):
        rng = np.random.default_rng(11)
        feats = np.zeros((4, 24, 16), dtype=np.float64)
        feats[:, :, :6] = rng.normal(size=(4, 24, 6)) + 1.5
        bundle = compute_scientific_matrices(feats)
        self.assertIn("matrices", bundle)
        self.assertIn("validity_masks", bundle)
        self.assertIn("metadata", bundle)
        fdim_mask = bundle["validity_masks"]["feature_dimension_correlation"]
        self.assertTrue(np.all(fdim_mask[:6, :6]))
        self.assertFalse(np.any(fdim_mask[6:, :]))


if __name__ == "__main__":
    unittest.main()
