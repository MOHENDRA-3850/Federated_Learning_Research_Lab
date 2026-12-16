"""Comprehensive tests for disjoint 4-way split (train/proxy/val/test) & zero validation contamination."""

import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from src.datasets.download import UnlabeledProxyDataset, load_synthetic_four_way_splits
from src.datasets.validation import validate_disjoint_image_hashes, validate_disjoint_splits
from src.experiments.ablation.runner import run_fccl_plus_ablation, run_fedharm_ablation
from src.experiments.benchmark.runner import _run_single_method_seed
from src.implementation.common.models import build_model
from src.simulation.evaluation import evaluate_classifier


def _image_byte_set(ds) -> set[bytes]:
    out = set()
    for i in range(len(ds)):
        item = ds[i]
        t = item[0] if isinstance(item, tuple) else item
        out.add(t.detach().cpu().contiguous().numpy().tobytes())
    return out


class TestProxyDataIntegrity(unittest.TestCase):
    def test_four_way_split_disjoint_indices_hashes_and_determinism(self):
        tr1, pr1, va1, te1 = load_synthetic_four_way_splits(
            num_train_pool=200, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=42, proxy_labeled=False
        )
        tr2, pr2, va2, te2 = load_synthetic_four_way_splits(
            num_train_pool=200, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=42, proxy_labeled=False
        )

        # Deterministic identical partitions across identical seeds
        self.assertEqual(tr1.indices, tr2.indices)
        self.assertEqual(pr1.source_indices, pr2.source_indices)
        self.assertEqual(va1.indices, va2.indices)
        self.assertTrue(torch.equal(pr1.images, pr2.images))

        # Strictly disjoint index sets and zero pixel-hash intersections
        validate_disjoint_splits(tr1, pr1, va1)
        validate_disjoint_image_hashes(tr1, pr1, va1, te1)

        # Bad ratios must raise ValueError rather than silently falling back
        with self.assertRaises(ValueError):
            load_synthetic_four_way_splits(num_train_pool=100, val_ratio=0.6, proxy_ratio=0.5, seed=42)
        with self.assertRaises(ValueError):
            load_synthetic_four_way_splits(num_train_pool=25, val_ratio=0.5, proxy_ratio=0.4, num_classes=10, seed=42)

    def test_fccl_and_fccl_plus_proxy_exposes_zero_labels(self):
        _, proxy_unlabeled, _, _ = load_synthetic_four_way_splits(
            num_train_pool=120, num_test=30, val_ratio=0.2, proxy_ratio=0.1, seed=7, proxy_labeled=False
        )
        self.assertIsInstance(proxy_unlabeled, UnlabeledProxyDataset)
        self.assertFalse(hasattr(proxy_unlabeled, "labels"))
        self.assertFalse(hasattr(proxy_unlabeled, "targets"))
        self.assertFalse(hasattr(proxy_unlabeled, "subset"))

        # Iterating proxy returns image tensor ONLY (attempting tuple unpack fails)
        sample = proxy_unlabeled[0]
        self.assertIsInstance(sample, torch.Tensor)
        self.assertEqual(sample.shape, (3, 32, 32))
        batch = next(iter(DataLoader(proxy_unlabeled, batch_size=4, shuffle=False)))
        self.assertIsInstance(batch, torch.Tensor)
        self.assertEqual(batch.shape, (4, 3, 32, 32))

    def test_validation_never_reaches_optimizers_and_test_only_final_eval(self):
        # Verify at runtime across FCCL, FCCL+, FedHARM that ZERO validation or test bytes
        # ever enter optimizer-updating collaborative / alignment steps.
        from src.implementation.fccl.fccl import FCCLClient
        from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient
        from src.implementation.fedharm.fedharm import FedHARMClient

        for method in ("FCCL", "FCCL+", "FedHARM"):
            seed = 42
            val_ratio = 0.2
            proxy_ratio = 0.1
            total_pool = int(round((2 * 36) / (1.0 - val_ratio - proxy_ratio)))
            _, _, val_sub, test_ds = load_synthetic_four_way_splits(
                num_train_pool=total_pool, num_test=80, val_ratio=val_ratio, proxy_ratio=proxy_ratio,
                seed=seed, proxy_labeled=(method == "FedHARM"),
            )
            val_bytes = _image_byte_set(val_sub)
            test_bytes = _image_byte_set(test_ds)
            seen_opt_bytes: set[bytes] = set()

            orig_fccl = FCCLClient.collaborative_step
            orig_plus = FCCLPlusClient.collaborative_step
            orig_harm = FedHARMClient.align_on_shared

            def wrap_fccl(self_c, x_pub, z_bar):
                for row in x_pub:
                    seen_opt_bytes.add(row.detach().cpu().contiguous().numpy().tobytes())
                return orig_fccl(self_c, x_pub, z_bar)

            def wrap_plus(self_c, x_pub, z_bar, s_bar):
                for row in x_pub:
                    seen_opt_bytes.add(row.detach().cpu().contiguous().numpy().tobytes())
                return orig_plus(self_c, x_pub, z_bar, s_bar)

            def wrap_harm(self_c, x_shared, y_shared, g_desc):
                for row in x_shared:
                    seen_opt_bytes.add(row.detach().cpu().contiguous().numpy().tobytes())
                return orig_harm(self_c, x_shared, y_shared, g_desc)

            with patch.object(FCCLClient, "collaborative_step", wrap_fccl), \
                 patch.object(FCCLPlusClient, "collaborative_step", wrap_plus), \
                 patch.object(FedHARMClient, "align_on_shared", wrap_harm):
                res = _run_single_method_seed(
                    method=method, seed=seed, partition="dirichlet", use_domain_shift=False,
                    rounds=1, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
                )

            self.assertGreater(len(seen_opt_bytes), 0, f"{method} must inspect proxy batch")
            self.assertEqual(seen_opt_bytes & val_bytes, set(), f"{method} leaked validation samples into optimizer!")
            self.assertEqual(seen_opt_bytes & test_bytes, set(), f"{method} leaked test samples into optimizer!")

            dp = res["data_protocol"]
            self.assertEqual(dp["split_seed"], seed)
            self.assertGreater(dp["sample_counts"]["proxy"], 0)
            if method in ("FCCL", "FCCL+"):
                self.assertEqual(dp["public_proxy_protocol"], "unlabeled_public_proxy")
                self.assertFalse(dp["proxy_labels_available"])
            else:
                self.assertEqual(dp["public_proxy_protocol"], "labeled_shared_subset")
                self.assertTrue(dp["proxy_labels_available"])

    def test_ablation_runners_use_separated_proxy_and_leave_val_untouched(self):
        from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient
        from src.implementation.fedharm.fedharm import FedHARMClient

        _, proxy_fccl, val_fccl, _ = load_synthetic_four_way_splits(
            num_train_pool=120, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=42, proxy_labeled=False
        )
        proxy_fccl_bytes = _image_byte_set(proxy_fccl)
        val_fccl_bytes = _image_byte_set(val_fccl)
        seen_fccl: set[bytes] = set()
        orig_signals = FCCLPlusClient.compute_public_signals

        def spy_signals(self_c, x_pub):
            for row in x_pub:
                seen_fccl.add(row.detach().cpu().contiguous().numpy().tobytes())
            return orig_signals(self_c, x_pub)

        with patch.object(FCCLPlusClient, "compute_public_signals", spy_signals):
            fccl_res = run_fccl_plus_ablation(seed=42, rounds=1)
        self.assertGreater(len(seen_fccl), 0)
        self.assertTrue(seen_fccl.issubset(proxy_fccl_bytes))
        self.assertEqual(seen_fccl & val_fccl_bytes, set())
        self.assertEqual(fccl_res[0]["data_protocol"]["public_proxy_protocol"], "unlabeled_public_proxy")

        _, _, val_harm, _ = load_synthetic_four_way_splits(
            num_train_pool=136, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=42, proxy_labeled=True
        )
        val_harm_bytes = _image_byte_set(val_harm)
        seen_harm: set[bytes] = set()
        orig_harm = FedHARMClient.align_on_shared

        def spy_harm(self_c, x_shared, y_shared, g_desc):
            for row in x_shared:
                seen_harm.add(row.detach().cpu().contiguous().numpy().tobytes())
            return orig_harm(self_c, x_shared, y_shared, g_desc)

        with patch.object(FedHARMClient, "align_on_shared", spy_harm):
            harm_res = run_fedharm_ablation(seed=42, rounds=1)
        self.assertGreater(len(seen_harm), 0)
        self.assertEqual(seen_harm & val_harm_bytes, set())
        self.assertEqual(harm_res[0]["data_protocol"]["public_proxy_protocol"], "labeled_shared_subset")

    def test_validation_eval_does_not_mutate_model_weights_or_gradients(self):
        _, _, val_sub, _ = load_synthetic_four_way_splits(num_train_pool=100, num_test=20, seed=42)
        val_loader = DataLoader(val_sub, batch_size=16, shuffle=False)
        model = build_model("SimpleCNN", in_channels=3, num_classes=10)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        evaluate_classifier(model, val_loader, torch.device("cpu"), num_classes=10)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v))
        for p in model.parameters():
            self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
