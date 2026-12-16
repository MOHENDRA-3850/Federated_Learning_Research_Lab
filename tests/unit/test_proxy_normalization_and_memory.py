"""Task 17.1 Regression Tests: Explicit Proxy Normalization, Memory Safety & Validation."""

from __future__ import annotations

import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.io as sio
import torch

from src.datasets.adapters import CIFAR10Adapter, MNISTAdapter
from src.datasets.augmentations import TransformConfig
from src.datasets.download import (
    UnlabeledProxyDataset,
    estimate_proxy_materialization_bytes,
    load_real_four_way_splits,
    select_deterministic_proxy_indices,
)
from src.experiments.real_2d import (
    Real2DExperimentConfig,
    run_real_2d_experiment,
)
from src.experiments.real_2d.runner import LazyProxyRoundSchedule
from tests.unit.test_real_2d_runner import (
    _write_all_fixtures,
    _write_cifar10_fixture,
    _write_mnist_fixture,
    _write_svhn_fixture,
)


class TestProxyNormalizationAndValidation(unittest.TestCase):
    """Section 4: Configuration and protocol validation tests (fail-before-training)."""

    def test_rejects_missing_and_invalid_proxy_normalization_policy(self) -> None:
        with self.assertRaisesRegex(ValueError, "proxy_normalization_policy"):
            Real2DExperimentConfig(
                dataset_name="MNIST", method="FCCL", proxy_normalization_policy=""
            ).validate()
        with self.assertRaisesRegex(ValueError, "proxy_normalization_policy"):
            Real2DExperimentConfig(
                dataset_name="MNIST", method="FCCL", proxy_normalization_policy="domain0_inherit"
            ).validate()

    def test_rejects_invalid_explicit_normalization_parameters_and_channel_mismatch(self) -> None:
        # Missing mean/std
        with self.assertRaisesRegex(ValueError, "requires both explicit_proxy_mean and explicit_proxy_std"):
            Real2DExperimentConfig(
                dataset_name="SVHN", method="FCCL+", proxy_normalization_policy="explicit_shared_normalization"
            ).validate()
        # Zero std
        with self.assertRaisesRegex(ValueError, "Invalid std value"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FCCL+",
                proxy_normalization_policy="explicit_shared_normalization",
                explicit_proxy_mean=(0.5,),
                explicit_proxy_std=(0.0,),
            ).validate()
        # NaN mean
        with self.assertRaisesRegex(ValueError, "Non-finite value"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FCCL+",
                proxy_normalization_policy="explicit_shared_normalization",
                explicit_proxy_mean=(float("nan"),),
                explicit_proxy_std=(0.5,),
            ).validate()
        # Length mismatch vs target_channels
        with self.assertRaisesRegex(ValueError, "target_channels"):
            Real2DExperimentConfig(
                dataset_name="SVHN",
                method="FCCL+",
                target_channels=3,
                proxy_normalization_policy="explicit_shared_normalization",
                explicit_proxy_mean=(0.5,),
                explicit_proxy_std=(0.5,),
            ).validate()
        # Explicit mean/std when policy != explicit_shared_normalization
        with self.assertRaisesRegex(ValueError, "only be provided when"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FCCL",
                proxy_normalization_policy="native_proxy_normalization",
                explicit_proxy_mean=(0.5,),
                explicit_proxy_std=(0.5,),
            ).validate()

        # Channel mismatch caught against resolved 3ch runtime geometry
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)
            with self.assertRaisesRegex(ValueError, "Incompatible channels"):
                run_real_2d_experiment(
                    Real2DExperimentConfig(
                        domain_datasets=("MNIST", "USPS", "SVHN"),
                        data_root=str(root),
                        method="FCCL+",
                        num_clients=3,
                        partition="iid",
                        external_proxy_dataset="CIFAR10",
                        proxy_normalization_policy="explicit_shared_normalization",
                        explicit_proxy_mean=(0.5,),
                        explicit_proxy_std=(0.5,),
                    )
                )

    def test_rejects_invalid_proxy_limits_memory_and_seeds(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_proxy_samples"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL", max_proxy_samples=1).validate()
        with self.assertRaisesRegex(ValueError, "max_proxy_memory_mb"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL", max_proxy_memory_mb=0.0).validate()
        with self.assertRaisesRegex(ValueError, "proxy_selection_seed"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL", proxy_selection_seed=-1).validate()
        with self.assertRaisesRegex(ValueError, "proxy_selection_seed"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL", proxy_selection_seed=True).validate()

    def test_enforces_method_specific_proxy_contracts(self) -> None:
        with self.assertRaisesRegex(ValueError, "proxy-free"):
            Real2DExperimentConfig(
                dataset_name="MNIST", method="FedAvg", external_proxy_dataset="CIFAR10"
            ).validate()
        with self.assertRaisesRegex(ValueError, "proxy-free"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FedFoA",
                proxy_normalization_policy="explicit_shared_normalization",
                explicit_proxy_mean=(0.5,),
                explicit_proxy_std=(0.5,),
            ).validate()
        with self.assertRaisesRegex(ValueError, "requires either external_proxy_dataset or proxy_ratio > 0.0"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL", proxy_ratio=0.0).validate()
        with self.assertRaisesRegex(ValueError, "requires either external_proxy_dataset or proxy_ratio > 0.0"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FCCL+", proxy_ratio=0.0).validate()
        with self.assertRaisesRegex(ValueError, "labeled shared subset"):
            Real2DExperimentConfig(
                dataset_name="MNIST", method="FedHARM", external_proxy_dataset="CIFAR10"
            ).validate()
        with self.assertRaisesRegex(ValueError, "requires labeled shared subset proxy_ratio > 0.0"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FedHARM", proxy_ratio=0.0).validate()


class TestProxyMemoryAndNormalizationExecution(unittest.TestCase):
    """Section 5: Offline fixture tests for memory safety, normalization isolation, and reproducibility."""

    def test_unlabeled_proxy_avoids_duplicate_float32_and_uint8_buffers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=60, n_test=20)
            _write_cifar10_fixture(root, n_train_per_batch=10, n_test=10)
            m_tr = MNISTAdapter(root=root, split="train")
            m_te = MNISTAdapter(root=root, split="test")
            c_tr = CIFAR10Adapter(root=root, split="train")
            before_raw = c_tr.raw_images.clone()

            _tr, proxy, _va, _te, proto = load_real_four_way_splits(
                m_tr, m_te, seed=42, method="FCCL+", external_proxy_adapter=c_tr,
                max_proxy_samples=20, max_proxy_memory_mb=16.0, proxy_selection_seed=42,
            )
            self.assertIsInstance(proxy, UnlabeledProxyDataset)
            assert isinstance(proxy, UnlabeledProxyDataset)
            # Zero-copy index-backed view: no duplicate float32 or uint8 image tensor copy
            self.assertTrue(proxy.is_index_backed)
            self.assertEqual(proxy.storage_mode, "index_backed_uint8_view")
            self.assertIsNotNone(proxy._raw_image_source)
            assert proxy._raw_image_source is not None
            self.assertEqual(proxy._raw_image_source.data_ptr(), c_tr.raw_images.data_ptr())
            self.assertEqual(proxy.allocated_bytes, 20 * 8)
            self.assertEqual(proxy.referenced_source_slice_bytes, 20 * 3 * 32 * 32)
            self.assertFalse(hasattr(proxy, "labels"))
            self.assertFalse(hasattr(proxy, "targets"))
            self.assertFalse(hasattr(proxy, "subset"))
            # Source adapter images unmodified
            self.assertTrue(torch.equal(before_raw, c_tr.raw_images))
            audit = proto["proxy_resource_audit"]
            self.assertEqual(audit["selected_proxy_samples"], 20)
            self.assertEqual(audit["proxy_selection_seed"], 42)
            self.assertTrue(audit["selection_applied"])
            self.assertEqual(audit["allocated_proxy_bytes"], 20 * 8)
            self.assertEqual(audit["index_array_bytes"], 20 * 8 * 2)
            self.assertEqual(audit["referenced_source_slice_bytes"], 20 * 3 * 32 * 32)
            self.assertEqual(audit["schedule_tensor_bytes"], 0)
            self.assertEqual(audit["dataloader_and_worker_bytes"], 0)

            # Dropping adapter wrapper still keeps underlying raw image storage alive cleanly
            del c_tr
            gc.collect()
            item0 = proxy[0]
            self.assertEqual(tuple(item0.shape), (3, 32, 32))
            self.assertEqual(item0.dtype, torch.float32)

    def test_memory_budget_rejects_before_materialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=80, n_test=20)
            _write_cifar10_fixture(root, n_train_per_batch=20, n_test=10)
            m_tr = MNISTAdapter(root=root, split="train")
            m_te = MNISTAdapter(root=root, split="test")
            c_tr = CIFAR10Adapter(root=root, split="train")

            est = estimate_proxy_materialization_bytes(
                c_tr, selected_count=50, target_channels=3, target_size=(32, 32), batch_size=16, dual_views=True
            )
            # Budget set below estimate -> must fail BEFORE UnlabeledProxyDataset.__init__ executes
            with patch.object(UnlabeledProxyDataset, "__init__", side_effect=AssertionError("Should not materialize!")):
                with self.assertRaisesRegex(ValueError, "exceeds configured budget"):
                    load_real_four_way_splits(
                        m_tr,
                        m_te,
                        seed=42,
                        method="FCCL+",
                        external_proxy_adapter=c_tr,
                        max_proxy_samples=50,
                        max_proxy_memory_mb=est["estimated_total_mb"] * 0.5,
                    )

    def test_deterministic_proxy_selection_respects_seed_and_avoids_head_truncation(self) -> None:
        pool = list(range(100))
        sel_a1, meta_a1 = select_deterministic_proxy_indices(pool, max_proxy_samples=20, selection_seed=42)
        sel_a2, _ = select_deterministic_proxy_indices(pool, max_proxy_samples=20, selection_seed=42)
        sel_b, meta_b = select_deterministic_proxy_indices(pool, max_proxy_samples=20, selection_seed=99)

        self.assertEqual(sel_a1, sel_a2)
        self.assertNotEqual(sel_a1, list(range(20)))  # Not naive head truncation [:20]
        self.assertNotEqual(sel_a1, sel_b)
        self.assertEqual(meta_a1["selection_method"], "deterministic_seeded_permutation")
        self.assertEqual(meta_b["proxy_selection_seed"], 99)

    def test_multi_domain_cifar10_proxy_never_inherits_domain0_stats_and_supports_all_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)

            # 1. native_proxy_normalization -> CIFAR-10 uses (0.4914, 0.4822, 0.4465), NOT MNIST (0.1307,...)
            res_native = run_real_2d_experiment(
                Real2DExperimentConfig(
                    domain_datasets=("MNIST", "USPS", "SVHN"),
                    data_root=str(root),
                    method="FCCL+",
                    num_clients=3,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    external_proxy_dataset="CIFAR10",
                    proxy_normalization_policy="native_proxy_normalization",
                    max_proxy_samples=30,
                    max_proxy_memory_mb=16.0,
                    proxy_selection_seed=123,
                    seed=42,
                )
            )
            pn_native = res_native["proxy_normalization"]
            self.assertIsNotNone(pn_native)
            self.assertFalse(pn_native["inherited_from_domain0"])
            self.assertEqual(pn_native["proxy_source_dataset"], "CIFAR10")
            self.assertEqual(pn_native["resolved_mean"], [0.4914, 0.4822, 0.4465])
            self.assertEqual(pn_native["resolved_std"], [0.247, 0.2435, 0.2616])
            self.assertTrue(pn_native["normalize_enabled"])
            audit0 = res_native["data_protocol"][0]["proxy_resource_audit"]
            self.assertEqual(audit0["selected_proxy_samples"], 30)
            self.assertEqual(audit0["proxy_selection_seed"], 123)
            self.assertEqual(audit0["max_proxy_memory_mb"], 16.0)

            # Same-seed reproducibility
            res_native_rep = run_real_2d_experiment(
                Real2DExperimentConfig(
                    domain_datasets=("MNIST", "USPS", "SVHN"),
                    data_root=str(root),
                    method="FCCL+",
                    num_clients=3,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    external_proxy_dataset="CIFAR10",
                    proxy_normalization_policy="native_proxy_normalization",
                    max_proxy_samples=30,
                    max_proxy_memory_mb=16.0,
                    proxy_selection_seed=123,
                    seed=42,
                )
            )
            self.assertEqual(res_native["val_accuracy_curve"], res_native_rep["val_accuracy_curve"])
            self.assertEqual(res_native["proxy_schedule"], res_native_rep["proxy_schedule"])

            # 2. unit_interval_normalization -> normalize_enabled=False, mean/std=None
            res_unit = run_real_2d_experiment(
                Real2DExperimentConfig(
                    domain_datasets=("MNIST", "USPS", "SVHN"),
                    data_root=str(root),
                    method="FCCL",
                    num_clients=3,
                    partition="iid",
                    rounds=1,
                    local_epochs=1,
                    batch_size=12,
                    external_proxy_dataset="CIFAR10",
                    proxy_normalization_policy="unit_interval_normalization",
                    max_proxy_samples=24,
                    seed=42,
                )
            )
            pn_unit = res_unit["proxy_normalization"]
            self.assertEqual(pn_unit["policy"], "unit_interval_normalization")
            self.assertIsNone(pn_unit["resolved_mean"])
            self.assertFalse(pn_unit["normalize_enabled"])

            # 3. explicit_shared_normalization -> exact user mean/std persisted
            res_exp = run_real_2d_experiment(
                Real2DExperimentConfig(
                    domain_datasets=("MNIST", "USPS", "SVHN"),
                    data_root=str(root),
                    method="FCCL+",
                    num_clients=3,
                    partition="iid",
                    rounds=1,
                    local_epochs=1,
                    batch_size=12,
                    external_proxy_dataset="CIFAR10",
                    proxy_normalization_policy="explicit_shared_normalization",
                    explicit_proxy_mean=(0.5, 0.5, 0.5),
                    explicit_proxy_std=(0.25, 0.25, 0.25),
                    max_proxy_samples=24,
                    seed=42,
                )
            )
            pn_exp = res_exp["proxy_normalization"]
            self.assertEqual(pn_exp["policy"], "explicit_shared_normalization")
            self.assertEqual(pn_exp["resolved_mean"], [0.5, 0.5, 0.5])
            self.assertEqual(pn_exp["resolved_std"], [0.25, 0.25, 0.25])

    def test_lazy_proxy_round_schedule_non_retention_and_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=60, n_test=20)
            _write_cifar10_fixture(root, n_train_per_batch=10, n_test=10)
            m_tr = MNISTAdapter(root=root, split="train")
            m_te = MNISTAdapter(root=root, split="test")
            c_tr = CIFAR10Adapter(root=root, split="train")

            _, proxy, _, _, _ = load_real_four_way_splits(
                m_tr, m_te, seed=42, method="FCCL+", external_proxy_adapter=c_tr,
                max_proxy_samples=24, max_proxy_memory_mb=16.0, proxy_selection_seed=42,
            )
            cfg = TransformConfig(channels=3, image_size=(32, 32), mean=None, std=None, normalize=False)
            s1 = LazyProxyRoundSchedule(proxy, batch_size=8, rounds=3, seed=42, proxy_cfg=cfg, dual_views=True)
            s2 = LazyProxyRoundSchedule(proxy, batch_size=8, rounds=3, seed=42, proxy_cfg=cfg, dual_views=True)

            w0_ref = None
            for r in range(3):
                xw1, xs1, e1 = s1.get_round_batches(r)
                xw2, xs2, e2 = s2.get_round_batches(r)
                assert xs1 is not None and xs2 is not None
                self.assertEqual(e1["source_indices"], e2["source_indices"])
                self.assertTrue(torch.equal(xw1, xw2))
                self.assertTrue(torch.equal(xs1, xs2))
                if r == 0:
                    w0_ref = weakref.ref(xw1)
                del xw1, xs1, xw2, xs2
            gc.collect()
            self.assertIsNotNone(w0_ref)
            assert w0_ref is not None
            # Round 0 tensor must NOT be retained inside the schedule after loop iteration
            self.assertIsNone(w0_ref())
            cov = s1.coverage_summary()
            self.assertEqual(cov["lazy_schedule_retained_batches"], 0)
            self.assertEqual(cov["unique_samples_covered"], 24)

    def test_fccl_plus_dual_view_pixel_scaling_and_channel_normalization_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=60, n_test=20)
            _write_cifar10_fixture(root, n_train_per_batch=10, n_test=10)
            m_tr = MNISTAdapter(root=root, split="train")
            m_te = MNISTAdapter(root=root, split="test")
            c_tr = CIFAR10Adapter(root=root, split="train")

            # Unit interval on RGB 3ch
            _, px_rgb, _, _, _ = load_real_four_way_splits(
                m_tr, m_te, seed=7, method="FCCL+", external_proxy_adapter=c_tr,
                max_proxy_samples=16, max_proxy_memory_mb=16.0, proxy_selection_seed=7,
            )
            cfg_unit = TransformConfig(channels=3, image_size=(32, 32), mean=None, std=None, normalize=False)
            sched_u = LazyProxyRoundSchedule(px_rgb, batch_size=4, rounds=1, seed=7, proxy_cfg=cfg_unit, dual_views=True)
            xw_u, xs_u, _ = sched_u.get_round_batches(0)
            assert xs_u is not None
            self.assertGreaterEqual(float(xw_u.min()), 0.0)
            self.assertLessEqual(float(xw_u.max()), 1.0)
            self.assertGreaterEqual(float(xs_u.min()), 0.0)
            self.assertLessEqual(float(xs_u.max()), 1.0)

            # Native grayscale 1ch normalization on internal MNIST proxy
            _, px_gray, _, _, _ = load_real_four_way_splits(
                m_tr, m_te, seed=7, method="FCCL+", proxy_ratio=0.25,
                max_proxy_samples=12, max_proxy_memory_mb=16.0, proxy_selection_seed=7,
            )
            cfg_nat = TransformConfig(channels=1, image_size=(28, 28), mean=(0.1307,), std=(0.3081,), normalize=True)
            sched_n = LazyProxyRoundSchedule(px_gray, batch_size=4, rounds=1, seed=7, proxy_cfg=cfg_nat, dual_views=True)
            xw_n, xs_n, _ = sched_n.get_round_batches(0)
            assert xs_n is not None
            self.assertEqual(tuple(xw_n.shape), (4, 1, 28, 28))
            self.assertEqual(tuple(xs_n.shape), (4, 1, 28, 28))
            # Verify (x - 0.1307) / 0.3081 spans negative and positive values cleanly
            self.assertLess(float(xw_n.min()), 0.0)
            self.assertGreater(float(xw_n.max()), 0.0)

    def test_runner_resource_accounting_and_fccl_protocol_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)
            res_fccl = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="MNIST",
                    data_root=str(root),
                    method="FCCL",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    proxy_ratio=0.2,
                    max_proxy_samples=16,
                    seed=42,
                )
            )
            self.assertEqual(res_fccl["protocol_fidelity"]["paper_reference"], "Huang et al., CVPR 2022 (FCCL)")
            self.assertEqual(res_fccl["proxy_coverage"]["lazy_schedule_retained_batches"], 0)
            ra = res_fccl["resource_accounting"]
            self.assertEqual(ra["retained_schedule_tensor_bytes"], 0)
            self.assertEqual(ra["dataloader_and_worker_bytes"], 0)
            self.assertEqual(ra["gpu_vram_bytes_estimate"], 0)
            self.assertGreater(ra["model_parameters_bytes"], 0)
            self.assertEqual(ra["optimizer_state_estimated_bytes"], 2 * ra["model_parameters_bytes"])
            self.assertGreater(ra["current_round_batch_peak_bytes"], 0)
            self.assertIn("measured", ra["estimation_classification"])
            self.assertIn("estimated", ra["estimation_classification"])

            # Multi-domain FedHARM lazy loader & budget enforcement
            res_harm = run_real_2d_experiment(
                Real2DExperimentConfig(
                    domain_datasets=("MNIST", "USPS"),
                    data_root=str(root),
                    method="FedHARM",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    proxy_ratio=0.2,
                    max_proxy_samples=16,
                    max_proxy_memory_mb=64.0,
                    seed=42,
                )
            )
            self.assertEqual(res_harm["proxy_coverage"]["lazy_schedule_retained_batches"], 0)
            self.assertEqual(res_harm["resource_accounting"]["retained_schedule_tensor_bytes"], 0)
            ra_harm = res_harm["resource_accounting"]
            self.assertEqual(
                ra_harm["proxy_storage_modes"],
                ["index_backed_transformed_subset", "index_backed_transformed_subset"],
            )
            self.assertEqual(ra_harm["optimizer_state_estimated_bytes"], 4 * ra_harm["model_parameters_bytes"])
            # Validate both shared extraction (1) and alignment (align_epochs=1) batches are counted
            n_shared_batches = len(res_harm["protocol_fidelity"]["batch_sizes_per_round"])
            expected_min_shared = n_shared_batches * (1 + 1) * 2  # 2 rounds
            for cid_batches in res_harm["batches_executed_per_client"]:
                self.assertGreater(cid_batches, expected_min_shared)

    def test_multi_domain_internal_and_external_cross_isolation_rejects_collisions(self) -> None:
        from src.datasets.adapters import SVHNAdapter
        from src.experiments.real_2d.runner import _validate_multi_domain_cross_isolation

        # Case A: Two individually clean SVHN domains where internal px_0 collides with te_1 -> rejected!
        with tempfile.TemporaryDirectory() as tmp:
            root_d0 = Path(tmp) / "d0"
            root_d1 = Path(tmp) / "d1"
            _write_svhn_fixture(root_d0, n_train=60, n_test=20, seed=55)
            _write_svhn_fixture(root_d1, n_train=60, n_test=20, seed=77)
            s0_tr = sio.loadmat(str(root_d0 / "SVHN" / "train_32x32.mat"))
            s1_te_path = root_d1 / "SVHN" / "test_32x32.mat"
            s1_te = sio.loadmat(str(s1_te_path))
            # Put ALL d0 train images into d1 test so px_0 inevitably collides with te_1 (while d0 & d1 are each clean alone)
            sio.savemat(str(s1_te_path), {"X": s0_tr["X"][:, :, :, :20], "y": s1_te["y"]})

            pair_0 = (SVHNAdapter(root=root_d0, split="train"), SVHNAdapter(root=root_d0, split="test"))
            pair_1 = (SVHNAdapter(root=root_d1, split="train"), SVHNAdapter(root=root_d1, split="test"))
            with patch(
                "src.experiments.real_2d.runner._load_adapter_pair",
                side_effect=[pair_0, pair_1],
            ):
                with self.assertRaisesRegex(AssertionError, "Image content SHA-256 overlap detected"):
                    run_real_2d_experiment(
                        Real2DExperimentConfig(
                            domain_datasets=("SVHN", "MNIST"),
                            data_root=str(root_d0),
                            method="FCCL+",
                            num_clients=2,
                            partition="iid",
                            rounds=1,
                            local_epochs=1,
                            batch_size=12,
                            proxy_ratio=0.2,
                            max_proxy_samples=20,
                            seed=42,
                        )
                    )

            # Verify reverse cross-direction (px_1 vs te_0 and px_0 vs val_1) via _validate_multi_domain_cross_isolation
            tr0, px0, val0, te0, _ = load_real_four_way_splits(pair_0[0], pair_0[1], seed=42, method="FCCL+", proxy_ratio=0.2)
            tr1, px1, val1, te1, _ = load_real_four_way_splits(pair_1[0], pair_1[1], seed=142, method="FCCL+", proxy_ratio=0.2)
            assert px0 is not None and px1 is not None
            with self.assertRaisesRegex(AssertionError, "Image content SHA-256 overlap detected"):
                _validate_multi_domain_cross_isolation(
                    [
                        {"tr": tr0, "px": px0, "val": val0, "te": te0},
                        {"tr": tr1, "px": px1, "val": val1, "te": te1},
                    ]
                )
            with self.assertRaisesRegex(AssertionError, "Image content SHA-256 overlap detected"):
                _validate_multi_domain_cross_isolation(
                    [
                        {"tr": tr0, "px": px0, "val": val0, "te": te1},
                        {"tr": tr1, "px": px1, "val": val1, "te": te0},
                    ]
                )

        # Case B: External proxy collides with domain-1 test even when dedup_by_content_hash=False
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=60, n_test=20)
            _write_svhn_fixture(root, n_train=60, n_test=20, seed=91)
            _write_cifar10_fixture(root, n_train_per_batch=12, n_test=10, seed=92)
            c_tr = CIFAR10Adapter(root=root, split="train")
            # Copy exact CIFAR-10 external proxy images into SVHN domain test_32x32.mat
            s_test_path = root / "SVHN" / "test_32x32.mat"
            c_imgs_hwcn = np.transpose(c_tr.raw_images[:20].numpy(), (2, 3, 1, 0))
            s_lbls = np.ones((20, 1), dtype=np.uint8)
            sio.savemat(str(s_test_path), {"X": c_imgs_hwcn, "y": s_lbls})

            with self.assertRaisesRegex(AssertionError, "Image content SHA-256 overlap detected"):
                run_real_2d_experiment(
                    Real2DExperimentConfig(
                        domain_datasets=("MNIST", "SVHN"),
                        data_root=str(root),
                        method="FCCL+",
                        num_clients=2,
                        partition="iid",
                        rounds=1,
                        local_epochs=1,
                        batch_size=12,
                        external_proxy_dataset="CIFAR10",
                        max_proxy_samples=60,
                        dedup_by_content_hash=False,
                        seed=42,
                    )
                )


if __name__ == "__main__":
    unittest.main()
