"""Offline fixture tests for Real-2D Federated Learning & Cross-Domain Experiment Runner (Task 16)."""

from __future__ import annotations

import bz2
import gzip
import pickle
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import t as student_t
import torch

from src.experiments.real_2d import (
    METHOD_SUPERVISION_GROUP,
    Real2DExperimentConfig,
    compute_a_intra_and_a_inter,
    evaluate_cross_domain_matrix,
    get_real_2d_confirmatory_templates,
    run_real_2d_experiment,
    run_real_2d_multi_seed,
)
from src.experiments.real_2d.runner import _deterministic_split_fingerprint
from src.datasets.augmentations import TransformConfig, weak_transform
from src.datasets.download import TransformedSubset
from torch.utils.data import DataLoader, Subset, TensorDataset


def _write_mnist_fixture(root: Path, n_train: int = 120, n_test: int = 30, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    raw_dir = root / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for prefix, count in (("train", n_train), ("t10k", n_test)):
        imgs = rng.integers(0, 256, size=(count, 28, 28), dtype=np.uint8)
        lbls = (np.arange(count, dtype=np.uint8) % 10)
        with gzip.open(raw_dir / f"{prefix}-images-idx3-ubyte.gz", "wb") as f:
            f.write(struct.pack(">IIII", 2051, count, 28, 28))
            f.write(imgs.tobytes())
        with gzip.open(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", "wb") as f:
            f.write(struct.pack(">II", 2049, count))
            f.write(lbls.tobytes())


def _write_usps_fixture(root: Path, n_train: int = 100, n_test: int = 20, seed: int = 17) -> None:
    rng = np.random.default_rng(seed)
    usps_dir = root / "USPS"
    usps_dir.mkdir(parents=True, exist_ok=True)
    for fname, count in (("usps.bz2", n_train), ("usps.t.bz2", n_test)):
        lines = []
        for i in range(count):
            cls_tok = (i % 10) + 1
            feats = rng.uniform(-1.0, 1.0, size=256)
            feat_str = " ".join(f"{j + 1}:{val:.5f}" for j, val in enumerate(feats))
            lines.append(f"{cls_tok} {feat_str}\n")
        with bz2.open(usps_dir / fname, "wb") as f:
            f.write("".join(lines).encode("utf-8"))


def _write_svhn_fixture(root: Path, n_train: int = 100, n_test: int = 20, seed: int = 23) -> None:
    rng = np.random.default_rng(seed)
    svhn_dir = root / "SVHN"
    svhn_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n_train), ("test", n_test)):
        imgs_hwcn = rng.integers(0, 256, size=(32, 32, 3, count), dtype=np.uint8)
        lbls = ((np.arange(count, dtype=np.uint8) % 10) + 1).reshape(-1, 1)
        sio.savemat(str(svhn_dir / f"{split}_32x32.mat"), {"X": imgs_hwcn, "y": lbls})


def _write_cifar10_fixture(root: Path, n_train_per_batch: int = 20, n_test: int = 20, seed: int = 29) -> None:
    rng = np.random.default_rng(seed)
    c_dir = root / "CIFAR10" / "cifar-10-batches-py"
    c_dir.mkdir(parents=True, exist_ok=True)
    for b_idx in range(1, 6):
        data = rng.integers(0, 256, size=(n_train_per_batch, 3072), dtype=np.uint8)
        lbls = (np.arange(n_train_per_batch) % 10).tolist()
        with open(c_dir / f"data_batch_{b_idx}", "wb") as f:
            pickle.dump({"data": data, "labels": lbls}, f)
    t_data = rng.integers(0, 256, size=(n_test, 3072), dtype=np.uint8)
    t_lbls = (np.arange(n_test) % 10).tolist()
    with open(c_dir / "test_batch", "wb") as f:
        pickle.dump({"data": t_data, "labels": t_lbls}, f)


def _write_all_fixtures(root: Path) -> None:
    _write_mnist_fixture(root)
    _write_usps_fixture(root)
    _write_svhn_fixture(root)
    _write_cifar10_fixture(root)


class TestReal2DMetricsAndConfig(unittest.TestCase):
    """Verify exact A_Intra/A_Inter math, config validation, and safety rejections."""

    def test_a_intra_and_a_inter_hand_calculated_3x3(self) -> None:
        matrix = [
            [0.90, 0.60, 0.30],  # intra=0.90, inter=(0.60+0.30)/2 = 0.45
            [0.50, 0.80, 0.40],  # intra=0.80, inter=(0.50+0.40)/2 = 0.45
            [0.20, 0.40, 0.85],  # intra=0.85, inter=(0.20+0.40)/2 = 0.30
        ]
        res = compute_a_intra_and_a_inter(matrix, domain_names=("MNIST", "USPS", "SVHN"))
        self.assertTrue(res["a_inter_defined"])
        self.assertEqual(res["per_domain_a_intra"], [0.9, 0.8, 0.85])
        self.assertEqual(res["per_domain_a_inter"], [0.45, 0.45, 0.3])
        self.assertAlmostEqual(res["a_intra_avg"], (0.9 + 0.8 + 0.85) / 3.0, places=5)
        self.assertAlmostEqual(res["a_inter_avg"], (0.45 + 0.45 + 0.3) / 3.0, places=5)

    def test_a_intra_and_a_inter_single_domain_undefined_none(self) -> None:
        res = compute_a_intra_and_a_inter([[0.82]], domain_names=("MNIST",))
        self.assertFalse(res["a_inter_defined"])
        self.assertEqual(res["per_domain_a_intra"], [0.82])
        self.assertEqual(res["per_domain_a_inter"], [None])
        self.assertIsNone(res["a_inter_avg"])

    def test_evaluate_cross_domain_matrix_nontrivial_multi_client_hand_calculated(self) -> None:
        class _FixedPredictor(torch.nn.Module):
            def __init__(self, target_map: dict[int, int]):
                super().__init__()
                self.target_map = target_map

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                logits = torch.zeros((b, 2), dtype=torch.float32)
                for i in range(b):
                    domain_tag = int(round(float(x[i, 0, 0, 0].item())))
                    pred = self.target_map[domain_tag]
                    logits[i, pred] = 10.0
                return logits

        # Domain 0 test (domain_tag=0): 4 samples with labels [0,0,0,1] -> predict 0 gives 0.75, predict 1 gives 0.25
        d0_loader = DataLoader(
            TensorDataset(torch.zeros((4, 1, 4, 4)), torch.tensor([0, 0, 0, 1])), batch_size=4
        )
        # Domain 1 test (domain_tag=1): 4 samples with labels [1,1,1,0] -> predict 1 gives 0.75, predict 0 gives 0.25
        d1_loader = DataLoader(
            TensorDataset(torch.ones((4, 1, 4, 4)), torch.tensor([1, 1, 1, 0])), batch_size=4
        )
        domain_models = [
            [_FixedPredictor({0: 0, 1: 0}), _FixedPredictor({0: 0, 1: 1})],  # D0: [0.75, 0.25] & [0.75, 0.75] -> mean [0.75, 0.50]
            [_FixedPredictor({0: 1, 1: 1}), _FixedPredictor({0: 0, 1: 0})],  # D1: [0.25, 0.75] & [0.75, 0.25] -> mean [0.50, 0.50]
        ]
        res = evaluate_cross_domain_matrix(
            domain_models=domain_models,
            domain_test_loaders=(d0_loader, d1_loader),
            domain_names=("D0", "D1"),
            device=torch.device("cpu"),
            num_classes=2,
        )
        self.assertEqual(res["accuracy_matrix"], [[0.75, 0.5], [0.5, 0.5]])
        self.assertEqual(res["per_domain_a_intra"], [0.75, 0.5])
        self.assertEqual(res["per_domain_a_inter"], [0.5, 0.5])
        self.assertAlmostEqual(res["a_intra_avg"], 0.625, places=6)
        self.assertAlmostEqual(res["a_inter_avg"], 0.5, places=6)
        self.assertEqual(len(res["per_client_cross_domain"]), 4)

    def test_deterministic_split_fingerprint_ignores_stochastic_rng(self) -> None:
        ds = TensorDataset(torch.arange(10 * 3 * 4 * 4, dtype=torch.float32).view(10, 3, 4, 4), torch.arange(10) % 2)
        sub = Subset(ds, [0, 2, 4, 6])
        tf = weak_transform(seed=123, config=TransformConfig(channels=3, image_size=(4, 4), normalize=False))
        wrapped = TransformedSubset(sub, transform=tf, split_role="train")
        fp1 = _deterministic_split_fingerprint(wrapped)
        _ = tf(torch.zeros((3, 4, 4)))  # mutate stochastic transform RNG state
        fp2 = _deterministic_split_fingerprint(wrapped)
        self.assertEqual(fp1, fp2)

    def test_config_rejects_nonzero_num_workers_and_download_and_hetero_fedavg(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_workers=0"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FedAvg", num_workers=2).validate()
        with self.assertRaisesRegex(ValueError, "download=False"):
            Real2DExperimentConfig(dataset_name="MNIST", method="FedAvg", download=True).validate()
        with self.assertRaisesRegex(ValueError, "Homogeneous FedAvg"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FedAvg",
                num_clients=2,
                client_models=("SimpleCNN", "ResNetMini"),
            ).validate()
        with self.assertRaisesRegex(ValueError, "proxy-free"):
            Real2DExperimentConfig(
                dataset_name="MNIST",
                method="FedFoA",
                external_proxy_dataset="CIFAR10",
            ).validate()

    def test_missing_local_dataset_raises_explicit_error_no_synthetic_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Real2DExperimentConfig(dataset_name="MNIST", data_root=tmp, method="FedAvg")
            with self.assertRaises(FileNotFoundError):
                run_real_2d_experiment(cfg)

    def test_confirmatory_templates_available_without_disk_downloads(self) -> None:
        templates = get_real_2d_confirmatory_templates()
        self.assertIn("multi_domain_digits_fccl_plus", templates)
        self.assertEqual(templates["multi_domain_digits_fccl_plus"]["seeds"], (42, 123, 456, 789, 2024))


class TestReal2DRunnerFixtures(unittest.TestCase):
    """End-to-end offline fixture tests across all 5 methods and domain protocols."""

    def test_same_domain_all_five_methods_on_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)

            # 1. FedAvg on MNIST (homogeneous 1ch)
            fedavg_res = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="MNIST",
                    data_root=str(root),
                    method="FedAvg",
                    num_clients=3,
                    partition="dirichlet",
                    alpha=0.8,
                    rounds=2,
                    local_epochs=1,
                    batch_size=16,
                    seed=42,
                )
            )
            self.assertEqual(fedavg_res["num_workers"], 0)
            self.assertEqual(fedavg_res["test_eval_audit"]["events_per_loader"], [["global_model_eval"]])
            self.assertEqual(fedavg_res["test_eval_audit"]["passes_per_loader"], [1])
            self.assertEqual(fedavg_res["per_client"]["evaluation_split"], "val")

            # 2. FCCL on USPS (unlabeled internal proxy)
            fccl_res = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="USPS",
                    data_root=str(root),
                    method="FCCL",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    seed=42,
                )
            )
            self.assertEqual(fccl_res["supervision_group"], METHOD_SUPERVISION_GROUP["FCCL"])
            self.assertEqual(fccl_res["data_protocol"][0]["public_proxy_protocol"], "unlabeled_public_proxy")
            self.assertFalse(fccl_res["data_protocol"][0]["proxy_labels_available"])
            self.assertGreater(fccl_res["communication"]["algo_total_bytes"], 0)

            # 3. FCCL+ on SVHN with external unlabeled CIFAR10 proxy & dual weak+strong views
            fcclp_res = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="SVHN",
                    data_root=str(root),
                    method="FCCL+",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=16,
                    external_proxy_dataset="CIFAR10",
                    seed=42,
                )
            )
            self.assertTrue(fcclp_res["proxy_coverage"]["dual_weak_strong_views"])
            self.assertEqual(
                fcclp_res["protocol_fidelity"]["status"],
                "real_2d_reduced_scale_weak_to_strong_variation",
            )
            self.assertEqual(len(fcclp_res["proxy_schedule"]), 2)
            self.assertIn("weak_batch_fingerprint", fcclp_res["proxy_schedule"][0])
            self.assertIn("strong_batch_fingerprint", fcclp_res["proxy_schedule"][0])

            # 4. FedHARM on CIFAR10 (explicit reduced_scale_full_shared_coverage_variant)
            harm_res = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="CIFAR10",
                    data_root=str(root),
                    method="FedHARM",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    local_epochs=1,
                    batch_size=12,
                    seed=42,
                )
            )
            self.assertEqual(
                harm_res["protocol_fidelity"]["status"],
                "reduced_scale_full_shared_coverage_variant",
            )
            self.assertTrue(harm_res["data_protocol"][0]["proxy_labels_available"])

            # 5. FedFoA on MNIST (public-data-free + deterministic linear probe)
            foa_res = run_real_2d_experiment(
                Real2DExperimentConfig(
                    dataset_name="MNIST",
                    data_root=str(root),
                    method="FedFoA",
                    num_clients=2,
                    partition="iid",
                    rounds=2,
                    batch_size=16,
                    proj_dim=8,
                    seed=42,
                )
            )
            self.assertEqual(foa_res["communication"]["proxy_provisioning_bytes"], 0)
            self.assertGreater(foa_res["timing"]["ssl_train_time_sec"], 0.0)
            self.assertIsNotNone(foa_res["final_macro_f1"])

    def test_cross_domain_all_four_required_digit_pairs_on_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)
            for src, tgt in (("MNIST", "USPS"), ("USPS", "MNIST"), ("MNIST", "SVHN"), ("SVHN", "MNIST")):
                res = run_real_2d_experiment(
                    Real2DExperimentConfig(
                        source_domain=src,
                        target_domain=tgt,
                        data_root=str(root),
                        method="FCCL+",
                        num_clients=2,
                        partition="iid",
                        rounds=2,
                        local_epochs=1,
                        batch_size=12,
                        external_proxy_dataset="CIFAR10",
                        seed=42,
                    )
                )
                self.assertEqual(res["execution_mode"], "cross_domain_transfer")
                transfer = res["cross_domain_transfer"]
                self.assertEqual(transfer["source_domain"], src)
                self.assertEqual(transfer["target_domain"], tgt)
                self.assertEqual(transfer["evaluation_protocol"], "preprocessing_aligned_zero_target_adaptation_transfer")
                self.assertIsNone(transfer["a_inter_avg"])
                self.assertEqual(res["test_eval_audit"]["passes_per_loader"], [2, 2])

    def test_multi_domain_fccl_and_fccl_plus_produce_a_intra_and_a_inter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_all_fixtures(root)
            for method in ("FCCL", "FCCL+"):
                res = run_real_2d_experiment(
                    Real2DExperimentConfig(
                        domain_datasets=("MNIST", "USPS", "SVHN"),
                        data_root=str(root),
                        method=method,
                        num_clients=3,
                        partition="iid",
                        rounds=2,
                        local_epochs=1,
                        batch_size=12,
                        client_models=("SimpleCNN", "ResNetMini", "MobileNetMini"),
                        external_proxy_dataset="CIFAR10",
                        seed=42,
                    )
                )
                cd = res["cross_domain_metrics"]
                self.assertIsNotNone(cd)
                self.assertEqual(cd["num_domains"], 3)
                self.assertEqual(len(cd["accuracy_matrix"]), 3)
                self.assertTrue(cd["a_inter_defined"])
                self.assertIsNotNone(cd["a_intra_avg"])
                self.assertIsNotNone(cd["a_inter_avg"])
                self.assertEqual(len(cd["per_client_cross_domain"]), 3)
                # Every domain test loader passed once per client (3 clients -> 3 passes per domain)
                self.assertEqual(res["test_eval_audit"]["passes_per_loader"], [3, 3, 3])

    def test_fedfoa_rejects_infeasible_proj_dim_without_fabricating_r(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_usps_fixture(root, n_train=60, n_test=20)
            # 60 train * 0.7 = 42 train samples across 3 clients => ~14 samples/client < proj_dim=32
            cfg = Real2DExperimentConfig(
                dataset_name="USPS",
                data_root=str(root),
                method="FedFoA",
                num_clients=3,
                partition="iid",
                rounds=1,
                batch_size=32,
                proj_dim=32,
                min_client_samples=8,
                seed=42,
            )
            with self.assertRaisesRegex(ValueError, "fewer than minimum required"):
                run_real_2d_experiment(cfg)

    def test_multi_seed_n1_none_and_n3_student_t_ci(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root)
            base_cfg = Real2DExperimentConfig(
                dataset_name="MNIST",
                data_root=str(root),
                method="FedAvg",
                num_clients=2,
                partition="iid",
                rounds=1,
                local_epochs=1,
                batch_size=16,
            )
            n1_res = run_real_2d_multi_seed(base_cfg, seeds=(42,))
            n1_acc = n1_res["statistical_summary"]["test_accuracy"]
            self.assertEqual(n1_acc["n"], 1)
            self.assertEqual(n1_acc["ci_method"], "undefined_n1")
            self.assertIsNone(n1_acc["std"])
            self.assertIsNone(n1_acc["ci95_lower"])
            self.assertIsNone(n1_acc["ci95_upper"])

            n3_res = run_real_2d_multi_seed(base_cfg, seeds=(42, 43, 44))
            n3_acc = n3_res["statistical_summary"]["test_accuracy"]
            self.assertEqual(n3_acc["n"], 3)
            self.assertEqual(n3_acc["df"], 2)
            self.assertEqual(n3_acc["ci_method"], "student_t_95")
            self.assertAlmostEqual(n3_acc["t_crit"], float(student_t.ppf(0.975, df=2)), places=5)

    def test_determinism_identical_seeds_and_target_test_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            r1, r2 = Path(tmp1), Path(tmp2)
            _write_mnist_fixture(r1, seed=11)
            _write_usps_fixture(r1, seed=17)
            _write_mnist_fixture(r2, seed=11)
            # Mutate ONLY target test fixture in r2!
            _write_usps_fixture(r2, seed=999)

            cfg1 = Real2DExperimentConfig(
                source_domain="MNIST", target_domain="USPS", data_root=str(r1),
                method="FedAvg", num_clients=2, partition="iid", rounds=2, local_epochs=1, batch_size=16, seed=77,
            )
            cfg1_repeat = Real2DExperimentConfig(
                source_domain="MNIST", target_domain="USPS", data_root=str(r1),
                method="FedAvg", num_clients=2, partition="iid", rounds=2, local_epochs=1, batch_size=16, seed=77,
            )
            cfg2_diff_target = Real2DExperimentConfig(
                source_domain="MNIST", target_domain="USPS", data_root=str(r2),
                method="FedAvg", num_clients=2, partition="iid", rounds=2, local_epochs=1, batch_size=16, seed=77,
            )
            cfg_diff_seed = Real2DExperimentConfig(
                source_domain="MNIST", target_domain="USPS", data_root=str(r1),
                method="FedAvg", num_clients=2, partition="iid", rounds=2, local_epochs=1, batch_size=16, seed=88,
            )

            res1 = run_real_2d_experiment(cfg1)
            res1_rep = run_real_2d_experiment(cfg1_repeat)
            res2 = run_real_2d_experiment(cfg2_diff_target)
            res_seed = run_real_2d_experiment(cfg_diff_seed)

            self.assertEqual(res1["val_accuracy_curve"], res1_rep["val_accuracy_curve"])
            self.assertEqual(res1["final_test_accuracy"], res1_rep["final_test_accuracy"])
            # Mutating target test must NEVER affect source validation curve or source test accuracy
            self.assertEqual(res1["val_accuracy_curve"], res2["val_accuracy_curve"])
            self.assertEqual(
                res1["cross_domain_transfer"]["source_test_accuracy"],
                res2["cross_domain_transfer"]["source_test_accuracy"],
            )
            # Different seed must yield different source train split fingerprint
            self.assertNotEqual(
                res1["data_protocol"][0]["split_fingerprints"]["source_train"],
                res_seed["data_protocol"][0]["split_fingerprints"]["source_train"],
            )


if __name__ == "__main__":
    unittest.main()
