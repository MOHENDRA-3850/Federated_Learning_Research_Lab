"""Offline contract tests for 2D real-dataset adapters, 4-way isolation, augmentations, and cross-domain alignment."""

import bz2
import gzip
import pickle
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import DataLoader

from src.datasets.adapters import (
    CIFAR10Adapter,
    MNISTAdapter,
    SVHNAdapter,
    USPSAdapter,
    convert_svhn_labels,
    load_real_2d_adapter,
)
from src.datasets.augmentations import (
    TransformConfig,
    ensure_eval_transform_only,
    evaluation_transform,
    strong_transform,
    weak_transform,
)
from src.datasets.cross_domain import check_cross_domain_compatibility, prepare_cross_domain_pair
from src.datasets.download import UnlabeledProxyDataset, load_real_four_way_splits
from src.datasets.partitioning import build_federated_partitions, compute_class_histogram
from src.datasets.validation import (
    validate_dataset_integrity,
    validate_disjoint_image_hashes,
    validate_disjoint_splits,
    validate_partition_coverage,
)


def _write_mnist_fixture(root: Path, n_train: int = 80, n_test: int = 30, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    raw_dir = root / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for prefix, count in (("train", n_train), ("t10k", n_test)):
        imgs = rng.integers(0, 256, size=(count, 28, 28), dtype=np.uint8)
        lbls = np.arange(count, dtype=np.uint8) % 10
        with gzip.open(raw_dir / f"{prefix}-images-idx3-ubyte.gz", "wb") as f:
            f.write(struct.pack(">IIII", 2051, count, 28, 28))
            f.write(imgs.tobytes())
        with gzip.open(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", "wb") as f:
            f.write(struct.pack(">II", 2049, count))
            f.write(lbls.tobytes())


def _write_usps_fixture(root: Path, n_train: int = 60, n_test: int = 20, seed: int = 17) -> None:
    rng = np.random.default_rng(seed)
    usps_dir = root / "USPS"
    usps_dir.mkdir(parents=True, exist_ok=True)
    for fname, count in (("usps.bz2", n_train), ("usps.t.bz2", n_test)):
        lines = []
        for i in range(count):
            cls_tok = (i % 10) + 1  # raw libsvm 1..10
            feats = rng.uniform(-1.0, 1.0, size=256)
            feat_str = " ".join(f"{j + 1}:{val:.5f}" for j, val in enumerate(feats))
            lines.append(f"{cls_tok} {feat_str}\n")
        with bz2.open(usps_dir / fname, "wb") as f:
            f.write("".join(lines).encode("utf-8"))


def _write_svhn_fixture(root: Path, n_train: int = 60, n_test: int = 20, seed: int = 23) -> None:
    rng = np.random.default_rng(seed)
    svhn_dir = root / "SVHN"
    svhn_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n_train), ("test", n_test)):
        imgs_hwcn = rng.integers(0, 256, size=(32, 32, 3, count), dtype=np.uint8)
        # Explicitly include raw label 10 (digit 0) alongside 1..9
        lbls = ((np.arange(count, dtype=np.uint8) % 10) + 1).reshape(-1, 1)
        sio.savemat(str(svhn_dir / f"{split}_32x32.mat"), {"X": imgs_hwcn, "y": lbls})


def _write_cifar10_fixture(root: Path, n_train_per_batch: int = 16, n_test: int = 20, seed: int = 29) -> None:
    rng = np.random.default_rng(seed)
    c_dir = root / "CIFAR10" / "cifar-10-batches-py"
    c_dir.mkdir(parents=True, exist_ok=True)
    for b_idx in range(1, 6):
        data = rng.integers(0, 256, size=(n_train_per_batch, 3072), dtype=np.uint8)
        lbls = (np.arange(n_train_per_batch) % 10).tolist()
        with open(c_dir / f"data_batch_{b_idx}", "wb") as f:
            pickle.dump({b"data": data, b"labels": lbls}, f)
    test_data = rng.integers(0, 256, size=(n_test, 3072), dtype=np.uint8)
    test_lbls = (np.arange(n_test) % 10).tolist()
    with open(c_dir / "test_batch", "wb") as f:
        pickle.dump({b"data": test_data, b"labels": test_lbls}, f)


class TestRealDatasetAdaptersAndProtocol(unittest.TestCase):
    def test_adapters_shapes_ranges_metadata_and_label_conventions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root)
            _write_usps_fixture(root)
            _write_svhn_fixture(root)
            _write_cifar10_fixture(root)

            mnist = MNISTAdapter(root=root, split="train")
            usps = USPSAdapter(root=root, split="train")
            svhn = SVHNAdapter(root=root, split="train")
            cifar = CIFAR10Adapter(root=root, split="train")

            self.assertEqual(mnist.metadata.channels, 1)
            self.assertEqual(mnist.metadata.image_size, (28, 28))
            self.assertEqual(usps.metadata.channels, 1)
            self.assertEqual(usps.metadata.image_size, (16, 16))
            self.assertEqual(svhn.metadata.channels, 3)
            self.assertEqual(svhn.metadata.image_size, (32, 32))
            self.assertEqual(cifar.metadata.channels, 3)
            self.assertEqual(cifar.metadata.image_size, (32, 32))
            self.assertEqual(cifar.metadata.label_mapping[0], "airplane")
            self.assertTrue(all(ds.metadata.downloaded for ds in (mnist, usps, svhn, cifar)))

            validate_dataset_integrity(mnist, expected_shape=(1, 28, 28), num_classes=10)
            validate_dataset_integrity(usps, expected_shape=(1, 16, 16), num_classes=10)
            validate_dataset_integrity(svhn, expected_shape=(3, 32, 32), num_classes=10)
            validate_dataset_integrity(cifar, expected_shape=(3, 32, 32), num_classes=10)

            for ds in (mnist, usps, svhn, cifar):
                x0, _ = ds[0]
                self.assertEqual(x0.dtype, torch.float32)
                self.assertGreaterEqual(float(x0.min().item()), 0.0)
                self.assertLessEqual(float(x0.max().item()), 1.0)

            # Verify explicit SVHN 10 -> 0 conversion
            raw_svhn = np.array([10, 1, 9, 10])
            self.assertEqual(convert_svhn_labels(raw_svhn).tolist(), [0, 1, 9, 0])
            self.assertEqual(int(svhn.labels[9].item()), 0)

            # Reproducible USPS resize policy only when requested explicitly
            usps_resized = USPSAdapter(root=root, split="train", resize_to=(28, 28))
            self.assertEqual(usps_resized[0][0].shape, (1, 28, 28))
            self.assertEqual(usps_resized.metadata.image_size, (28, 28))
            self.assertEqual(usps_resized.metadata.native_image_size, (16, 16))

    def test_offline_first_blocks_missing_datasets_and_unconfirmed_downloads(self):
        with tempfile.TemporaryDirectory() as empty_root:
            for name in ("MNIST", "USPS", "SVHN", "CIFAR10"):
                with self.assertRaises(FileNotFoundError):
                    load_real_2d_adapter(name, root=empty_root, split="train")
                with self.assertRaises(RuntimeError):
                    load_real_2d_adapter(name, root=empty_root, split="train", download=True)

    def test_four_way_split_isolation_deduplication_and_method_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=100, n_test=25, seed=31)
            tr_adapter = MNISTAdapter(root=root, split="train")
            te_adapter = MNISTAdapter(root=root, split="test")

            # Inject 1 intra-train duplicate and 1 exact train-test overlap sample to verify SHA-256 filtering
            tr_adapter.raw_images[1] = tr_adapter.raw_images[0].clone()
            tr_adapter.raw_images[2] = te_adapter.raw_images[0].clone()

            # FCCL+: unlabeled proxy, deterministic seeded splits
            tr1, pr1, va1, te1, proto1 = load_real_four_way_splits(
                tr_adapter, te_adapter, seed=42, method="FCCL+"
            )
            tr2, pr2, va2, te2, proto2 = load_real_four_way_splits(
                tr_adapter, te_adapter, seed=42, method="FCCL+"
            )
            tr3, _, va3, _, _ = load_real_four_way_splits(
                tr_adapter, te_adapter, seed=123, method="FCCL+"
            )
            self.assertEqual(tr1.indices, tr2.indices)
            self.assertEqual(va1.indices, va2.indices)
            self.assertNotEqual(tr1.indices, tr3.indices)
            self.assertIsInstance(pr1, UnlabeledProxyDataset)
            self.assertIsInstance(pr1[0], torch.Tensor)
            self.assertFalse(proto1["proxy_labels_available"])
            self.assertFalse(proto1["downloaded_automatically"])
            self.assertEqual(proto1["excluded_internal_duplicates"], 1)
            self.assertEqual(proto1["excluded_test_overlap_samples"], 1)
            self.assertIsNone(proto1["class_distributions"]["proxy"])

            validate_disjoint_splits(tr1, pr1, va1)
            validate_disjoint_image_hashes(tr1, pr1, va1, te1)
            self.assertEqual(proto1["sample_counts"], proto2["sample_counts"])

            # Client partitions (IID & Dirichlet) remain disjoint and sum to train size
            for part_mode in ("iid", "dirichlet"):
                clients = build_federated_partitions(tr1, num_clients=3, partition=part_mode, seed=42, min_samples=5)
                validate_partition_coverage(clients, len(tr1))
                hist = compute_class_histogram(clients[0], num_classes=10)
                self.assertEqual(sum(hist), len(clients[0]))

            # FedHARM receives labeled shared subset; FedFoA/FedAvg receive no proxy dataset
            _, pr_harm, _, _, proto_harm = load_real_four_way_splits(
                tr_adapter, te_adapter, seed=42, method="FedHARM"
            )
            self.assertIsInstance(pr_harm[0], tuple)
            self.assertTrue(proto_harm["proxy_labels_available"])
            self.assertIsNotNone(proto_harm["class_distributions"]["proxy"])

            for m_name, exp_proto in (("FedFoA", "public_data_free"), ("FedAvg", "none")):
                _, pr_none, _, _, proto_none = load_real_four_way_splits(
                    tr_adapter, te_adapter, seed=42, method=m_name
                )
                self.assertIsNone(pr_none)
                self.assertEqual(proto_none["public_proxy_protocol"], exp_proto)
                self.assertEqual(proto_none["sample_counts"]["proxy"], 0)

    def test_augmentations_determinism_separation_and_val_test_guard(self):
        cfg = TransformConfig(
            channels=3, image_size=(32, 32), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), allow_horizontal_flip=True
        )
        ev_tf = evaluation_transform(config=cfg)
        w1 = weak_transform(seed=99, config=cfg)
        w2 = weak_transform(seed=99, config=cfg)
        s1 = strong_transform(seed=99, config=cfg)
        s2 = strong_transform(seed=99, config=cfg)

        img_u8 = torch.randint(0, 256, (1, 28, 28), dtype=torch.uint8)
        out_ev_a = ev_tf(img_u8)
        out_ev_b = ev_tf(img_u8)
        self.assertEqual(out_ev_a.shape, (3, 32, 32))
        self.assertEqual(out_ev_a.dtype, torch.float32)
        self.assertTrue(torch.equal(out_ev_a, out_ev_b))

        self.assertTrue(torch.equal(w1(img_u8), w2(img_u8)))
        self.assertTrue(torch.equal(s1(img_u8), s2(img_u8)))
        self.assertFalse(torch.equal(w1(img_u8), s1(img_u8)))

        with self.assertRaises(ValueError):
            ensure_eval_transform_only("val", w1)
        with self.assertRaises(ValueError):
            ensure_eval_transform_only("test", s1)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_cifar10_fixture(root)
            tr_c = CIFAR10Adapter(root=root, split="train")
            te_c = CIFAR10Adapter(root=root, split="test")
            with self.assertRaises(ValueError):
                load_real_four_way_splits(tr_c, te_c, seed=42, method="FCCL+", eval_transform=w1)
            tr_sub, _, val_sub, test_sub, proto = load_real_four_way_splits(
                tr_c, te_c, seed=42, method="FCCL+", train_transform=w1, proxy_transform=s1, eval_transform=ev_tf
            )
            self.assertEqual(proto["transforms"]["train"], "WeakTransform")
            self.assertEqual(proto["transforms"]["proxy"], "StrongTransform")
            self.assertEqual(proto["transforms"]["val_and_test"], "EvaluationTransform")
            self.assertEqual(int(tr_sub[0][1].item()), int(tr_c.labels[tr_sub.indices[0]].item()))
            self.assertTrue(torch.equal(val_sub[0][0], val_sub[0][0]))
            self.assertTrue(torch.equal(test_sub[0][0], test_sub[0][0]))

    def test_cross_domain_compatibility_and_invalid_mapping_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=40, n_test=10)
            _write_usps_fixture(root, n_train=40, n_test=10)
            _write_svhn_fixture(root, n_train=40, n_test=10)
            _write_cifar10_fixture(root, n_train_per_batch=10, n_test=10)

            mnist = MNISTAdapter(root=root, split="train")
            usps = USPSAdapter(root=root, split="train")
            svhn = SVHNAdapter(root=root, split="train")
            cifar = CIFAR10Adapter(root=root, split="train")

            pair_mu = prepare_cross_domain_pair(mnist, usps)
            self.assertEqual(pair_mu["source_view"][0][0].shape, (1, 28, 28))
            self.assertEqual(pair_mu["target_view"][0][0].shape, (1, 28, 28))

            pair_um = prepare_cross_domain_pair(usps, mnist)
            self.assertEqual(pair_um["source_view"][0][0].shape, (1, 28, 28))

            pair_ms = prepare_cross_domain_pair(mnist, svhn)
            self.assertEqual(pair_ms["source_view"][0][0].shape, (3, 32, 32))
            self.assertEqual(pair_ms["target_view"][0][0].shape, (3, 32, 32))

            pair_sm = prepare_cross_domain_pair(svhn, mnist)
            self.assertEqual(pair_sm["target_view"][0][0].shape, (3, 32, 32))

            # Original adapter metadata & native tensor shapes remain untouched
            self.assertEqual(usps.metadata.image_size, (16, 16))
            self.assertEqual(mnist.metadata.channels, 1)
            self.assertEqual(mnist[0][0].shape, (1, 28, 28))

            # Semantically mismatched label maps (digits vs objects) rejected by default
            with self.assertRaises(ValueError):
                check_cross_domain_compatibility(mnist.metadata, cifar.metadata, strict_class_mapping=True)

    def test_partial_cifar10_and_corrupt_usps_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_cifar10_fixture(root)
            (root / "CIFAR10" / "cifar-10-batches-py" / "data_batch_3").unlink()
            with self.assertRaises(FileNotFoundError):
                CIFAR10Adapter(root=root, split="train")

            # Sparse/malformed USPS row rejected explicitly
            usps_dir = root / "USPS"
            usps_dir.mkdir(parents=True, exist_ok=True)
            with bz2.open(usps_dir / "usps.bz2", "wb") as f:
                f.write(b"1 1:0.0 2:0.5\n")
            with self.assertRaises(ValueError):
                USPSAdapter(root=root, split="train")

    def test_external_proxy_collisions_and_client_rng_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mnist_fixture(root, n_train=80, n_test=20, seed=41)
            tr_m = MNISTAdapter(root=root, split="train")
            te_m = MNISTAdapter(root=root, split="test")
            ext_root = root / "ext_proxy"
            _write_mnist_fixture(ext_root, n_train=30, n_test=5, seed=99)
            ext_proxy = MNISTAdapter(root=ext_root, split="train")

            # Inject 1 collision with train and 1 collision with held-out test into external proxy
            ext_proxy.raw_images[0] = tr_m.raw_images[5].clone()
            ext_proxy.raw_images[1] = te_m.raw_images[3].clone()

            cfg = TransformConfig(channels=1, image_size=(28, 28), normalize=False)
            w_train = weak_transform(seed=77, config=cfg)
            tr, pr, va, te, proto = load_real_four_way_splits(
                tr_m, te_m, seed=42, method="FCCL+", external_proxy_adapter=ext_proxy, train_transform=w_train
            )
            self.assertEqual(len(pr), 28)
            self.assertEqual(proto["proxy_source"], "MNIST")
            validate_disjoint_image_hashes(tr, pr, va, te)

            # Client augmentation RNG isolation: advancing client 0 must NOT perturb client 1's RNG stream
            clients_a = build_federated_partitions(tr, num_clients=2, partition="iid", seed=42)
            clients_b = build_federated_partitions(tr, num_clients=2, partition="iid", seed=42)
            c1_ref = [clients_b[1][i][0].clone() for i in range(5)]

            for i in range(12):
                _ = clients_a[0][i % len(clients_a[0])]
            c1_after_c0 = [clients_a[1][i][0].clone() for i in range(5)]
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(c1_ref, c1_after_c0)))

            # Repeated calls yield stochastic diversity while different seeds yield different outputs
            w_seq = weak_transform(seed=55, config=cfg)
            w_diff = weak_transform(seed=56, config=cfg)
            sample = tr_m.raw_images[0]
            v1 = w_seq(sample)
            v2 = w_seq(sample)
            v3 = w_diff(sample)
            self.assertFalse(torch.equal(v1, v2))
            self.assertFalse(torch.equal(v1, v3))


if __name__ == "__main__":
    unittest.main()
