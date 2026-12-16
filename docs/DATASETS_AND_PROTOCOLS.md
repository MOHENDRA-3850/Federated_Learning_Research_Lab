# Real 2D Dataset Adapters, Splitting & Augmentation Protocols (`src/datasets/`)

This document defines the offline-first dataset infrastructure added in **Task 15** for **MNIST**, **USPS**, **SVHN**, and **CIFAR-10**.

---

## 1. Local Dataset Preparation & Root Configuration

- All real dataset adapters default to `data_root="data"` (configurable via `root=...` on every adapter and `load_real_2d_adapter(...)`).
- Expected local folder layout:
  - `data/MNIST/raw/` (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-*`)
  - `data/USPS/` (`usps.bz2`, `usps.t.bz2`)
  - `data/SVHN/` (`train_32x32.mat`, `test_32x32.mat`)
  - `data/CIFAR10/cifar-10-batches-py/` (`data_batch_1..5`, `test_batch`)
- **Strict Offline-First Policy (`download=False` by default):**
  - Automatic internet downloads are disabled everywhere.
  - Missing local datasets raise an explicit `FileNotFoundError` and **never** silently substitute synthetic data.
  - Calling any adapter with `download=True` without explicit confirmation raises `RuntimeError`.

### Authorized Download (Future Task Only)
When explicitly authorized by the researcher in a future benchmark task:
```python
from src.datasets.catalog import download_benchmark_dataset

download_benchmark_dataset("MNIST", data_root="data", confirm_download=True)
```

---

## 2. Dataset Metadata, Dimensions & Label Mapping Conventions

| Dataset | Native Shape | Classes | Label Mapping Notes | Default Normalization `(mean, std)` | Source / License |
|---|---|---|---|---|---|
| **MNIST** | `(1, 28, 28)` | `10` (`0..9`) | Canonical IDX digits `0..9` | `(0.1307,)`, `(0.3081,)` | `torchvision.datasets.MNIST` / No formal SPDX on official page (commercial unclear) |
| **USPS** | `(1, 16, 16)` | `10` (`0..9`) | Raw libsvm `1..10` converted via `raw - 1`; pixels `[-1, 1]` scaled to `[0, 255]` | `(0.5,)`, `(0.5,)` | `torchvision.datasets.USPS` / Academic non-commercial unverified (no SPDX) |
| **SVHN** | `(3, 32, 32)` | `10` (`0..9`) | Raw `.mat` encodes digit `'0'` as `10`; `convert_svhn_labels()` maps `10 -> 0` | `(0.4377, 0.4438, 0.4728)`, `(0.1980, 0.2010, 0.1970)` | `torchvision.datasets.SVHN` / Non-Commercial Research Only (Stanford UFLDL) |
| **CIFAR10** | `(3, 32, 32)` | `10` (`airplane..truck`) | Official CIFAR-10 integer indices `0..9` | `(0.4914, 0.4822, 0.4465)`, `(0.2470, 0.2435, 0.2616)` | `torchvision.datasets.CIFAR10` / No formal SPDX on official page (citation required; commercial unclear) |

USPS resizing is never applied silently; `USPSAdapter(..., resize_to=(28, 28))` or cross-domain alignment must request bilinear resizing explicitly.

---

## 3. Four-Way Split Methodology & Leakage Prevention

`load_real_four_way_splits(...)` in [`src/datasets/download.py`](../src/datasets/download.py) enforces strict separation across four partitions:
1. **Private Client Training Data (`train`)**
2. **Public / Shared Proxy Data (`proxy`)** — governed per method
3. **Validation Data (`val`)** — hyperparameter selection only
4. **Held-Out Test Data (`test`)** — strictly reserved for final evaluation

**Leakage Guarantees:**
- Deterministic NumPy `default_rng(seed)` permutation.
- Before splitting the training pool, exact image content SHA-256 digests are compared against `test` and deduplicated internally (`dedup_by_content_hash=True`).
- `validate_disjoint_splits(...)` asserts zero index intersection, and `validate_disjoint_image_hashes(...)` asserts zero SHA-256 content-hash intersection across all partitions.
- Class distribution histograms are stored in `data_protocol["class_distributions"]` (`proxy` histogram intentionally omitted when proxy is unlabeled).

---

## 4. Method-Specific Data Protocols & Proxy Resource Safety

| Method | Supervision Group | Proxy Allocation | Augmentation Consumption |
|---|---|---|---|
| **FedAvg** | Group A (Homogeneous Supervised) | `None` (3-way train/val/test) | `weak_transform` / `evaluation_transform` |
| **FCCL** | Group B (Heterogeneous Unlabeled Proxy KD) | `UnlabeledProxyDataset` (`proxy_labels_available=False`) | Weak train; deterministic proxy; deterministic eval |
| **FCCL+** | Group B (Heterogeneous Unlabeled Proxy KD) | `UnlabeledProxyDataset` (`proxy_labels_available=False`) | Weak train; `weak_transform` & `strong_transform` proxy views ($X_0$); deterministic eval |
| **FedHARM** | Group C (Heterogeneous Labeled Shared Subset) | Labeled `Subset` (`proxy_labels_available=True`, ECCV 2024) | Weak train & shared subset; deterministic eval |
| **FedFoA** | Group D (Public-Data-Free FedSSL) | `None` (`public_data_free`) | Retains existing `FedFoAClient._augment` NT-Xent variant (BYOL not silently substituted) |

### Explicit Proxy Normalization Policies (`Real2DExperimentConfig.proxy_normalization_policy`)
External proxies (such as `CIFAR10` used alongside `MNIST` / `USPS` / `SVHN`) **never** inherit domain-0 statistics:
1. **`native_proxy_normalization`** (default): Applies the proxy dataset's own published `normalization_stats` (adapted across channels when `target_channels != native_channels`, logged explicitly in `proxy_normalization`). Best when comparing against standard dataset-specific preprocessing.
2. **`unit_interval_normalization`**: Scales `uint8` pixels cleanly to `[0.0, 1.0]` without mean/std subtraction. Best for cross-domain / RGB-proxy setups where uniform pixel scaling across heterogeneous domains is preferred over dataset-specific moments.
3. **`explicit_shared_normalization`**: Requires valid, finite, matching-channel `explicit_proxy_mean` and strictly positive `explicit_proxy_std` (`> 0`). Use when harmonizing proxy and private inputs under an explicit fixed convention such as `(0.5,)` / `(0.5, 0.5, 0.5)`.

### Proxy Memory Budget & Deterministic Selection (`src/datasets/download.py`)
- `UnlabeledProxyDataset` uses zero-copy index-backed storage when backed by an image adapter (`_raw_image_source` referencing `adapter.raw_images` + int64 `_source_idx_tensor`, `is_index_backed=True`, `storage_mode="index_backed_uint8_view"`), allocating only `8 * N_selected` bytes instead of duplicating the selected `uint8` or `float32` image tensor. Legacy synthetic callers (`SyntheticDomainDataset` without `raw_images`) retain `storage_mode="legacy_float32_tensor_copy"`.
- `select_deterministic_proxy_indices()` uses `np.random.default_rng(proxy_selection_seed).permutation(eligible)` when `eligible > max_proxy_samples` (default pilot ceiling `5000`), avoiding naive `[:k]` head slicing.
- `estimate_proxy_materialization_bytes()` estimates index array storage, working round batch bytes, dual-view / FedHARM batch bytes, transform intermediates, and resident upstream adapter bytes (`full_adapter_dataset_bytes`, `schedule_tensor_bytes=0`, `dataloader_and_worker_bytes=0`) **before** allocation, raising `ValueError` if `estimated_total_mb > max_proxy_memory_mb`.
- **Multi-Domain Cross-Split Isolation Scope:** `_validate_multi_domain_cross_isolation()` verifies pre-transform raw SHA-256 disjointness across ALL `(domain_i, split)` pairs (both internal domain proxies vs sibling domain val/test splits and external proxies vs all domains). This guarantees exact byte-level duplicate isolation only; cross-resolution/recompressed perceptual near-duplicates across domains would require perceptual hashing (`pHash`) outside current raw-byte guarantees.

---

## 5. IID / Non-IID Client Partitioning & Augmentation Guards

- `build_federated_partitions(...)` in [`src/datasets/partitioning.py`](../src/datasets/partitioning.py) partitions `train_sub` into client subsets under `iid`, `dirichlet` (`label_skew`), `quantity_skew`, or `domain_shift`.
- [`src/datasets/augmentations.py`](../src/datasets/augmentations.py) exposes `weak_transform(seed=...)`, `strong_transform(seed=...)`, and strictly deterministic `evaluation_transform(...)`.
- `ensure_eval_transform_only(split_role, transform)` raises `ValueError` if any stochastic transform is attached to `"val"` or `"test"` splits.

---

## 6. Cross-Domain Compatibility (`src/datasets/cross_domain.py`)

Supports non-mutating alignment views for `MNIST <-> USPS` (`1ch 28x28`), `MNIST <-> SVHN` (`3ch 32x32`), while rejecting semantic label-space mismatches (e.g., `MNIST` digits vs `CIFAR10` objects under `strict_class_mapping=True`). Original dataset tensors and metadata are never mutated.

---

## 7. Implementation vs. Empirical Execution Status

| Dataset | Adapter Implemented | Fixture Tests Passed | Real Data Available | Real Experiment Run |
|---|---|---|---|---|
| **MNIST** | Yes (`MNISTAdapter`) | Yes (`tests/unit/test_real_dataset_adapters.py`) | **No** | **No (`NOT RUN`)** |
| **USPS** | Yes (`USPSAdapter`) | Yes (`tests/unit/test_real_dataset_adapters.py`) | **No** | **No (`NOT RUN`)** |
| **SVHN** | Yes (`SVHNAdapter`) | Yes (`tests/unit/test_real_dataset_adapters.py`) | **No** | **No (`NOT RUN`)** |
| **CIFAR10** | Yes (`CIFAR10Adapter`) | Yes (`tests/unit/test_real_dataset_adapters.py`) | **No** | **No (`NOT RUN`)** |

**Limitation Notice:** Passing fixture tests proves only format parsing, shape/label invariants, deduplication, and leakage prevention. Real empirical validation remains blocked until an explicit future task authorizes downloading the datasets and running multi-seed benchmarks.
