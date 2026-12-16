# Known Limitations (`Federated_Learning_Research_Lab`)

This document states the exact, current scientific, algorithmic, computational, and experimental boundaries of `Federated_Learning_Research_Lab` so reviewers and readers never confuse unit-verified mechanisms or single-seed pilots with multi-seed publication claims.

---

## 1. Incomplete & Placeholder Research Components
- **Proposed Algorithm (`src/implementation/proposed/`):** `NOT IMPLEMENTED`. The directory contains only a specification/placeholder note and provides zero runnable classes or benchmark metrics.
- **Partial Paper Fidelity (`FedHARM`, `FedFoA`, `MAPSeg`):** `PARTIALLY IMPLEMENTED` / `UNIT TESTED` with documented deviations:
  - **FedHARM (`src/implementation/fedharm/fedharm.py`):** While Task 26 repaired `FeatureExtractorWrapper.extract_blocks_and_logits` and `extract_grad_topk_descriptor` so all four heterogeneous CNNs (`SimpleCNN`, `ResNetMini`, `MobileNetMini`, `EfficientNetMini`) compute Eq. (1) softmax probability gradients on one connected forward graph, the current runner uses heuristic `align_blocks_to_four` (repeating stage 2 for 2-stage `SimpleCNN`), zero-pads spatial maps smaller than `k`, and runs a `reduced_scale_full_shared_coverage_variant` (`3` rounds, `local_epochs=1`, `align_epochs=1`, `batch_size=32`, constant `Adam lr=0.001`) instead of the ECCV 2024 schedule (`10` rounds, `25` epochs/round, `batch_size=128`, One-Cycle SGD LR `0.01 -> 0.0001`).
  - **FedFoA (`src/implementation/fedfoa/fedfoa.py`):** Uses lightweight noise+flip augmentations with NT-Xent contrastive loss (`tau=0.2`) instead of BYOL momentum encoders, requires `batch_size >= proj_dim` (`drop_last=True`) for reduced QR factorization, and filters `Tr(|R|)` locally on the client rather than server-side per-client filtering.
  - **MAPSeg (`src/implementation/mapseg/mapseg.py`):** Verified mathematically (`glc_cosine_loss` fixed to `[0, 2]`, masked-voxel-only 3D MAE loss fixed in Task 13) only on synthetic `32^3` volumetric phantoms (`SyntheticVolumetricSegDataset`).

## 2. Unexecuted Real-World Benchmarks (`NOT RUN`)
- **Single-Seed Real-Data Boundary (MNIST):** Official MNIST (`60,000` train / `10,000` test) has been executed ONLY for **4 methods** (`FedAvg`, `FCCL`, `FCCL+`, `FedHARM`) at a **single exploratory seed (`seed=42`)**, single-domain (`K = 1`, so cross-domain accuracy `A_Inter` is undefined/`None`), and `3` communication rounds. **No statistical significance is claimed from `n = 1` seed.**
- **FedFoA on MNIST:** **`NOT RUN`**. Real-data MNIST execution for `FedFoA` has not yet been performed; its `5`-seed empirical validation remains on `SyntheticDomainDataset` only.
- **Additional Real 2D Datasets (`USPS`, `SVHN`, `CIFAR-10`):** Offline adapters, SHA-256 deduplication, cross-domain compatibility, proxy normalization policies, and seeded transform pipelines in `src/datasets/` are verified on offline synthetic fixtures (`tests/unit/test_real_dataset_adapters.py`, `test_real_2d_runner.py`, `test_proxy_normalization_and_memory.py`), **not** on downloaded full-scale benchmarks (`MNIST+USPS+SVHN` multi-domain `A_Inter` or `CIFAR-10/100` remain **`NOT RUN`**).
- **Real 3D Clinical Segmentation (`MMWHS_CT_MRI`, 3D Brain MRI):** **`NOT RUN`**. Access is gated by manual licensing (`PermissionError` in `src/datasets/catalog.py`) and GPU memory constraints for `96^3` clinical volumes.

## 3. Supervision & Comparability Boundaries
- Implemented methods belong to distinct supervision regimes and must **not** be compared as equivalent algorithms:
  - **Group A (`FedAvg`):** Homogeneous architecture consensus (`SimpleCNN`), supervised private data, full parameter exchange.
  - **Group B (`FCCL`, `FCCL+`):** Heterogeneous architectures using an **unlabeled** public proxy buffer (`UnlabeledProxyDataset` strips all labels, sub-sampled to `96` unique items on MNIST).
  - **Group C (`FedHARM`):** Heterogeneous architectures using a **labeled** shared public subset (`5,000` labeled samples on MNIST iterated every round per ECCV 2024 Sec. 3.1 & Alg. 1).
  - **Group D (`FedFoA`):** Public-data-free self-supervised learning (`QR`/`SVD` correlation transfer) evaluated via deterministic linear probing.

## 4. Computational & Hardware Constraints
- All verified experiments and test suites ran on **CPU-only PyTorch (`2.9.1+cpu`)** on Windows (`Python 3.14.0`). Long multi-round/multi-seed real-image runs and high-resolution 3D medical volumes are runtime-bound without CUDA hardware.

## 5. Privacy & Security Threat Model
- None of the current implementations enforce $(\epsilon, \delta)$-differential privacy (`DP-SGD`), secure multiparty aggregation, or encrypted gradients/descriptors.
- `FedFoA` relies on an honest-but-curious / trusted server assumption for sorting uploaded $\bar{R}$ matrices ($\bar{R}^\top \bar{R} = Z^\top Z$).
- `FedAvg`, `FCCL`, `FCCL+`, and `FedHARM` transmit raw model parameters, logit matrices, or `1920-D` gradient-weighted top-$k$ activation descriptors without formal privacy guarantees.

## 6. Static Web Showcase Scope
- `web/frontend/` is strictly a **static research showcase** backed by curated precomputed JSONs (`archive_manifest.json` currently exposes verified synthetic experiments and pre-MNIST archives; backend FastAPI, SQLite `experiments.db`, and live remote execution were intentionally retired in Task 4).
