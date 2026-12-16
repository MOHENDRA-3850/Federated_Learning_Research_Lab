# Experiments Guide (`FL_Research_Lab`)

## 1. Datasets (`src/datasets/`)
- **Active Synthetic Datasets:**
  - `SyntheticDomainDataset` (`3x32x32`, 10 classes, Gaussian noise `1.0`, signal `0.65`, spatial jitter `+-2px`, `5%` label noise, optional domain shift).
  - `SyntheticVolumetricSegDataset` (`1x32x32x32`, 3 classes) for 3D MAPSeg unit tests.
- **Disjoint Split Protocols (`src/datasets/download.py` & `validation.py`):**
  - Homogeneous `FedAvg`: 3-way split (`train_sub`, `val_sub`, `test_ds`).
  - Heterogeneous Benchmarks & Ablations: 4-way split (`train_sub`, `proxy_sub`, `val_sub`, `test_ds`):
    - *Unlabeled public proxy (`UnlabeledProxyDataset`):* `FCCL`, `FCCL+`.
    - *Labeled shared subset:* `FedHARM` (ECCV 2024 Sec. 3.1 & Alg. 1 shared-label requirement, strictly disjoint from `val_sub` and `test_ds`).
    - *Public-data-free:* `FedFoA` (FedSSL + `train_sub` linear probe), `MAPSeg` (unlabeled 3D target adaptation).
- **Active Real 2D Pilots (Single-Seed Exploratory `seed=42`):**
  - Official `MNIST` (`60,000` train / `10,000` test, staged offline with `confirm_download=True`) executed cleanly across `FedAvg`, `FCCL`, `FCCL+`, and `FedHARM` under strict `train / proxy / val / test` SHA-256 deduplication (`results/real_data_pilot_mnist_v1/`). **`FedFoA` on MNIST remains `NOT RUN`**.
- **Cataloged & Fixture-Tested Benchmark Datasets (`NOT RUN` on Full Real Benchmarks):** `FashionMNIST`, `USPS`, `SVHN`, `CIFAR10`, `CIFAR100`, `Office31`, `OfficeHome`, `MMWHS_CT_MRI` (download gated on `confirm_download=True`). Offline real-2D adapters, 4-way deduplicated split policies, cross-domain alignment, and seeded augmentations for `MNIST`, `USPS`, `SVHN`, and `CIFAR10` are documented in [`docs/DATASETS_AND_PROTOCOLS.md`](DATASETS_AND_PROTOCOLS.md).

## 2. Partition Strategies (`src/datasets/partitioning.py`)
- `iid`: Uniform random split across clients.
- `dirichlet` (`label_skew`): Dirichlet($\alpha$) class-proportion skew (default $\alpha = 0.5$); raises `ValueError` instead of silent fallback unless `allow_fallback=True`.
- `quantity_skew`: Dirichlet($\beta$) sample-count skew across clients.
- `domain_shift`: `DomainShiftedSubset` applying deterministic contrast, bias, and channel permutation (`np.roll`) per client.

## 3. Baselines, Hyperparameters & Evaluation Metrics
- **Prototype / Reliability Config (`configs/prototype_config.json`):** `num_clients=4`, `rounds=5`, `local_epochs=2`, `batch_size=32`, `lr=0.01`, `dirichlet_alpha=0.5`, `seed=42`.
- **Classification Metrics (`src/simulation/evaluation.py`):** Accuracy, Balanced/Macro Accuracy, Macro Precision/Recall/F1, Weighted F1, Per-class metrics, ECE, Brier Score, ROC-AUC (OvR), Confusion Matrix.
- **3D Segmentation Metrics (`src/implementation/mapseg/mapseg.py`):** Mean Dice, Mean IoU, Per-class Dice, HD95, ASSD.
- **Federated Metrics (`src/simulation/simulator.py`, `communication.py`):** Upload/broadcast/total MB, client compute time, server aggregation time, round wall-clock time, client selection history.
- **Statistical Analysis (`src/experiments/reliability/runner.py`):** 5-seed (`42, 123, 456, 789, 2024`) `mean`, sample `std`, and `95% CI`.

## 4. Hardware Environment
- Verified on Windows, Python `3.14.0`, PyTorch `2.9.1+cpu` (CPU-only; automatic CUDA selection via `get_device(prefer_gpu=True)` when a CUDA GPU is present).
