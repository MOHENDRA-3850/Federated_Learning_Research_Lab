# Experiments Guide (`FL_Research_Lab`)

## 1. Datasets (`src/datasets/catalog.py`)
- **Active Synthetic Datasets:**
  - `SyntheticDomainDataset` (`3x32x32`, 10 classes, Gaussian noise `1.0`, signal `0.65`, spatial jitter `+-2px`, `5%` label noise, optional domain shift).
  - `SyntheticVolumetricSegDataset` (`1x32x32x32`, 3 classes) for 3D MAPSeg unit tests.
- **Cataloged Benchmark Datasets (Download Gated on Confirmation):** `MNIST`, `FashionMNIST`, `USPS`, `SVHN`, `CIFAR10`, `CIFAR100`, `Office31`, `OfficeHome`, `MMWHS_CT_MRI` — currently `NOT RUN`.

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
