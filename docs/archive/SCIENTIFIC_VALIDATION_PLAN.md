# Scientific Validation Plan

## 1. Validation Principles
1. **Strict Split Hygiene:** Never select hyperparameters or checkpoints on the final held-out test set. Always use `train -> val -> test`.
2. **Real Domain Shift:** Evaluate both **intra-domain** (client's own domain) and **inter-domain** (cross-client domains) accuracy.
3. **Honest Baselines:** Compare `SOLO`, `FedAvg`, `FedProx`, `FedBN`, `FCCL`, `FCCL+`, `FedHARM`, and `FedFoA` under identical data splits, client counts, and budgets.
4. **Negative Results Retained:** Keep `results/prototype_instrumented_run.json` (`7.5%`) and `docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md` intact as scientific evidence.

## 2. Planned Benchmark Suites (Pending Dataset Download Confirmation)
1. **Digits Domain-Shift Benchmark (for FCCL / FCCL+):**
   - Domains: `MNIST`, `USPS`, `SVHN` (+ `SyntheticDomainDataset` for smoke tests).
   - Heterogeneous models: `SimpleCNN` (128-D), `ResNetMini` (256-D), `MobileNetMini` (64-D), `EfficientNetMini` (96-D).
   - Metrics: Intra-domain accuracy, Inter-domain accuracy, Macro-F1, Communication (MB).
2. **CIFAR-10 / CIFAR-100 Heterogeneous Benchmark (for FedHARM / FedFoA):**
   - Partitions: IID and Dirichlet(`alpha in {0.1, 0.5}`).
   - Metrics: Global/mean client accuracy, linear-probe accuracy (FedFoA), client fairness (std/min accuracy), wall-clock time.
3. **3D Volumetric Segmentation Benchmark (for MAPSeg):**
   - Smoke test: `SyntheticVolumetricSegDataset` (`32^3` volumes).
   - Target benchmark: `MMWHS_CT_MRI` (CT -> MRI cross-modality Dice score).

## 3. Statistical & Ablation Protocol
- Minimum **3 random seeds** (`42, 123, 456`) per benchmark configuration.
- Report `mean ± std` and 95% confidence intervals (`src/visualization/scientific_plots.py`).
- Required ablations:
  - `FCCL+`: `FCCM` only vs `FCCM + FISL` vs `FCCM + FISL + FNTD`.
  - `FedFoA`: `NT-Xent` only vs `NT-Xent + SVD calibration`.
  - `MAPSeg`: `CE+Dice` only vs `+MAE` vs `+GLC`.
