# Research Benchmarks & Ablation Studies (`FL_Research_Lab`)

- **Git Commit:** `f299796`
- **Seeds:** `[42, 123, 456, 789, 2024]`
- **Dataset:** `SyntheticDomainDataset` (2D benchmarks) and `SyntheticVolumetricSegDataset` (3D MAPSeg ablation). Real external datasets (`MNIST`, `CIFAR10`, `MMWHS_CT_MRI`) remain `NOT RUN` pending download confirmation.

## 1. Fair Baseline Comparison (Part A)
| Method | Status | Accuracy (Mean ± Std) | 95% CI | Comm (MB) | Runtime (s) | Notes |
|---|---|---:|---:|---:|---:|---|
| FedAvg | `completed` | 38.75% ± 17.30% | ±21.48% | 46.4691 | 8.80 | — |
| FCCL | `completed` | 22.88% ± 3.10% | ±3.85% | 0.0977 | 30.20 | — |
| FCCL+ | `completed` | 22.19% ± 3.24% | ±4.02% | 0.4004 | 25.72 | — |
| FedHARM | `completed` | 28.12% ± 3.26% | ±4.04% | 32.2266 | 36.27 | reduced_scale_full_shared_coverage_variant |
| FedFoA | `completed` | 14.50% ± 4.20% | ±5.22% | 0.3273 | 13.73 | — |

### Protocol Identity & Fidelity (`FedHARM`)
- **Protocol Fidelity:** `reduced_scale_full_shared_coverage_variant` (reduced-scale synthetic variant, NOT a full-scale paper reproduction)
- **Shared Subset Size:** `55` | **Batch Sizes / Round:** `[32, 23]` | **Full-Subset Coverage:** `True`
- **Epochs / Round (Private / Align):** `2` / `2` | **Optimizer:** `Adam` | **LR:** `0.001` (`constant_lr_0.001`)
- **Deviations from ECCV 2024 Paper:** Shared subset size 55 vs paper C=5000; Mini-batch size 32 vs paper 128; Private/alignment epochs per round 2/2 vs paper 25; Fixed Adam lr=0.001 vs paper Adam with One-Cycle LR (0.01 -> 0.0001)

## 2. Controlled Non-IID Regimes (`None (5-seed baseline only)` — Part C)
| Regime | Partition | Domain Shift | Accuracy (Mean ± Std) | 95% CI |
|---|---|---|---:|---:|

## 3. Ablation Studies (Part B)
### FCCL+
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|

### FedFoA (Linear Probe)
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|

### FedHARM
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|

### MAPSeg (3D Dice)
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|
