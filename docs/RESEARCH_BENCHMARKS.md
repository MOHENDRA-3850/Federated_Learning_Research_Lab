# Research Benchmarks & Ablation Studies (`FL_Research_Lab`)

- **Git Commit:** `497a0bb`
- **Seeds:** `[42, 123, 456]`
- **Dataset:** `SyntheticDomainDataset` (2D benchmarks) and `SyntheticVolumetricSegDataset` (3D MAPSeg ablation). Real external datasets (`MNIST`, `CIFAR10`, `MMWHS_CT_MRI`) remain `NOT RUN` pending download confirmation.

## 1. Fair Baseline Comparison (Part A)
| Method | Status | Accuracy (Mean ± Std) | 95% CI | Comm (MB) | Runtime (s) | Notes |
|---|---|---:|---:|---:|---:|---|
| FedAvg | `skipped_incompatible` | N/A | N/A | N/A | N/A | FedAvg requires homogeneous state_dict structures and cannot aggregate heterogeneous models. |
| FCCL | `completed` | 11.98% ± 1.88% | ±2.13% | 0.0195 | 5.05 | — |
| FCCL+ | `completed` | 10.31% ± 0.00% | ±0.00% | 0.0801 | 2.64 | — |
| FedHARM | `completed` | 12.71% ± 0.79% | ±0.89% | 3.7500 | 2.94 | — |
| FedFoA | `completed` | 10.10% ± 1.78% | ±2.01% | 0.0560 | 2.41 | — |
| MAPSeg | `skipped_incompatible` | N/A | N/A | N/A | N/A | MAPSeg is a 3D volumetric segmentation UDA method, not compatible with 2D classification benchmarks. |

## 2. Controlled Non-IID Regimes (`FCCL+` — Part C)
| Regime | Partition | Domain Shift | Accuracy (Mean ± Std) | 95% CI |
|---|---|---|---:|---:|
| iid | `iid` | `False` | 12.19% ± 1.65% | ±1.87% |
| label_skew | `dirichlet` | `False` | 10.31% ± 0.00% | ±0.00% |
| quantity_skew | `quantity_skew` | `False` | 11.77% ± 0.48% | ±0.54% |
| domain_shift | `iid` | `True` | 11.35% ± 1.48% | ±1.67% |

## 3. Ablation Studies (Part B)
### FCCL+
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|
| `full_fccl_plus` | `accuracy` | 0.1125 | `ablate_fcclplus_full_fccl_plus_s42_ac892a` |
| `without_fccm` | `accuracy` | 0.125 | `ablate_fcclplus_without_fccm_s42_a39b1f` |
| `without_fisl` | `accuracy` | 0.1125 | `ablate_fcclplus_without_fisl_s42_e22142` |
| `without_fntd` | `accuracy` | 0.1125 | `ablate_fcclplus_without_fntd_s42_bc7894` |
| `without_private_ce` | `accuracy` | 0.1125 | `ablate_fcclplus_without_private_ce_s42_fa8499` |

### FedFoA (Linear Probe)
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|
| `contrastive_only` | `linear_probe_accuracy` | 0.1125 | `ablate_fedfoa_contrastive_only_s42_cdc896` |
| `calibration_only` | `linear_probe_accuracy` | 0.1375 | `ablate_fedfoa_calibration_only_s42_0f2071` |
| `full_fedfoa` | `linear_probe_accuracy` | 0.1125 | `ablate_fedfoa_full_fedfoa_s42_b7d3b7` |
| `lambda_0.1` | `linear_probe_accuracy` | 0.1 | `ablate_fedfoa_lambda_0.1_s42_67c397` |
| `clients_3` | `linear_probe_accuracy` | 0.116667 | `ablate_fedfoa_clients_3_s42_f75903` |

### FedHARM
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|
| `without_alignment` | `accuracy` | 0.1125 | `ablate_fedharm_without_alignment_s42_198334` |
| `without_iterative_refinement` | `accuracy` | 0.1125 | `ablate_fedharm_without_iterative_refinement_s42_dec1f9` |
| `cosine_only` | `accuracy` | 0.1 | `ablate_fedharm_cosine_only_s42_b7e624` |
| `full_fedharm` | `accuracy` | 0.0875 | `ablate_fedharm_full_fedharm_s42_08a252` |

### MAPSeg (3D Dice)
| Variant | Metric | Value | Experiment ID |
|---|---|---:|---|
| `without_mae` | `dice_mean` | 0.035663 | `ablate_mapseg_without_mae_s42_cf711b` |
| `without_mpl` | `dice_mean` | 0.035663 | `ablate_mapseg_without_mpl_s42_feae92` |
| `without_glc` | `dice_mean` | 0.035663 | `ablate_mapseg_without_glc_s42_972d35` |
| `full_mapseg` | `dice_mean` | 0.035663 | `ablate_mapseg_full_mapseg_s42_43ba2e` |
