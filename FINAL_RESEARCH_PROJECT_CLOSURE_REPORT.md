# FINAL RESEARCH PROJECT CLOSURE & COMPLETION AUDIT (`Federated_Learning_Research_Lab`)

**Audit Date:** 2026-12-12  
**Project:** `MOHENDRA-3850/Federated_Learning_Research_Lab`  
**Audit Scope:** Task 29 (Four-Method MNIST Scientific Audit) & Task 30 (Final Project Closure & Completion Audit)  
**Policy:** Strictly documentation-only closure. Zero training runs, zero test/benchmark executions, zero source/config/result/manifest edits, zero commits, pushes, or deployments.

---

## 1. Executive Summary

`Federated_Learning_Research_Lab` is a modular PyTorch research platform for homogeneous and heterogeneous Federated Learning paired with a strictly static React + TypeScript + Three.js web showcase deployed via Netlify. Across Tasks 1–28B, the repository was restructured into cleanly separated core modules (`src/datasets/`, `src/implementation/`, `src/simulation/`, `src/experiments/`, `src/visualization/`), legacy FastAPI/SQLite/backend artifacts were retired, strict four-way disjoint split isolation (`train / proxy / val / test`) with SHA-256 deduplication and Student-$t$ statistical reporting was established, a 5-seed synthetic confirmatory benchmark (`results/rebaseline_proxy_v2/`) and centralized sanity baseline were completed, real-2D dataset infrastructure (`MNIST`, `USPS`, `SVHN`, `CIFAR10`) was implemented offline-first, FedHARM's disconnected gradient-saliency defect on `SimpleCNN` and `MobileNetMini` was repaired and test-verified, and four exploratory `seed=42` MNIST real-data pilots (`FedAvg`, `FCCL`, `FCCL+`, `FedHARM`) executed cleanly on CPU (`python 3.14.0`, `torch 2.9.1+cpu`).

Scientifically, the completed artifacts establish infrastructure correctness, leakage-free evaluation, deterministic reproducibility, and clear behavioral patterns on synthetic and single-seed MNIST settings. However, full cross-method scientific claims, multi-seed real-world benchmarks (`MNIST`, `USPS`, `SVHN`, `CIFAR10`), MNIST `FedFoA`, cross-domain $A_{\text{Inter}}$ evaluations, and real 3D medical segmentation (`MAPSeg` on `MMWHS_CT_MRI`) remain incomplete (`NOT RUN`).

---

## 2. Project Objectives & Achieved Outcomes

| Objective | Achieved Outcome | Status Classification |
|---|---|---|
| Clean repository structure & pure Python engine | Modular separation under `src/`, unified `docs/`, offline-first architecture; backend/FastAPI/SQLite retired | **Completed and verified** |
| Disjoint 4-way split hygiene & leakage prevention | Strict index & SHA-256 content-hash isolation across `train`, `proxy`, `val`, `test`; unlabeled `UnlabeledProxyDataset` blocking proxy labels for `FCCL`/`FCCL+`; `eval_events == 1` test lock | **Completed and verified** |
| Heterogeneous FL implementations (5 methods + FedAvg) | `FedAvg`, `FCCL`, `FCCL+`, `FedHARM` (repaired Eq. 1 gradient saliency), `FedFoA`, `MAPSeg` implemented with persistent `ManagedOptimizer` lifecycles | **Completed with limitations** |
| Confirmatory synthetic benchmarking & sanity baseline | 5-seed synthetic suite (`seeds = 42, 123, 456, 789, 2024`, Student-$t$ 95% CIs) + `CentralizedSanityBaseline` (`88.75%` acc) saved and frozen under `results/rebaseline_proxy_v2/` | **Completed and verified** |
| Real-2D dataset adapters & memory-bounded pipeline | `MNIST`, `USPS`, `SVHN`, `CIFAR10` adapters, `Weak/Strong/Evaluation` transforms, explicit proxy normalization policies, index-backed lazy round scheduling | **Completed and verified** |
| Controlled real-data MNIST pilot (`seed=42`) | Official MNIST staged & verified (`60k/10k`); `FedAvg`, `FCCL`, `FCCL+`, and `FedHARM` completed cleanly; **`FedFoA` remains `NOT RUN`** | **Partially completed** |
| Full multi-seed real-2D, cross-domain, & 3D medical validation | Multi-seed Digits/CIFAR-10 benchmarks, cross-domain `A_Inter` studies, full paper-scale reproductions, and `MMWHS_CT_MRI` 3D segmentation unexecuted | **Not completed** |
| Proposed original algorithm (`src/implementation/proposed/`) | Remains a research design placeholder without runnable implementation | **Not completed** |
| Static React/Vite/Three.js research showcase | 100% backend-free static build (`web/frontend/` + `archive_manifest.json`); UI still shows pre-Task-12/15 `65/65` test metrics & pre-MNIST synthetic archives only | **Completed with limitations** |

---

## 3. Final Project Inventory (Classified)

| # | Category | Key Artifacts / Modules | Status Classification |
|---:|---|---|---|
| 1 | **Implemented FL Methods** | `src/simulation/simulator.py` (`FedAvg`), `src/implementation/fccl/fccl.py` (`FCCL`), `src/implementation/fccl_plus/fccl_plus.py` (`FCCL+`), `src/implementation/fedharm/fedharm.py` (`FedHARM`), `src/implementation/fedfoa/fedfoa.py` (`FedFoA`), `src/implementation/mapseg/mapseg.py` (`MAPSeg`), `src/implementation/proposed/` (placeholder) | **Completed with limitations** (`proposed/` Not completed) |
| 2 | **Reference Research PDFs** | `papers/01_FCCL/` (`CVPR 2022`), `papers/02_FCCL+/` (`IEEE TPAMI 2024`), `papers/03_FedHARM/` (`ECCV 2024`), `papers/04_FedFoA/` (`IEEE TNNLS 2025`), `papers/05_MAPSeg/` (`CVPR 2024`) | **Completed and verified** (Audited against source) |
| 3 | **Synthetic Benchmark Results** | Frozen: `results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.json`, `confirmatory_benchmark_5seed.md`, `centralized_synthetic_sanity.json`; Pre-confirmatory: `results/rebaseline_proxy_v1/`, legacy pre-proxy-fix: `results/benchmarks/`, `results/prototype_*.json` | **Completed and verified** |
| 4 | **Real-Data MNIST Pilot Results** | `results/real_data_pilot_mnist_v1/per_method/{fedavg,fccl,fccl_plus,fedharm}_pilot.json`, `mnist_pilot_results.json`, `mnist_pilot_report.md` (`FedFoA` absent) | **Partially completed** (`4/5` methods; `seed=42` single-domain) |
| 5 | **Model Architectures** | `SimpleCNN` (`128-D`, `151,498` 1-ch params), `ResNetMini` (`256-D`, `834,874`), `MobileNetMini` (`64-D`, `9,034`), `EfficientNetMini` (`96-D`, `47,554`) in `src/implementation/common/models.py`, `model_registry.py`, `feature_extractor.py`; 3D `MAPSegModel` | **Completed and verified** |
| 6 | **Datasets & Client Partitioning** | `src/datasets/adapters.py`, `augmentations.py`, `cross_domain.py`, `download.py`, `partitioning.py`, `validation.py`, `catalog.py`; staged official MNIST in `data/MNIST/raw/` (`USPS`, `SVHN`, `CIFAR10`, `MMWHS_CT_MRI` fixture-tested only) | **Completed with limitations** (MNIST staged; other real datasets fixture-only) |
| 7 | **Evaluation Metrics** | `src/simulation/evaluation.py` (`accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `roc_auc_ovr`, `ece`, `brier_score`, `pred_hist`, `true_hist`, `present_union_zero_division_0`), `src/experiments/real_2d/metrics.py` (`A_Intra`, `A_Inter`), `mapseg.py` (`Dice`, `IoU`, `HD95`, `ASSD`) | **Completed and verified** |
| 8 | **Communication & Resource Accounting** | Exact tensor byte uploads/downloads, transmission counts, separate provisioning (`proxy_provisioning_bytes`, `shared_subset_provisioning_bytes`), `psutil` RSS + `tracemalloc` + analytical `4×` dual-Adam (`FedHARM`) & lazy zero-retention counters (`mnist_resource_usage_report.json`) | **Completed with limitations** (`FedAvg`/`FCCL`/`FCCL+` pilots retain pre-Task-26 `2×` optimizer estimate; preflight JSON retains Task 18 `526,480` param figure) |
| 9 | **Tests & Validation Reports** | `30` non-init test modules containing `135` static `def test_*` methods (`tests/unit/`, `tests/mathematical/`, `tests/reproducibility/`, `tests/`); `reports/SCIENTIFIC_TEST_REPORT.md` (`70/70` recorded pre-Task-14); Task 26 targeted suite (`38/38` passed in `41.808s`) | **Completed with limitations** (Full `135`-test discovery not re-run post-Task-26) |
| 10 | **Documentation & Figures** | `docs/` (methods, reliability, limitations, real-2D specs, Task 17 audits, `docs/research/*_VALIDATION.md`, `docs/archive/`); `results/figures/` (`16+` synthetic figures × PNG/SVG/PDF); `results/real_data_pilot_mnist_v1/figures/` (`10` MNIST PNG/SVG files) | **Completed with limitations** (`FCCL_FCCL_PLUS_VALIDATION.md` has pre-Task-13 stale notes; `README.md` badge shows `65/65`) |
| 11 | **Static Website & Archive** | `web/frontend/` (Vite + React + TS + Three.js, `netlify.toml`, `scripts/generateArchiveManifest.mjs`); `web/frontend/public/research-experiments/archive_manifest.json` (`31` catalog entries across `11` synthetic JSONs) | **Completed with limitations** (No backend/API refs; UI displays stale `65/65` tests & synthetic-only archives) |
| 12 | **Known Limitations & Uncompleted Items** | Listed in Sections 10 & 11 below | **Not completed** (Real-world multi-seed / 3D / `FedFoA` MNIST / `proposed/`) |

---

## 4. Research-Paper & Algorithm Status

*Note: Metrics from distinct supervision groups (Group A homogeneous, Group B unlabeled proxy, Group C labeled shared subset, Group D public-data-free FedSSL) are never ranked as equivalent algorithmic comparisons.*

| Method & Paper | Paper Study | Source Code Fidelity | Synthetic Validation | Real-Data Validation |
|---|---|---|---|---|
| **FedAvg** (*McMahan et al., AISTATS 2017*) | Verified homogeneous baseline | Exact parameter averaging + explicit `check_homogeneous_compatibility` reject guard for mixed backbones | **5-seed (`v2`) + Prototype:** `38.75% ± 17.30%` (95% CI `±21.48%`); collapses from `46.0%` to `7.5%` under domain shift | **MNIST (`seed=42`):** Homogeneous `SimpleCNN`, `48k` train, `0.9736` acc (`val` per-client diagnostics) |
| **FCCL** (*Huang et al., CVPR 2022*) | Verified Eqs. (1)–(5), (8)–(9) | Cross-correlation matrix, collaborative loss (`lambda_col=0.0051`), dual intra/inter teacher KD, persistent `ManagedOptimizer`s (`Adam 0.001`); reduced-scale proxy mini-batches & mini-CNNs | **5-seed (`v2`):** `22.88% ± 3.10%` (95% CI `±3.85%`), `0.0977 MB` comm | **MNIST (`seed=42`, `reduced_scale`):** `42k` train, `96` unique unlabeled proxy samples (`3/5000`), `0.8127` acc, `A_Inter = None` ($K=1$) |
| **FCCL+** (*Huang et al., IEEE TPAMI 2024*) | Verified Eqs. (1)–(6), (13)–(14), Alg. 1 | Exact FCCM, raw-`S` averaging + softmax FISL (`Eq. 5`), FNTD against $\theta_i^{e-1}$ (`tau=3.0`), `omega=3.0`, persistent `ManagedOptimizer`s; deliberate `weak -> strong` asymmetric dual proxy variation & no horizontal flips for digits | **5-seed (`v2`):** `22.19% ± 3.24%` (95% CI `±4.02%`), `0.4004 MB` comm | **MNIST (`seed=42`, `real_2d_reduced_scale_weak_to_strong_variation`):** `0.8393` acc (`macro_f1=0.835062`), `0.1201 MiB` comm, $K=1$ |
| **FedHARM** (*Kastellos et al., ECCV 2024*) | Verified Eqs. (1)–(2), Alg. 1, Sec. 3.1–4.2 (`C=5000` labeled) | Task 26 repaired `FeatureExtractorWrapper.extract_blocks_and_logits` + `extract_grad_topk_descriptor` so **all 4 models** compute Eq. (1) $\left\|\partial p_j^c/\partial F_j^b\right\|$ on one connected graph (`abs(F)` fallback removed; explicit error on disconnect). Deviations: heuristic `align_blocks_to_four` repeating stage 2 on `SimpleCNN` (`[b0, b1, b1, b1]`), `3` rounds/`1` epoch/constant `Adam lr=0.001`/`bs=32` vs. paper `10` rounds/`25` epochs/`One-Cycle LR`/`bs=128` | **5-seed (`v2`):** `28.12% ± 3.26%` (95% CI `±4.04%`), `32.23 MB` comm (`reduced_scale_full_shared_coverage_variant`) | **MNIST (`seed=42`, `reduced_scale_full_shared_coverage_variant`):** `5,000` labeled shared samples × `3` rounds (`1,884` extraction + `1,884` align batches), `0.97235` acc (`macro_f1=0.972099`), `878.91 MiB` comm (`+59.97 MiB` prov) |
| **FedFoA** (*Liu et al., IEEE TNNLS 2025*) | Verified Eqs. (3)–(10), Lemma 1 | QR (`Z=QR`), trace-pool ranking, SVD Procrustes $Q^* = V U^\top$ calibration loss (`lam=0.01`), `SGD(momentum=0.9, lr=0.032)`, `drop_last=True` batch-safety check (`m >= proj_dim`), linear probe evaluation; uses noise+flip + NT-Xent (`tau=0.2`) vs. paper BYOL | **5-seed (`v2`):** `14.50% ± 4.20%` (95% CI `±5.22%`), `0.3273 MB` comm, `0` prov | **`NOT RUN`** on real MNIST or external 2D datasets (verified offline on synthetic fixtures & unit tests only) |
| **MAPSeg** (*Zhang et al., CVPR 2024*) | Verified 3D MAE, MPL, GLC, FL UDA | 3D ResNet/Decoder (`MAPSegModel`), `apply_3d_patch_mask` (`70%`), Task 13 fixed `masked_mae_loss` (masked voxels only), fixed `glc_cosine_loss` (`[0, 2]`), EMA teacher, Dice/IoU/HD95/ASSD | Ablation & unit tests on `32^3` synthetic phantoms only | **`NOT RUN`** on real 3D medical datasets (`MMWHS_CT_MRI`, requires licensed download + GPU) |

---

## 5. Synthetic Benchmark Summary (Task 11 Frozen Baseline)

Source: [confirmatory_benchmark_5seed.json](results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.json), [confirmatory_benchmark_5seed.md](results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.md), [centralized_synthetic_sanity.json](results/rebaseline_proxy_v2/centralized_synthetic_sanity.json).  
Configuration (`longer_synthetic_fl_confirmatory_v1`): `SyntheticDomainDataset`, seeds `[42, 123, 456, 789, 2024]`, `4` clients, `dirichlet (alpha=0.5)`, `train=384`, `proxy=55`, `val=110`, independent `test=80` (`test_seed_offset=50000`), `rounds=10`, `local_epochs=2`, `batch_size=32`, Student-$t$ 95% CI (`df=4`, `t_crit=2.776445`).

| Method | Supervision Group | Mean Acc | Sample Std | 95% CI ($\pm$) | Mean Macro F1 | Mean Bal. Acc | Algo Comm (MiB) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg** | Group A (Homogeneous `SimpleCNN`) | `38.75%` | `17.30%` | `21.48%` | `0.2754` | `0.3413` | `46.4691` | `8.80` |
| **FCCL** | Group B (Heterogeneous Unlabeled Proxy) | `22.88%` | `3.10%` | `3.85%` | `0.2235` | `0.2272` | `0.0977` | `30.20` |
| **FCCL+** | Group B (Heterogeneous Unlabeled Proxy) | `22.19%` | `3.24%` | `4.02%` | `0.2265` | `0.2227` | `0.4004` | `25.72` |
| **FedHARM** | Group C (`reduced_scale_full_shared_coverage_variant`) | `28.12%` | `3.26%` | `4.04%` | `0.2809` | `0.2764` | `32.2266` | `36.27` |
| **FedFoA** | Group D (Public-Data-Free SSL + Probe) | `14.50%` | `4.20%` | `5.22%` | `0.0750` | `0.1246` | `0.3273` | `13.73` |

*Reference Sanity Baseline (`CentralizedSanityBaseline`, `SimpleCNN`, seed 42, 15 epochs, `train=192`, `val=55`, `test=80`):* `88.75%` test accuracy, `0.8945` macro F1 (`best_val_accuracy = 83.64%` at epoch 10). Historical pre-proxy-separation runs under `results/benchmarks/` and Task 10 `results/rebaseline_proxy_v1/` are explicitly distinguished from `rebaseline_proxy_v2/` and `real_data_pilot_mnist_v1/`.

---

## 6. Real-Data MNIST Pilot Summary & Scientific Audit (Task 29 Findings)

All four completed MNIST records reside in `results/real_data_pilot_mnist_v1/per_method/`: `fedavg_pilot.json` (Task 18), `fccl_pilot.json` (Task 22), `fccl_plus_pilot.json` (Task 24), and `fedharm_pilot.json` (Task 28B). Common constraints: Official MNIST (`60,000` train / `10,000` test, `28×28` 1-ch, SHA-256 disjoint, `0` duplicates/test collisions), `seed=42`, `num_clients=4`, `dirichlet (alpha=0.5)`, `rounds=3`, `local_epochs=1`, `num_workers=0`, `device="cpu"`, identical `val = 12,000` (`d556f6f9a1be`) and `test = 10,000` (`1fddeb7964c4`).

### 6.1 Result Provenance & Performance Comparison (*Single Seed = 42 — No Statistical Significance Claimed*)

| Method | Group & Status | Config FP | Train / Proxy | Optimizer & LR | Test Acc | Macro F1 | Weighted F1 | Bal. Acc | ROC-AUC OvR | ECE | Brier |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg** | Group A (`COMPLETED`) | `9cddec1212e660f0` | `48,000` / `0` | `SGD(0.9)`, `0.01` | `0.9736` | `0.9734` | `0.9736` | `0.9735` | `0.9997` | `0.0128` | `0.0387` |
| **FCCL** | Group B (`COMPLETED WITH LIMITATIONS`) | `8d219e74af063f7e` | `42,000` / `96` of `5,000` (unlabeled) | `Adam`, `0.001` | `0.8127` | `0.8066` | `0.8091` | `0.8098` | `0.9655` | `0.0223` | `0.2754` |
| **FCCL+** | Group B (`COMPLETED WITH LIMITATIONS`) | `0f70e35a247a891b` | `42,000` / `96` of `5,000` (unlabeled, W+S) | `Adam`, `0.001` | `0.8393` | `0.8351` | `0.8372` | `0.8361` | `0.9776` | `0.0729` | `0.2266` |
| **FedHARM** | Group C (`COMPLETED WITH LIMITATIONS`) | `1f32004cca4a8b1f` | `42,000` / `5,000` **labeled** (all `3×`) | `Adam`, `0.001` | `0.9724` | `0.9721` | `0.9723` | `0.9721` | `0.9993` | `0.0292` | `0.0464` |

- **Per-Client Behavior (Heterogeneous Test Accuracies `[SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini]`):**
  - `FedAvg` evaluates **val** per-client (`[0.97225]*4`) on homogeneous consensus `SimpleCNN` (`[14093, 12865, 13249, 7793]` train split), then global model once on `test` (`0.9736`, `passes=1`).
  - `FCCL` (`test` split): `[0.8629, 0.8681, 0.7545, 0.7653]` (`std=0.0530`, `mean=0.8127`).
  - `FCCL+` (`test` split): `[0.8777, 0.8754, 0.7655, 0.8386]` (`std=0.0453`, `mean=0.8393`; Dirichlet scarcity caused local omissions such as Client 0 `pred_hist[9]=0`, Client 2 `pred_hist[0]=0, [7]=0`, pooled across all 4 clients `10/10` classes predicted).
  - `FedHARM` (`test` split): `[0.9730, 0.9854, 0.9553, 0.9757]` (`std=0.0109`, `mean=0.97235`; `0` omitted classes per client or pooled).
- **Pooled Class Collapse Diagnostics:** All 4 methods achieved `num_predicted_classes = 10` and `collapsed_to_single_class = false` (`dominant_class_fraction` in `0.1137–0.1267`).

### 6.2 Communication & Timing Audit (Code-Traced Sources)

| Method | Upload Bytes | Download Bytes | Algo Total | Total Transmissions | Provisioning Bytes (Separate) | Wall Clock | Code Cause of Payload Volume |
|---|---:|---:|---:|---:|---:|---:|---|
| **FedAvg** | `7,281,312` | `7,281,312` | `14,562,624 B` (`13.89 MiB`) | `24` | `0 B` | `422.12s` | Full `SimpleCNN` (`151,498` params + buffers) uploaded & broadcast per round (`3 × 4 × 2`) |
| **FCCL** | `15,360` | `15,360` | `30,720 B` (`0.029 MiB`) | `24` | `1,204,224 B` (unlabeled proxy) | `1391.33s` | `32 × 10` float32 logits (`1,280 B`) per client/round (`+ pretrain_intra_teacher`) |
| **FCCL+** | `62,976` | `62,976` | `125,952 B` (`0.120 MiB`) | `24` | `1,204,224 B` (unlabeled proxy) | `992.98s` | `32 × 10` logits (`1,280 B`) + `32 × 31` FISL rows (`3,968 B`) = `5,248 B` per client/round |
| **FedHARM** | `460,800,000` | `460,800,000` | `921,600,000 B` (`878.91 MiB`) | `3,768` | `62,880,000 B` (labeled shared) | `1538.29s` | All `5,000` shared images (`157` batches) × `1,920-D` float32 descriptors exchanged every round (`3` rounds × `4` clients × `2` directions) |

### 6.3 FedHARM-Specific Audit Findings (Task 29 Objective 5)
1. **5,000 Labeled Shared Samples (`proxy_source="MNIST"`, `proxy_labels_available=true`):** Serves both as the labeled anchor pool $C$ for Eq. (1) target-class gradient saliency extraction and dual-loss supervised+cosine alignment (`0.5 * L_CE + 0.5 * L_COS`). Directly accounts for `FedHARM` recovering from extreme client Dirichlet skew (`n=1` private class-9 sample on Client 0 $\to$ `984` predicted class-9 test instances) while transferring **~5,200×** more labeled information exposure across shared rounds than `FCCL`/`FCCL+`'s `96` unlabeled images.
2. **3,768 Descriptor Transfers:** `157` shared batches (`bs=32`, final `8`) × `4` clients × `3` rounds = `1,884` uploads (`460.8 MB`) + `1,884` downloads (`460.8 MB`), with shared descriptors `round_g_descs` (`38.4 MB`) retained per round between Phase 2 and Phase 3.
3. **SimpleCNN 4-Block Mapping (`align_blocks_to_four`):** `SimpleCNN.features` emits `2` ReLU feature maps `[b0, b1]`, which `align_blocks_to_four` maps to `[b0, b1, b1, b1]`. Thus stages `1–3` draw nested Top-`256/512/1024` activations from the identical layer-6 map (`1,792/1,920` dims), diverging from ECCV 2024's angular-divergence/KL block alignment heuristic.
4. **Gradient-Saliency Fidelity:** Verified Task 26 fix in `feature_extractor.py` + `fedharm.py` executed during Task 28B so all 4 heterogeneous clients (`SimpleCNN`, `ResNetMini`, `MobileNetMini`, `EfficientNetMini`) computed connected Eq. (1) $\left|\partial p_j^c/\partial F_j^b\right|$ saliency (zero `abs(F)` fallback). Remaining semantic nuance: `float32` softmax saturation could produce `max|grad|=0` with deterministic low-index `topk` tie-breaking.
5. **Single-Domain $K=1$ Implications:** `cross_domain_metrics = null`, `cross_domain_transfer = null`, and `A_Inter` is undefined; feature/cross-domain generalization across shifted domains (`MNIST -> USPS / SVHN`) remains unmeasured.
6. **Missing Gradient Norm Logging:** `gradient_norm_logging_enabled = false` across all four pilots; step counts (`batches_executed_per_client`) and optimizer hyperparameters are persisted cleanly, while per-step gradient magnitude traces remain unrecorded.

---

## 7. Scientific Comparability Matrix (Task 29 Objective 2)

| Comparison Axis | `FedAvg` | `FCCL` | `FCCL+` | `FedHARM` |
|---|---|---|---|---|
| **Architecture** | Homogeneous `SimpleCNN` (`605,992` total) | Heterogeneous 4-CNN (`1,042,960`) | Heterogeneous 4-CNN (`1,042,960`) | Heterogeneous 4-CNN (`1,042,960`) |
| **Private Train / Client Split** | `48,000` (`[14093, 12865, 13249, 7793]`) | `42,000` (`[9410, 11207, 10538, 10845]`) | Identical `42,000` split | Identical `42,000` split |
| **Shared / Proxy Labels** | None | **Unlabeled** (`UnlabeledProxyDataset`) | **Unlabeled** (`UnlabeledProxyDataset`) | **Labeled** (`y_shared` in Eq. 1 & $\mathcal{L}_{CE}$) |
| **Shared Coverage / Run** | N/A | `96 / 5,000` (`1.92%`, `eval` view) | `96 / 5,000` (`1.92%`, `weak+strong` views) | **`5,000 / 5,000` (`100%` every round, `weak`)** |
| **Optimizer / LR / Effective BS** | `SGD(0.9)`, `0.01`, `[32,31,31,32]` | `Adam`, `0.001`, `[32,32,32,32]` | `Adam`, `0.001`, `[32,32,32,32]` | `Adam` (dual), `0.001`, `[32,32,32,32]` |
| **Test Evaluation Scope** | Global model (`passes=1`); `per_client` on `val` | Pooled 4 client models on `test` (`passes=4`) | Pooled 4 client models on `test` (`passes=4`) | Pooled 4 client models on `test` (`passes=4`) |

**Comparability Classification:**
- **VALID (Descriptive Engineering Comparison, Subject to Single Seed):** `FCCL` vs. `FCCL+` share identical Group B supervision, client partitions, model architectures (`1,042,960` params), lazy `96`-sample cyclic schedules, `Adam(0.001)`, and `test` pooling (`0.8127` vs. `0.8393` acc; `0.029` vs. `0.120 MiB` comm).
- **CONDITIONAL (Different Supervision Budget / Resource Footprint):** Comparing infrastructure runtime/memory/tradeoffs across `FedAvg`, `FCCL`/`FCCL+`, and `FedHARM` requires explicit disclosure of labeled `C=5,000` vs. unlabeled `96` proxy access, homogeneous `48k` vs. heterogeneous `42k` training splits, and `878.91 MiB` vs. `0.03–13.89 MiB` communication.
- **INVALID:** Any claim that `FedHARM` (`0.9724`) "outperforms" `FCCL` (`0.8127`) or `FCCL+` (`0.8393`) algorithmically on equal terms, or that `FedAvg` (`0.9736`) wins heterogeneous benchmarks (since `FedAvg` cannot aggregate heterogeneous backbones and used `48k` private samples + parameter averaging).

---

## 8. Reproducibility & Integrity Assessment

All protected baseline artifacts and completed pilot JSONs remain verified intact on disk with zero running Python processes (`python_procs=0`):

| Protected Artifact | Size (Bytes) | Verified SHA-256 |
|---|---:|---|
| [fedavg_pilot.json](results/real_data_pilot_mnist_v1/per_method/fedavg_pilot.json) | `39,785` | `E05DC188A910E9F14AD204EDBAD9A30816FC28568DF7349369637FEB4A0B657D` |
| [fccl_pilot.json](results/real_data_pilot_mnist_v1/per_method/fccl_pilot.json) | `45,769` | `4E048001ADDA09EBC745C66A09A5CF3FCC59C263D4E24C8113CDEB7ED893B792` |
| [fccl_plus_pilot.json](results/real_data_pilot_mnist_v1/per_method/fccl_plus_pilot.json) | `46,139` | `3D13E35C986C8D834039384CE9BF7D77180DAA5E5216356141EFF1C28F58F976` |
| [fedharm_pilot.json](results/real_data_pilot_mnist_v1/per_method/fedharm_pilot.json) | `53,596` | `262368BFED678373EA8E33A36F25BCA54C24060793FB6C29DB00C2135FE939FE` |
| [mnist_experiment_config.json](results/real_data_pilot_mnist_v1/mnist_experiment_config.json) | `12,668` | `07E8A8FEA1611A87C5B498EDA7AEFCA1378A16CC732E102489C8A200787FB0B6` |
| [confirmatory_benchmark_5seed.json](results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.json) | `1,286,545` | `B05AB1E53497BB7229F429D210E719959F8A76E014A7B72801044BAB9336C6B1` |
| [confirmatory_benchmark_5seed.md](results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.md) | `2,148` | `76520F288D192AC09BDE5DCEAD202A73679F07907959004D98A817D2C162BEDB` |
| [centralized_synthetic_sanity.json](results/rebaseline_proxy_v2/centralized_synthetic_sanity.json) | `6,567` | `E0FB9DC04AFC622CB47FBECAAB9A39507F21321A627E8570873DC1705E453DCF` |
| [archive_manifest.json](web/frontend/public/research-experiments/archive_manifest.json) | `25,241` | `707ADD945B63C9D7D68F237531FEC51A63001B17D91CC3A258768928B6C63CBF` |

**Known Reproducibility Caveats:** Deterministic seeding (`set_seed`, `num_workers=0`, `torch.set_num_threads(1)`) and locked `config_fingerprint` values are verified, while: (a) earlier `FCCL`/`FCCL+` pilot JSONs retain pre-Task-26 `2×` optimizer estimates (only `FedHARM` reflects `4×` and the post-Task-26 `batches_executed_per_client` formula); (b) `mnist_preflight_report.json` retains historical `526,480` param counts from pre-Task-26 `mnist_preflight.py`; and (c) the full `135`-test discovery suite was not re-executed after Task 26 (`38/38` targeted tests verified passing post-repair).

---

## 9. Static Website Architecture Status

- **Architecture Compliance:** **Confirmed strictly static.** Audited [netlify.toml](netlify.toml) (`base = "web/frontend"`, `command = "npm run build"`, `publish = "dist"`), [package.json](web/frontend/package.json), [vite.config.ts](web/frontend/vite.config.ts), [generateArchiveManifest.mjs](web/frontend/scripts/generateArchiveManifest.mjs), and [archive_manifest.json](web/frontend/public/research-experiments/archive_manifest.json). Zero references to FastAPI, SQLite, `onrender`, `localhost:8000`, `/api/`, or runtime backend execution exist under `web/frontend/src/`.
- **Archive & Offline Publisher Design:** `31` precomputed synthetic experiment entries across `11` archived JSONs (`12` total files under `web/frontend/public/research-experiments/`) drive `experimentsCatalog.ts`, React charts, and Three.js visualizations cleanly.
- **Remaining Website Issues (Unmodified per Closure Rules):**
  1. [HeroSection.tsx](web/frontend/src/components/HeroSection.tsx#L93) and [galleryAndTestsData.ts](web/frontend/src/data/galleryAndTestsData.ts#L188-L197) still display historical `65 / 65` test counts (`101.439s`) rather than the subsequent `70/70` (`reports/SCIENTIFIC_TEST_REPORT.md`) or current `135` static test methods.
  2. Public web archives contain pre-MNIST synthetic data only (`real_data_pilot_mnist_v1` and `rebaseline_proxy_v2` were intentionally not published to `web/frontend/public/research-experiments/`).

---

## 10. Known Limitations

1. **Single Seed & Exploratory Scale on Real Data:** MNIST pilot covers only `seed=42`, `rounds=3`, `local_epochs=1`, mini-CNNs, and constant learning rates (`FedAvg 0.01`, others `0.001`), preventing variance estimation or statistical significance testing on real images.
2. **Reduced Paper Scale Across Heterogeneous Methods:** `FCCL`/`FCCL+` sample `96/5,000` cyclic proxy examples per run (vs. full `5,000` batches × `40` epochs on CIFAR-100/TinyImageNet); `FedHARM` lacks `25`-epoch `One-Cycle LR`; `FedFoA` substitutes NT-Xent + noise/flip for BYOL; `MAPSeg` lacks clinical multi-site `96^3` UDA runs.
3. **Single-Domain Real Execution ($K=1$):** Multi-domain `A_Inter` cross-domain knowledge preservation was tested only on synthetic fixtures (`tests/unit/test_real_2d_runner.py`), not on downloaded multi-domain digits (`MNIST + USPS + SVHN`).
4. **Heuristic Block Alignment & Zero-Grad Edge Case:** `SimpleCNN` repeats stage 2 (`[b0, b1, b1, b1]`) in `FedHARM`, and `float32` softmax saturation remains indistinguishable at runtime from identically zeroed connected paths.
5. **Unlogged Gradient Norms & No Mid-Run Checkpoints:** `gradient_norm_logging_enabled = false`; long CPU runs cannot resume mid-round.
6. **Stale Documentation / UI Counters:** `README.md` (`65/65`), frontend (`65/65`), and `FCCL_FCCL_PLUS_VALIDATION.md` (lines 28, 38) contain pre-repair/pre-expansion figures; full `135`-test discovery was not re-run post-Task-26.

---

## 11. Uncompleted Objectives

- `FedFoA` MNIST pilot (`NOT RUN` — `fedfoa_pilot.json` does not exist).
- Multi-seed real-2D benchmarks across `MNIST`, `USPS`, `SVHN`, and `CIFAR10` (including cross-domain `A_Inter` transfer & external `CIFAR10` proxy normalization sweeps).
- Full-scale paper hyperparameter reproductions (`10–40` rounds, `ResNet18/EfficientNet/MobileNetV3` scale, `One-Cycle LR`, BYOL).
- Real 3D medical segmentation benchmark (`MAPSeg` on `MMWHS_CT_MRI` / 3D Brain MRI).
- Implementation of `src/implementation/proposed/`.
- Publishing verified `rebaseline_proxy_v2` / MNIST pilot summaries to the static frontend or updating stale `65/65` UI badges.

---

## 12. Final Research Readiness Assessment (Task 29 Decision & Requirements)

- **Is the current four-method MNIST pilot ready for a carefully qualified research report?**
  **YES — strictly as a qualified engineering and exploratory pilot report** (`Federated Learning Infrastructure Validation on MNIST, Seed 42`), reporting Group A (`FedAvg`), Group B (`FCCL`, `FCCL+`), and Group C (`FedHARM`) separately with full transparency on labeled `C=5,000` vs. unlabeled `96` proxy access, reduced scale, missing `FedFoA`, and single seed.
- **What must happen before a defensible comparative scientific claim or paper submission can be made?**
  1. Complete `FedFoA` on MNIST and expand real-data runs (`MNIST`, `USPS`, `SVHN`, `CIFAR10`) to `>= 5` independent seeds with two-sided Student-$t$ confidence intervals.
  2. Evaluate fair intra-group baselines (`FCCL` vs. `FCCL+` on identical unlabeled external `CIFAR10` proxy across multi-domain Digits to measure `A_Intra` and `A_Inter` with equal proxy budgets).
  3. Scale training horizons/architectures (or explicitly test sensitivity to rounds, local epochs, and LR schedules) and execute `MAPSeg` on real 3D clinical volumes if claiming 3D UDA validation.
  4. Run and archive a clean full-suite verification across all `30` test modules (`135` test methods) and align frontend/README counts with actual verified outputs.

---

## 13. Final Project Status

**`PROJECT COMPLETED — TECHNICAL WORK COMPLETE, SCIENTIFIC VALIDATION INCOMPLETE`**

All engineering architecture, data-isolation guarantees, visualization/reporting infrastructure, 5-seed synthetic benchmarking, static React web showcase preservation, FedHARM gradient-saliency repair, and exploratory 4-method MNIST real-data validation (`FedAvg`, `FCCL`, `FCCL+`, `FedHARM`) are verified complete and integrity-checked. Multi-seed external real-2D/cross-domain benchmarks, `FedFoA` real-data execution, 3D clinical segmentation, and `proposed/` remain incomplete for full scientific paper validation.
