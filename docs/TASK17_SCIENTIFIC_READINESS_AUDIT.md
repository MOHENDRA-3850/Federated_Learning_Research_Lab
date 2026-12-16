# Task 17 — Research-Grade Real Dataset Readiness & Scientific Validation Audit

**Audit Timestamp:** `2026-12-12T12:46:18+05:30`  
**Repository:** `MOHENDRA-3850/Federated_Learning_Research_Lab`  
**Branch / Git HEAD:** `cleanup/repo-structure` @ `f299796ef5ce376811a589707c332e05c954f357`  
**Final Readiness Classification:** **`READY WITH CONDITIONS`**

---

## 1. Executive Summary

An independent, offline, source-level audit was conducted across the Real-2D dataset adapters (`MNIST`, `USPS`, `SVHN`, `CIFAR10`), four-way split isolation, cross-domain alignment, all five federated learning algorithm implementations (`FedAvg`, `FCCL`, `FCCL+`, `FedHARM`, `FedFoA`), optimizer/gradient flow, evaluation metrics (`A_Intra`, `A_Inter`, Student-$t$ CIs), reproducibility guarantees, and computational resource envelopes.

- **Architecture Preservation (`VERIFIED`):** Pure Python Research Engine + Static React Showcase (`web/frontend/`) + Offline Archive Publisher (`src/experiments/publish_archives.py`). FastAPI, SQLite, runtime APIs, and legacy vanilla frontends remain cleanly retired.
- **Mathematical, Isolation & Gradient Correctness (`VERIFIED` on code + 120 offline tests):** Four-way split SHA-256 content isolation, target-test collision checks, `num_workers=0` RNG enforcement, `A_Intra`/`A_Inter` equations, Student-$t$ CIs (`n=1 -> None`), and gradient/frozen-parameter invariants across all five methods are verified.
- **Why Classification is `READY WITH CONDITIONS` (and NOT unconditional `READY`):**
  1. **`BLOCKER` for immediate real run:** Real datasets (`MNIST`, `USPS`, `SVHN`, `CIFAR-10`) are not staged locally (`Test-Path data == False`), and archive parsers have been verified only on format-faithful binary/libsvm/`.mat`/pickle fixtures — not yet against downloaded canonical archives.
  2. **Compute & RAM Pilot Scoping Needed:** `set_seed()` sets `torch.set_num_threads(1)`, `UnlabeledProxyDataset` materializes full float32 + uint8 copies (~732 MiB on 50k CIFAR-10), and `FedHARM` invokes `torch.autograd.grad(..., retain_graph=True)` per shared batch. Unbounded 5-seed full-dataset `FedHARM` or 50k-sample proxy runs on CPU require explicit proxy/shared subset sizing (`<= 5,000` samples) and a single-seed pilot gate first.
  3. **Documented Method & Dataset Variations:** Lightweight mini-CNNs vs paper backbones, asymmetric `weak -> strong` public views in `FCCL+`, constant-LR reduced-scale `FedHARM`, NT-Xent + digit-flip `_augment()` in `FedFoA`, `CIFAR-10` vs `CIFAR-100`/`ImageNet` proxy diversity, and domain-0 normalization stats applied to external `CIFAR-10` proxy in multi-domain mode.

---

## 2. Git Baseline and Working-Tree Status (`VERIFIED`)

- **Git `HEAD`:** `f299796ef5ce376811a589707c332e05c954f357`
- **`git diff --stat` (tracked modifications from prior cleanup/refactoring tasks):** `67 files changed, 2523 insertions(+), 6664 deletions(-)` (zero commits or deployments performed).
- **Archive Manifest (`web/frontend/public/research-experiments/archive_manifest.json`):** `SHA256 = 707ADD945B63C9D7D68F237531FEC51A63001B17D91CC3A258768928B6C63CBF` (31 entries; zero diff vs `HEAD`).
- **Offline Dataset Boundary:** `Test-Path data == False` (zero external datasets downloaded).
- **Frozen Task 11 Artifacts (`results/rebaseline_proxy_v2/` SHA-256 Verified Unchanged):**
  - `centralized_synthetic_sanity.json`: `E0FB9DC04AFC622CB47FBECAAB9A39507F21321A627E8570873DC1705E453DCF`
  - `confirmatory_benchmark_5seed.json`: `B05AB1E53497BB7229F429D210E719959F8A76E014A7B72801044BAB9336C6B1`
  - `confirmatory_benchmark_5seed.md`: `76520F288D192AC09BDE5DCEAD202A73679F07907959004D98A817D2C162BEDB`

---

## 3. Real Dataset Adapter Readiness Audit

| Dataset | Format & Parser Verification (`src/datasets/adapters.py`) | Key Checks Verified | Fixture vs Real Archive Status |
| :--- | :--- | :--- | :--- |
| **MNIST** | `_parse_idx_images()` (`L68-76`), `_parse_idx_labels()` (`L79-87`), `MNISTAdapter` (`L201-249`) | Big-endian IDX3 (`magic=2051`) & IDX1 (`magic=2049`), exact buffer-size check, `(N, 1, 28, 28)` uint8, matching image/label counts, canonical labels `0..9`. | Fixture: `VERIFIED`<br>Real canonical `.gz`: `NOT VERIFIED` |
| **USPS** | `USPSAdapter` (`L252-313`) | Decompresses `usps.bz2` / `usps.t.bz2`, validates 256 dense features, scales `[-1, 1] -> [0, 255]` uint8 `(N, 1, 16, 16)`, maps raw libsvm `1..10 -> 0..9` (`c - 1`), rejects out-of-range labels. *Note:* Assumes dense ordered features `1:..256:`; does not explicitly parse non-dense feature indices or `NaN` tokens before scaling. | Fixture: `VERIFIED`<br>Real canonical `.bz2`: `NOT VERIFIED` |
| **SVHN** | `convert_svhn_labels()` (`L42-52`), `SVHNAdapter` (`L316-370`) | Parses `.mat` keys `X` & `y`, validates `(32, 32, 3, N)` shape, transposes `(3, 2, 0, 1)` (`HWCN -> NCHW` uint8), converts raw label `10 -> 0` while preserving `1..9`, enforces clean train/test/extra split separation. | Fixture: `VERIFIED`<br>Real `.mat`: `NOT VERIFIED` |
| **CIFAR-10** | `CIFAR10Adapter` (`L373-439`) | Requires all 5 `data_batch_1..5` files for `train` and `test_batch` for `test` (partial batch sets raise `FileNotFoundError`), `pickle.load(encoding="bytes")`, reshapes `(-1, 3, 32, 32)` planar RGB uint8, preserves `0..9` class mapping. | Fixture: `VERIFIED`<br>Real Python batch archive: `NOT VERIFIED` |

All adapters enforce `_guard_offline()` (`download=True` without `confirm_download=True` raises `RuntimeError`) and missing files raise explicit `FileNotFoundError` without silent synthetic fallback (`VERIFIED` in `src/datasets/adapters.py:L156-173` and `tests/unit/test_real_dataset_adapters.py`).

---

## 4. Dataset Provenance and Licensing Table (`VERIFIED` Legal Honesty)

Source: [`src/datasets/catalog.py`](../src/datasets/catalog.py) (`L21-32`). No unverified SPDX license identifiers are fabricated.

| Dataset | Official Origin / Wrapper Source | License / Usage Statement | Academic Research | Commercial Use | Redistribution & Legal Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MNIST** | LeCun, Cortes, Burges (served via `torchvision.datasets.MNIST`) | No formal SPDX license on canonical site; copyright held by authors | Standard academic use | **UNCLEAR / UNVERIFIED** | Avoid unverified commercial deployment; cite original authors |
| **USPS** | Hull (1994) / LIBSVM host (`torchvision.datasets.USPS`) | No explicit SPDX license; Academic / Non-Commercial Unverified | Standard academic benchmark | **NOT CLEARED / UNVERIFIED** | Original U.S. Postal Service terms unverified |
| **SVHN** | Netzer et al. (2011), Stanford UFLDL (`torchvision.datasets.SVHN`) | **Non-Commercial Research Only** per Stanford UFLDL terms | Permitted (citation required) | **PROHIBITED without separate permission** | Do not redistribute commercially |
| **CIFAR-10** | Krizhevsky & Hinton (2009), Univ. of Toronto (`torchvision.datasets.CIFAR10`) | No formal SPDX license on canonical page; citation required | Standard academic benchmark | **UNCLEAR / UNVERIFIED** | Underlying 80M Tiny Images copyright uncertain |

---

## 5. Data Isolation and Leakage Audit (`VERIFIED`)

End-to-end pipeline checked across `load_real_four_way_splits()` (`src/datasets/download.py:L224-412`), `validation.py` (`L33-137`), `partitioning.py` (`L125-176`), and `real_2d/runner.py`:

- **Four-Way Partition Disjointness (`VERIFIED`):** Test-set image SHA-256 hashes are extracted first (`L253`); matching duplicates inside `train_adapter` or internal training duplicates are excluded before random permuting (`val`, optional internal `proxy`, `train`). `validate_disjoint_splits()` enforces zero same-pool index overlap; `validate_disjoint_image_hashes()` enforces zero pixel-level SHA-256 collisions across `(train, val, test, [proxy], [target_test])`.
- **Cross-Domain Target-Test Guard Hardening (`VERIFIED`, Task 16.1 fix):** `_run_cross_domain_transfer()` passes `extra_disjoint_sets=(tgt_test_sub,)` to `_validate_four_way_isolation()` (`runner.py:L1039-1046`), preventing accidental source-proxy/train collision with held-out target test data.
- **Label Stripping (`VERIFIED`):** `UnlabeledProxyDataset` (`download.py:L52-85`) stores tensors only (`__getitem__` returns a single `torch.Tensor`, verified against tuple leakage in `_compute_unlabeled_fingerprint()`).
- **Transform & Normalization Safety (`VERIFIED`):** `ensure_eval_transform_only()` blocks any `is_stochastic=True` transform from `val` and `test`. Normalization uses published static constants from `DATASET_CATALOG` / adapter `normalization_stats`, **never** computing batch/dataset mean/std from held-out `val`/`test` samples.
- **One-Time Held-Out Test Evaluation (`VERIFIED`):** `_TrackedTestDataLoader` rejects iterations before `unlock_final_eval()` and aborts on extra passes (`max_eval_events=1`).

---

## 6. Cross-Domain Compatibility & CIFAR-10 Proxy Audit (`PARTIALLY VERIFIED` / Documented Variations)

### Domain Pairs (`MNIST <-> USPS`, `MNIST <-> SVHN`)
- Checked in [`src/datasets/cross_domain.py`](../src/datasets/cross_domain.py) (`L26-95`, `L133-173`) and `real_2d/runner.py` (`L98-140`):
  - **Label space:** Strict class count (`10`) & `{0..9}` semantic map verified before any transform (`strict_class_mapping=True`).
  - **Resolution & Channels:** `MNIST <-> USPS` uses `(1, 28, 28)` (upsampling USPS `16x16 -> 28x28` bilinear rather than degrading MNIST to `16x16`); `MNIST <-> SVHN` uses `(3, 32, 32)` (expanding MNIST `1->3` channels and bilinear `28x28 -> 32x32`).
  - **Augmentation Safety:** `allow_horizontal_flip=False` avoids invalid mirror digits (`6/9`, `2/5`) in `WeakTransform` and `StrongTransform`.
  - **Normalization Nuance:** Default `normalization_policy="preserve_native"` keeps each domain's own stats; `explicit_01_range` or `shared_source_stats` are supported explicitly. Note: Under multi-domain `preserve_native` with `external_proxy_dataset="CIFAR10"`, `d_idx=0` passes `domain 0` (`MNIST`) normalization stats into `proxy_cfg` (`runner.py:L1101-1126`). Uniform across clients, but we recommend passing `normalization_policy="explicit_01_range"` or explicit CIFAR-10 proxy stats in confirmatory multi-domain pilots.

### CIFAR-10 Proxy vs Original Paper Protocols
- **Papers (FCCL CVPR 2022, FCCL+ TPAMI 2024):** Use `5,000` unlabeled samples from `CIFAR-100`, `ImageNet`/`Tiny-ImageNet`, or `Fashion-MNIST` (`32x32` RGB, `B_0 = 512`) alongside four Domains (`MNIST, USPS, SVHN, SYN`).
- **CIFAR-10 Assessment:** Semantically disjoint from digits `0..9` (zero label/class overlap), making it **protocol-compatible as a documented experimental variation** (similarly irrelevant object domain, though 10 object classes vs 100/1000 in `CIFAR-100`/`ImageNet`). Converting `CIFAR-10` to grayscale `1x28x28` in single-domain `MNIST`/`USPS` runs discards color variation; multi-domain `3x32x32` preserves RGB structure. **Recommendation:** Cap proxy subset to `<= 5,000` samples and normalize consistently (`[0, 1]` or CIFAR-10 native stats) when launching multi-domain pilots.

---

## 7. Mathematical and Algorithmic Correctness Audit

| Method | Code Reference | Paper Alignment Status | Verified Operations & Documented Deviations |
| :--- | :--- | :--- | :--- |
| **FedAvg** | `src/simulation/client.py`, `server.py`, `aggregation.py` | `VERIFIED` | Exact sample-weighted averaging $w = \sum_k \frac{n_k}{N} w_k$ on floating params/buffers; integer `num_batches_tracked` takes element-wise max; heterogeneous shapes rejected; `FedAvgClient` resets SGD optimizer between rounds. |
| **FCCL** | `src/implementation/fccl/fccl.py` | `PARTIALLY VERIFIED` | Implements pretraining $\theta_i^*$, non-mean-centered $L_2$ Eq. (1) cross-correlation $M_i$, Eq. (2) $\mathcal{L}_{Col}$ ($\lambda_{Col}=0.0051$), and Eq. (6–7) dual distillation against frozen $\theta_i^*$ & updating $\theta_i^{t-1}$. Deviates on backbone scale (`Mini` CNNs) & mini-batch cyclic proxy schedule. |
| **FCCL+** | `src/implementation/fccl_plus/fccl_plus.py` | `PARTIALLY VERIFIED` | Implements mean-centered Eq. (1) $\mathcal{M}_i$ (`FCCM`), diagonal-removed Eq. (3–5) `FISL` ($\mu=0.02$, invariant to heterogeneous feature dims `128/256/64/96`), and Eq. (13–14) `FNTD` ($\tau=3.0$) using $\theta^{e-1}$. Deviates via asymmetric `weak->strong` public views vs Alg. 1 symmetric single batch, and `allow_horizontal_flip=False` for Digits. |
| **FedHARM** | `src/implementation/fedharm/fedharm.py` | `PARTIALLY VERIFIED` | Computes $|\partial p_c / \partial F^b|$ Top-$k$ `(128, 256, 512, 1024)` $\to$ `1920-D` descriptors and optimizes $\alpha \mathcal{L}_{CE} + (1-\alpha)\mathcal{L}_{COS}$. Explicitly tagged `reduced_scale_full_shared_coverage_variant` (`Adam(0.001)` vs One-Cycle LR, smaller $|C|$ & epochs). |
| **FedFoA** | `src/implementation/fedfoa/fedfoa.py`, `common/knowledge_transfer.py` | `PARTIALLY VERIFIED` | Exact QR factorization ($Z_1 = QR$), strict upper-triangular `R` payload validator (`validate_qr_payload` supporting rank deficiency), $\text{Tr}(|R|)$ selection, SVD Procrustes calibration (`svd_procrustes_calibration`), and deterministic linear probe (`_fit_and_eval_linear_probe`). Retains NT-Xent contrastive objective + `_augment()` (includes horizontal flip!) rather than BYOL; raises `ValueError` instead of fabricating zero-batch `R` matrices when `num_samples < max(2, proj_dim)`. |

---

## 8. Optimizer, Gradient, and Parameter-Update Audit (`VERIFIED`)

Implemented explicit regression tests in [`tests/mathematical/test_optimizer_gradient_audit.py`](../tests/mathematical/test_optimizer_gradient_audit.py) (**5/5 passing**):

1. **FedAvg:** Verified `local_train` updates all client parameters with finite gradients while leaving `srv.global_model` untouched until `srv.aggregate()` applies exact $\frac{n_k}{N}$ weights.
2. **FCCL:** Verified `pretrained_teacher` ($\theta^*$) stays bit-identical and `requires_grad=False` across all collaborative & continual steps; `collab_optimizer` & `local_optimizer` persist moments; `prev_teacher` updates to current $\theta^t$ only after `local_continual_step()`.
3. **FCCL+:** Verified both backbone and classifier receive finite gradients during `collaborative_step()` and `local_fntd_step()`; `prev_teacher` remains frozen during loss steps and syncs cleanly at end of local epoch.
4. **FedHARM:** Verified across **all four** architectures (`SimpleCNN`, `ResNetMini`, `MobileNetMini`, `EfficientNetMini`) that `extract_shared_descriptors()` performs `torch.autograd.grad(..., retain_graph=True)` without modifying model parameters or leaving `.grad` buffers, while `align_on_shared()` updates both feature blocks and classifier weights cleanly.
5. **FedFoA:** Verified `local_ssl_epoch()` updates backbone/projector layers via persistent SGD momentum while keeping `model.classifier` frozen (`grad=None`, weights bit-identical); verified `_fit_and_eval_linear_probe()` keeps the SSL encoder bit-identical while fitting only the linear probe head cleanly.

---

## 9. Metrics and Statistical Integrity (`VERIFIED`)

- **Classification metrics (`src/simulation/evaluation.py`):** Accuracy, macro-F1, weighted-F1, balanced accuracy, per-class precision/recall/F1, confusion matrices, ECE, Brier, and ROC-AUC (explicitly `None` when undefined).
- **`A_Intra` & `A_Inter` (`src/experiments/real_2d/metrics.py`):** Exact Eqs. (8–9) / (21–22) verified on $3\times 3$, nontrivial multi-client $2\times 2$ (4 clients), and $1\times 1$ (`a_inter_avg=None`).
- **Statistical Unit & Student-$t$ CIs:** `aggregate_real_2d_seed_results()` summarizes across independent seeds (`df = n - 1`, `t.ppf(0.975, df)`); $n=1$ explicitly sets CIs/SD/SE/`t_crit` to `None` (`undefined_n1`).
- **Communication & Timing Separation:** Algorithmic upload/download bytes separated cleanly from `proxy_provisioning_bytes`, `shared_subset_provisioning_bytes`, and `modeled_control_metadata_bytes`.

---

## 10. Reproducibility Audit (`VERIFIED` within `num_workers=0` CPU Scope)

- `Real2DExperimentConfig.validate()` enforces `num_workers == 0`, `download == False`, and unique `config_fingerprint()`.
- Regression fix applied to `_deterministic_split_fingerprint()` so `split_fingerprints["train"]` is invariant to stochastic `WeakTransform._gen` consumption (`test_deterministic_split_fingerprint_ignores_stochastic_rng` passes).
- Determinism across identical seeds and divergence across distinct seeds verified in `test_determinism_identical_seeds_and_target_test_isolation`. Cross-GPU/OS bitwise determinism is explicitly `NOT VERIFIED`.

---

## 11. Computational Resource Readiness (Measured Shapes vs Theoretical Estimates)

| Dataset | Full Samples (`train` + `test`) | Raw uint8 Tensor Memory (**Calculated Exact**) | Float32 Materialized (**Calculated Exact**) | Pilot Notes / Risk |
| :--- | :--- | :--- | :--- | :--- |
| **MNIST** | `60,000 + 10,000` (`1x28x28`) | `52.34 MiB` (`54.88 MB`) | `209.35 MiB` | Low RAM; fast CPU training |
| **USPS** | `7,291 + 2,007` (`1x16x16`) | `2.27 MiB` (`2.38 MB`) | `9.08 MiB` | Minimal RAM; watch `FedFoA` `proj_dim` on skewed client partitions |
| **SVHN** | `73,257 + 26,032` (`3x32x32`) | `290.89 MiB` (`305.02 MB`) | `1,163.54 MiB` | Largest sample count; CPU wall-time dominant under single-thread `set_seed()` |
| **CIFAR-10** | `50,000 + 10,000` (`3x32x32`) | `175.78 MiB` (`184.32 MB`) | `703.13 MiB` | **Proxy RAM risk:** `UnlabeledProxyDataset` over all 50k allocates `~732.4 MiB` (`uint8 + float32`). Cap proxy pool `<= 5,000` (`~73.2 MiB`). |

- **Measured Model Profiles (`create_client_profile`):** `SimpleCNN` (`152,074` params, `0.5809 MiB` @ 3ch), `ResNetMini` (`835,162` params, `3.1944 MiB`), `MobileNetMini` (`9,322` params, `0.0378 MiB`), `EfficientNetMini` (`47,986` params, `0.1903 MiB`).
- **Theoretical Runtime Hazard (NOT measured on real data):** Single-threaded `torch.set_num_threads(1)` (`utils.py:L21`) combined with `FedHARM`'s double backward (`autograd.grad(retain_graph=True)` across every shared batch per align epoch) will make unbudgeted full-SVHN or large-$|C|$ `FedHARM` runs expensive on CPU.

---

## 12. Research Publication Readiness Matrix

| Algorithm | Paper Fidelity | Architectural / Hyperparam Deviations | Dataset Deviations | Current Validation Evidence | Safe Claims / Forbidden Claims |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FedAvg** | High (core SGD + weighted avg) | `SimpleCNN` vs paper CNNs; stateless round optimizer | Synthetic / offline fixtures only | Unit-tested + Fixture-validated (`NOT` Real-dataset) | Safe: clean homogeneous baseline.<br>Forbidden: real-world domain superiority. |
| **FCCL** | High core Eq.(1–7) | `Mini` CNNs; cyclic mini-batch proxy schedule | Offline fixtures (`CIFAR-10` vs `CIFAR-100`/`ImageNet` + `SYN`) | Unit + Math + Fixture-validated | Safe: faithful Eq.(1–9) objective implementation.<br>Forbidden: CVPR 2022 accuracy reproduction. |
| **FCCL+** | Moderate-High (all 3 modules present) | `Mini` CNNs; asymmetric `weak->strong` proxy views; Digits horizontal flip off | Offline fixtures (`CIFAR-10` proxy; 3 digits without `SYN`) | Unit + Math + Fixture-validated | Safe: verified FCCM+FISL+FNTD equations & heterogeneous head compatibility.<br>Forbidden: TPAMI 2024 SOTA benchmark claims. |
| **FedHARM** | Reduced-Scale Variant | Fixed `Adam(0.001)` vs One-Cycle LR; small epochs/pool | Fixtures only | Unit + Math + Gradient + Fixture-validated | Safe: explicitly labeled reduced-scale variant.<br>Forbidden: ECCV 2024 full reproduction. |
| **FedFoA** | Moderate (QR/SVD faithful; objective adapted) | NT-Xent (`_augment` flip) vs BYOL; single post-SSL linear probe | Fixtures; requires `num_samples >= max(2, proj_dim)` | Unit + Math + Gradient + Fixture-validated | Safe: strict QR validation, Procrustes math & deterministic probe.<br>Forbidden: superior to supervised/proxy methods across supervision groups. |

---

## 13. Verified Defects & Task 16.1 Fixes Applied

1. **Fixed:** `_deterministic_split_fingerprint()` in `src/experiments/real_2d/runner.py` previously called `compute_dataset_fingerprint(train_sub)` on stochastic `TransformedSubset(WeakTransform)`, consuming RNG state. Fixed to hash the underlying immutable `Subset` cleanly (with regression test).
2. **Fixed:** `_run_cross_domain_transfer()` omitted `tgt_test_sub` from `validate_disjoint_image_hashes`. Added `extra_disjoint_sets=(tgt_test_sub,)` so target test collision with source/proxy is explicitly checked.
3. **Fixed:** Added `protocol_fidelity` documentation block on `FCCL+` outputs matching `FedHARM`'s explicit variation logging.

---

## 14. Remaining Blockers & Conditions Before Real-Data Pilot

1. **Staged Local Datasets (`BLOCKER` until downloaded by user authorization):** Real archives (`MNIST`, `USPS`, `SVHN`, `CIFAR-10`) are absent; real parser end-to-end validation against canonical upstream files is `NOT VERIFIED`.
2. **Proxy Size & Multi-Domain Normalization Policy:** Add a pilot sample cap (`max_proxy_samples = 5000`) when using `CIFAR-10` as external proxy and explicitly set `normalization_policy` (`explicit_01_range` or native `CIFAR-10` stats) rather than inheriting domain-0 (`MNIST`) normalization stats.
3. **USPS Dense Index Validation Hardening (Non-blocking hardening):** Verify libsvm feature indices `1..256` explicitly when reading real `usps.bz2` / `usps.t.bz2`.
4. **CPU Wall-Clock Pilot Sizing:** Run 1 single-seed real pilot (`rounds=3..5`, capped $|C|$ / $N_0$) first before 5-seed runs to establish measured CPU timings.

---

## 15. Recommended Next Tasks

1. **Task 18 (Pre-Pilot Hardening & Dataset Staging Gate):** Implement bounded external proxy sampling (`proxy_max_samples=5000`), dedicated proxy normalization handling in multi-domain runs, and explicit USPS `1..256` feature-index validation; upon user authorization, download and checksum-verify real `MNIST`, `USPS`, `SVHN`, and `CIFAR-10` archives.
2. **Task 19 (Single-Seed Real-Data Sanity Pilot):** Run 1 controlled pilot seed (`seed=42`) on real digits + centralized sanity check to measure actual accuracy, RAM, and wall-clock CPU runtime before authorizing any 5-seed real benchmark.
