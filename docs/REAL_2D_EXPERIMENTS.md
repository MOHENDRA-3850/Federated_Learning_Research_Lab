# Real-2D Federated Learning & Cross-Domain Experiment Pipeline

This document describes the offline-first real-2D experiment runner implemented in [`src/experiments/real_2d/`](../src/experiments/real_2d/__init__.py) for MNIST, USPS, SVHN, and CIFAR-10.

> **Current Execution Status (Verified Honest Reporting):**
> - **Implemented & Verified on Offline Fixtures:** Adapter loading, strict four-way split isolation, cross-domain compatibility checks, `FedAvg` / `FCCL` / `FCCL+` / `FedHARM` / `FedFoA` orchestration, `A_Intra`/`A_Inter` matrix evaluation, and Student-t multi-seed aggregation have been executed and tested on synthetic format-valid offline fixtures (`tests/unit/test_real_2d_runner.py`).
> - **Not Staged & Not Executed on Full Real Datasets:** Full MNIST, USPS, SVHN, and CIFAR-10 benchmarks have **not** been downloaded (`data/` is not present) and no real-dataset experiment results have been produced or published.

---

## 1. Execution Status Matrix

| Component / Mode | Pipeline Status | Supervision Group | Real Datasets Downloaded? | Multi-Seed Real Run Executed? |
| :--- | :--- | :--- | :--- | :--- |
| Same-domain (`MNIST`, `USPS`, `SVHN`, `CIFAR10`) | Fixture-verified | Method-dependent | No | No |
| Cross-domain pairs (`MNIST <-> USPS`, `MNIST <-> SVHN`) | Fixture-verified | Preprocessing-aligned transfer (no target adaptation) | No | No |
| Multi-domain Digits (`MNIST`, `USPS`, `SVHN` + `CIFAR10` proxy) | Fixture-verified | `FCCL` / `FCCL+` / `FedHARM` / `FedFoA` / `FedAvg` | No | No |

Do **not** compare algorithms across incompatible supervision groups as though they shared equal external information:
1. `homogeneous_supervised_no_proxy`: **FedAvg** (shared architecture, zero proxy)
2. `heterogeneous_unlabeled_public_proxy`: **FCCL**, **FCCL+** (heterogeneous architectures, image-only `UnlabeledProxyDataset`)
3. `heterogeneous_labeled_shared_subset_reduced_variant`: **FedHARM** (`reduced_scale_full_shared_coverage_variant`, labeled shared subset `C`)
4. `heterogeneous_public_data_free_ssl`: **FedFoA** (heterogeneous architectures, self-supervised QR/SVD + linear probe, zero public proxy)

---

## 2. Exact `A_Intra` and `A_Inter` Definitions

Implemented in [`compute_a_intra_and_a_inter`](../src/experiments/real_2d/metrics.py) strictly following:
- **FCCL (CVPR 2022)**, Eqs. (8)–(9), p. 10138
- **FCCL+ (IEEE TPAMI 2024)**, Eqs. (21)–(22), p. 720

Given $K$ participating domain client groups $i \in \{0, \dots, K-1\}$ evaluated against held-out domain test splits $D_j^{\text{test}}$:

- **Intra-domain accuracy** for domain $i$:
  $$\mathcal{A}_i^{\text{Intra}} = \text{Acc}(\theta_i, D_i^{\text{test}}), \qquad \mathcal{A}^{\text{Intra}}_{\text{AVG}} = \frac{1}{K} \sum_{i=0}^{K-1} \mathcal{A}_i^{\text{Intra}}$$
- **Inter-domain accuracy** for domain $i$ ($K \ge 2$):
  $$\mathcal{A}_i^{\text{Inter}} = \frac{1}{K - 1} \sum_{j \neq i} \text{Acc}(\theta_i, D_j^{\text{test}}), \qquad \mathcal{A}^{\text{Inter}}_{\text{AVG}} = \frac{1}{K} \sum_{i=0}^{K-1} \mathcal{A}_i^{\text{Inter}}$$
- **Single-domain (`K = 1`) and Source-to-Target transfer (`MNIST -> USPS`, etc.):**
  $\mathcal{A}^{\text{Inter}}$ is mathematically undefined across trained source domains and is explicitly recorded as `None` (never fabricated from $\mathcal{A}^{\text{Intra}}$ or zero-filled).

---

## 3. Data Isolation & Deterministic RNG Policy

1. **Offline-first adapters:** `Real2DExperimentConfig.validate()` enforces `download=False`. Missing local data raises `FileNotFoundError` rather than falling back to synthetic data.
2. **Four-way sample isolation:** `load_real_four_way_splits()` enforces SHA-256 content-hash deduplication against held-out `test` and internal splits (`train`, `proxy`, `val`, `test`), then `validate_disjoint_splits()` verifies disjoint index sets.
3. **Evaluation transform safety:** `val` and `test` strictly reject stochastic augmentations (`ensure_eval_transform_only()`).
4. **Digit geometry guard:** Horizontal flips are disabled (`allow_horizontal_flip=False`) so mirror-sensitive digits (`2`/`5`, `6`/`9`) remain semantically valid.
5. **Single-process DataLoader isolation (`num_workers=0`):** `Real2DExperimentConfig.validate()` rejects `num_workers != 0` so per-client cloned `WeakTransform`/`StrongTransform` generators stay isolated and reproducible.
6. **Single-pass held-out test guard:** `_TrackedTestDataLoader` rejects test-set access before training ends and restricts held-out evaluation to one final event per test loader.

---

## 3A. Proxy Normalization & Memory Safety Controls

- **No silent domain-0 inheritance:** External proxy normalization uses `proxy_normalization_policy` (`native_proxy_normalization`, `unit_interval_normalization`, or `explicit_shared_normalization`) derived strictly from the proxy adapter or caller-validated `(explicit_proxy_mean, explicit_proxy_std)`, persisted in `result["proxy_normalization"]`.
- **Single-buffer proxy storage & pre-flight RAM guard:** `UnlabeledProxyDataset` keeps a single contiguous `uint8` buffer for real adapters. Before allocation, `estimate_proxy_materialization_bytes()` checks `selected_count * per_sample_bytes + working_batch_bytes <= max_proxy_memory_mb` (assuming CPU float32 per-round working batches and exact raw adapter storage bytes; excludes framework allocator overhead).
- **Deterministic seeded proxy sampling:** When an eligible proxy pool exceeds `max_proxy_samples` (default pilot ceiling `5000`, configurable via `Real2DExperimentConfig`), `select_deterministic_proxy_indices()` samples without replacement using `proxy_selection_seed` (default `config.seed`) and persists counts and seeds inside `data_protocol[*]["proxy_resource_audit"]`.

---

## 4. Paper Fidelity & Explicit Deviations

- **CIFAR-10 proxy vs original FCCL/FCCL+ datasets:** Both FCCL (CVPR 2022) and FCCL+ (TPAMI 2024) use 5,000 unlabeled images from `CIFAR-100`, `ImageNet`, or `Fashion-MNIST` alongside 4 digit domains (`MNIST, USPS, SVHN, SYN`). Using `CIFAR-10` (10 natural object classes, disjoint from digits `0..9`) with `max_proxy_samples=5000` is a **documented experimental variation** (lower inter-class diversity than `CIFAR-100`), **not** a reproduction of the papers' full proxy benchmark.
- **FCCL+ public proxy views:** Computes server consensus logits/similarities on `weak_transform` views and optimizes client alignment on `strong_transform` views (a dual-view consistency variation vs TPAMI 2024 Alg. 1 single-view passes), with `allow_horizontal_flip=False` for digits and per-client mini-CNN classifier heads.
- **FedHARM:** Explicitly tagged `protocol_fidelity.status = "reduced_scale_full_shared_coverage_variant"` (constant Adam `lr=0.001` vs paper One-Cycle LR, smaller shared subset `|C|` and epoch counts).
- **FedFoA:** Retains existing NT-Xent self-supervised objective + `_augment` transform pair (rather than BYOL) and rejects infeasible partitions where client sample count `< max(2, proj_dim)`.
- **Memory-Bounded Lazy Proxy & Resource Accounting:** `FCCL` and `FCCL+` generate proxy batches round-by-round via `LazyProxyRoundSchedule` (`lazy_schedule_retained_batches = 0`), and `FedHARM` streams its shared subset via a lazy `DataLoader` with deterministic per-round transform seed resets rather than pre-stacking all epoch batches in RAM. Every run records `out["resource_accounting"]` across all 10 memory components with explicit `measured` vs `estimated` classification and CPU host RAM vs GPU VRAM separation.
- **MAPSeg:** Remains strictly isolated in its 3D volumetric segmentation pipeline (`src/implementation/mapseg/`) and is not part of this 2D image runner.

---

## 5. Multi-Seed Confidence Intervals

`run_real_2d_multi_seed()` aggregates metrics strictly across **independent random seeds** using `summarize_metric_series()` (`df = n - 1`, two-sided Student-$t$ 95% confidence interval):
- When `n = 1`: `std`, `se`, `t_crit`, `ci95`, `ci95_lower`, `ci95_upper` are all explicitly `None` (`ci_method = "undefined_n1"`).
- Client-level predictions are never pooled as independent statistical replicates for confidence intervals.

---

## 6. Future Real-Dataset Usage (Requires Explicit User Authorization)

Only when explicitly authorized to stage real datasets locally under `data/`:

```python
from src.datasets.adapters import download_benchmark_dataset
# download_benchmark_dataset("MNIST", data_root="data", confirm_download=True)
```

Once datasets are staged locally (`download=False` during runs), unexecuted 5-seed (`42, 123, 456, 789, 2024`) configuration templates are available via:

```python
from src.experiments.real_2d import get_real_2d_confirmatory_templates
templates = get_real_2d_confirmatory_templates(data_root="data")
```
