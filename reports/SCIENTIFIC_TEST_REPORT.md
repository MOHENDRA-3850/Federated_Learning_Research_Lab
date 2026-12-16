# Scientific Test Report (`reports/SCIENTIFIC_TEST_REPORT.md`)

**Execution Timestamp:** 2026-12-16
**Environment:** Windows, Python `3.14.0`, PyTorch `2.9.1+cpu`, NumPy `2.3.5`
**Command Executed:** `python -m unittest discover -s tests -v`
**Summary:** **PASS: 135** | **FAIL: 0** | **SKIPPED: 0** (30 non-init test modules; zero modifications to frozen `results/rebaseline_proxy_v2/` or `results/real_data_pilot_mnist_v1/`).

---

## 1. Executed Pure Scientific Test Suites by Category

| Category | Test Module(s) | Cases | Result |
|---|---|---:|---|
| 1. Unit, Dataset Adapters, Proxy Memory & Archive Tests (`tests/unit/`) | `test_datasets_and_eval.py` (3), `test_heterogeneous_registry.py` (3), `test_proxy_normalization_and_memory.py` (12), `test_publish_archives.py` (1), `test_real_2d_runner.py` (13), `test_real_dataset_adapters.py` (7) | 39 | **PASS (39/39)** |
| 2. Mathematical Invariants, Paper Audits & Optimizer Tests (`tests/mathematical/`) | `test_algorithm_negative_cases.py` (4), `test_fccl_and_fccl_plus.py` (2), `test_fccl_fccl_plus_audit.py` (4), `test_fedavg_and_cka_math.py` (4), `test_fedfoa_audit.py` (3), `test_fedfoa_qr_validation_and_determinism.py` (5), `test_fedharm_and_fedfoa.py` (2), `test_fedharm_audit.py` (6), `test_mapseg_3d.py` (2), `test_mapseg_audit.py` (3), `test_mapseg_mae_and_optimizers.py` (4), `test_optimizer_gradient_audit.py` (5), `test_optimizer_lifecycle.py` (6), `test_scientific_matrices.py` (6) | 56 | **PASS (56/56)** |
| 3. Reproducibility & Determinism Tests (`tests/reproducibility/`) | `test_determinism.py` (1), `test_full_reproducibility.py` (3) | 4 | **PASS (4/4)** |
| 4. Data Leakage, Evaluation, Proxy & Metrics Integrity (`tests/`) | `test_data_leakage.py` (3), `test_evaluation_integrity.py` (4), `test_federated_metrics.py` (2), `test_proxy_data_integrity.py` (5), `test_scientific_metrics_and_fedfoa.py` (10) | 24 | **PASS (24/24)** |
| 5. End-to-End, Benchmark, Ablation & Visualization (`tests/`) | `test_benchmark_and_ablation.py` (2), `test_prototype.py` (6), `test_visualization.py` (4) | 12 | **PASS (12/12)** |
| **Total Executed** | **All 30 pure scientific test modules under `tests/`** | **135** | **PASS (135/135)** |

*(Enforces strictly disjoint 4-way `(train, proxy, val, test)` splits, SHA-256 content deduplication, `UnlabeledProxyDataset` label isolation for `FCCL`/`FCCL+`, single held-out test pass `eval_events == 1`, Student-$t$ confidence intervals, FedFoA QR/SVD orthogonality + probe determinism, connected Eq. (1) softmax saliency gradients in `FedHARM`, masked-only 3D MAE loss in `MAPSeg`, and offline-first `MNIST`/`USPS`/`SVHN`/`CIFAR-10` adapters.)*

---

## 2. Explicit Empirical Scope & `NOT RUN` Boundaries (Never Claimed as Executed)
| Scope | Status | Reason |
|---|---|---|
| Real `MNIST` exploratory pilot (`seed=42`, 3 rounds, single-domain $K=1$) | **EXECUTED (4/5 methods)** | `FedAvg`, `FCCL`, `FCCL+`, `FedHARM` completed under `results/real_data_pilot_mnist_v1/`; **single seed only (`n=1`, no statistical claims)** |
| Real `MNIST` `FedFoA` pilot | **NOT RUN** | Real-data MNIST execution for `FedFoA` remains pending (`FedFoA` is validated on 5-seed synthetic + unit tests only) |
| Multi-seed real 2D & multi-domain (`MNIST+USPS+SVHN` $A_{\text{Inter}}$, `CIFAR-10/100`, `Office31`, `Office-Home`) | **NOT RUN** | Offline adapters and runners are verified on synthetic fixtures (`tests/unit/`); full-scale real downloads/multi-seed runs await compute/confirmation |
| Real 3D clinical segmentation (`MMWHS_CT_MRI`, 3D Brain MRI) | **NOT RUN** | Requires licensed manual dataset download (`PermissionError` gate) and GPU compute (`96^3` volumes) |
