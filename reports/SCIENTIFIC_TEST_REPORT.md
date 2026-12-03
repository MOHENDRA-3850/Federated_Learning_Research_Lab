# Scientific Test Report (`reports/SCIENTIFIC_TEST_REPORT.md`)

**Execution Timestamp:** 2026-11-28  
**Environment:** Windows, Python `3.14.0`, PyTorch `2.9.1+cpu`  
**Command Executed:** `python -m unittest discover -s tests -v`  
**Summary:** **PASS: 60** | **FAIL: 0** | **SKIPPED: 0** | **Runtime: 83.665s** (`ResourceWarning: unclosed database` observed on `sqlite3.Connection` in API tests).

---

## 1. Executed Test Suites by Category

| Category | Test Module(s) | Cases | Result |
|---|---|---:|---|
| 1. Unit Tests | `tests/unit/test_datasets_and_eval.py`, `tests/unit/test_heterogeneous_registry.py` | 5 | **PASS (5/5)** |
| 2. Integration Tests | `tests/integration/test_api_and_db_lifecycle.py` | 2 | **PASS (2/2)** |
| 3. Mathematical Invariant Tests | `tests/mathematical/test_fedavg_and_cka_math.py`, `test_scientific_matrices.py`, `test_fccl_fccl_plus_audit.py`, `test_fedfoa_audit.py`, `test_fedharm_audit.py`, `test_mapseg_audit.py`, `test_algorithm_negative_cases.py` | 27 | **PASS (27/27)** |
| 4. Research Algorithm Tests | `tests/mathematical/test_fccl_and_fccl_plus.py`, `test_fedharm_and_fedfoa.py`, `test_mapseg_3d.py` | 6 | **PASS (6/6)** |
| 5. Data Integrity Tests | `tests/test_data_leakage.py`, `tests/test_evaluation_integrity.py` | 6 | **PASS (6/6)** |
| 6. Reproducibility Tests | `tests/reproducibility/test_determinism.py`, `tests/test_federated_metrics.py` | 3 | **PASS (3/3)** |
| 7. End-to-End Experiment Tests | `tests/test_prototype.py`, `tests/test_visualization_and_api.py`, `tests/test_benchmark_and_ablation.py` | 11 | **PASS (11/11)** |
| **Total Executed** | **All 17 test modules under `tests/`** | **60** | **PASS (60/60)** |

---

## 2. Explicit NOT RUN Scope (Never Marked as Passed)
| Scope | Status | Reason |
|---|---|---|
| Real external image benchmarks (`MNIST`, `USPS`, `SVHN`, `CIFAR10`, `CIFAR100`, `Office31`, `Office-Home`) | **NOT RUN** | Dataset downloads gated on explicit user confirmation (`src/datasets/catalog.py`) and CPU-only compute (`2.9.1+cpu`). |
| Real 3D clinical segmentation (`MMWHS_CT_MRI`, 3D Brain MRI) | **NOT RUN** | Requires licensed manual dataset download and GPU compute. |
