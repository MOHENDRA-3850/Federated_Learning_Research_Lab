# Research Methodology, Experimental Protocol & Paper Outline

## 1. Research Contribution & Gap Analysis (Step 1)
- **Research Problem:** Standard `FedAvg` fails under combined model heterogeneity, Dirichlet label skew, and covariate domain shift (verified in `docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md`, where `FedAvg` collapses to `7.5%` under channel-permuted domain shift + Dirichlet `0.5`).
- **Existing Limitations & Research Gap:** Prior methods (`FCCL`, `FCCL+`, `FedHARM`, `FedFoA`, `MAPSeg`) address different slices of heterogeneity (public-data logits/similarity, block saliency, public-free QR/SVD SSL, and 3D volumetric UDA), but lack a unified, reproducible, leak-free evaluation harness that separates label skew from domain shift and enforces representation-matrix numerical validity.
- **No Unsubstantiated Novelty Claims:** All 5 implemented research algorithms originate from their cited papers (CVPR 2022, TPAMI 2024, ECCV 2024, TNNLS 2025, CVPR 2024). `src/implementation/proposed/` is `NOT IMPLEMENTED`; therefore, **no algorithmic novelty is claimed yet**. The current contribution is strictly **infrastructure, verification, and failure-analysis tooling**.
- **Alternative Explanations for Current Smoke Results:** On `SyntheticDomainDataset` with `rounds=2` and `samples_per_client=48`, all heterogeneous methods achieve `10.1%–12.7%` (near chance) because 2 communication rounds at SNR `0.65/1.0` are insufficient for convergence—not evidence of method failure on standard benchmarks.

---

## 2. Experimental Protocol (Step 5)
1. **Splits:** Strict `train` / `val` / `test` separation (`src/datasets/download.py`); checkpoint selection uses `val` only; `test` is evaluated once.
2. **Partitions:** Controlled `iid`, `dirichlet` (`label_skew`), `quantity_skew`, and `domain_shift` (`src/datasets/partitioning.py`).
3. **Seeds & Statistics:** 5-seed protocol (`42, 123, 456, 789, 2024`) reporting `mean`, `std`, and `95% CI` (`src/experiments/reliability/runner.py`).
4. **Benchmark & Ablation Tables:** Automated generation in `docs/RESEARCH_BENCHMARKS.md` and `src/experiments/benchmark/reporting.py`.
5. **Reproducibility Appendix & Limitations:** Documented in `docs/REPRODUCIBILITY.md` and `docs/LIMITATIONS.md`.

---

## 3. Future Research Paper Outline (Draft Structure — Pending Empirical Benchmarks)
1. **Introduction:** Motivation for genuinely heterogeneous FL under domain shift.
2. **Related Work:** `FedAvg`, `FCCL`, `FCCL+`, `FedHARM`, `FedFoA`, `MAPSeg`.
3. **Diagnostic Analysis:** Controlled breakdown of `FedAvg` collapse (`7.5%`) under channel permutation vs label skew.
4. **Unified Heterogeneous Framework & Proposed Method:** *(Pending `src/implementation/proposed/` design and implementation)*.
5. **Experimental Setup:** Standard benchmarks (`MNIST`/`USPS`/`SVHN`, `CIFAR-10/100`, `Office-Home`, `MMWHS`), 5 seeds, ablations.
6. **Results & Discussion:** *(Blocked until real-dataset benchmarks are executed)*.
7. **Limitations & Reproducibility Statement:** Honest hardware, privacy, and synthetic-vs-real scope.
