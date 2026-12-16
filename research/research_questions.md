# Core Research Questions (`Federated_Learning_Research_Lab`)

These research questions define the ongoing investigative agenda of the laboratory and explicitly separate **questions answered with verified evidence** from **open hypotheses requiring unexecuted multi-seed or multi-domain experiments**.

---

## RQ1 — Heterogeneous Knowledge Transfer Without Parameter Averaging
> **Question:** How effectively can heterogeneous client backbones (`SimpleCNN` 128-D, `ResNetMini` 256-D, `MobileNetMini` 64-D, `EfficientNetMini` 96-D — an `89.6x` parameter span on 1-channel MNIST) collaborate under non-IID Dirichlet partitioning (`alpha = 0.5`) without touching `state_dict` averaging?

- **Current Verified Evidence:**
  - `FCCL`, `FCCL+`, and `FedHARM` all converge cleanly above random baseline on single-seed real MNIST (`0.8127`, `0.8393`, and `0.9724` pooled test accuracy at `seed=42`, `rounds=3`) without averaging heterogeneous parameters (`results/real_data_pilot_mnist_v1/`).
  - Heterogeneous failure of homogeneous `FedAvg` is explicitly enforced via a fail-fast `ValueError` guard (`src/simulation/simulator.py`).
- **Open Work:** Multi-seed confidence intervals on real 2D datasets and per-backbone ablation across weaker vs. stronger local capacities (`MobileNetMini` `9,034` params vs. `ResNetMini` `834,874` params).

---

## RQ2 — Impact of Public Proxy Supervision Regime & Sampling Budget
> **Question:** What is the scientific and communication cost trade-off between **unlabeled proxy distillation** (`FCCL` / `FCCL+`, Group B) versus **labeled shared-subset alignment** (`FedHARM`, Group C) versus **public-data-free geometric correlation calibration** (`FedFoA`, Group D)?

- **Current Verified Evidence:**
  - On frozen 5-seed synthetic `rebaseline_proxy_v2/`, under identical `55`-sample proxy budget and `10` rounds, `FedHARM` (`28.12% ± 4.04%`, `32.23 MB` algo comm) exceeds `FCCL` (`22.88% ± 3.85%`, `0.0977 MB`) and `FCCL+` (`22.19% ± 4.02%`, `0.4004 MB`), while public-data-free `FedFoA` scores `14.50% ± 5.22%` (`0.3273 MB`) under limited `384`-sample supervised linear probing.
  - On single-seed MNIST (`seed=42`, `3` rounds), `FedHARM` (`0.9724` acc) consumes `5,000` **labeled** shared samples iterated completely each round (`1,884` extract + `1,884` align batches, `878.91 MiB` algo comm + `59.97 MiB` provisioning), whereas `FCCL` (`0.8127`) and `FCCL+` (`0.8393`) observe only `96` unique **unlabeled** proxy samples (`3 × 32`, `0.029 MiB` / `0.120 MiB` algo comm). Comparing raw test accuracies without normalizing for label supervision and multi-thousandfold bandwidth asymmetry is scientifically invalid.
- **Open Work:** Controlled proxy-budget & label-availability parity ablations on real image datasets and completing `FedFoA` MNIST evaluation.

---

## RQ3 — Data Isolation, Validation Leakage & Proxy Normalization Sensitivity
> **Question:** Does enforcing strict four-way split isolation (`train`, `proxy`, `val`, `test` with SHA-256 deduplication) and explicit external proxy normalization policies (`native_proxy_normalization` vs. `unit_interval_normalization` vs. `explicit_shared_normalization`) prevent optimistic accuracy inflation and cross-domain corruption?

- **Current Verified Evidence:**
  - Task 6 eliminated validation-to-proxy leakage present in pre-fix `results/benchmarks/`. Post-fix `results/rebaseline_proxy_v2/` provides uncontaminated baselines (`eval_events == 1` enforced by `tests/test_evaluation_integrity.py` and `tests/test_proxy_data_integrity.py`).
  - Task 17.1–17.3 resolved silent domain-0 normalization inheritance for external `CIFAR-10` proxies (`tests/unit/test_proxy_normalization_and_memory.py`).
- **Open Work:** Empirical sensitivity measurement of external `CIFAR-10` proxy normalization policies during full multi-domain `MNIST + USPS + SVHN` runs.

---

## RQ4 — Channel-Permuted Domain Shift & Local Intra-Domain Forgetting
> **Question:** Why do homogeneous `FedAvg` models collapse severely (`56.5% -> 7.5%` in controlled ablation) under simultaneous Dirichlet label skew and channel-permuted covariate shift, and do FISL/FNTD (`FCCL+`) and gradient-saliency descriptors (`FedHARM`) stabilize cross-domain accuracy $A_{\text{Inter}}$?

- **Current Verified Evidence:**
  - Synthetic ablation (`results/domain_shift_investigation.json`) quantifies a `−49.0 pp` collapse under channel permutation + `alpha=0.5` label skew.
  - `src/experiments/real_2d/metrics.py` verifies `A_Intra` and `A_Inter` definitions on offline multi-domain fixtures (`K >= 2`).
- **Open Work:** Full multi-domain `MNIST + USPS + SVHN` execution (`A_Inter` was `None` on single-domain `K=1` MNIST).

---

## RQ5 — Gradient Saliency Integrity & 3D Volumetric Domain Adaptation Fidelity
> **Question:** How do structural implementation details (connected autograd softmax saliency $\partial p_j^c / \partial F_j^b$ in `FedHARM`; masked-voxel-only MAE and bounded GLC cosine normalization in `MAPSeg`) alter optimization stability and downstream representation alignment?

- **Current Verified Evidence:**
  - Task 26 uncovered and repaired a disconnected forward-graph defect affecting `SimpleCNN` and `MobileNetMini` in `FedHARM` (`tests/mathematical/test_fedharm_audit.py`).
  - Task 13 fixed `MAPSeg`'s full-volume MAE denominator and `glc_cosine_loss` normalization (`tests/mathematical/test_mapseg_mae_and_optimizers.py`).
- **Open Work:** Evaluating full clinical `3D MMWHS_CT_MRI` adaptation once GPU compute and licensed volumes are available.
