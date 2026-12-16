# Research Note: Single-Seed MNIST Pilot & Supervision Asymmetry Analysis

**Date:** 2026-12-16 (Synthesizing Tasks 18–29)
**Source Artifacts:** `results/real_data_pilot_mnist_v1/per_method/{fedavg,fccl,fccl_plus,fedharm}_pilot.json`
**Scope Disclaimer:** Exploratory single-seed execution (`seed = 42`, `rounds = 3`, `local_epochs = 1`, `alpha = 0.5`, single-domain `K = 1` MNIST). **No statistical significance or universal ranking is claimed from `n = 1`.** `FedFoA` on MNIST remains **`NOT RUN`**.

---

## 1. Experimental Parity & Split Guarantees
- All four completed pilots share identical SHA-256 verified validation (`12,000` samples, digest `d556f6f9a1be`) and held-out test (`10,000` samples, digest `1fddeb7964c4`) partitions from official MNIST (`60,000` train / `10,000` test, zero inter-split image hash collisions).
- **Important Difference in Private Training Pool Size:**
  - `FedAvg` receives `48,000` private client training samples (`0` proxy samples) and exchanges consensus `SimpleCNN` parameters (`151,498` params, `14,562,624 B` / `13.89 MiB` algo traffic).
  - `FCCL`, `FCCL+`, and `FedHARM` carve `5,000` shared proxy samples out of the training budget (`42,000` private samples partitioned across `SimpleCNN`, `ResNetMini`, `MobileNetMini`, and `EfficientNetMini`, `1,042,960` parameters combined).

## 2. Empirical Results Summary (`seed = 42`)

| Method | Supervision Group | Pooled Test Acc | Macro F1 | Balanced Acc | ROC-AUC OvR | ECE | Brier | Algo Comm | Provisioning |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg** | Group A (Homogeneous `SimpleCNN`) | `0.9736` | `0.9734` | `0.9735` | `0.9997` | `0.0128` | `0.0387` | `13.89 MiB` (`24 tx`) | `0 B` |
| **FCCL** | Group B (Unlabeled Proxy, `96` unique) | `0.8127` | `0.8066` | `0.8098` | `0.9655` | `0.0223` | `0.2754` | `0.029 MiB` (`30,720 B`) | `1.15 MiB` (`1,204,224 B`) |
| **FCCL+** | Group B (Unlabeled Proxy, `W+S`, `96` unique) | `0.8393` | `0.8351` | `0.8361` | `0.9776` | `0.0729` | `0.2266` | `0.120 MiB` (`125,952 B`) | `1.15 MiB` (`1,204,224 B`) |
| **FedHARM** | Group C (`5,000` Labeled Shared $\times 3$ rds) | `0.9724` | `0.9721` | `0.9721` | `0.9993` | `0.0292` | `0.0464` | `878.91 MiB` (`3,768 tx`) | `59.97 MiB` (`62,880,000 B`) |

## 3. Per-Client Heterogeneity Findings
1. **`FCCL` -> `FCCL+` Within Group B:** Under matched `96` unique unlabeled proxy samples (`3 × 32`), `FCCL+` improved pooled accuracy (`0.8127 -> 0.8393`, `+2.66 pp`) and calibration (`Brier 0.2754 -> 0.2266`), elevating three of four heterogeneous backbones and sharply boosting compact learners:
   - `FCCL` client test accuracies: `SimpleCNN 0.8629`, `ResNetMini 0.8681`, `MobileNetMini 0.7545`, `EfficientNetMini 0.7653` (`std = 0.0530`).
   - `FCCL+` client test accuracies: `SimpleCNN 0.8777`, `ResNetMini 0.8754`, `MobileNetMini 0.7655`, `EfficientNetMini 0.8386` (`std = 0.0453`).
   - Notice compact `EfficientNetMini` (`47,554` params) gains `+7.33 pp` (`0.7653 -> 0.8386`) under `FISL + FNTD`.
2. **Why `FedHARM` Cannot Be Compared Directly to `FCCL`/`FCCL+`:**
   - `FedHARM`'s `0.9724` accuracy (`SimpleCNN 0.9730`, `ResNetMini 0.9854`, `MobileNetMini 0.9553`, `EfficientNetMini 0.9757`) reflects **full supervised cross-entropy + descriptor alignment over all `5,000` labeled shared samples per round** (`1,884` extraction + `1,884` alignment batches across `3` rounds, `1538.29s` runtime, `878.91 MiB` algorithmic communication — roughly **`7,317×` more bandwidth than `FCCL+`** and **`30,000×` more than `FCCL`**).
   - Both variants intentionally operated as documented reduced-scale configurations (`reduced_scale` vs. full paper `10`-round / `25`-epoch schedules).

## 4. Concrete Next Priorities
1. Execute **`FedFoA` MNIST pilot (`seed=42`)** using the exact shared split metadata (`val = d556f6f9a1be`, `test = 1fddeb7964c4`).
2. Scale to **3–5 independent seeds** on MNIST and run multi-domain `MNIST + USPS + SVHN` to populate `A_Inter` (`K >= 2`).
3. Keep `FCCL+` and `FedHARM` reported in separate supervision tables (`Group B` vs. `Group C`).
