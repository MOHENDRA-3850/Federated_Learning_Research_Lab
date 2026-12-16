# Domain-Shift Failure Investigation (`7.5%` Accuracy on 10-Class Task)

## Executive Summary

The instrumented non-IID + domain-shift prototype run (`results/prototype_instrumented_run.json`) records **`7.5%` (`0.075`)** held-out test accuracy (`macro_f1 = 0.0140`, `loss = 2.3247`) on a 10-class task — worse than the `10.0%` uniform random baseline.

**This negative result is genuine and retained without modification.** Controlled ablation experiments (`src/experiments/scripts/investigate_domain_shift.py`, saved in `results/domain_shift_investigation.json` and plotted in `results/figures/domain_shift_failure_investigation.png`) isolate the exact mathematical and algorithmic causes.

---

## 1. Controlled Experimental Matrix

All experiments use `SimpleCNN`, `num_clients=4`, `num_classes=10`, `samples_per_client=200`, `batch_size=32`, `lr=0.01`, `local_epochs=2`, `seed=42`, and `label_noise=0.05` unless explicitly varied for diagnostics.

| Case | Partition | Contrast / Bias | Channel Perm | Rounds | SNR (`amp/noise`) | Test Acc | Macro F1 | Test Loss | Behavior |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `1_no_shift_iid` | IID | `0.00 / 0.00` | No | 5 | `0.65 / 1.0` | **56.5%** | 0.5220 | 1.8305 | Mid-convergence |
| `2_mild_shift_iid` | IID | `0.05 / 0.10` | No | 5 | `0.65 / 1.0` | **61.5%** | 0.5527 | 1.8681 | Mild affine shift tolerated |
| `3_moderate_shift_iid` | IID | `0.15 / 0.25` | No | 5 | `0.65 / 1.0` | **60.0%** | 0.5123 | 1.9486 | Contrast/bias alone tolerated |
| `4_strong_shift_perm_iid` | IID | `0.15 / 0.25` | **Yes** | 5 | `0.65 / 1.0` | **12.0%** | 0.0503 | 2.2683 | Collapses to 2 classes (`[4, 7]`) |
| `5_label_skew_only` | Dirichlet (`0.5`) | `0.00 / 0.00` | No | 5 | `0.65 / 1.0` | **46.0%** | 0.4010 | 1.7852 | Label skew slows FedAvg |
| `6_domain_shift_only` | IID | `0.15 / 0.25` | **Yes** | 5 | `0.65 / 1.0` | **12.0%** | 0.0503 | 2.2683 | Channel perm breaks FedAvg |
| `7_combined_skew_and_shift` | Dirichlet (`0.5`) | `0.15 / 0.25` | **Yes** | 5 | `0.65 / 1.0` | **7.5%** | 0.0140 | 2.3574 | **Total collapse to Class 4 (200/200)** |
| `8_diag_no_shift_12rounds` | IID | `0.00 / 0.00` | No | 12 | `0.65 / 1.0` | **91.0%** | 0.9070 | 0.5292 | Converges with more rounds |
| `9_diag_high_snr_no_shift` | IID | `0.00 / 0.00` | No | 8 | `2.00 / 0.5` | **93.5%** | 0.9326 | 0.4202 | High-SNR ceiling |
| `10_diag_high_snr_with_perm` | IID | `0.15 / 0.25` | **Yes** | 8 | `2.00 / 0.5` | **93.5%** | 0.9326 | 0.5864 | Spatial cue overrides channel perm |
| `11_diag_high_snr_combined` | Dirichlet (`0.5`) | `0.15 / 0.25` | **Yes** | 8 | `2.00 / 0.5` | **85.5%** | 0.8639 | 0.9092 | Recovers when spatial SNR is high |

---

## 2. Root Causes Identified

### Cause 1 (Primary): Conflicting Channel Permutations Across Clients (`np.roll`)
In `src/implementation/common/data.py` (`SyntheticDomainDataset`), class `c` is encoded by both a spatial patch `(base_r, base_c)` and a **channel index** `channel = c % 3`. Under `apply_domain_shift_tensor(images, domain_id)`:
- Client 0 (`domain_id=0`) and Client 3 (`domain_id=3`, `3 % 3 = 0`) keep the original RGB channel order.
- Client 1 (`domain_id=1`) rolls channels by `+1`.
- Client 2 (`domain_id=2`) rolls channels by `+2`.

At the default signal-to-noise ratio (`signal_amp=0.65`, `noise_scale=1.0`), channel identity is a strong discriminative feature. Clients 1 and 2 therefore learn **mutually contradictory conv-filter-to-class mappings** relative to Clients 0 and 3. Averaging their parameters with `FedAvg` cancels class-discriminative channel weights. Removing *only* channel permutation (`3_moderate_shift_iid`) raises accuracy from **`12.0%`** to **`60.0%`**.

### Cause 2: Dirichlet Label Skew (`alpha=0.5`) Amplifies Mode Collapse
In Case 7 (`7_combined_skew_and_shift`), `Dirichlet(alpha=0.5)` creates severe class imbalance across clients (e.g., Client 1 has 64 samples of Class 1 and 44 of Class 4; Client 2 has 44 of Class 7 and 34 of Class 4). When combined with conflicting channel permutations, `FedAvg` collapses completely to predicting **Class 4 for all 200 test samples** (`predicted_class_counts = [0, 0, 0, 0, 200, 0, 0, 0, 0, 0]`), yielding `7.5%` accuracy (the empirical frequency of Class 4 in the test set).

Importantly, per-client local evaluation in Round 5 shows that **clients do learn locally**, even when global `FedAvg` fails:
- **Client 1:** Intra-domain accuracy = **`37.5%`**, Inter-domain accuracy = **`9.0%`**, Unshifted test = **`9.0%`**.
- **Client 2:** Intra-domain accuracy = **`34.5%`**, Inter-domain accuracy = **`8.8%`**, Unshifted test = **`6.0%`**.

### Cause 3: Short Training Horizon (5 Rounds) at Low SNR (`0.65 / 1.0`)
With 5 communication rounds (`local_epochs=2`, `lr=0.01`), even the clean IID baseline (`1_no_shift_iid`) is still mid-convergence at **`56.5%`** (`loss=1.8305`). Extending to 12 rounds (`8_diag_no_shift_12rounds`) reaches **`91.0%`**. Similarly, increasing SNR (`signal_amp=2.0`, `noise_scale=0.5`) makes spatial patch position strong enough to overcome channel permutation (`93.5%` in Case 10, `85.5%` in Case 11).

### Cause 4: BatchNorm Statistics Mismatch & Unshifted Test Domain
`SimpleCNN` uses `BatchNorm2d` layers. Clients 1–3 train on inputs with shifted mean (`bias = 0.25 * (domain_id % 4)`) and contrast (`1.0 ± 0.15`), whereas `val_loader` and `test_loader` use unshifted `domain_id=0` inputs. Averaging `BatchNorm2d` running means/variances via `FedAvg` degrades inference on unshifted test data.

---

## 3. Scientific Conclusion

1. **The `7.5%` result is NOT an evaluation bug.** `evaluate_classifier`, label generation, and partitioning are functioning correctly.
2. **The failure is a genuine, reproducible demonstration of why naive parameter averaging (`FedAvg`) fails under severe feature-space covariate shift (channel permutation) combined with Dirichlet label skew.**
3. **This motivates personalized / representation-alignment / knowledge-distillation FL methods** (such as `FCCL`, `FCCL+`, `FedHARM`, `FedFoA`, and `FedBN`) rather than modifying data or labels to artificially inflate `FedAvg` scores.
