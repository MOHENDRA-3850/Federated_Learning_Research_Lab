# MNIST Controlled Real-Data Federated Learning Pilot Report (`real_data_pilot_mnist_v1`)

- **Dataset:** Official MNIST (`60,000` train, `10,000` test, `28x28` grayscale, labels `0..9`)
- **Seed:** `42` (1 exploratory real-data pilot seed; NOT multi-seed benchmark)
- **Clients / Partition:** `4` clients, `dirichlet` (`alpha=0.5`), `rounds=3`, `local_epochs=1`, `batch_size=32`, `num_workers=0`, `device=cpu`
- **Execution Environment:** Python `3.14.0`, PyTorch `2.9.1+cpu`, torchvision `0.24.1+cpu`

> **Supervision-Group Non-Equivalence Notice:** Methods belong to 4 distinct supervision/architectural groups and are reported together for infrastructure validation rather than head-to-head winner claims.

## 1. Per-Method Classification & Federated Metrics

| Method | Group | Status | Test Acc | Macro F1 | Balanced Acc | ECE | ROC-AUC | Algo Comm (MiB) | Train / Eval Time (s) | RSS After (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg** | `homogeneous_supervised_no_proxy` | COMPLETED | 0.9736 | 0.9734 | 0.9735 | 0.0128 | 0.9997 | 13.888 | 282.78 / 101.46 | 402.5 |
| **FCCL** | `heterogeneous_unlabeled_public_proxy` | COMPLETED WITH LIMITATIONS | 0.8127 | 0.8066 | 0.8098 | 0.0223 | 0.9655 | 0.029 | 1066.72 / 289.08 | 271.2 |
| **FCCL+** | `heterogeneous_unlabeled_public_proxy` | COMPLETED WITH LIMITATIONS | 0.8393 | 0.8351 | 0.8361 | 0.0729 | 0.9776 | 0.120 | 680.99 / 278.70 | 324.3 |
| **FedHARM** | `heterogeneous_labeled_shared_subset_reduced_variant` | COMPLETED WITH LIMITATIONS | 0.9724 | 0.9721 | 0.9721 | 0.0292 | 0.9993 | 878.906 | 1223.24 / 279.98 | 241.0 |
| **FedFoA** | `heterogeneous_public_data_free_ssl` | NOT RUN | — | — | — | — | — | — | — | — |

## 2. Diagnostic Integrity & Isolation Verification

- **Test Evaluations Per Loader:** Verified `len(eval_events) == 1` across every completed method (`10,000` held-out test set untouched until final eval).
- **Proxy Label Isolation:** `UnlabeledProxyDataset` (`FCCL`, `FCCL+`) verified label-free (`hasattr(labels)==False`).
- **Four-Way Split Dedup & SHA-256 Check:** Zero train/test content collisions; zero internal duplicates.
- **Lazy Scheduling Active:** `retained_schedule_tensor_bytes == 0` for all proxy-using methods (`FCCL`, `FCCL+`, `FedHARM`).

## 3. Artifacts Generated in `results/real_data_pilot_mnist_v1/`

- `mnist_dataset_provenance.json`
- `mnist_preflight_report.json`
- `mnist_experiment_config.json`
- `mnist_pilot_results.json`
- `mnist_resource_usage_report.json`
- `mnist_failure_and_warning_log.json`
- Confusion matrix and summary figures under `figures/`
