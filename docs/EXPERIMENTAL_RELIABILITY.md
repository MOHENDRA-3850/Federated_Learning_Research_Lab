# Experimental Reliability Overhaul (`FL_Research_Lab`)

## 1. Strict Dataset Separation
- `src/datasets/download.py` provides:
  1. **Three-way `FedAvg` splits (`load_synthetic_splits`):** `train_sub` (client partitions), `val_sub` (round monitoring & `best_state_dict` selection), and `test_ds` (single post-training evaluation).
  2. **Four-way heterogeneous benchmark/ablation splits (`load_synthetic_four_way_splits` / `split_four_way_pool`):** strictly disjoint `train_sub`, `proxy_sub`, `val_sub`, and `test_ds`:
     - **Unlabeled public proxy methods (`FCCL`, `FCCL+`):** receive `UnlabeledProxyDataset(proxy_sub)` exposing image tensors only (zero labels, zero validation contact).
     - **Labeled shared subset method (`FedHARM`):** receives labeled `proxy_sub` (`(x_shared, y_shared)`) disjoint from `val_sub` and `test_ds`, matching Kastellos et al. (ECCV 2024 Sec. 3.1 & Alg. 1).
     - **Public-data-free methods (`FedFoA`, `MAPSeg`):** never use `proxy_sub` (`FedFoA` evaluates via linear probing on `train_sub`).

## 2. Elimination of Metric Contamination
- **Fixed in `src/simulation/simulator.py`, `src/experiments/benchmark/runner.py`, and `src/experiments/ablation/runner.py`:**
  - During training rounds, `history[r]["test_accuracy"]` and `history[r]["test_loss"]` are set to `None` (never copied from `val_accuracy`/`val_loss`).
  - Per-client rows record `local_val_accuracy` and `local_val_loss`, with `local_test_accuracy: None`.
  - `src/visualization/generate_plots.py` labels per-round curves honestly as `"Global Validation Accuracy"` / `"Global Validation Loss"` whenever per-round `test_accuracy` is `None`.

## 3. Configurable Experiment Control & Validity Guards
- Configurable `num_clients`, `rounds`, `local_epochs`, `participation_rate`, `batch_size`, `lr`, `optimizer` (`SGD` / `Adam`), `dirichlet_alpha`, `partition` (`iid`, `dirichlet`, `quantity_skew`), and `model_name` / `client_models` heterogeneity.
- `src/simulation/client.py`, `src/simulation/aggregation.py`, and `src/simulation/evaluation.py` reject empty src/datasets/loaders, negative/zero aggregation weights, and non-finite (`NaN`/`Inf`) losses, logits, or parameters with explicit `ValueError`s.

## 4. Five-Seed Statistical Reporting
- `src/experiments/reliability/runner.py` (`DEFAULT_SEEDS = (42, 123, 456, 789, 2024)`) executes 5 independent seeds and reports `mean`, sample `std`, and `95% CI` (`1.96 * std / sqrt(n)`), storing per-seed configs, round histories, and `client_selection_history`.

## 5. Remaining Limitations
- Multi-seed runs on real downloaded benchmarks (`MNIST`, `CIFAR10`, etc.) remain pending user confirmation to download datasets and run heavy CPU compute.
- Historical JSON files generated prior to this overhaul (`results/prototype_run.json`, `results/prototype_instrumented_run.json`) retain their original schema until re-run.
