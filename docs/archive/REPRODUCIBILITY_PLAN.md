# Reproducibility Plan

## 1. Deterministic Execution Controls
- **Seeding:** `src/implementation/common/utils.py` (`set_seed(seed, single_thread=...)`) sets `random`, `numpy`, `torch.manual_seed`, `cudnn.deterministic=True`, and `cudnn.benchmark=False`.
  - *Note:* `web/backend/services/experiment_service.py` uses `single_thread=False` for interactive UI responsiveness while keeping `seed` deterministic on CPU.
- **Data Splits:** `src/datasets/download.py` (`load_synthetic_splits`) creates deterministic disjoint `train`, `val`, and `test` splits (`seed` and `seed + 1000`).
- **Partitioning:** `src/datasets/partitioning.py` (`partition_iid`, `partition_label_skew`, `partition_quantity_skew`) raises `ValueError` instead of silently falling back to IID unless `allow_fallback=True`.

## 2. Provenance & Artifact Traceability
Every experiment stores:
1. Full JSON config + SHA-1 `config_hash` (`results/<exp>.json`).
2. Environment metadata (`python_version`, `torch_version`, `numpy_version`, `device`, `timestamp_utc`).
3. SQLite record in `results/experiments.db` (`web/backend/database.py`) linking `experiment_id` to `result_file`, `checkpoint_file`, `seed`, and `experiment_logs`.
4. Matrix validity masks and metadata (`src/visualization/matrices.py`).

## 3. Exact Reproduction Workflow
- **CLI:**
  ```powershell
  python -m src.simulation.prototype_fedavg --config configs/prototype_config.json
  python -m src.experiments.run_prototype_instrumented
  python -u -m src.experiments.scripts.investigate_domain_shift
  ```
- **API / UI:** `POST /api/experiments/{experiment_id}/reproduce` reads the stored `config` JSON and launches an identical run.
- **Required Improvement:** Pin exact dependency versions in `requirements.txt` / `pyproject.toml` and close SQLite connections cleanly via `contextlib.closing`.
