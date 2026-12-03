# Reproducibility Infrastructure (`FL_Research_Lab`)

## 1. Randomness Control
- **Centralized Seeding (`src/implementation/common/utils.py`):**
  - `set_seed(seed, single_thread=True, deterministic_algorithms=False)` sets `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic = True`, and `cudnn.benchmark = False`.
  - `make_generator(seed + client_id)` ensures deterministic `DataLoader` shuffling per client.
  - `FedAvgServer.select_clients(..., rng=...)` uses a seeded `np.random.Generator` for client sampling.
  - `capture_rng_state()` and `restore_rng_state()` save/restore Python, NumPy, PyTorch CPU, and CUDA RNG states.
- **Documented Nondeterministic Operations:**
  - Multi-threaded CPU reductions (`single_thread=False` used for interactive UI responsiveness) and certain CUDA atomic scatter/reduction kernels (`scatter_add_`, `F.interpolate` trilinear backward on GPU) can introduce minor floating-point order nondeterminism across different hardware/driver versions.

## 2. Experiment Configuration & Tracking
- Version-controlled configs live in `configs/` (e.g., `configs/prototype_config.json`).
- Every run stores `experiment_id`, UTC `timestamp_utc`, `git_commit` SHA, `config_hash` (SHA-1), `dataset_fingerprint` (SHA-256), `metadata` (Python/PyTorch/NumPy/device), `history`, `final_test_metrics`, and SQLite records in `results/experiments.db`.

## 3. Resumable Checkpoints
- `src/experiments/reproducibility.py`:
  - `save_resumable_checkpoint(...)` saves `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `rng_state`, and `round`.
  - `load_resumable_checkpoint(...)` restores all four states to resume interrupted training identically.

## 4. Environment Reproduction (Windows PowerShell)
- Dependencies: `requirements.txt` and `pyproject.toml`.
- Compatibility check: `python -c "from src.experiments.reproducibility import check_environment_compatibility; print(check_environment_compatibility())"`.
- **CPU Execution:** `prefer_gpu=False` (or automatic fallback when `torch.cuda.is_available() == False`).
- **CUDA Execution:** Install CUDA-enabled PyTorch wheel matching your NVIDIA driver (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`) and set `prefer_gpu=True`.

## 5. Reproduction & Artifact Export Command
```powershell
python -m src.experiments.reproducibility --from-result results/prototype_run.json --export-dir results/reproduced_proto
```
Exports `config.json`, `metrics.csv`, `training_history.json`, `reproduced_checkpoint.pt`, `environment_manifest.json`, and `research_report.md`.
