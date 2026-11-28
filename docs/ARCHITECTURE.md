# System Architecture (`FL_Research_Lab`)

## 1. Client-Server & Training Lifecycle
1. **Dataset Pipeline (`datasets/`):** `load_synthetic_splits` (`datasets/download.py`) produces disjoint `train`, `val`, and `test` splits; `build_federated_partitions` (`datasets/partitioning.py`) partitions `train` across clients (`iid`, `dirichlet`, `quantity_skew`, `domain_shift`); `datasets/validation.py` verifies shape/label integrity and zero overlap.
2. **Federated Training Loop (`simulation/simulator.py`):**
   - `FedAvgServer.select_clients` samples participating clients per round using a seeded `np.random.Generator`.
   - `FedAvgClient.local_train` trains on private client data and returns weights, `train_loss`, `train_accuracy`, `bytes_sent`, and `compute_time_sec`.
   - `FedAvgServer.aggregate` delegates to `fedavg_aggregate` (`simulation/aggregation.py`) with strict shape, finite-value, and integer-buffer policies.
   - Validation evaluation (`val_loader`) selects `best_state_dict`; `test_loader` is evaluated **once** at completion (`test_accuracy`/`test_loss` remain `None` during rounds).
3. **Research Module Architecture (`implementation/`):**
   - `implementation/common/`: `models.py`, `model_registry.py`, `feature_extractor.py`, `knowledge_transfer.py`, `data.py`, `utils.py`.
   - Independent paper modules: `fccl/`, `fccl_plus/`, `fedharm/`, `fedfoa/`, `mapseg/` (never conflating incompatible heterogeneous weights with FedAvg).
4. **Experiment Tracking & Web Layer (`website/backend/` & `website/frontend/`):**
   - Backend is split into `config.py`, `security.py`, `schemas.py`, `database.py` (SQLite `results/experiments.db`), and `services/{registry,experiment,report}_service.py`, exposed via `app.py`.
   - Frontend (`index.html`, `styles.css`, `app.js`) communicates via REST endpoints (`/api/overview`, `/api/algorithms`, `/api/models`, `/api/simulation/*`, `/api/experiments/*`).
