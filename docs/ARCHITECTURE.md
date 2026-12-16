# System Architecture (`FL_Research_Lab`)

## 1. Pure Python Research Engine
1. **Dataset Pipeline (`src/datasets/`):**
   - `load_synthetic_splits` (`src/datasets/download.py`) provides disjoint `(train, val, test)` splits for homogeneous `FedAvg`.
   - `load_synthetic_four_way_splits` and `split_four_way_pool` (`src/datasets/download.py`) provide strictly disjoint **4-way splits (`train_sub`, `proxy_sub`, `val_sub`, `test_ds`)** for heterogeneous benchmarks and ablations:
     - **Unlabeled Public Proxy (`UnlabeledProxyDataset`):** Strips all labels (`x_pub` images only) for `FCCL` and `FCCL+`.
     - **Labeled Shared Subset:** Preserves `(x_shared, y_shared)` strictly for `FedHARM` per Kastellos et al. (ECCV 2024 Sec. 3.1 & Alg. 1), disjoint from `val_sub` and `test_ds`.
     - **Public-Data-Free / Standard:** `FedFoA` (self-supervised QR/SVD + linear probe on `train_sub`), `FedAvg` (parameter averaging), and `MAPSeg` (unlabeled 3D target adaptation) do not consume `proxy_sub`.
   - `build_federated_partitions` (`src/datasets/partitioning.py`) partitions `train_sub` across clients (`iid`, `dirichlet`, `quantity_skew`, `domain_shift`); `src/datasets/validation.py` enforces index and pixel-byte disjointness (`validate_disjoint_splits`, `validate_disjoint_image_hashes`); `src/datasets/catalog.py` gates external downloads behind `confirm_download=True`.
2. **Homogeneous Federated Training Loop (`src/simulation/simulator.py`):**
   - Strictly restricted to homogeneous `FedAvg` configurations (raises `ValueError` upfront if heterogeneous client models are supplied).
   - `FedAvgServer.select_clients` samples participating clients per round using a seeded `np.random.Generator`.
   - `FedAvgClient.local_train` trains on private client data and returns weights, `train_loss`, `train_accuracy`, `bytes_sent`, and `compute_time_sec`.
   - `FedAvgServer.aggregate` delegates to `fedavg_aggregate` (`src/simulation/aggregation.py`) with strict shape, finite-value, and integer-buffer policies.
   - Validation evaluation (`val_loader`) selects `best_state_dict`; `test_loader` is evaluated **once** at completion (`test_accuracy`/`test_loss` remain `None` during rounds).
3. **Heterogeneous & 3D Research Orchestration (`src/implementation/` & `src/experiments/`):**
   - `src/implementation/common/`: `models.py`, `model_registry.py` (`create_client_profile`, `inspect_model_layers`), `feature_extractor.py`, `knowledge_transfer.py`, `data.py`, `utils.py`.
   - Independent paper modules executed via `src/experiments/benchmark/` and `src/experiments/ablation/`: `fccl/`, `fccl_plus/`, `fedharm/`, `fedfoa/`, and 3D `mapseg/`.
4. **Scientific Matrices & Reporting (`src/visualization/`):**
   - `matrices.py` computes `Linear CKA`, `Pearson correlation`, and `cosine similarity` with explicit zero-variance `NaN` masking.
   - `generate_plots.py` and `reports.py` render 300-DPI PNG/SVG/PDF plates, CSVs, and reproducible Markdown experiment reports from saved JSON outputs.

## 2. Completely Static Research Showcase (`web/frontend/`)
- **Archive Publishing Workflow (`src/experiments/publish_archives.py` -> `generateArchiveManifest.mjs`):**
  - Offline CLI publisher validates completed JSON results in `results/` and `results/benchmarks/`, rejects failed/incomplete/conflicting runs, detects SHA-256 and canonical config duplicates, defaults to `--dry-run`, and copies explicitly published JSONs to `web/frontend/public/research-experiments/`.
  - During `npm run dev` or `npm run build`, `web/frontend/scripts/generateArchiveManifest.mjs` scans `web/frontend/public/research-experiments/*.json` and writes `archive_manifest.json`.
- **Zero-Backend Public Website (`web/frontend/`):**
  - React + TypeScript + Vite + Three.js SPA deployed cleanly on Netlify (`netlify.toml`).
  - Loads precomputed archives locally from `/research-experiments/*.json`, dynamically constrains controls to genuinely archived parameter tuples (`experimentsCatalog.ts`), and renders synchronized 2D SVG curves (`ExperimentChart2D.tsx`) and interactive 3D WebGL visualizations (`ExperimentChart3D.tsx`) without any API server or SQLite database.
