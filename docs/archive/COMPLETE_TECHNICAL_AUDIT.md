# Complete Technical Audit — `FL_Research_Lab`

**Audit Scope:** Full repository inspection (`README.md`, `requirements.txt`, `pyproject.toml`, `configs/`, `src/implementation/`, `src/simulation/`, `src/experiments/`, `src/visualization/`, `web/backend/`, `web/legacy_frontend/website/`, `tests/`, `docs/analysis/`, `docs/archive/`, `results/`, and the 5 PDFs in `papers/`).  
**Git Status Finding:** `FL_Research_Lab/` does **not** currently have its own `.git` repository (`git status` resolves to the parent user directory `C:\Users\mohen`). Before any major refactor, initialize a dedicated repo inside `FL_Research_Lab/` (`git init`) and create a backup/feature branch.

---

## 1. Implementation Status Inventory

### 1.1 Existing Implemented Features
- **Reproducibility & Utilities (`src/implementation/common/utils.py`):** `set_seed()` (Python, NumPy, PyTorch, `torch.set_num_threads(1)`), `make_generator()`, `get_device()`, `save_checkpoint()`, `load_checkpoint(..., weights_only=True)`, `save_json()`, `count_model_bytes()` (sums over `state_dict().values()`).
- **Debug Dataset & Partitioning (`src/implementation/common/data.py`):** `SyntheticDomainDataset` (noise scale `1.0`, signal `0.65`, spatial jitter `±2` px, `5%` label noise), `apply_domain_shift_tensor()`, `DomainShiftedSubset`, `partition_data_iid()`, `partition_data_dirichlet()` (with `RuntimeWarning` fallback), `compute_class_histogram()`, `make_client_subsets()`.
- **Lightweight CNN Backbones (`src/implementation/common/models.py`):** `SimpleCNN`, `ResNetMini` (with `forward_blocks()`), `MobileNetMini`, `build_model()`.
- **FedAvg Simulation Engine (`src/simulation/base.py`, `src/simulation/prototype_fedavg.py`):** `BaseClient`, `BaseServer`, `PrototypeClient`, `PrototypeServer` (sample-weighted FedAvg + `max` on integer buffers), `run_prototype_simulation(config, instrument=...)`, `linear_cka()`, `extract_client_representations()`, `compute_scientific_matrices()`.
- **Scientific Visualization (`src/visualization/theme.py`, `src/visualization/generate_plots.py`):** Centralized Nature/IEEE 300-DPI theme (`#FFFFFF` bg, `#172B4D` text, `#356AE6` blue, `#159D9A` teal), 25 generated PNGs and 7 CSVs.
- **Backend & Persistence (`web/backend/app.py`):** FastAPI server with SQLite registry (`results/experiments.db`), real PyTorch forward-hook layer introspection (`/api/models/{id}/architecture`), hardware capability check (`/api/system/compute`), repository module map (`/api/system/architecture`), safe path-guarded downloads, and background simulation Start/Stop/Status.
- **Frontend (`web/legacy_frontend/website/`):** 10-page Liquid Glass × Claymorphism SPA (`index.html`, `styles.css`, `network3d.js`, `app.js`) with Three.js 3D Hero/Model/FL visualizations, KaTeX equations, Plotly charts, and Arabic-styled creator attribution.
- **Tests (`tests/test_prototype.py`, `tests/test_visualization_and_api.py`):** 9 passing unit & API tests.

### 1.2 Partially Implemented Features
- **Domain Shift & Heterogeneous Evaluation:** `DomainShiftedSubset` and `intra_domain_accuracy`/`inter_domain_accuracy` exist in `src/simulation/prototype_fedavg.py`, but only for `SyntheticDomainDataset` and homogeneous `FedAvg`—not for real multi-domain benchmarks (Digits, Office-Home) or heterogeneous client models.
- **Experiment Lifecycle Persistence:** `web/backend/app.py` writes live runs to `results/experiments.db`, but `src/simulation/prototype_fedavg.py` CLI runs (`prototype_run.json`, `prototype_instrumented_run.json`) bypass the SQLite database unless seeded at startup.
- **Report Center (`Page 09`):** Generates structured HTML + print-to-PDF and artifact links, but lacks automated statistical significance tests, multi-seed mean ± std tables, and LaTeX export.

### 1.3 Planned Features (Not Implemented)
- **Research Paper Algorithms:** `src/implementation/fccl/`, `src/implementation/fccl_plus/`, `src/implementation/fedharm/`, `src/implementation/fedfoa/`, `src/implementation/mapseg/`, and `src/implementation/proposed/` are empty directories (`0` Python files).
- **Real Benchmark Dataset Loaders:** No `torchvision` loaders for **Digits** (MNIST, USPS, SVHN, SYN), **Office-Caltech / Office-Home**, **CIFAR-10 / CIFAR-100**, or unlabeled public datasets ($D_0$, 5,000 samples).
- **Production Backbones:** No `torchvision.models` wrappers for ResNet-18/34/50, EfficientNet-B0/B1, MobileNetV3, AlexNet, VGG-9, or 3D-ResNet + DeepLabV3 (MAPSeg).
- **Multi-Seed Evaluation & Advanced Metrics:** No multi-seed runner, no Macro-F1 / Precision / Recall / ROC-AUC, no forgetting measure, and no paired statistical tests.
- **Bengali Guides for the 5 Papers:** Only `docs/guides/bengali_guides/00_PROTOTYPE_BENGALI_GUIDE.md` exists.

---

## 2. Detailed Technical Issues by Category

### 2.1 Python Implementation Issues

#### Issue PY-01 — `MEDIUM` — Empty algorithm packages & missing `FederatedSimulator` orchestration class
- **File path:** `src/implementation/fccl/`, `src/implementation/fccl_plus/`, `src/implementation/fedharm/`, `src/implementation/fedfoa/`, `src/implementation/mapseg/`, `src/simulation/`
- **Function / Component:** Missing algorithm modules & `FederatedSimulator`
- **Problem description:** Only `src/simulation/prototype_fedavg.py` implements a training loop. There is no unified `FederatedSimulator` or algorithm registry plugin pattern to dispatch heterogeneous-model FL methods (logits/similarity/gradient/QR-matrix payloads).
- **Why it matters:** Adding FCCL, FCCL+, FedHARM, FedFoA, or MAPSeg without a shared simulator/payload abstraction leads to duplicated boilerplate and inconsistent metrics.
- **Proposed correction:** Implement a generic `FederatedSimulator` in `src/simulation/simulator.py` supporting heterogeneous client lists and arbitrary round payload dicts, plus a clean `ALGORITHMS` registry.
- **Verification test:** Unit test running `FederatedSimulator` with mixed `SimpleCNN` + `ResNetMini` clients using a mock/real heterogeneous payload.

#### Issue PY-02 — `LOW` — NumPy `corrcoef` division-by-zero `RuntimeWarning` on dead ReLU dimensions
- **File path:** `src/simulation/prototype_fedavg.py`
- **Function / Component:** `compute_scientific_matrices()` (lines 72, 76)
- **Problem description:** `np.corrcoef(mean_sample_feats, rowvar=False)` emits `RuntimeWarning: invalid value encountered in divide` during runs/tests whenever a ReLU latent dimension has zero variance across the probe batch.
- **Why it matters:** Pollutes test/CLI output and silently turns dead-neuron correlations into `0.0` via `nan_to_num` without filtering zero-variance columns.
- **Proposed correction:** Compute standard deviation explicitly with an epsilon mask or filter zero-variance columns before correlation, eliminating the `RuntimeWarning`.
- **Verification test:** `test_compute_scientific_matrices_no_warnings` using `warnings.catch_warnings(record=True)` asserting zero `RuntimeWarning`s.

---

### 2.2 Mathematical Issues

#### Issue MATH-01 — `HIGH` — `linear_cka` uses `np.linalg.norm(..., ord="fro") ** 2` on $(D \times D)$ without sample normalization check
- **File path:** `src/simulation/prototype_fedavg.py`
- **Function / Component:** `linear_cka(X, Y)` (lines 32–40)
- **Problem description:** `linear_cka` is mathematically invariant to isotropic scaling and orthogonal transforms, which is correct; however, if `X` or `Y` is all-zero (dead layer), `denom` is `1e-12` and returns `0.0`, while `client_cosine_similarity` uses `(client_feats - global_mean).mean(axis=1)` which for $K=4$ sums to zero across clients (forcing off-diagonal average $\approx -1/3$).
- **Why it matters:** Centered-deviation cosine similarity artificially forces negative off-diagonals for small $K$, whereas Linear CKA is well-behaved in $[0, 1]$.
- **Proposed correction:** Keep Linear CKA as the primary similarity metric, add a unit test verifying CKA identity properties ($\text{CKA}(X, X) = 1$, orthogonal invariance $\text{CKA}(X, XQ) = 1$, scale invariance $\text{CKA}(X, cX) = 1$), and add a clear note in `compute_scientific_matrices` docstring.
- **Verification test:** `test_linear_cka_invariances` verifying self-similarity `1.0`, scale invariance, and orthogonal-matrix invariance.

#### Issue MATH-02 — `CRITICAL` — Core paper mathematical operators not yet implemented or unit-tested
- **File path:** `src/implementation/{fccl,fccl_plus,fedharm,fedfoa,mapseg}/`
- **Function / Component:** Paper-specific loss/decomposition functions
- **Problem description:** None of the 5 papers' core mathematical equations (FCCL Eq. 1–6, FCCL+ FISL Eq. 3–5 & FNTD Eq. 13, FedHARM Top-$k$ grad Eq. 1, FedFoA QR + Lemma 1 $Q^* = VU^\top$ Eq. 4–10, MAPSeg 3D MAE/MPL/GLC Eq. 1–10) are implemented yet.
- **Why it matters:** Without faithful mathematical implementations and equation-level unit tests, no paper reproduction or novel contribution is scientifically valid.
- **Proposed correction:** Implement each paper's exact equations sequentially (FCCL → FCCL+ → FedHARM → FedFoA → MAPSeg) with dedicated math unit tests.
- **Verification test:** Per-method math tests (e.g., `Q* = V U^T` orthogonality `Q*^T Q* = I` and `Z = QR` reconstruction error `< 1e-5` for FedFoA; zero diagonal on FISL $S_i$; non-target mask excluding ground-truth class $t$ in FNTD).

---

### 2.3 Dataset Issues

#### Issue DATA-01 — `CRITICAL` — Only synthetic debug dataset exists; no standard FL benchmarks
- **File path:** `src/implementation/common/data.py`
- **Function / Component:** `SyntheticDomainDataset`
- **Problem description:** All experiments currently run on `SyntheticDomainDataset` (800 train / 200 test samples). Standard paper benchmarks—**Digits** (MNIST, USPS, SVHN, SYN), **CIFAR-10**, **CIFAR-100**, and **5,000-sample unlabeled public datasets** ($D_0$)—are absent.
- **Why it matters:** Synthetic data is suitable only for unit tests and smoke checks; it cannot support publication-grade experimental claims or paper reproduction.
- **Proposed correction:** Add `torchvision`-backed dataset loaders with explicit `train / val / test` splits and a public-dataset loader (`D_0` of 5,000 samples) in `src/implementation/common/benchmarks.py`, while keeping `SyntheticDomainDataset` strictly for fast unit tests.
- **Verification test:** Test verifying train/val/test split disjointness and exact tensor shapes on MNIST/CIFAR-10 (or mock/cached subsets).

#### Issue DATA-02 — `HIGH` — No validation split; hyperparameter/checkpoint selection has no val set
- **File path:** `src/simulation/prototype_fedavg.py` (lines 222–237), `web/backend/app.py` (lines 480–495)
- **Function / Component:** `run_prototype_simulation()`, `_run_live_simulation()`
- **Problem description:** Data is split only into `train_ds` and `test_ds`. Every round evaluates directly on `test_loader`.
- **Why it matters:** Selecting checkpoints or hyperparameters using the test set leaks test information and violates standard ML evaluation methodology.
- **Proposed correction:** Add a `val_loader` split (e.g., 15% of train) for round-wise validation tracking and checkpoint selection, reserving `test_loader` strictly for final evaluation.
- **Verification test:** Assert `len(train) + len(val)` equals total training pool and indices are disjoint.

---

### 2.4 Training and Evaluation Issues

#### Issue EVAL-01 — `HIGH` — Missing multi-seed execution, Macro-F1, Precision/Recall, and ROC-AUC
- **File path:** `src/simulation/prototype_fedavg.py`, `web/backend/app.py`
- **Function / Component:** `PrototypeClient.evaluate()`, `get_confusion_matrix()`
- **Problem description:** Evaluation computes only `accuracy` and `loss`. Macro-F1, Precision, Recall, ROC-AUC, worst-client accuracy, and multi-seed mean ± std are not computed or stored.
- **Why it matters:** Under Dirichlet label-skew Non-IID, accuracy alone can mask class collapse; reviewers require Macro-F1, worst-client accuracy, and multi-seed variance.
- **Proposed correction:** Compute `macro_f1`, `precision`, `recall`, and per-class metrics from the confusion matrix using `sklearn.metrics` (already in `requirements.txt`), and add a multi-seed experiment runner.
- **Verification test:** Unit test verifying `macro_f1` and `confusion_matrix` match `sklearn.metrics.f1_score` on known predictions.

#### Issue EVAL-02 — `HIGH` — Only 5 communication rounds on CPU-only `Mini` models
- **File path:** `configs/prototype_config.json` (line 13), `src/implementation/common/models.py`
- **Function / Component:** `rounds: 5`, `SimpleCNN` / `ResNetMini` / `MobileNetMini`
- **Problem description:** 5 rounds is a smoke test, and the "Mini" models are custom 2–4 block networks rather than standard `torchvision` ResNet-18/34, MobileNetV3, and EfficientNet-B0 used in FCCL/FCCL+/FedHARM/FedFoA.
- **Why it matters:** Cannot compare against published paper accuracy numbers without standard backbones and 40–100 rounds.
- **Proposed correction:** Add `torchvision` backbone adapters (`ResNet18`, `MobileNetV3Small`, `EfficientNetB0`) in `src/implementation/common/models.py` alongside the fast `Mini` models for unit tests.
- **Verification test:** Forward-shape test for each `torchvision` backbone with `32x32` and `224x224` inputs.

---

### 2.5 Federated Aggregation Issues

#### Issue AGG-01 — `HIGH` — `PrototypeServer.aggregate()` assumes homogeneous `state_dict` keys
- **File path:** `src/simulation/prototype_fedavg.py` (lines 170–191)
- **Function / Component:** `PrototypeServer.aggregate()`
- **Problem description:** Iterates over `client_payloads[0]["state_dict"].keys()` and averages tensors across clients. If clients use heterogeneous architectures, this raises `KeyError` or `RuntimeError` (shape mismatch).
- **Why it matters:** Four of the five target papers (FCCL, FCCL+, FedHARM, FedFoA) are explicitly designed for **heterogeneous** client architectures.
- **Proposed correction:** Keep `PrototypeServer` strictly for homogeneous FedAvg (with an explicit architecture-match validation check) and implement separate logit/similarity/descriptor/correlation aggregators for the heterogeneous papers.
- **Verification test:** Assert `PrototypeServer.aggregate()` raises a clear `ValueError` if mismatched `state_dict` shapes are passed.

---

### 2.6 Visualization Issues

#### Issue VIZ-01 — `MEDIUM` — `test_visualization_and_api.py` checks 8 PNGs, while `confusion_matrix.png` & `client_class_distribution.png` are not explicitly asserted
- **File path:** `tests/test_visualization_and_api.py` (lines 38–53)
- **Function / Component:** `test_png_files_exist_and_open()`
- **Problem description:** `generate_plots.py` now generates 25 PNGs (including `confusion_matrix.png`, `prototype_instrumented_run_client_wise_accuracy.png`, `prototype_instrumented_run_client_class_distribution.png`), but the test only asserts the original 8 filenames.
- **Why it matters:** Regressions in the newly added Nature/IEEE figures would go undetected by CI.
- **Proposed correction:** Expand `test_png_files_exist_and_open` to assert all key generated figures including `confusion_matrix.png` and client-wise/domain-shift figures.
- **Verification test:** `python -m unittest tests/test_visualization_and_api.py -v`.

---

### 2.7 API Issues

#### Issue API-01 — `HIGH` — `GET /api/experiments/{experiment_id}/metrics` assumes `experiment_id` equals JSON filename stem
- **File path:** `web/backend/app.py` (lines 406–409)
- **Function / Component:** `get_experiment_metrics(experiment_id)`
- **Problem description:** `_safe_resolve(RESULTS_DIR, f"{experiment_id}.json")` works for `prototype_run`, `prototype_instrumented_run`, and `exp_simplecnn_...`, **but** `/api/simulation/start` assigns a UUID `experiment_id` like `exp_a1b2c3d4` in SQLite while saving the JSON file as `exp_simplecnn_dirichlet_r4_<hash>_<ts>.json`. Calling `/api/experiments/exp_a1b2c3d4/metrics` or `/logs` would mismatch!
- **Why it matters:** Clicking a newly run experiment in the Report Center or querying `/api/experiments/{id}/metrics` by its DB `experiment_id` can return `404`.
- **Proposed correction:** Look up `result_file` in SQLite `src/experiments` table by `experiment_id` first, falling back to `{experiment_id}.json` if not in DB.
- **Verification test:** API test creating/querying an experiment by DB `experiment_id` and verifying `200 OK`.

#### Issue API-02 — `MEDIUM` — `POST /api/experiments` (create-without-immediately-starting) not separated from `/api/simulation/start`
- **File path:** `web/backend/app.py` (lines 539–575)
- **Function / Component:** `start_simulation()`
- **Problem description:** Experiment creation and execution are coupled in `POST /api/simulation/start`.
- **Why it matters:** Users cannot stage/configure an experiment in the DB before starting it, and `/api/experiments/{id}/start` & `/stop` routes are missing.
- **Proposed correction:** Add `POST /api/experiments`, `POST /api/experiments/{id}/start`, and `POST /api/experiments/{id}/stop` alongside existing `/api/simulation/*` routes for backward compatibility.
- **Verification test:** `TestClient` test for `POST /api/experiments` -> `GET /api/experiments/{id}`.

---

### 2.8 Frontend Issues

#### Issue FE-01 — `MEDIUM` — `Page 06` Analytics reads hardcoded `/api/experiments/prototype` & `instrumented` instead of an experiment selector
- **File path:** `web/legacy_frontend/website/app.js` (lines 240–295)
- **Function / Component:** `renderAnalytics()`
- **Problem description:** Page 06 displays `prototype_run.json` and `prototype_instrumented_run.json` only, rather than letting the user switch between any completed experiment in the DB.
- **Why it matters:** Newly executed experiments in Page 05 appear in Page 08 (Comparison) and Page 09 (Reports), but not in Page 06 (Analytics) without selecting them.
- **Proposed correction:** Add an experiment selector dropdown on Page 06 that fetches `/api/experiments/{id}/metrics` dynamically and renders available plots (or clean empty states if a field is absent).
- **Verification test:** Manual/automated check that selecting an experiment updates Page 06 KPIs and charts.

#### Issue FE-02 — `LOW` — External CDN dependencies (`katex`, `plotly`, `three.js`, Google Fonts) fail if offline
- **File path:** `web/legacy_frontend/website/index.html` (lines 8–12)
- **Function / Component:** `<head>` CDN script/link tags
- **Problem description:** `plotly-2.35.2.min.js`, `three.min.js`, `katex`, and Google Fonts are loaded from CDNs. While `network3d.js` has a 2D Canvas fallback when `THREE` is undefined, Plotly charts and KaTeX equations require internet access unless vendored locally.
- **Why it matters:** Offline lab usage on a local Windows machine without internet would break Plotly charts.
- **Proposed correction:** Document offline CDN requirement or vendor minified `plotly.min.js` / `three.min.js` into `web/legacy_frontend/website/vendor/` if full offline operation is needed.
- **Verification test:** Check HTTP 200 for vendored assets or graceful fallback message when `window.Plotly` is absent.

---

### 2.9 Security Issues

#### Issue SEC-01 — `LOW` — `experiment_id` in `/api/experiments/{id}/logs` & `downloads`
- **File path:** `web/backend/app.py`
- **Function / Component:** `_safe_resolve()`, `get_experiment_logs()`
- **Problem description:** Path traversal on downloads is properly guarded via `Path.is_relative_to`, and SQLite queries use parameterized `?` placeholders. `load_checkpoint` uses `weights_only=True`. No critical security vulnerabilities remain; however, CORS allows `http://localhost:8000` and `http://127.0.0.1:8000` without auth (acceptable for local-only single-user research server, but not for public internet exposure).
- **Why it matters:** If exposed on a shared network without binding to `127.0.0.1`, anyone could trigger CPU simulations.
- **Proposed correction:** Keep default host `127.0.0.1` and document that the server is for local research use only.
- **Verification test:** Existing `test_fastapi_endpoints_and_path_traversal_guard` passes.

---

### 2.10 Reproducibility Issues

#### Issue REPRO-01 — `MEDIUM` — Result JSONs lack Python/PyTorch versions, config hash, and git commit
- **File path:** `src/simulation/prototype_fedavg.py` (lines 310–323)
- **Function / Component:** `run_prototype_simulation()`
- **Problem description:** Result JSONs store `seed`, `device`, and `config`, but omit `python_version`, `pytorch_version`, `numpy_version`, `config_hash`, and `git_commit`.
- **Why it matters:** Long-term reproducibility across environment upgrades requires recording exact library versions and config hashes inside every artifact.
- **Proposed correction:** Add a `metadata` block (`python_version`, `torch_version`, `numpy_version`, `config_hash`, `timestamp_utc`) to every saved result JSON.
- **Verification test:** Assert `metadata.config_hash` and `metadata.torch_version` are present in `run_prototype_simulation` output.

---

### 2.11 Testing Gaps

#### Issue TEST-01 — `HIGH` — Missing tests for `DomainShiftedSubset`, `linear_cka` invariances, and live simulation Start/Stop API
- **File path:** `tests/test_prototype.py`, `tests/test_visualization_and_api.py`
- **Function / Component:** Test suite
- **Problem description:** `tests/` currently has 9 tests covering FedAvg math, buffer byte counting, synthetic dataset non-triviality, PNG/CSV parsing, and read-only GET endpoints. There are no tests for `DomainShiftedSubset`, `linear_cka` mathematical properties, `PrototypeServer.aggregate()` shape mismatch error handling, or `POST /api/simulation/start` + `stop`.
- **Why it matters:** Bugs in domain transforms, CKA, or background thread lifecycle could go uncaught.
- **Proposed correction:** Add dedicated unit tests for `DomainShiftedSubset`, `linear_cka` invariances, `PrototypeServer` error handling, and `/api/simulation/start` + `/status`.
- **Verification test:** `python -m unittest discover -s tests -v`.

---

### 2.12 Deployment Issues

#### Issue DEP-01 — `MEDIUM` — No dedicated `.git` repository inside `FL_Research_Lab/` & unpinned `requirements.txt`
- **File path:** `FL_Research_Lab/`, `requirements.txt`
- **Function / Component:** Project root & dependency manifest
- **Problem description:** `git status` inside `FL_Research_Lab/` walks up to `C:\Users\mohen\.git` instead of a project-scoped repository. Also `requirements.txt` uses `>=` lower bounds without upper bounds or a lockfile, and `pyproject.toml` does not list dependencies or `pytest`.
- **Why it matters:** Clean-checkout reproducibility and safe branching before major changes are hindered without a project-local `.git` repo.
- **Proposed correction:** Run `git init` inside `FL_Research_Lab/` (creating an initial baseline commit and a feature branch before Phase 1+ edits) and pin tested versions in `requirements.txt`.
- **Verification test:** `git rev-parse --show-toplevel` resolves to `FL_Research_Lab`.

---

## 3. Summary Priority Matrix

| Severity | Count | Key Issues |
|---|---:|---|
| **CRITICAL** | 2 | `MATH-02` (5 paper algorithms unimplemented), `DATA-01` (no real benchmark loaders yet) |
| **HIGH** | 6 | `DATA-02` (no val split), `EVAL-01` (no Macro-F1/multi-seed), `EVAL-02` (mini backbones / 5 rounds), `AGG-01` (homogeneous-only server), `API-01` (UUID vs filename stem lookup), `TEST-01` (domain shift/CKA/live-sim test gaps) |
| **MEDIUM** | 5 | `PY-01` (missing `FederatedSimulator`), `VIZ-01` (new PNGs unasserted), `API-02` (decoupled `/api/experiments`), `FE-01` (Page 06 experiment selector), `REPRO-01` & `DEP-01` (provenance metadata & local `.git`) |
| **LOW** | 3 | `PY-02` (`corrcoef` warning), `FE-02` (CDN offline fallback), `SEC-01` (local-only binding note) |
