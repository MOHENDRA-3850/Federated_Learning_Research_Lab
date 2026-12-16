# Independent Repository Research Audit (`FL_Research_Lab`)

**Audit Date:** 2026-11-28  
**Scope:** Complete inspection of `src/implementation/`, `src/simulation/`, `src/datasets/`, `src/visualization/`, `website/`, `src/experiments/`, `docs/analysis/`, `tests/`, and `docs/archive/`.  
**Mode:** Read-only independent audit (no large-scale refactoring performed).

---

## 1. Repository Architecture Overview
- **Core Simulation (`src/simulation/`):** `simulator.py`, `client.py`, `server.py`, `aggregation.py`, `communication.py`, `evaluation.py`, `experiment_runner.py`, `prototype_fedavg.py` (facade).
- **Models & Heterogeneous Infrastructure (`src/implementation/common/`):** `models.py` (`SimpleCNN` 128-D, `ResNetMini` 256-D, `MobileNetMini` 64-D, `EfficientNetMini` 96-D), `model_registry.py`, `feature_extractor.py`, `knowledge_transfer.py`, `data.py`, `utils.py`.
- **Research Methods (`src/implementation/`):** `fccl/`, `fccl_plus/`, `fedharm/`, `fedfoa/`, `mapseg/`, and `proposed/` (`NOT_IMPLEMENTED`).
- **Data & Partitioning (`src/datasets/`):** `catalog.py`, `download.py`, `partitioning.py`, `preprocessing.py`, `validation.py`.
- **Visualization & Matrices (`src/visualization/`):** `matrices.py`, `theme.py`, `scientific_plots.py`, `generate_plots.py`, `reports.py`.
- **Web Platform (`website/`):** Modular FastAPI backend (`config.py`, `security.py`, `schemas.py`, `database.py`, `services/{registry,experiment,report}_service.py`, `app.py`) and 10-section scientific SPA (`frontend/{index.html,styles.css,app.js}`).

---

## 2. Prioritized Issues Found (P0–P5)

### P0 — Scientific Correctness or Data Leakage
*(No active train/val/test leakage found in `src/simulation/simulator.py` or `src/datasets/download.py`; `val_loader` is used for checkpoint selection and `test_loader` only for final evaluation.)*

### P1 — Incorrect Algorithm Implementation / Mathematical Bugs
1. **MAPSeg GLC Cosine Loss Denominator Bug**
   - **File:** `src/implementation/mapseg/mapseg.py`
   - **Function:** `glc_cosine_loss` (lines 165–171)
   - **Problem:** Uses `denom = torch.clamp(torch.maximum(v_loc.norm(dim=1), v_glo.norm(dim=1)), min=eps)` instead of `v_loc.norm(dim=1) * v_glo.norm(dim=1)` (or `F.cosine_similarity`). When feature norms exceed `1.0`, `cos` exceeds `1.0` and loss becomes negative.
   - **Scientific Impact:** Unbounded negative regularization loss during 3D GLC training.
   - **Proposed Correction:** Replace with `1.0 - F.cosine_similarity(v_loc, v_glo, dim=1, eps=eps).mean()`.
   - **Verification Test:** Assert `0.0 <= glc_cosine_loss(a, b) <= 2.0` for arbitrary scaled tensors `10 * a`, `10 * b`.

2. **Backend API Accepts Research Algorithms Without Dispatching Them**
   - **File:** `web/backend/schemas.py` (`SimulationRequest.algorithm`) & `web/backend/services/experiment_service.py` (`_run_live_simulation`)
   - **Problem:** `SimulationRequest` accepts `Literal["FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA"]`, but `_run_live_simulation` always instantiates `FedAvgServer` and `FedAvgClient`.
   - **Scientific Impact:** Calling `POST /api/simulation/start` with `algorithm="FCCL"` would silently run `FedAvg` while labeling the record `"FCCL"`.
   - **Proposed Correction:** Either restrict `SimulationRequest.algorithm` strictly to `"FedAvg"` until method runners are wired, or dispatch to `FCCLClient`/`FCCLPlusClient`/`FedHARMClient`/`FedFoAClient` explicitly.
   - **Verification Test:** Integration test asserting `POST /api/simulation/start` with an unwired algorithm returns `400`/`422` or executes the exact requested algorithm class.

3. **FedHARM Saliency Uses Raw Logits Instead of Softmax Probabilities**
   - **File:** `src/implementation/fedharm/fedharm.py`
   - **Function:** `extract_grad_topk_descriptor` (line 55)
   - **Problem:** Computes `target_scores = logits.gather(1, y.view(-1, 1)).sum()` rather than `F.softmax(logits, dim=1)` probabilities $p_j^c$ (Paper Eq. 1: $|\partial p_j^c / \partial F_j^b|$).
   - **Scientific Impact:** Saliency magnitude scales linearly with logit temperature rather than class probability sensitivity.
   - **Proposed Correction:** Use `probs = F.softmax(logits, dim=1)` in `target_scores`.
   - **Verification Test:** Gradient saliency shape and scale invariance check in `tests/mathematical/test_fedharm_and_fedfoa.py`.

### P2 — Experimental Reliability
4. **Per-Step Optimizer Re-Instantiation in Paper Clients**
   - **Files:** `src/implementation/fccl/fccl.py` (lines 104, 118), `src/implementation/fccl_plus/fccl_plus.py` (lines 115, 130), `src/implementation/fedharm/fedharm.py` (lines 107, 131), `src/implementation/fedfoa/fedfoa.py` (line 90).
   - **Problem:** `torch.optim.Adam(...)` / `SGD(..., momentum=0.9)` is created inside each step/epoch call, discarding optimizer momentum/variance state across communication rounds.
   - **Scientific Impact:** Slower or noisier convergence compared to persistent client optimizers.
   - **Proposed Correction:** Initialize persistent optimizers in `__init__` (or separate collaborative/local optimizers).
   - **Verification Test:** Multi-round convergence test confirming persistent optimizer state dict updates across rounds.

5. **FedFoA Batch Size vs Projection Dimension Constraint**
   - **File:** `src/implementation/fedfoa/fedfoa.py` (`qr_factorize_features`, line 18; `FedFoAClient`, line 64)
   - **Problem:** Reduced QR requires `batch_size >= proj_dim`, but `FedFoAClient` defaults to `batch_size=64` while `SimpleCNN` (`128-D`) and `ResNetMini` (`256-D`) exceed `64`.
   - **Scientific Impact:** Runtime `ValueError` unless caller manually sets `batch_size >= feat_dim` or projects to `n <= batch_size`.
   - **Proposed Correction:** Validate `batch_size >= profile.feature_dim` in `FedFoAClient.__init__` with a clear error or add a configurable projection head (`proj_dim=64`).
   - **Verification Test:** Unit test verifying `FedFoAClient` with `proj_dim <= batch_size` and explicit error otherwise.

6. **SQLite Connection Closing (`ResourceWarning`)**
   - **File:** `web/backend/database.py` (all `sqlite3.connect(DB_PATH)` blocks)
   - **Problem:** `with sqlite3.connect(DB_PATH) as conn:` commits transactions but does not close the connection, triggering `ResourceWarning: unclosed database` in tests.
   - **Scientific Impact:** File descriptor leak under heavy polling/load.
   - **Proposed Correction:** Wrap with `contextlib.closing(sqlite3.connect(DB_PATH))`.
   - **Verification Test:** Run `python -W error::ResourceWarning -m unittest tests/integration/test_api_and_db_lifecycle.py`.

### P3 — Reproducibility
7. **Benchmark Reproduction Pending Real Datasets (`Part 7`)**
   - **Files:** `src/datasets/catalog.py`, `src/implementation/{fccl,fccl_plus,fedharm,fedfoa,mapseg}/`
   - **Problem:** All 5 paper methods are verified only on synthetic tensors (`UNIT_TESTED`), not on multi-seed standard benchmarks (`MNIST`/`USPS`/`SVHN`, `CIFAR10`, `Office31`, `MMWHS`).
   - **Scientific Impact:** Cannot yet claim `REPRODUCED` or publish empirical comparison tables.
   - **Proposed Correction:** Execute multi-seed benchmark suite once dataset downloads are approved.

### P4 — Documentation
8. **Per-Method Docs & Audit Alignment**
   - **Files:** `docs/archive/WORKSPACE_VERIFICATION.md` and `docs/archive/PUBLICATION_ROADMAP.md` (earlier docs) vs `docs/archive/FINAL_VERIFICATION_REPORT.md`.
   - **Problem:** Older docs should be clearly marked historical or superseded by `RESEARCH_AUDIT.md` and `FINAL_VERIFICATION_REPORT.md`.

### P5 — UI and Usability
9. **Frontend Static Verification**
   - **Files:** `web/legacy_frontend/website/app.js`, `web/legacy_frontend/website/index.html`
   - **Problem:** Simulator dropdown currently exposes `FedAvg` only; other algorithms (`FCCL`, `FCCL+`, etc.) await backend multi-algorithm runner wiring (linked to P1 #2).
