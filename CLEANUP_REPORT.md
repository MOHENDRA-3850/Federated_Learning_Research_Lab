# Repository Cleanup & Refactoring Report (`cleanup/repo-structure`)

**Date:** 2026-12-03  
**Branch:** `cleanup/repo-structure` (`main` untouched)  
**Test Suite Before:** `63/63 OK` (`118.024s` — `python -m unittest discover -s tests -v`)  
**Test Suite After:** `63/63 OK` (`100.359s` — `python -m unittest discover -s tests -v`, passed after every commit)  

---

## 1. GitHub Metadata Suggestions (Manual UI Update)

- **GitHub "About" Description (1 line):**  
  `Modular PyTorch platform for heterogeneous Federated Learning under Non-IID and domain-shift regimes.`
- **Suggested GitHub Topics / Tags:**  
  `federated-learning`, `pytorch`, `heterogeneous-fl`, `domain-shift`, `non-iid`, `representation-learning`, `cka`, `medical-image-segmentation`, `fastapi`, `react-three-fiber`

---

## 2. Structural Moves & File Changes (History Preserved via `git mv`)

| Commit | Scope | Key Moves & Changes |
|---|---|---|
| `b05729a` | **Frontend** (`web/frontend/` & `web/legacy_frontend/`) | Moved root `src/`, `index.html`, `public/`, `scripts/`, `package.json`, `package-lock.json`, `vite.config.ts`, `tsconfig.json`, `tailwind.config.js`, and `postcss.config.js` into `web/frontend/`; archived older vanilla HTML/JS frontends (`website/frontend/` and `netlify-deploy/`) under `web/legacy_frontend/{website,netlify-deploy}/`; updated `generateArchiveManifest.mjs` to resolve paths from script location (`web/frontend/public/research-experiments/`). |
| `9b274ba` | **Backend** (`web/backend/`) | Moved `website/backend/` to `web/backend/`; updated `website.backend` imports to `web.backend` across backend modules and integration/API tests; updated `FRONTEND_DIR` in `web/backend/config.py` to `web/legacy_frontend/website`. |
| `94004e8` | **Artifacts & Empty Dirs** (`results/`) | Moved `experiments/prototype_checkpoint.pt` and `experiments/prototype_instrumented_checkpoint.pt` (+ 7 local untracked `exp_*.pt` checkpoints) to `results/checkpoints/`; moved `visualization/figures/` (84 PNG/SVG/PDF files) to `results/figures/`; updated `.gitignore` exceptions and Python/test artifact paths; removed 11 verified 0-file empty directories (`architecture/`, `benchmarks/`, `configs/{algorithms,benchmarks,datasets,experiments}/`, `database/`, `experiments/{checkpoints,configurations}/`, `tests/end_to_end/`, `src/context/`). |
| `50c224a` | **Core Python Packages** (`src/`) | Moved `datasets/`, `implementation/`, `simulation/`, `experiments/`, and `visualization/` into `src/`; added package `__init__.py` markers; updated imports across 52 Python files to `src.<package>` (AST-verified 0 remaining bare top-level imports); updated path metadata in `src/datasets/catalog.py`, `web/backend/services/registry_service.py`, and frontend UI labels. |
| `78b28ba` | **Unified Documentation** (`docs/`) | Merged `analysis/` -> `docs/analysis/` (4 files), `documentation/{DEPLOYMENT_GUIDE.md,bengali_guides/}` -> `docs/guides/`, and 10 historical audit/roadmap/planning docs from `documentation/` -> `docs/archive/`; updated CLI/module paths and verified zero broken relative Markdown links across `docs/` and `reports/`. |
| `aad5082` | **Deploy & Hygiene** (`deploy/`, root manifests) | Moved `Dockerfile` to `deploy/Dockerfile` (updated `CMD` to `web.backend.app:app`); kept root `netlify.toml` (`base = "web/frontend"`, `command = "npm run build"`, `publish = "dist"`) and root `render.yaml` (`runtime: docker`, `dockerfilePath: ./deploy/Dockerfile`, `dockerContext: .`) for platform auto-discovery; added `.dockerignore` and expanded `.gitignore`. |
| Final commit | **Docs, Docstrings, README & Report** | Added missing docstrings across public classes/functions in `src/` and `web/backend/`; rewrote `README.md`; updated `CONTRIBUTING.md`, `CHANGELOG.md` (`[0.4.1]`), and added `CLEANUP_REPORT.md`. |

---

## 3. Data Integrity & Checkpoint Verification

### A. SHA-256 Verification of `results/**/*.json` (Before vs. After)
All 13 core result JSON files remain **100% byte-identical** (`MATCH=True` for every file):

| File | SHA-256 Prefix | Status |
|---|---|---|
| `results/benchmarks/ablation_studies.json` | `0b1ecaec6eb81737...` | `MATCH=True` |
| `results/benchmarks/benchmark_suite.json` | `e0ca6ddd91407d7a...` | `MATCH=True` |
| `results/benchmarks/non_iid_suite.json` | `1b41c81ad4e0051f...` | `MATCH=True` |
| `results/domain_shift_investigation.json` | `f351062b4a2c5638...` | `MATCH=True` |
| `results/exp_fedavg_simplecnn_dirichlet_r2_d3a7b0_20261202_034340.json` | `2ae686fc5f449732...` | `MATCH=True` |
| `results/exp_fedavg_simplecnn_dirichlet_r5_3618cf_20261202_034501.json` | `e707df26997a8cc0...` | `MATCH=True` |
| `results/exp_fedavg_simplecnn_dirichlet_r5_3618cf_20261202_040014.json` | `ec0b34ec2c535ce6...` | `MATCH=True` |
| `results/exp_fedavg_simplecnn_dirichlet_r5_b7a42e_20261202_040130.json` | `9ec9d31103e1175f...` | `MATCH=True` |
| `results/exp_fedavg_simplecnn_dirichlet_r9_90be47_20261202_034659.json` | `0e7041b1af3fdd66...` | `MATCH=True` |
| `results/exp_simplecnn_dirichlet_r4_db7efb_20261126_222305.json` | `22b0f031955cb8d7...` | `MATCH=True` |
| `results/exp_simplecnn_dirichlet_r5_6fad9b_20261127_143329.json` | `ae618662e24024e4...` | `MATCH=True` |
| `results/prototype_instrumented_run.json` | `adbb29f2a966af34...` | `MATCH=True` |
| `results/prototype_run.json` | `eb47733b98b48f64...` | `MATCH=True` |

### B. Moved Checkpoint Safety Check
All 9 checkpoints under `results/checkpoints/` (`prototype_checkpoint.pt`, `prototype_instrumented_checkpoint.pt`, plus 7 local `exp_*.pt` files) were verified via `torch.load(..., map_location="cpu", weights_only=True)`. Each loaded cleanly as a pure state dictionary (`['round', 'model_state_dict', 'model_name', 'config']`, 18 tensors) with zero pickled class paths.

---

## 4. Command & Build Verification Log

| Command | Outcome | Observed Result |
|---|---|---|
| `python -m unittest discover -s tests -v` | **PASS** | `63/63 OK` (`118.024s` baseline; `100.359s` post-docstring refactor; verified after every commit) |
| `python -m src.simulation.prototype_fedavg --config configs/prototype_config.json` | **PASS** | `test_acc=0.4600, macro_f1=0.4010, ece=0.2171, comm=23.2346 MB` |
| `python -m src.experiments.run_prototype_instrumented` | **PASS** | `final_acc=0.075, time=40.3482s, comm=23.2346 MB` |
| `python -u -m src.experiments.benchmark.run_all` | **PASS** | Generated benchmark JSONs, `docs/RESEARCH_BENCHMARKS.md`, and figures (committed `results/` restored afterwards) |
| `python -m src.experiments.reproducibility --from-result results/prototype_run.json --export-dir results/reproduced_proto` | **PASS** | `Original acc=0.46, Reproduced acc=0.46, exact_match=True` |
| `python -m src.visualization.generate_plots` | **PASS** | `Generated 10 PNG figures (300 DPI) and 11 CSV files.` (committed `results/` restored afterwards) |
| `python -c "from src.experiments.reproducibility import check_environment_compatibility; print(check_environment_compatibility())"` | **PASS** | `{'compatible': True, 'issues': [], 'python_version': '3.14.0', ...}` |
| `uvicorn web.backend.app:app --host 127.0.0.1 --port 8011` + probe `/api/health` & `/` | **PASS** | HTTP `200` on `/api/health` and `/` |
| `npm --prefix web/frontend run build` | **PASS** | Regenerated `archive_manifest.json` (`31` entries) & compiled `2551` Vite modules (`24.07s`) |
| `docker build -t fl-research-lab:verify -f deploy/Dockerfile .` | **NOT RUN LIVE** | Docker CLI failed because local Docker Desktop daemon was not running (`open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`) |

---

## 5. Remaining Caveats & Intentional Retention Decisions

1. **Docker Daemon Offline Locally:** `deploy/Dockerfile` and `.dockerignore` paths were verified by inspection for root-context builds, while a live `docker build` requires starting Docker Desktop first.
2. **Static Web Asset Mirrors (`web/frontend/public/research-{experiments,figures}/`):** The 11 JSON files and 16 PNG figures in `web/frontend/public/` duplicate files in `results/` so Vite/Netlify static hosting works without backend runtime access. Nothing was deleted.
3. **Unmodified Research Scope:** No algorithm logic, model layers, hyperparameters, numeric seeds, or `papers/` PDFs were changed. External dataset benchmarks (`MNIST`, `CIFAR-10/100`, `Office31`, `Office-Home`, `MMWHS_CT_MRI`) remain `NOT RUN`, and `src/implementation/proposed/` remains `NOT IMPLEMENTED`.

---

## 6. Post-Audit Backend Retirement Finalization (`[0.5.0]`, 2026-12-11)

- **Architecture:** Transitioned cleanly to a **Pure Python FL Research Engine + 100% Static React/Vite Showcase (`web/frontend/`)**.
- **Retired:** Removed `web/backend/`, `web/legacy_frontend/`, `render.yaml`, `deploy/Dockerfile`, `.dockerignore`, `.env.example`, `tests/integration/test_api_and_db_lifecycle.py`, `tests/test_visualization_and_api.py`, `results/experiments.db`, and 7 backed-up local `exp_*.pt` checkpoints (preserving all matching `results/*.json` records and both `prototype*.pt` baseline checkpoints).
- **Extracted & Added:** Added `inspect_model_layers()` to `src/implementation/common/model_registry.py`, heterogeneous fail-safe guard in `src/simulation/simulator.py`, offline `src/experiments/publish_archives.py`, and pure `tests/test_visualization.py`.
- **Verified:** `65/65` pure scientific unit/math/leakage/reproducibility/visualization tests pass cleanly with zero mutation to tracked `results/`, and `npm --prefix web/frontend run build` compiles with zero backend dependency.
