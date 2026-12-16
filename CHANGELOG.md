# Changelog

## [0.6.0] - 2026-12-16
### Added
- **Option A Research Lab Harmonization & Governance:**
  - Created root `LIMITATIONS.md` and `.gitattributes`, dedicated `research/` knowledge base (`paper_references.md` with verified DOIs and full author metadata, `research_questions.md`, `research_gaps.md`, `literature_review/heterogeneous_fl_survey.md`, `research_notes/mnist_pilot_and_supervision_asymmetry.md`).
  - Untracked copyrighted publisher PDFs (`papers/**/*.pdf`) from Git via `.gitignore` and `git rm --cached` while preserving all local PDF files intact.
- **Tasks 15–17.3 Real-2D Dataset Infrastructure:**
  - Implemented offline-first adapters for `MNIST`, `USPS`, `SVHN`, and `CIFAR-10` (`src/datasets/adapters.py`), SHA-256 content deduplication (`validation.py`), seeded weak/strong/evaluation augmentations (`augmentations.py`), cross-domain alignment (`cross_domain.py`), explicit external proxy normalization policies, and memory-bounded index-backed proxy scheduling (`src/experiments/real_2d/`).
- **Tasks 18–29 Controlled Real-Data MNIST Pilots (`seed=42`) & Forensic Audits:**
  - Staged verified official `MNIST` (`60,000` train / `10,000` test) and completed exploratory `seed=42` pilots for `FedAvg` (`0.9736`), `FCCL` (`0.8127`), `FCCL+` (`0.8393`), and `FedHARM` (`0.9724`); `FedFoA` MNIST remains `NOT RUN`.
- **Tasks 31–33 Source-Verified Visual Documentation System:**
  - Generated 25 standardized `300 DPI PNG` + `SVG` figures and 4 multi-page PDF atlases under `results/visual_documentation/`, deployed `/research-atlas/*.png` to `web/frontend/public/`, and removed the unverified `prototype_instrumented_matrices.npz` Linear CKA explorer from `MathSection.tsx`.

### Fixed
- **Task 6–14 Scientific Correctness Overhaul:**
  - Enforced 4-way split isolation (`train / proxy / val / test`) across benchmarks/ablations, froze clean 5-seed synthetic baseline (`results/rebaseline_proxy_v2/` + `CentralizedSanityBaseline`), corrected Student-$t$ 95% confidence intervals (`n=0/1/2/3/5`), deterministic FedFoA linear probing and QR payload validation, masked-voxel-only 3D MAE loss (`MAPSeg`), and persistent `ManagedOptimizer` states.
- **Task 26 FedHARM Autograd Saliency Repair:**
  - Fixed `FeatureExtractorWrapper.extract_blocks_and_logits` and `extract_grad_topk_descriptor` so `SimpleCNN` and `MobileNetMini` maintain unbroken autograd graphs for ECCV 2024 Eq. (1) softmax gradient saliency (no silent `abs(F)` fallback).
- **Dependencies & Metadata (`0.6.0`):**
  - Removed invalid `torch==2.15.0+cpu` / `torchvision==0.29.1+cpu` Linux pins in `requirements.txt`, synchronized versions across `pyproject.toml` and `CITATION.cff`, and updated test ledgers to verified `135/135` tests across 30 modules.

## [0.5.0] - 2026-12-11
### Changed
- **Architecture Finalization (Pure Python Research Engine + Static Showcase):**
  - Retired `web/backend/`, `web/legacy_frontend/`, `render.yaml`, `deploy/Dockerfile`, `.dockerignore`, `.env.example`, and `results/experiments.db` (exported verified offline JSON/SQL/raw backups beforehand).
  - Removed FastAPI, Uvicorn, and Pydantic from `requirements.txt` and removed the unused `/api` proxy from `web/frontend/vite.config.ts`.
  - Extracted layer-by-layer forward-hook profiling (`inspect_model_layers`) from `registry_service.py` into `src/implementation/common/model_registry.py` with independent unit tests.
  - Hardened `src/simulation/simulator.py` to fail fast (`ValueError`) on heterogeneous client configs instead of silently evaluating an untrained global model.
  - Added offline archive publisher (`src/experiments/publish_archives.py`) with SHA-256 verification, duplicate detection, conflict protection, and dry-run default.
  - Isolated `matrix_path` in simulation/reproducibility/prototype/metrics tests so running `unittest` never mutates committed `results/matrices/prototype_instrumented_matrices.npz`.
  - Replaced legacy API test files with pure `tests/test_visualization.py` (PNG/CSV checks, Markdown report generation, and isolated figure export); verified `65/65` tests passing and `npm --prefix web/frontend run build` cleanly.

## [0.4.1] - 2026-12-03
### Changed
- **Repository Refactor (`cleanup/repo-structure`):**
  - Consolidated Python core research packages under `src/` (`src.datasets`, `src.implementation`, `src.simulation`, `src.experiments`, `src.visualization`) with `src.<package>` imports so `python -m unittest discover -s tests -v` runs from root with zero path hacks.
  - Moved the React + Vite + Three.js frontend to `web/frontend/`, FastAPI + SQLite backend to `web/backend/`, and preserved older vanilla HTML/JS UIs under `web/legacy_frontend/{website,netlify-deploy}/`.
  - Separated generated model checkpoints (`results/checkpoints/*.pt`) and Matplotlib figures (`results/figures/`) out of source directories into `results/`.
  - Unified scattered documentation (`docs/`, `analysis/`, `documentation/`) into `docs/` (`docs/analysis/`, `docs/archive/`, `docs/guides/`, `docs/publication/`, `docs/research/`) while retaining verification summaries in `reports/`.
  - Moved `Dockerfile` to `deploy/Dockerfile`, kept root `netlify.toml` (`base = "web/frontend"`) and `render.yaml` (`runtime: docker`, `dockerfilePath: ./deploy/Dockerfile`) for host auto-discovery, added `.dockerignore`, expanded `.gitignore`, pruned 11 empty placeholder directories, and added docstrings across public research/backend APIs.

## [0.4.0] - 2026-11-28
### Added
- **Experimental Reliability Overhaul:** Eliminated validation-to-test metric contamination in `simulation/simulator.py` and `website/backend/services/experiment_service.py`; added 5-seed runner (`experiments/reliability/`), data-leakage/evaluation-integrity/FL-metrics tests, and `docs/EXPERIMENTAL_RELIABILITY.md`.
- **Method Validation Audits:** Independent audits & test suites for FCCL/FCCL+ (`docs/research/FCCL_FCCL_PLUS_VALIDATION.md`), FedFoA (`docs/research/FEDFOA_VALIDATION.md`), FedHARM (`docs/research/FEDHARM_VALIDATION.md`), and MAPSeg (`docs/research/MAPSEG_VALIDATION.md`).
- **Benchmarking & Ablation Framework:** Fair multi-method benchmark suite (`experiments/benchmark/`), 18 ablation variants across 4 methods (`experiments/ablation/`), and `docs/RESEARCH_BENCHMARKS.md`.
- **Reproducibility Infrastructure:** RNG capture/restore (`implementation/common/utils.py`), resumable checkpoints with optimizer/scheduler/RNG state (`experiments/reproducibility.py`), artifact bundle export, and `docs/REPRODUCIBILITY.md`.
- **Scientific Test Suite & Documentation:** Negative-input tests (`tests/mathematical/test_algorithm_negative_cases.py`), `reports/SCIENTIFIC_TEST_REPORT.md` (`63/63` tests passing), `README.md`, `docs/{ARCHITECTURE,RESEARCH_METHODS,EXPERIMENTS,LIMITATIONS}.md`, `CITATION.cff`, `CONTRIBUTING.md`.

### Fixed
- `implementation/fedharm/fedharm.py`: Fixed `extract_grad_topk_descriptor` to differentiate softmax probabilities instead of raw logits.
- `implementation/mapseg/mapseg.py`: Fixed `glc_cosine_loss` normalization (`F.cosine_similarity`) and added chunked `evaluate_segmentation_3d` (Dice, IoU, per-class Dice, HD95, ASSD).
- `implementation/fccl/fccl.py` & `fccl_plus.py`: Added explicit 2D shape checks in cross-correlation matrices.

## [0.3.0] - 2026-11-27
- Investigated `7.5%` domain-shift collapse (`analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md`), upgraded `visualization/matrices.py` and `scientific_plots.py` (300-DPI PNG/SVG/PDF), modularized `website/backend/`, and redesigned `website/frontend/`.
