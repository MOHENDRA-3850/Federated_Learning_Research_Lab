# Federated Learning Research Lab (`FL_Research_Lab`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Tests: 63%2F63 Passing](https://img.shields.io/badge/Tests-63%2F63%20Passing-2ea44f.svg)](reports/SCIENTIFIC_TEST_REPORT.md)

**Modular PyTorch platform for heterogeneous Federated Learning under Non-IID and domain-shift regimes.**

---

## Why This Exists

Standard `FedAvg` assumes homogeneous client neural architectures and degrades sharply under combined label skew and feature-space domain shift. As documented in [DOMAIN_SHIFT_FAILURE_INVESTIGATION.md](docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md), pairing channel-permuted domain shift with Dirichlet (`α=0.5`) partitioning collapses homogeneous `FedAvg` to `7.5%` test accuracy on a 10-class synthetic task (down from `46.0%` without domain shift). `FL_Research_Lab` implements and audits heterogeneous knowledge-transfer and 3D federated UDA modules under strict split hygiene, numerically safe representation matrices, and repeatable multi-seed tooling.

---

## Core Capabilities

- **Heterogeneous Model Registry (`src/implementation/common/model_registry.py`):** Compares `SimpleCNN` (`128-D`), `ResNetMini` (`256-D`), `MobileNetMini` (`64-D`), and `EfficientNetMini` (`96-D`) with explicit shape compatibility guards preventing invalid parameter averaging.
- **Zero-Leakage Evaluation (`src/simulation/simulator.py`):** Enforces disjoint `train` / `val` / `test` splits (`src/datasets/download.py`), keeps per-round `test_accuracy`/`test_loss` as `None` (selecting checkpoints on validation only), guards against `NaN`/`Inf` weights or losses, and summarizes 5-seed `mean ± std` + `95% CI` ([docs/EXPERIMENTAL_RELIABILITY.md](docs/EXPERIMENTAL_RELIABILITY.md)).
- **Representation Matrix & Figure Engine (`src/visualization/`):** Computes `Linear CKA`, `Pearson correlation`, `cosine similarity`, cross-correlation, and instance similarity with explicit `NaN` masking, exporting 300-DPI PNG/SVG/PDF plates and CSVs to `results/`.
- **Web Analytics & Provenance Platform (`web/`):** Includes a static React/Vite/Three.js archive Explorer (`web/frontend/`) backed by committed repository experiment manifests plus a FastAPI + SQLite API (`web/backend/app.py`).

---

## Architecture

```text
+-----------------------------------------------------------------------------+
|  Web Layer                                                                  |
|  - Vite + React + Three.js Explorer (web/frontend/) --> Netlify static dist |
|  - FastAPI + SQLite API (web/backend/)              --> Docker / Render     |
+-----------------------------------------------------------------------------+
                                      |
          +---------------------------+---------------------------+
          v                           v                           v
+-------------------+     +-----------------------+     +---------------------+
| src/datasets/     |     | src/implementation/ & |     | src/visualization/  |
| catalog,          |---->| src/simulation/       |---->| matrices (CKA,      |
| download,         |     | common, fccl,         |     | Pearson, Cosine),   |
| partitioning,     |     | fccl_plus, fedharm,   |     | 300-DPI PNG/SVG/PDF |
| validation        |     | fedfoa, mapseg        |     | & Markdown reports  |
+-------------------+     +-----------------------+     +---------------------+
                                      |
                                      v
                         results/ (JSON, CSV, NPZ, .pt, SQLite)
```

---

## Method Status (Strictly Audited)

| Method | Reference | Code Status | Test Status | Benchmark Status |
|---|---|---|---|---|
| **FedAvg** | McMahan et al., AISTATS 2017 | `IMPLEMENTED` | `UNIT TESTED` | `EXPERIMENTALLY VALIDATED` (Synthetic) |
| **FCCL** | Huang et al., CVPR 2022 | `IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FCCL+** | Huang et al., IEEE TPAMI 2024 | `IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FedHARM** | Kastellos et al., ECCV 2024 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FedFoA** | Liu et al., IEEE TNNLS 2025 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **MAPSeg** | Zhang et al., CVPR 2024 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (Real 3D Clinical Data) |
| **Proposed** | — | `NOT IMPLEMENTED` | `NOT RUN` | `NOT RUN` |

> External benchmarks (`MNIST`, `USPS`, `SVHN`, `CIFAR-10/100`, `Office31`, `Office-Home`, `MMWHS_CT_MRI`) are explicitly `NOT RUN`; dataset auto-downloads remain gated behind `confirm_download=True` in [catalog.py](src/datasets/catalog.py). See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

---

## Quick Start

### 1. Install Dependencies (Windows PowerShell)
```powershell
git clone https://github.com/MOHENDRA-3850/Federated_Learning_Research_Lab.git
cd Federated_Learning_Research_Lab
pip install -r requirements.txt
```

### 2. Run Scientific Test Suite & Reproducible Experiments
```powershell
# Run full 63-test suite (unit, math invariants, leakage, reproducibility, API)
python -m unittest discover -s tests -v

# Run baseline & instrumented domain-shift FedAvg simulations
python -m src.simulation.prototype_fedavg --config configs/prototype_config.json
python -m src.experiments.run_prototype_instrumented

# Run fair heterogeneous benchmark & ablation suites (updates results/benchmarks & docs)
python -u -m src.experiments.benchmark.run_all

# Reproduce a completed experiment and export its artifact bundle
python -m src.experiments.reproducibility --from-result results/prototype_run.json --export-dir results/reproduced_proto

# Regenerate 300-DPI figures and CSV exports
python -m src.visualization.generate_plots
```

### 3. Run the Web Platform
```powershell
# Build & preview the static React/Vite experiment archive explorer
npm --prefix web/frontend install
npm --prefix web/frontend run build

# Or launch the FastAPI provenance & simulation server (http://127.0.0.1:8000)
uvicorn web.backend.app:app --host 127.0.0.1 --port 8000
```

---

## Repository Structure

```text
Federated_Learning_Research_Lab/
├── configs/                # Versioned experiment JSONs (prototype_config.json)
├── deploy/                 # Container definition (Dockerfile)
├── docs/                   # Unified documentation (specs, analysis/, archive/, guides/, publication/, research/)
├── papers/                 # Read-only reference PDFs (FCCL, FCCL+, FedHARM, FedFoA, MAPSeg)
├── reports/                # Test & quality gate reports
├── results/                # Experiment JSONs, benchmarks/, checkpoints/, csv/, figures/, matrices/, experiments.db
├── src/                    # Core Python research code
│   ├── datasets/           # Synthetic loaders, partitioning, preprocessing, validation
│   ├── implementation/     # Common models/utils & paper modules (fccl, fccl_plus, fedharm, fedfoa, mapseg, proposed)
│   ├── simulation/         # FL loop, client, server, aggregation, communication, evaluation
│   ├── experiments/        # Benchmark, ablation, 5-seed reliability, reproducibility CLI, diagnostic scripts
│   └── visualization/      # Scientific similarity matrices, Matplotlib plots, Markdown reports
├── tests/                  # 63-test suite (unit/, mathematical/, reproducibility/, integration/)
├── web/                    # Web platform
│   ├── frontend/           # Active Vite + React + TypeScript + Three.js application
│   ├── backend/            # FastAPI + SQLite provenance service
│   └── legacy_frontend/    # Archived vanilla HTML/JS/CSS frontend snapshots
├── netlify.toml            # Netlify build config (base = "web/frontend")
├── render.yaml             # Render Docker web service blueprint (./deploy/Dockerfile)
├── pyproject.toml          # Project metadata & pytest configuration
└── requirements.txt        # Python dependencies
```

---

## Documentation Index

- **Architecture & Design:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Paper-to-Code Methods:** [docs/RESEARCH_METHODS.md](docs/RESEARCH_METHODS.md) ([FCCL/FCCL+](docs/research/FCCL_FCCL_PLUS_VALIDATION.md), [FedHARM](docs/research/FEDHARM_VALIDATION.md), [FedFoA](docs/research/FEDFOA_VALIDATION.md), [MAPSeg](docs/research/MAPSEG_VALIDATION.md))
- **Experiments & Reliability:** [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/EXPERIMENTAL_RELIABILITY.md](docs/EXPERIMENTAL_RELIABILITY.md), [docs/RESEARCH_BENCHMARKS.md](docs/RESEARCH_BENCHMARKS.md)
- **Domain-Shift Analysis:** [docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md](docs/analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md), [docs/analysis/COMPARATIVE_ANALYSIS.md](docs/analysis/COMPARATIVE_ANALYSIS.md)
- **Reproducibility & Deployment:** [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), [docs/guides/DEPLOYMENT_GUIDE.md](docs/guides/DEPLOYMENT_GUIDE.md)
- **Limitations & Scope:** [docs/LIMITATIONS.md](docs/LIMITATIONS.md), [docs/PUBLICATION_READINESS.md](docs/PUBLICATION_READINESS.md)
- **Test & Refactor Reports:** [reports/SCIENTIFIC_TEST_REPORT.md](reports/SCIENTIFIC_TEST_REPORT.md), [CLEANUP_REPORT.md](CLEANUP_REPORT.md)

---

## Citation & License

Licensed under the **MIT License** ([LICENSE](LICENSE)). Citation metadata is provided in [CITATION.cff](CITATION.cff).
