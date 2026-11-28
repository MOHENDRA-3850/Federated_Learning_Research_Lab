# Federated Learning Research Lab (`FL_Research_Lab`)

A modular PyTorch research, simulation, scientific visualization, and interactive analytics platform for **heterogeneous Federated Learning** under Non-IID and domain-shift regimes.

## Research Motivation & Problem Statement
Standard `FedAvg` assumes homogeneous model architectures and struggles under severe feature-space domain shift and label skew (demonstrated in [DOMAIN_SHIFT_FAILURE_INVESTIGATION.md](analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md), where channel-permuted domain shift + Dirichlet(`0.5`) skew collapses `FedAvg` to `7.5%` on a 10-class synthetic task). This repository implements and audits heterogeneous knowledge-transfer and 3D federated UDA methods alongside strict train/validation/test separation, numerically safe representation matrices, and reproducible multi-seed tooling.

## Main Capabilities
- **Genuine Model Heterogeneity:** `SimpleCNN` (`128-D`), `ResNetMini` (`256-D`), `MobileNetMini` (`64-D`), and `EfficientNetMini` (`96-D`) with architectural profiles and compatibility guards ([model_registry.py](implementation/common/model_registry.py)).
- **Experimental Reliability:** Disjoint `train`/`val`/`test` splits, zero validation-to-test metric leakage, 5-seed statistical summaries (`mean ± std`, `95% CI`), and non-finite loss/weight guards ([docs/EXPERIMENTAL_RELIABILITY.md](docs/EXPERIMENTAL_RELIABILITY.md)).
- **Scientific Matrix & Figure Engine:** `Linear CKA`, `Pearson correlation`, `cosine similarity`, `cross-correlation`, and `instance similarity` with `NaN` masking and 300-DPI PNG/SVG/PDF export ([visualization/matrices.py](visualization/matrices.py), [visualization/scientific_plots.py](visualization/scientific_plots.py)).
- **Modular Web Platform:** FastAPI + SQLite provenance backend ([website/backend/app.py](website/backend/app.py)) and 10-section scientific frontend ([website/frontend/index.html](website/frontend/index.html)).

## Architecture Diagram
```text
+-----------------------------------------------------------------------+
|  Frontend SPA (website/frontend/)  <-- HTTP/JSON -->  FastAPI + SQLite |
+-----------------------------------------------------------------------+
                                   |
        +--------------------------+--------------------------+
        v                          v                          v
+---------------+        +-------------------+      +-------------------+
| datasets/     |        | simulation/ &     |      | visualization/    |
| catalog,      |------->| implementation/   |----->| matrices (CKA,    |
| download,     |        | common, fccl,     |      | Pearson, Cosine), |
| partitioning, |        | fccl_plus,        |      | 300-DPI PNG/SVG/  |
| validation    |        | fedharm, fedfoa,  |      | PDF & reports     |
+---------------+        | mapseg            |      +-------------------+
                         +-------------------+
```

## Research Status Table
| Method | Reference | Code Status | Test Status | Benchmark Status |
|---|---|---|---|---|
| **FedAvg** | McMahan et al., AISTATS 2017 | `IMPLEMENTED` | `UNIT TESTED` | `EXPERIMENTALLY VALIDATED` (Synthetic) |
| **FCCL** | Huang et al., CVPR 2022 | `IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FCCL+** | Huang et al., IEEE TPAMI 2024 | `IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FedHARM** | Kastellos et al., ECCV 2024 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **FedFoA** | Liu et al., IEEE TNNLS 2025 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (External Benchmarks) |
| **MAPSeg** | Zhang et al., CVPR 2024 | `PARTIALLY IMPLEMENTED` | `UNIT TESTED` | `NOT RUN` (Real 3D Clinical Data) |
| **Proposed** | — | `NOT IMPLEMENTED` | `NOT RUN` | `NOT RUN` |

## Installation (Windows PowerShell)
```powershell
git clone https://github.com/MOHENDRA-3850/Federated_Learning_Research_Lab.git
cd Federated_Learning_Research_Lab
pip install -r requirements.txt
```

## Quick Start, Experiments & Dashboard
```powershell
# Run full scientific test suite (63 tests)
python -m unittest discover -s tests -v

# Run prototype & instrumented FedAvg experiments
python -m simulation.prototype_fedavg --config configs/prototype_config.json
python -m experiments.run_prototype_instrumented

# Run benchmark & ablation smoke suite
python -u -m experiments.benchmark.run_all

# Reproduce a completed experiment & export artifacts
python -m experiments.reproducibility --from-result results/prototype_run.json --export-dir results/reproduced_proto

# Start the web platform (http://127.0.0.1:8000)
uvicorn website.backend.app:app --host 127.0.0.1 --port 8000
```

## Documentation Index
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System & module architecture
- [docs/RESEARCH_METHODS.md](docs/RESEARCH_METHODS.md) — Paper-to-code mapping & deviations
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Datasets, partitions, metrics & hardware
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — Seeds, checkpoints & reproduction CLI
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — Known gaps, CPU limits & privacy scope
- [reports/SCIENTIFIC_TEST_REPORT.md](reports/SCIENTIFIC_TEST_REPORT.md) — Verified test results

## License & Citation
Licensed under the **MIT License** ([LICENSE](LICENSE)). See [CITATION.cff](CITATION.cff) for citation metadata.
