# Federated Intelligence Lab (`FL_Research_Lab`)

A modular PyTorch research, simulation, scientific visualization, and interactive web platform for studying **genuinely heterogeneous Federated Learning**.

## Research Methods & Truthful Implementation Status
| Method | Venue | Status | Module |
|---|---|---|---|
| **FedAvg** | AISTATS 2017 | `EXPERIMENTALLY_TESTED` | [simulation/simulator.py](simulation/simulator.py) |
| **FCCL** | CVPR 2022 | `UNIT_TESTED` | [implementation/fccl/fccl.py](implementation/fccl/fccl.py) |
| **FCCL+** | IEEE TPAMI 2024 | `UNIT_TESTED` | [implementation/fccl_plus/fccl_plus.py](implementation/fccl_plus/fccl_plus.py) |
| **FedHARM** | ECCV 2024 | `UNIT_TESTED` | [implementation/fedharm/fedharm.py](implementation/fedharm/fedharm.py) |
| **FedFoA** | IEEE TNNLS 2025 | `UNIT_TESTED` | [implementation/fedfoa/fedfoa.py](implementation/fedfoa/fedfoa.py) |
| **MAPSeg** | CVPR 2024 | `UNIT_TESTED` | [implementation/mapseg/mapseg.py](implementation/mapseg/mapseg.py) |
| **Proposed** | — | `NOT_IMPLEMENTED` | [implementation/proposed/README.md](implementation/proposed/README.md) |

## Key Capabilities
- **Genuine Heterogeneous Models:** `SimpleCNN` (`128-D`), `ResNetMini` (`256-D`), `MobileNetMini` (`64-D`), `EfficientNetMini` (`96-D`) with compatibility guards ([model_registry.py](implementation/common/model_registry.py)).
- **Domain-Shift Failure Investigation:** Controlled ablation explaining the `7.5%` accuracy collapse under channel permutation + Dirichlet skew ([DOMAIN_SHIFT_FAILURE_INVESTIGATION.md](analysis/DOMAIN_SHIFT_FAILURE_INVESTIGATION.md)).
- **Numerically Safe Matrix Engine:** Linear CKA, Pearson correlation, cosine similarity, cross-correlation, and instance similarity with NaN/Inf detection and validity masks ([visualization/matrices.py](visualization/matrices.py)).
- **Publication Visualization:** 300-DPI PNG, SVG, and PDF exports ([visualization/scientific_plots.py](visualization/scientific_plots.py), [visualization/generate_plots.py](visualization/generate_plots.py)).
- **Modular FastAPI + SQLite Platform:** Separated config, security, database, schemas, and service modules ([website/backend/app.py](website/backend/app.py)) with a scientific light/dark UI ([website/frontend/index.html](website/frontend/index.html)).

## Quick Start (Windows PowerShell)
```powershell
# 1. Run full automated test suite
python -m unittest discover -s tests -v

# 2. Run prototype & instrumented experiments
python -m simulation.prototype_fedavg --config configs/prototype_config.json
python -m experiments.run_prototype_instrumented

# 3. Run controlled domain-shift investigation
python -u -m experiments.scripts.investigate_domain_shift

# 4. Regenerate all PNG/SVG/PDF figures & CSV exports
python -m visualization.generate_plots --all

# 5. Launch interactive web platform (http://127.0.0.1:8000)
uvicorn website.backend.app:app --host 127.0.0.1 --port 8000
```
