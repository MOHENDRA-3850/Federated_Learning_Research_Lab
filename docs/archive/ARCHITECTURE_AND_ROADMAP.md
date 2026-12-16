# FL Research & Development Lab — Software Architecture & Autonomous Execution Roadmap

**Workspace:** `.`  
**Environment:** Python 3.14.0, PyTorch 2.9.1+cpu (automatic CUDA/CPU device selection supported)  
**Target Papers:** FCCL (CVPR 2022), FCCL+ (IEEE TPAMI 2024), FedHARM (ECCV 2024), FedFoA (IEEE TNNLS 2025), MAPSeg (CVPR 2024)

---

## 1. Software Architecture Overview

```
FL_Research_Lab/
├── papers/                  # Original 5 research PDFs (READ-ONLY)
├── docs/analysis/                # Comparative, methodology, and research gap analyses
├── docs/archive/           # Verification, architecture, roadmap, and Bengali teaching guides
├── configs/                 # YAML/JSON experiment & simulation configs per method
├── src/implementation/          # Separate, modular PyTorch implementations
│   ├── common/              # [IMPLEMENTED] Seeds, device manager, backbones, data partitioning
│   ├── fccl/                # [PLANNED - Phase 2] FCCL: Cross-Correlation Matrix + Dual-Domain KD
│   ├── fccl_plus/           # [PLANNED - Phase 2] FCCL+: FCCM + FISL + FNTD
│   ├── fedharm/             # [PLANNED - Phase 3] FedHARM: Grad-based Top-k Feature Extraction
│   ├── fedfoa/              # [PLANNED - Phase 3] FedFoA: QR + Trace Selection + SVD Calibration
│   ├── mapseg/              # [PLANNED - Phase 4] MAPSeg: 3D Multi-Scale MAE + MPL + GLC
│   └── proposed/            # [PLANNED - Phase 5] Original research contribution
├── src/simulation/              # Federated Learning simulation engine (Server, Client, Runner, Metrics)
├── src/visualization/           # Publication-quality plots (Matplotlib/Plotly) & Matrix visualizers
├── website/                 # Full-stack interactive research dashboard
│   ├── backend/             # FastAPI REST + WebSocket/polling endpoints
│   └── frontend/            # Dark-themed interactive UI with Plotly & Bengali Learning Center
├── src/experiments/             # Executable experiment scripts & checkpoint storage
├── results/                 # Raw JSON/CSV metrics, confusion matrices, embeddings, & figures
├── tests/                   # Pytest unit & integration tests per module
└── manuscript/              # Complete LaTeX/Markdown research manuscript & bibliography
```

---

## 2. Module-by-Module Technical Design

### Module 1 & 7: Research Understanding & Bengali Teaching Mode
- Independent technical breakdowns for all 5 papers (already audited in `docs/analysis/`).
- Dedicated Bengali educational guides (`docs/guides/bengali_guides/`) explaining each method, mathematical equation, input/output tensor shapes, and code mapping in simple Bengali.

### Module 2 & 3: Modular PyTorch Implementations & FL Simulation Engine
- **Device & Reproducibility (`src/implementation/common/utils.py`):** Fixed seeds (`torch`, `numpy`, `random`), deterministic options, automatic `cuda` with `cpu` fallback.
- **Data Partitioning (`src/implementation/common/data.py`):** IID equal split, Non-IID Dirichlet ($\alpha$) split, class-bounded Non-IID, and multi-domain shift loaders (with synthetic/lightweight benchmark support for fast CPU testing and standard torchvision datasets for full runs).
- **Heterogeneous Backbones (`src/implementation/common/models.py`):** Configurable CNNs (ResNet-18/34, MobileNetV3, EfficientNet-B0, SimpleCNN, VGG-9, AlexNet) + 3D-ResNet/Decoder blocks for MAPSeg.
- **Simulation Engine (`src/simulation/`):**
  - `BaseClient` and `BaseServer` abstractions.
  - `FederatedSimulator` orchestrating communication rounds, local epochs, knowledge transfer payloads (logits, similarity matrices, gradient descriptors, $R$ matrices, or model weights), communication cost tracking (bytes/MB), wall-clock timing, and checkpointing.

### Module 4 & 5: Scientific Graphs & Matrix Visualization
- Real experimental outputs saved as JSON/NPZ in `results/` and rendered via `src/visualization/`:
  1. Training Loss & Accuracy vs. Communication Rounds
  2. Client-wise & Inter- vs. Intra-domain Accuracy
  3. Communication Cost (MB) & Training Time
  4. Confusion Matrices, ROC/AUC
  5. Cross-Correlation ($\mathcal{M}$), Instance Similarity ($S$), Cosine Similarity, QR ($Q, R$), and SVD ($U, \Sigma, V^\top$) heatmaps across rounds
  6. PCA & t-SNE feature embeddings
  7. Ablation & IID vs. Non-IID charts

### Module 6: Interactive Research Website
- **Backend:** FastAPI (`web/backend/app.py`) serving paper metadata, live simulation execution/status, saved experiment results, matrix tensors, and Bengali tutorials.
- **Frontend:** Dark-themed responsive web app (`web/legacy_frontend/website/`) using Plotly.js for interactive charts/heatmaps across all 10 required sections:
  1. Research Overview
  2. Five Paper Explorer
  3. Architecture Visualizer
  4. Federated Learning Simulator
  5. Live Training Dashboard
  6. Matrix Explorer
  7. Performance Comparison
  8. Experiment History
  9. Results and Reports
  10. Bengali Learning Center

---

## 3. Autonomous Research Execution Plan (Phased)

| Phase | Scope | Deliverables | Verification Gate |
|---|---|---|---|
| **Phase 1 (Current)** | Environment check, architecture roadmap, directory setup, **working FL simulation prototype** | `configs/`, `src/implementation/common/`, `src/simulation/`, `tests/test_prototype.py`, Bengali guide | `pytest` passes on prototype; real metrics & matrix logged |
| **Phase 2** | Implement **FCCL** & **FCCL+** separately + unit tests + Digits/synthetic domain-shift runs | `src/implementation/fccl/`, `src/implementation/fccl_plus/`, `tests/test_fccl*.py` | Verified tensor shapes, loss decrease, real $\mathcal{M}$ & $S$ matrices |
| **Phase 3** | Implement **FedHARM** & **FedFoA** separately + unit tests + heterogeneous runs | `src/implementation/fedharm/`, `src/implementation/fedfoa/`, `tests/test_fed*.py` | Verified Top-$k$ grad extraction, QR/SVD Lemma 1 accuracy |
| **Phase 4** | Implement **MAPSeg** (3D MAE, MPL, GLC, Fed-MAPSeg) + unit tests on 3D volumetric data | `src/implementation/mapseg/`, `tests/test_mapseg.py` | Verified 3D masking, GLC shapes, Dice/CE loss, FedAvg |
| **Phase 5** | Original Research Contribution (formulate, math-verify, implement `src/implementation/proposed/`, run ablations) | `src/implementation/proposed/`, `src/experiments/`, `results/` | Independent math & code review subagents verify claims |
| **Phase 6** | Scientific Visualization & Full-Stack Interactive Website (FastAPI + Plotly) | `src/visualization/`, `website/` | End-to-end API & UI verification |
| **Phase 7** | Independent Verification & Complete Research Manuscript | `manuscript/MANUSCRIPT.md`, reviewer audit logs | All claims cross-checked against real `results/` files |
