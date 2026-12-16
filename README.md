# Federated Learning Research Lab (`FL_Research_Lab`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Tests: 135%2F135 Passing](https://img.shields.io/badge/Tests-135%2F135%20Passing-2ea44f.svg)](reports/SCIENTIFIC_TEST_REPORT.md)
[![Version: 0.6.0](https://img.shields.io/badge/Release-0.6.0-0969da.svg)](CHANGELOG.md)

**Modular PyTorch research platform and reproducible benchmark laboratory for heterogeneous Federated Learning under Non-IID label skew, model diversity, supervision asymmetry, and domain-shift regimes.**

---

## Research Overview

`Federated_Learning_Research_Lab` investigates how edge/silo clients holding incompatible neural architectures (`SimpleCNN`, `ResNetMini`, `MobileNetMini`, `EfficientNetMini`) can collaborate under strict privacy/data boundaries without sharing raw private samples or averaging incompatible model weights. The project pairs a **pure Python + PyTorch research engine (`src/`)** with a **zero-backend static React + TypeScript + Three.js research showcase (`web/frontend/`)** driven solely by offline-published, SHA-256 verified JSON archives.

---

## Abstract

Classical parameter-averaging Federated Learning (`FedAvg`) fails both structurally under client model heterogeneity and empirically under simultaneous label skew and covariate domain shift (`56.5%` $\to$ `7.5%` accuracy collapse on controlled channel-permuted synthetic data). This repository implements, audits, and benchmarks six federated paradigms spanning homogeneous consensus (`FedAvg`), unlabeled public-proxy logit/similarity distillation (`FCCL`, `FCCL+`), gradient-saliency activation alignment (`FedHARM`), public-data-free orthogonal subspace calibration (`FedFoA`), and 3D masked volumetric domain adaptation (`MAPSeg`). Following an evidence-based audit overhaul, the platform enforces four-way SHA-256 disjoint splitting (`train / proxy / val / test`), single-pass held-out test isolation (`eval_events == 1`), two-sided Student-$t$ confidence intervals, broken-autograd repair in `FedHARM` Eq. (1), masked-voxel-only 3D MAE loss in `MAPSeg`, and offline real-2D dataset pipelines (`MNIST`, `USPS`, `SVHN`, `CIFAR-10`).

---

## Motivation & Problem Statement

- **Motivation:** Cross-silo and cross-device deployments rarely permit identical model architectures across participants, yet many open-source FL prototypes silently mask validation-to-proxy leakage, conflate supervision budgets across baselines, or average incompatible tensors without shape validation.
- **Problem Statement:** Given $K$ decentralized clients with distinct backbones $\theta_k$, heterogeneous latent dimensions (`64-D` to `256-D`), Non-IID Dirichlet label skew ($\alpha = 0.5$), and optional covariate domain shift, design a reproducible research harness that:
  1. Prevents parameter averaging across incompatible models cleanly (`ValueError`),
  2. Isolates private training, shared/proxy data, validation selection, and single-pass testing with content hashes,
  3. Separates labeled vs. unlabeled vs. public-data-free regimes honestly during scientific comparison, and
  4. Documents exact paper-to-code gaps without inflating experimental claims.

---

## Research Objectives

1. **Maintain a Pure Python Research Engine:** Separate datasets (`src/datasets/`), methods (`src/implementation/`), simulation/metrics (`src/simulation/`), reproducible runners (`src/experiments/`), and scientific plotting (`src/visualization/`) with zero backend runtime dependencies.
2. **Enforce Leakage-Free Protocols:** Enforce disjoint four-way splits (`train`, `proxy`, `val`, `test`) and explicit external proxy normalization policies (`research/research_questions.md`).
3. **Verify Paper-to-Code Mathematical Fidelity:** Validate every core equation via deterministic unit tests (`135 / 135` passing across `30` modules).
4. **Track Exploratory vs. Confirmatory Evidence Transparently:** Distinguish frozen multi-seed synthetic baselines (`rebaseline_proxy_v2/`), exploratory single-seed MNIST pilots (`real_data_pilot_mnist_v1/`), fixture-tested adapters (`USPS`, `SVHN`, `CIFAR-10`), and explicitly unexecuted work (`FedFoA` MNIST, `MMWHS_CT_MRI`, `proposed/`).

---

## System Architecture

```text
  [ src/datasets/ ]                         [ src/implementation/ ]
   • Synthetic 2D/3D & Offline Real-2D       • common/: SimpleCNN, ResNetMini, MobileNetMini, EfficientNetMini
   • 4-Way SHA-256 Disjoint Splits           • common/: FeatureExtractorWrapper (single connected autograd graph)
   • UnlabeledProxyDataset / Labeled Shared  • fccl/, fccl_plus/, fedharm/, fedfoa/, mapseg/
                     \                                  /
                      v                                v
             [ src/simulation/ & src/experiments/ ]
              • Homogeneous FedAvg loop (fail-fast ValueError on heterogeneous models)
              • Frozen 5-seed Student-t benchmark, ablations, & Real-2D MNIST pilot runner
              • Evaluation guard (eval_events == 1), communication & provisioning accounting
                                       |
                                       v
        [ results/ & results/visual_documentation/ & src/visualization/ ]
         • Frozen JSONs, MNIST pilot logs, 25 300-DPI PNG/SVG plates, 4 PDF atlases
                                       |
             Offline Publisher (python -m src.experiments.publish_archives)
                                       v
                         [ web/frontend/ (Static SPA) ]
                          • React 19 + TS + Three.js interactive showcase (Netlify)
                          • archive_manifest.json + /research-atlas/*.png (Zero Backend)
```

For architectural specifications and data-flow invariants, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Implemented Algorithms & Model Architectures

### Algorithms

| Method | Paper | Supervision Group | Mechanism Summary | Code Module |
|---|---|---|---|---|
| **FedAvg** | McMahan et al., AISTATS 2017 | Group A (Homogeneous) | Sample-weighted consensus over homogeneous parameters | [`src/simulation/simulator.py`](src/simulation/simulator.py) |
| **FCCL** | Huang et al., CVPR 2022 | Group B (Unlabeled Proxy) | Class cross-correlation matrix (`FCCM`) + dual intra/inter distillation | [`src/implementation/fccl/fccl.py`](src/implementation/fccl/fccl.py) |
| **FCCL+** | Huang et al., IEEE TPAMI 2024 | Group B (Unlabeled Proxy) | Mean-centered `FCCM` + instance similarity (`FISL`) + `FNTD` | [`src/implementation/fccl_plus/fccl_plus.py`](src/implementation/fccl_plus/fccl_plus.py) |
| **FedHARM** | Kastellos et al., ECCV 2024 | Group C (**Labeled** Shared Subset) | Connected softmax saliency $\|\partial p_j^c / \partial F_j^b\|$ top-$k$ (`1920-D`) + $\alpha\mathcal{L}_{CE}+(1-\alpha)\mathcal{L}_{COS}$ | [`src/implementation/fedharm/fedharm.py`](src/implementation/fedharm/fedharm.py) |
| **FedFoA** | Liu et al., IEEE TNNLS 2025 | Group D (Public-Data-Free) | $Z=QR$, trace-ranked $\bar{R}$ pool, Orthogonal Procrustes SVD calibration | [`src/implementation/fedfoa/fedfoa.py`](src/implementation/fedfoa/fedfoa.py) |
| **MAPSeg** | Zhang et al., CVPR 2024 | 3D Medical UDA | `70%` 3D MAE (masked-only loss) + EMA teacher pseudo-labeling + GLC | [`src/implementation/mapseg/mapseg.py`](src/implementation/mapseg/mapseg.py) |
| **Proposed** | — | — | Future original hybrid method (`NOT IMPLEMENTED` stub) | [`src/implementation/proposed/`](src/implementation/proposed/README.md) |

### Actual Heterogeneous Client Architectures ([`src/implementation/common/models.py`](src/implementation/common/models.py))

| Model Architecture | Penultimate Dim | MNIST 1-Ch Params | RGB 3-Ch Params | Heterogeneous Role |
|---|---:|---:|---:|---|
| `SimpleCNN` | `128-D` | `151,498` | `152,074` | Baseline 2-stage conv backbone & `FedAvg` consensus model |
| `ResNetMini` | `256-D` | `834,874` | `835,450` | High-capacity 4-stage residual client (`92.4×` MNIST params vs. `MobileNetMini`) |
| `MobileNetMini` | `64-D` | `9,034` | `9,322` | Ultra-lightweight depthwise-separable edge client |
| `EfficientNetMini` | `96-D` | `47,554` | `47,842` | Compact SE-weighted inverted-bottleneck client |

---

## Experimental Methodology, Datasets & Evaluation Metrics

- **Four-Way Disjoint Data Isolation ([`src/datasets/validation.py`](src/datasets/validation.py)):** Heterogeneous runs partition available data cleanly into `(train, proxy, val, test)` with exact index disjointness and pixel SHA-256 hash verification (`0` overlap).
- **Datasets & Status ([`docs/DATASETS_AND_PROTOCOLS.md`](docs/DATASETS_AND_PROTOCOLS.md)):**
  - `SyntheticDomainDataset` (`3×32×32`, 10 classes) & `SyntheticVolumetricSegDataset` (`1×32×32×32`, 3 classes): active baselines and ablations.
  - Official `MNIST` (`60,000` train / `10,000` test, staged opt-in): executed for single-seed (`seed=42`) exploratory pilots (`FedAvg`, `FCCL`, `FCCL+`, `FedHARM`); `FedFoA` MNIST **`NOT RUN`**.
  - `USPS`, `SVHN`, `CIFAR-10`: offline adapters, normalization policies, and memory-bounded schedulers unit-tested on fixtures (`NOT RUN` on full downloads).
  - `MMWHS_CT_MRI`: download gated by license (`NOT RUN`).
- **Evaluation Metrics ([`src/simulation/evaluation.py`](src/simulation/evaluation.py), [`src/experiments/real_2d/metrics.py`](src/experiments/real_2d/metrics.py)):** Accuracy, balanced accuracy, macro/weighted F1 (`present_union_zero_division_0`), ROC-AUC (OvR), Expected Calibration Error (`ECE`), Brier score, Student-$t$ 95% CIs (`df = n - 1`), `A_Intra`/`A_Inter`, and 3D `Dice`/`IoU`/`HD95`/`ASSD`.

---

## Verified Quantitative Results

> **Supervision Asymmetry Notice:** Group A (`48k` homogeneous private), Group B (`96` unlabeled proxy samples/round), Group C (`5,000` **labeled** shared samples $\times 3$ rounds), and Group D (public-data-free) operate under unequal supervision and communication budgets. Do **not** rank raw accuracies across groups as equivalent algorithms.

| Method | Supervision Group | Frozen 5-Seed Synthetic `v2` Acc (95% Student-$t$ CI) | Exploratory MNIST `seed=42` Test Acc (*n=1*) | MNIST Macro F1 | MNIST Algo Comm | Status |
|---|---|---|---|---:|---:|---|
| **FedAvg** | Group A (Homog. `SimpleCNN`) | `38.75% ± 21.48%` | `0.9736` (`48k` train) | `0.9734` | `13.89 MiB` (`24 tx`) | **Executed** (`MNIST seed=42` + `5-seed v2`) |
| **FCCL** | Group B (Unlabeled Proxy) | `22.88% ± 3.85%` | `0.8127` (`96` unlabeled) | `0.8066` | `0.029 MiB` (`24 tx`) | **Executed** (`MNIST seed=42` + `5-seed v2`) |
| **FCCL+** | Group B (Unlabeled Proxy W+S) | `22.19% ± 4.02%` | `0.8393` (`96` unlabeled) | `0.8351` | `0.120 MiB` (`24 tx`) | **Executed** (`MNIST seed=42` + `5-seed v2`) |
| **FedHARM** | Group C (`reduced_scale`, **Labeled**) | `28.12% ± 4.04%` | `0.9724` (`5,000` **labeled** $\times 3$) | `0.9721` | `878.91 MiB` (`3,768 tx`) | **Executed** (`MNIST seed=42` + `5-seed v2`) |
| **FedFoA** | Group D (Public-Data-Free) | `14.50% ± 5.22%` | **`NOT RUN`** | `—` | `—` | **Synthetic `v2` & Unit-Tested** (`MNIST NOT RUN`) |
| **MAPSeg** | 3D Medical UDA | `32³` Synthetic Smoke | **`NOT RUN`** | `—` | `—` | **`32³` Unit-Tested** (`MMWHS_CT_MRI NOT RUN`) |
| **Proposed** | — | `—` | **`NOT RUN`** | `—` | `—` | **`NOT IMPLEMENTED`** |

*Reference Sanity Baseline (`CentralizedSanityBaseline`, `SimpleCNN`, synthetic seed 42, 15 epochs):* `88.75%` test accuracy ([`centralized_synthetic_sanity.json`](results/rebaseline_proxy_v2/centralized_synthetic_sanity.json)). Deeper MNIST supervision analysis lives in [research/research_notes/mnist_pilot_and_supervision_asymmetry.md](research/research_notes/mnist_pilot_and_supervision_asymmetry.md) and [FINAL_RESEARCH_PROJECT_CLOSURE_REPORT.md](FINAL_RESEARCH_PROJECT_CLOSURE_REPORT.md).

---

## Visual Research Atlases & Static Web Showcase

All visualizations are standardized from verified source code and JSON records under [`results/visual_documentation/`](results/visual_documentation/TASK_33_VISUAL_TRANSFORMATION_REPORT.md):

| Research Volume (PDF) | Scope & Contents | Path |
|---|---|---|
| **Architecture Atlas** | System pipeline, FL paradigms, exact PyTorch layer graphs, 6 method blueprints, & 6-gate reproducibility | [FL_Research_Architecture_Atlas.pdf](results/visual_documentation/pdfs/FL_Research_Architecture_Atlas.pdf) |
| **Experimental Results Atlas** | Official MNIST pilot (`Seed 42`), Groups A–D comparability, `4×10` Dirichlet skew, calibration, & comm/CPU accounting | [FL_Research_Experimental_Results_Atlas.pdf](results/visual_documentation/pdfs/FL_Research_Experimental_Results_Atlas.pdf) |
| **Advanced Analysis Atlas** | Digit prediction skew, comm–accuracy Pareto frontier, 5-seed Student-$t$ baseline, domain-shift collapse, & prototype audit ledger | [FL_Research_Advanced_Analysis_Atlas.pdf](results/visual_documentation/pdfs/FL_Research_Advanced_Analysis_Atlas.pdf) |
| **Complete Figure Catalog** | Full evidence register of all `25` standardized figures (`300 DPI PNG` + `SVG`) and legacy asset dispositions | [FL_Research_Complete_Figure_Catalog.pdf](results/visual_documentation/pdfs/FL_Research_Complete_Figure_Catalog.pdf) |

---

## Reproducibility & Quick Start

```powershell
# 1. Install core Python dependencies (PyTorch >= 2.2, NumPy, SciPy, Matplotlib)
pip install -r requirements.txt

# 2. Run the full 135-test pure scientific verification suite across 30 modules
python -m unittest discover -s tests -v

# 3. Run the frozen 5-seed synthetic confirmatory benchmark
python -m src.experiments.benchmark.runner

# 4. Inspect or publish curated JSON results to the static showcase (dry-run default)
python -m src.experiments.publish_archives

# 5. Build the completely static React + TypeScript + Three.js showcase
npm --prefix web/frontend install
npm --prefix web/frontend run build
```

For full determinism guarantees and RNG/checkpoint protocols, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [reports/SCIENTIFIC_TEST_REPORT.md](reports/SCIENTIFIC_TEST_REPORT.md).

---

## Repository Structure

```text
Federated_Learning_Research_Lab/
├── configs/                # Versioned experiment JSON configurations
├── docs/                   # Unified architecture, methodology, reliability, & Task 17 audits
├── research/               # Literature catalog, research questions, gaps, survey, & MNIST notes
├── reports/                # Scientific test ledger (135/135) & verification reports
├── results/
│   ├── real_data_pilot_mnist_v1/ # Exploratory MNIST seed=42 pilot JSONs, metrics, & figures
│   ├── rebaseline_proxy_v1/      # Post-proxy-isolation 3-seed pilot records
│   ├── rebaseline_proxy_v2/      # Frozen Task 11 5-seed Student-t baseline + centralized sanity
│   └── visual_documentation/     # 25 standardized PNG+SVG plates, 4 PDF atlases, & Task 33 audit
├── src/
│   ├── datasets/           # Offline-first MNIST/USPS/SVHN/CIFAR-10 adapters, 4-way split guards
│   ├── implementation/     # Common models/registry/feature_extractor + FCCL, FCCL+, FedHARM, FedFoA, MAPSeg
│   ├── simulation/         # Homogeneous FedAvg engine, comms accounting, calibration metrics
│   ├── experiments/        # real_2d/, benchmark/, ablation/, reliability/, publish_archives.py
│   └── visualization/      # Linear CKA / correlation matrices & 300-DPI plotting utilities
├── tests/                  # 135 pure scientific tests across 30 modules
├── web/frontend/           # Completely static Vite + React + TS + Three.js showcase (Netlify)
├── .gitattributes          # Cross-platform line-ending & binary attribute rules
├── .gitignore              # Excludes raw data/, binary caches, and copyrighted papers/**/*.pdf
├── CITATION.cff            # Verified software & paper metadata (v0.6.0)
├── CHANGELOG.md            # Versioned research & engineering changelog
├── CONTRIBUTING.md         # Contributor workflow & reproducibility requirements
├── LIMITATIONS.md          # Explicit scientific, hardware, & unexecuted boundaries
└── pyproject.toml          # Package metadata & pytest configuration
```

*(Note: Reference publisher PDFs under `papers/` are retained locally for academic inspection and untracked from Git via `.gitignore`; verified bibliographic details and official DOIs live in [research/paper_references.md](research/paper_references.md).)*

---

## Honest Implementation Status Table

| Component | Status | Verification Basis |
|---|---|---|
| Four-way split & SHA-256 deduplication | **`IMPLEMENTED`** | `tests/test_proxy_data_integrity.py`, `tests/test_data_leakage.py` |
| `FedAvg` homogeneous engine + heterogeneity reject guard | **`IMPLEMENTED`** | `tests/test_evaluation_integrity.py`, `5-seed v2`, `MNIST seed=42` |
| `FCCL` & `FCCL+` heterogeneous learners | **`IMPLEMENTED`** | `tests/mathematical/test_fccl_*`, `5-seed v2`, `MNIST seed=42` |
| `FedHARM` connected Eq. (1) saliency alignment | **`PARTIALLY IMPLEMENTED`** | Task 26 repaired autograd (`test_fedharm_audit.py`), reduced-scale variant |
| `FedFoA` QR/SVD + deterministic linear probe | **`PARTIALLY IMPLEMENTED`** | `test_fedfoa_*`, `5-seed v2` (**real MNIST `NOT RUN`**) |
| `MAPSeg` 3D MAE + MPL + GLC | **`PARTIALLY IMPLEMENTED`** | Task 13 fixed MAE/GLC (`test_mapseg_*`), `32^3` synthetic (**`MMWHS_CT_MRI` `NOT RUN`**) |
| `USPS` / `SVHN` / `CIFAR-10` adapters & transforms | **`IMPLEMENTED (FIXTURE-TESTED)`** | `tests/unit/test_real_dataset_adapters.py` (**full benchmarks `NOT RUN`**) |
| `src/implementation/proposed/` | **`NOT IMPLEMENTED`** | Placeholder specification directory only |

---

## Limitations & Future Directions

- **Limitations ([LIMITATIONS.md](LIMITATIONS.md)):** Single-seed exploratory MNIST (`seed=42`, `K=1`), CPU-only execution (`torch 2.9.1+cpu`), absence of $(\epsilon, \delta)$-differential privacy / secure aggregation, `FedFoA` MNIST unexecuted, and real 3D medical datasets (`MMWHS_CT_MRI`) unexecuted.
- **Future Directions ([research/research_gaps.md](research/research_gaps.md)):** Execute `FedFoA` on real MNIST, scale to multi-seed `MNIST+USPS+SVHN` cross-domain $A_{\text{Inter}}$ evaluation, benchmark full ECCV 2024 `FedHARM` schedules on GPU, add privacy noise trade-offs, and implement original extensions in `src/implementation/proposed/`.

---

## References

Full author rosters, summaries, local code mappings, and deviations are maintained in [research/paper_references.md](research/paper_references.md):

1. H. B. McMahan et al., *"Communication-Efficient Learning of Deep Networks from Decentralized Data,"* AISTATS 2017 — <https://arxiv.org/abs/1602.05629>
2. W. Huang, M. Ye, and B. Du, *"Learn from Others and Be Yourself in Heterogeneous Federated Learning,"* CVPR 2022 — <https://doi.org/10.1109/CVPR52688.2022.00990>
3. W. Huang et al., *"Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning,"* IEEE TPAMI 2024 — <https://doi.org/10.1109/TPAMI.2023.3327373>
4. A. Kastellos et al., *"FedHARM: Harmonizing Model Architectural Diversity in Federated Learning,"* ECCV 2024 — <https://doi.org/10.1007/978-3-031-73036-8_3>
5. Y. Liu et al., *"Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning,"* IEEE TNNLS 2025 — <https://doi.org/10.1109/TNNLS.2025.3541642>
6. X. Zhang et al., *"MAPSeg: Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation,"* CVPR 2024 — <https://doi.org/10.1109/CVPR52733.2024.00559>

---

## Citation, Contributing & License

- **Citation:** See [CITATION.cff](CITATION.cff) (or GitHub's *Cite this repository* panel).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md).
- **License:** Released under the MIT License ([LICENSE](LICENSE)).
