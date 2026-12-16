# Publication Readiness Plan

## 1. Current Status Assessment
- **Engineering & Instrumentation:** Publication-grade modular architecture, 300-DPI PNG/SVG/PDF figures, numerically safe matrix computations, SQLite provenance, and documented failure analysis (`7.5%` domain-shift collapse).
- **Empirical Evidence:** **Not yet publication-ready** because all 5 heterogeneous research methods (`FCCL`, `FCCL+`, `FedHARM`, `FedFoA`, `MAPSeg`) are currently `UNIT_TESTED` only, not multi-seed `REPRODUCED` on real standard benchmarks.

## 2. Gate Checklist Before Paper Submission
1. **Fix P1 Mathematical/Dispatch Bugs:**
   - Fix `glc_cosine_loss` denominator in `src/implementation/mapseg/mapseg.py`.
   - Fix `extract_grad_topk_descriptor` softmax saliency in `src/implementation/fedharm/fedharm.py`.
   - Wire `FCCL`, `FCCL+`, `FedHARM`, `FedFoA` runners into `experiment_service.py` (or restrict API schema until wired).
2. **Fix P2 Reliability Items:**
   - Persist client optimizers across rounds in `fccl.py`, `fccl_plus.py`, `fedharm.py`, `fedfoa.py`.
   - Add projection/batch-size guard in `FedFoAClient`.
   - Wrap `sqlite3.connect` with `contextlib.closing` in `database.py`.
3. **Run Multi-Seed Real Benchmarks (Part 7):**
   - Download `MNIST`, `USPS`, `SVHN`, `CIFAR10`, `CIFAR100` (with user confirmation).
   - Execute 3+ seeds across `SOLO`, `FedAvg`, `FedProx`, `FedBN`, `FCCL`, `FCCL+`, `FedHARM`, `FedFoA`.
4. **Generate Camera-Ready Figures & Tables:**
   - Mean ± 95% CI convergence curves (`plot_multi_seed_curves`), ablation bars, and fairness/communication tables.
