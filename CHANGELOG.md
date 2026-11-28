# Changelog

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
