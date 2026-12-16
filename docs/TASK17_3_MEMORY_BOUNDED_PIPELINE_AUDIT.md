# Task 17.3 — Memory-Bounded Proxy Pipeline & Complete Leakage Isolation Audit Report

- **Repository:** `MOHENDRA-3850/Federated_Learning_Research_Lab`
- **Git HEAD:** `f299796ef5ce376811a589707c332e05c954f357`
- **Execution Mode:** Scoped engineering fixes + regression tests + full verification (`download=False`, `data/` absent)
- **Final Readiness Classification:** **READY WITH CONDITIONS** (all Task 17.2 engineering defects fixed and verified; live real-2D execution awaits explicit user authorization to stage upstream datasets under `data/`)

---

## 1. Baseline & Artifact Integrity

- `Test-Path data`: `False` (zero datasets downloaded).
- `archive_manifest.json` SHA-256: `707ADD945B63C9D7D68F237531FEC51A63001B17D91CC3A258768928B6C63CBF` (unchanged).
- Task 11 frozen artifact SHA-256 hashes (all verified unchanged):
  - `results/rebaseline_proxy_v2/centralized_synthetic_sanity.json`: `E0FB9DC04AFC622CB47FBECAAB9A39507F21321A627E8570873DC1705E453DCF`
  - `results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.json`: `B05AB1E53497BB7229F429D210E719959F8A76E014A7B72801044BAB9336C6B1`
  - `results/rebaseline_proxy_v2/confirmatory_benchmark_5seed.md`: `76520F288D192AC09BDE5DCEAD202A73679F07907959004D98A817D2C162BEDB`

---

## 2. Classification of Task 17.3 Engineering Fixes

| Item | Classification | Evidence & Verification |
|---|---|---|
| Zero-copy index-backed `UnlabeledProxyDataset` | **FIXED AND VERIFIED** | `src/datasets/download.py` (`UnlabeledProxyDataset`, lines 64–140): stores O(1) reference `_raw_image_source = subset.dataset.raw_images` + int64 `_source_idx_tensor`, avoiding selected-image copies and label references. Verified via `data_ptr()` equality, `allocated_bytes == 20 * 8 = 160` bytes vs `referenced_source_slice_bytes == 61440` bytes, surviving wrapper deletion (`del c_tr`), while preserving `materialized_float32_buffer` for legacy synthetic callers. |
| Zero-copy SHA-256 extraction | **FIXED AND VERIFIED** | `src/datasets/validation.py` (`_extract_image_sha256`, lines 50–52): calls `cur.get_raw_sample(cur_idx)` directly without cloning or stacking proxy tensors. |
| Lazy per-round proxy scheduling (`FCCL` / `FCCL+`) | **FIXED AND VERIFIED** | `src/experiments/real_2d/runner.py` (`LazyProxyRoundSchedule`, lines 335–419): generates only round `r_idx` batch(es) on demand, releases references with `del x_pub` / `del x_pub_w, x_pub_s`, maintains `lazy_schedule_retained_batches = 0`. Verified via `weakref.ref` non-retention after round iteration and identical-seed reproducibility. Also fixed copy-pasted `FCCL` `protocol_fidelity` citation (`Huang et al., CVPR 2022 (FCCL)`). |
| Lazy `FedHARM` shared loader | **FIXED AND VERIFIED** | `src/experiments/real_2d/runner.py` (`_prepare_fedharm_shared_plan`, lines 470–487, and `FedHARM` round loop): streams shared mini-batches via lazy `DataLoader` (`num_workers=0`) with deterministic per-round `WeakTransform.reset_seed(round_tf_seed)` synchronization between `extract_shared_descriptors` and `align_on_shared` passes instead of retaining all epoch float32 batches in RAM. |
| Complete 10-component resource accounting | **FIXED AND VERIFIED** | `src/datasets/download.py` (`estimate_proxy_materialization_bytes`, lines 193–266) and `src/experiments/real_2d/runner.py` (`_build_resource_accounting`, lines 489–565) report all 10 memory components, classify `measured` vs `estimated`, and separate `cpu_ram_bytes_estimate` from `gpu_vram_bytes_estimate` (`0` on CPU). |
| Adapter wrapper cleanup in runners | **FIXED AND VERIFIED** | `src/experiments/real_2d/runner.py` (`_run_single_domain`, `_run_cross_domain_transfer`, `_run_multi_domain_collaboration`): releases `ext_proxy_ad = None` (freeing external label arrays) and `domain_adapters.clear()` after split/isolation checks. |
| Complete multi-domain cross-split SHA-256 isolation | **FIXED AND VERIFIED** | `src/experiments/real_2d/runner.py` (`_validate_multi_domain_cross_isolation`, lines 84–102): checks every `(domain_i, domain_j)` split tuple (`tr_i vs val_j`, `tr_i vs te_j`, `val_i vs te_j`, `px_i vs tr_j/val_j/te_j`, and `external_proxy vs all tr/val/te`). Runs even when `dedup_by_content_hash=False`. Verified by collision injection tests (`px_0 vs te_1`, `px_1 vs te_0`, external proxy vs Domain 1 test). |

---

## 3. Worked CPU RAM Component Estimates (`batch_size=32`, index-backed uint8 adapter)

| Scenario | Method | Selected Count | Full Adapter RAM (Bytes) | Index Array Wrapper (Bytes) | Current-Round Peak Batch (Bytes) | Dual-View / FedHARM Work (Bytes) | Transform Temps (Bytes) | Retained Schedule (Bytes) | Conservative Est. Total (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MNIST` (60k raw `1x28x28`) | `FCCL` | 5,000 | 47,040,000 | 80,000 | 100,352 | 0 | 200,704 | 0 | **3.8341 MiB** |
| `MNIST` (60k raw `1x28x28`) | `FCCL+` | 5,000 | 47,040,000 | 80,000 | 100,352 | 200,704 | 200,704 | 0 | **3.9298 MiB** |
| `MNIST` (60k raw `1x28x28`) | `FedHARM` | 5,000 | 47,040,000 | 80,000 | 100,352 | 38,500,352 | 200,704 | 0 | **40.4552 MiB** |
| `USPS` (7,291 raw `1x16x16`) | `FCCL+` | 729 | 1,866,496 | 11,664 | 100,352 | 200,704 | 200,704 | 0 | **0.3694 MiB** |
| `SVHN` (73,257 raw `3x32x32`) | `FCCL+` | 5,000 | 225,045,504 | 80,000 | 393,216 | 786,432 | 786,432 | 0 | **15.3984 MiB** |
| `CIFAR10` (50k raw `3x32x32`) | `FCCL` | 5,000 | 153,600,000 | 80,000 | 393,216 | 0 | 786,432 | 0 | **15.0234 MiB** |
| `CIFAR10` (50k raw `3x32x32`) | `FCCL+` | 5,000 | 153,600,000 | 80,000 | 393,216 | 786,432 | 786,432 | 0 | **15.3984 MiB** |
| `CIFAR10` (50k raw `3x32x32`) | `FedHARM` | 5,000 | 153,600,000 | 80,000 | 393,216 | 38,793,216 | 786,432 | 0 | **51.6445 MiB** |
| `CIFAR10` (50k uncapped) | `FCCL+` | 50,000 | 153,600,000 | 800,000 | 393,216 | 786,432 | 786,432 | 0 | **147.2344 MiB** |

**Explicit Scope & Conservative Assumptions:**
- On CPU (`device="cpu"`), `gpu_vram_bytes_estimate = 0`; all model weights, estimated Adam (`2x`) / SGD (`1x`) optimizer state, adapter `uint8` tensors, and per-round float32 mini-batches reside in host CPU RAM.
- `fedharm_shared_tensors_bytes` uses `selected_count * 1920 * 4 + single_batch_bytes` as a conservative per-sample upper bound in the pre-check estimator, whereas the runtime lazy loader keeps only 1 `(x_b, y_b)` mini-batch and per-batch server descriptors `round_g_descs` live per round.
- `UnlabeledProxyDataset` preserves `adapter.raw_images` resident bytes cleanly for O(1) indexing; therefore `max_proxy_samples` bounds active proxy index mapping and per-round transforms, not the upstream adapter tensor size itself (`full_adapter_dataset_bytes`).

---

## 4. Known Scope Boundaries & Honest Limitations

1. **Exact Binary Hashing vs. Perceptual Similarity:** `_extract_image_sha256` hashes pre-transform raw uint8 pixel bytes. Identical re-encoded, JPEG-recompressed, or resized near-duplicates across domains would require perceptual hashing (`pHash`) and remain explicitly outside Task 17.3 guarantees.
2. **Dataset Staging Condition:** `data/` remains absent (`Test-Path data == False`). All empirical verification ran on deterministic synthetic binary/`.mat`/`.bz2`/pickle fixtures adhering to exact upstream schemas (`tests/unit/test_proxy_normalization_and_memory.py`, `tests/unit/test_real_dataset_adapters.py`, `tests/unit/test_real_2d_runner.py`).
3. **Full Test Suite Verification:** `python -m unittest discover -s tests -v` ran **132 tests in 381.193s** with **132 passed, 0 failures, 0 errors, 0 skipped**.
