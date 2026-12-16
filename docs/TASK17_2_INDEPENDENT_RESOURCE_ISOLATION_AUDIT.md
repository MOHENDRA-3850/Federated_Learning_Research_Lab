# Task 17.2 — Independent Proxy Memory, Normalization & Data-Isolation Audit

**Audit Timestamp:** `2026-12-12T17:33:06+05:30`  
**Audit Mode:** Strictly Read-Only Source & Fixture Inspection (zero code/test changes, zero downloads)  
**Git HEAD:** `f299796ef5ce376811a589707c332e05c954f357`  
**Final Classification:** **`READY WITH CONDITIONS`**

---

## Executive Verdict

Task 17.1 eliminated duplicate `float32 + uint8` storage inside `UnlabeledProxyDataset`, eliminated silent Domain-0 inheritance for external proxies, added pre-materialization memory checks, and verified deterministic permutation sampling. However, an independent source audit confirms several **partial-coverage boundaries and retention behaviors** that must be understood clearly before executing a real-dataset pilot:

1. `max_proxy_samples` bounds `UnlabeledProxyDataset` storage (`proxy_out`), **not** full upstream adapter memory (`ext_proxy_ad`, `train_ad`, `test_ad`), which stays resident in Python stack frames throughout `_execute_core_protocol()`.
2. `estimate_proxy_materialization_bytes()` is a **lower-bound component estimate under documented assumptions** (resident pool + 1 working batch), excluding `ext_proxy_ad` (~146.48 MiB for full CIFAR-10), `rounds`-long pre-stacked `float32` schedule batches, transient `torch.stack` clones, and model/optimizer tensors.
3. Normalization math is exact for `native_proxy_normalization` (native channels), `unit_interval_normalization`, and `explicit_shared_normalization`; **only** 3-channel-to-1-channel native adaptation uses a $\rho=1$ arithmetic-mean std approximation ($\frac{\sigma_R+\sigma_G+\sigma_B}{3}$).
4. Cross-domain external proxy SHA-256 isolation is complete across all participating domains, whereas multi-domain *internal* pooled proxies (`external_proxy_dataset=None`) validate per-domain disjointness without cross-domain test hash checks, and raw-byte SHA-256 detects exact binary duplicates only.

---

## 1. Full Dataset Memory Accounting (`PARTIALLY VERIFIED`)

### End-to-End Lifecycle Trace
1. **Adapter Loading (`_load_adapter_pair`, `runner.py:L248` & `_load_external_proxy_adapter`, `runner.py:L275`):**
   - Loads full raw `uint8` tensors `(N, C, H, W)` into RAM inside `BaseReal2DAdapter.raw_images` (`adapters.py:L120`).
   - **Important:** `ext_proxy_ad` loads **100%** of the external proxy source (`50,000` `CIFAR-10` train samples = `146.48 MiB` `uint8`) **before** `max_proxy_samples` or `max_proxy_memory_mb` is evaluated.
   - Because `_run_single_domain` (`runner.py:L1022`), `_run_cross_domain_transfer` (`L1123`), and `_run_multi_domain_collaboration` (`L1251`) keep `ext_proxy_ad`, `train_ad`, and `test_ad` referenced in local variables (and via `Subset` references inside `train_sub` / `val_sub` / `test_sub`), `ext_proxy_ad.raw_images` remains resident in RAM during `_execute_core_protocol()` rather than being explicitly deleted after filtering.
2. **Proxy Selection & `UnlabeledProxyDataset` Construction (`download.py:L61-84`, `L120-168`, `L490-541`):**
   - `select_deterministic_proxy_indices()` builds an integer index list (negligible RAM).
   - `UnlabeledProxyDataset.__init__()` (`download.py:L69-76`) allocates a single `uint8` `self.raw_images` buffer (`_images = None`) — reducing proxy pool retention by 5× on adapters compared to the prior `float32 + uint8` design.
   - **Temporary Copy Overhead (`L70-74`):** `[subset.dataset.raw_images[int(i)].detach().clone() ...]` followed by `torch.stack(...)` creates a `2×` peak transient allocation (`~29.30 MiB` peak for 5,000 CIFAR-10 images) before the temporary Python list drops.
3. **Transform, Dual-View & Multi-Round Batch Materialization (`_build_proxy_round_schedule_real`, `runner.py:L315-391`):**
   - Pre-materializes **all `rounds` batches simultaneously** as `float32` tensors in RAM: `batches_primary` (`rounds × [B, C, H, W]`) plus, for `FCCL+` (`dual_views=True`), `batches_strong` (`rounds × [B, C, H, W]`), alongside `WeakTransform`/`StrongTransform` intermediates (`F.pad`, `F.interpolate`, `torch.randn` noise).
   - For `FedHARM`, `_resolve_fedharm_batches()` (`runner.py:L430`) preloads all shared subset batches as `float32` tuples (`n_shared × C_out × H_out × W_out × 4` bytes).
4. **Client Partitions & Sequential Workers (`num_workers=0`):**
   - `build_federated_partitions()` (`partitioning.py:L166-175`) creates `Subset` / `TransformedSubset` views referencing `train_ad.raw_images` (no image duplication). `num_workers=0` prevents forked multi-worker memory duplication. Only one client's mini-batch gradients/activations are live at a time.

**Conclusion:** `max_proxy_samples` strictly bounds `UnlabeledProxyDataset.raw_images` and the hashed selection pool, **not** upstream `ext_proxy_ad` or private `train_ad`/`test_ad` memory already loaded on Python stack frames.

---

## 2. Memory Estimator Correctness (`PARTIALLY VERIFIED`)

Audited [`estimate_proxy_materialization_bytes()`](../src/datasets/download.py#L171-L213):

- **Exact Formula Implemented:**
  $$\text{estimated\_total\_bytes} = \underbrace{\text{selected\_count} \times (C_{\text{raw}} \cdot H_{\text{raw}} \cdot W_{\text{raw}} \cdot \text{elem\_bytes})}_{\text{resident\_storage\_bytes}} + \underbrace{\text{eff\_bs} \times C_{\text{out}} \cdot H_{\text{out}} \cdot W_{\text{out}} \cdot 4 \times (2 \text{ if dual\_views else } 1)}_{\text{working\_batch\_bytes}}$$
- **Verified Inputs:** Uses actual `raw_images.shape[1:]` & `.element_size()` (`1` for `uint8`, `4` for `float32`), exact `selected_count`, aligned `(C_out, H_out, W_out)`, `eff_bs = min(batch_size, selected_count)`, and `2×` factor when `proxy_dual_views=True`.
- **Classification of Estimator:** Strictly a **lower-bound component estimate under explicitly documented assumptions** (NOT total process RAM).
- **Excluded Memory Components:**
  1. Upstream `ext_proxy_ad` (`~146.48 MiB` for 50k CIFAR-10) and `train_ad`/`test_ad` adapters.
  2. Transient `torch.stack` clone list (`1× resident_storage_bytes` during `__init__`).
  3. Pre-stacked rounds `2..T` inside `_build_proxy_round_schedule_real()` (`(rounds - 1) * working_batch_bytes` or `(2*rounds - 1)` for `FCCL+`).
  4. `_resolve_fedharm_batches()` full shared-subset `float32` materialization (`proxy_labeled=True` branch uses `resident_storage_bytes` without copying `UnlabeledProxyDataset`, then preloads `float32` batches later).
  5. Model weights/optimizers (`0.04–3.19 MiB`/client), PyTorch allocator fragmentation, and per-sample transform intermediates.

### Worked Component Estimates (`batch_size = 32`, `uint8` `raw_images`)

| Dataset | Pool `selected_count` | Output Shape | Resident Proxy `uint8` | `FCCL` Lower-Bound Est. (`1` batch) | `FCCL+` Lower-Bound Est. (`2` views) | Excluded Upstream Raw Adapter (`train`) |
|---|---|---|---|---|---|---|
| **MNIST** (10% pool subset) | `5,000` | `(1, 28, 28)` | `3.7384 MiB` | `3.8341 MiB` | `3.9298 MiB` | `44.86 MiB` (`60k`) |
| **USPS** (10% internal) | `729` | `(1, 16, 16)` | `0.1780 MiB` | `0.2092 MiB` | `0.2405 MiB` | `1.78 MiB` (`7,291`) |
| **SVHN** (capped) | `5,000` | `(3, 32, 32)` | `14.6484 MiB` | `15.0234 MiB` | `15.3984 MiB` | `214.62 MiB` (`73,257`) |
| **CIFAR-10** (pilot cap) | `5,000` | `(3, 32, 32)` | `14.6484 MiB` | `15.0234 MiB` | `15.3984 MiB` | `146.48 MiB` (`50k`) |
| **CIFAR-10** (uncapped) | `50,000` | `(3, 32, 32)` | `146.4844 MiB` | `146.8594 MiB` | `147.2344 MiB` | `146.48 MiB` (`50k`) |

---

## 3. Normalization Mathematics Audit (`VERIFIED` + Documented Nuances)

Inspected [`_resolve_proxy_transform_config()`](../src/experiments/real_2d/runner.py#L177-L245) & [`_align_image_tensor()` / `_normalize_tensor()`](../src/datasets/augmentations.py#L26-L76):

1. **Pixel scaling before normalization & zero double normalization (`VERIFIED`):**
   - Read-only numerical verification confirmed `uint8 [0, 255]` passes through `_align_image_tensor` (`img / 255.0 -> [0.0, 1.0]`, channel align, resize) **before** geometric/photometric clamping in `[0, 1]`, followed once by `(x - mean) / std` (`_normalize_tensor`).
   - Exact tensor outputs matched analytic calculations (`atol=1e-6`) for all three policies (`native_proxy_normalization`, `unit_interval_normalization`, `explicit_shared_normalization`).
2. **External proxy isolation from domain-0 (`VERIFIED`):**
   - Multi-domain `MNIST + USPS + SVHN` + external `CIFAR10` sets `proxy_cfg` from `ext_proxy_ad.metadata` (`CIFAR10` `[0.4914, 0.4822, 0.4465] / [0.2470, 0.2435, 0.2616]`, `inherited_from_domain0 = False`). Private domain transforms stay untouched (`preserve_native`).
3. **Zero, negative, NaN, and Inf std rejection (`VERIFIED`):** Checked in both `Real2DExperimentConfig.validate()` (`config.py:L166-190`) and `_resolve_proxy_transform_config()` (`runner.py:L196-218`).
4. **Channel-adaptation mathematics nuances (`PARTIALLY VERIFIED`):**
   - `1 -> 3` channel expansion repeats `(m,)` -> `(m, m, m)` and `(s,)` -> `(s, s, s)`, which is **exact** when grayscale pixels are replicated across channels.
   - `3 -> 1` RGB-to-grayscale averaging computes `mean = sum(m)/3` (**exact** linearity of expectation) and `std = sum(s)/3` (**$\rho=1$ unit-correlation upper bound** of true $\sqrt{\sum \sigma_c^2 + 2\sum_{a<b}\text{Cov}(X_a,X_b)} / 3$ because off-diagonal channel covariances are unavailable). Explicitly flagged via `channel_adapted_from_native: True`; `unit_interval_normalization` avoids this heuristic cleanly.
   - When `external_proxy_dataset=None` in multi-domain `FCCL`/`FCCL+`, pooled internal proxies use Domain 0's `native_proxy_normalization` stats across the `ConcatDataset` batch (`shared_proxy_cfg = d_proxy_cfg` at `d_idx=0`, `runner.py:L1260-1266`) so all heterogeneous samples inside one proxy tensor share one scale (`unit_interval_normalization` avoids domain-specific skew).

---

## 4. Complete Image-Level Leakage Audit (`VERIFIED` External; `PARTIALLY VERIFIED` Internal Multi-Domain)

1. **Hashing timing & canonical input (`download.py:L388-403`, `validation.py:L44-69`):**
   - `_extract_image_sha256` traverses wrappers back to `raw_images[orig_idx]` (`uint8`) **before** any resize, channel conversion, or augmentation.
2. **All split intersections covered:**
   - **Single-domain:** `test_hashes` excluded from `train_adapter`; internal duplicates excluded; `(train, proxy, val)` disjoint by index and `(train, val, test, [proxy])` verified by SHA-256.
   - **Cross-domain transfer (`runner.py:L1146-1153`):** Verified `(train_sub, val_sub, src_test_sub, [proxy_sub], tgt_test_sub)` disjoint by SHA-256 via `extra_disjoint_sets=(tgt_test_sub,)`.
   - **Multi-domain collaboration with external proxy (`runner.py:L1217-1228`, `L1291-1311`):** Collects `extra_forbidden_hashes` across domains `1..K-1` (`tr_ad` + `te_ad`), merges with domain 0's `seen_train_hashes | test_hashes`, filters `ext_proxy_ad` **before** sampling/materialization, and asserts `validate_disjoint_image_hashes(proxy_pieces[0], *all_domain_split_refs)` across all $K$ domains' `train`, `val`, and `test`.
3. **Identified Limits & Minor Gap:**
   - **Minor internal-proxy gap (`runner.py:L1310`):** When `external_proxy_dataset=None` in multi-domain collaboration (`internal` pooled proxy), `validate_disjoint_image_hashes` checks each domain internally (`px_d` vs `tr_d, val_d, te_d`), not cross-domain (`px_0` vs `te_1`). Standard datasets (`MNIST` `28x28`, `USPS` `16x16`, `SVHN` `32x32`) differ in dimensions so exact bytes cannot collide anyway, though adding cross-domain checks is a good future hardening item.
   - **Exact binary SHA-256 boundary:** Resized, brightness-altered, or grayscale-vs-RGB-encoded equivalents have distinct raw bytes and are not caught by cryptographic SHA-256 (perceptual deduplication is `NOT IMPLEMENTED`).

---

## 5. Deterministic Sampling Audit (`VERIFIED`)

Verified on `select_deterministic_proxy_indices()` (`download.py:L120-168`):
- **Seed determinism & divergence (`VERIFIED`):** `np.random.default_rng(int(selection_seed)).permutation(n_eligible)[:cap]` guarantees identical seeds produce identical index lists and distinct seeds produce distinct permutations, avoiding `[:cap]` head truncation.
- **Training RNG isolation (`VERIFIED` by read-only run):** Uses a local `np.random.default_rng` instance; verified bit-exact preservation of global `torch.get_rng_state()`, `np.random.get_state()`, and `random.getstate()`.
- **Label agnosticism (`VERIFIED`):** Operates solely on integer index list `eligible_indices` (no label inspection).
- **Reproducibility metadata (`VERIFIED`):** Records `eligible_pool_size`, `selected_proxy_samples`, `max_proxy_samples`, `selection_applied`, `selection_method`, `proxy_selection_seed`, and `UnlabeledProxyDataset.source_indices`.

---

## 6. Test Quality Audit (`PARTIALLY VERIFIED`)

Audited [`tests/unit/test_proxy_normalization_and_memory.py`](../tests/unit/test_proxy_normalization_and_memory.py) (8 tests):

- **Strengths (Verified Runtime Checks, Not Merely Config Validation):**
  - Mocks `UnlabeledProxyDataset.__init__` with `AssertionError` to prove pre-materialization memory rejection happens **before** allocation (`test_memory_budget_rejects_before_materialization`).
  - Directly asserts `proxy._images is None`, `proxy.allocated_bytes == 20 * 3 * 32 * 32`, zero `labels`/`targets`, and untouched `c_tr.raw_images` (`test_unlabeled_proxy_avoids_duplicate_float32_and_uint8_buffers`).
  - Executes full 3-domain `MNIST+USPS+SVHN` + `CIFAR10` end-to-end runs under all 3 policies and checks determinism (`test_multi_domain_cifar10_proxy_never_inherits_domain0_stats_and_supports_all_policies`).
- **Missing Edge Cases Identified (Not Added — Read-Only Audit):**
  1. Tests verify `proxy_normalization` metadata fields (`resolved_mean`, `normalize_enabled`) rather than asserting actual normalized pixel tensors inside runtime proxy batches (independently verified in this audit via read-only numerical check).
  2. No test injects an image collision between `Domain 1/2` (`tr_other`/`te_other`) and `ext_proxy_ad` in multi-domain mode to exercise `extra_forbidden_hashes`.
  3. No test checks `MNIST` (1ch) + RGB `CIFAR10` single-domain channel adaptation (`channel_adapted_from_native=True`) or multi-domain `FedHARM` per-domain memory/cap division.

---

## 7. Final Classification: **`READY WITH CONDITIONS`**

All Task 17.1 normalization, deterministic sampling, and proxy memory caps function as designed with verified mathematical and label-isolation properties. Before claiming full `READY FOR CONTROLLED REAL-DATA PILOT`:
1. Real datasets must be downloaded/staged (`Test-Path data == False` currently).
2. Pilot scripts should account for full adapter memory retention (`ext_proxy_ad` + `train_ad` + `rounds`-stacked batches alongside `UnlabeledProxyDataset`), optionally explicitly deleting `ext_proxy_ad` after `proxy_out` creation in a future cleanup.
3. For mixed RGB/grayscale setups (`1ch` target with RGB `CIFAR10` proxy, or internal multi-domain pooling), prefer `unit_interval_normalization` to avoid `3->1` $\rho=1$ std approximation or domain-0 stats across internal concat pools.
