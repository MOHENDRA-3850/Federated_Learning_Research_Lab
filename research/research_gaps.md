# Scientific & Engineering Research Gaps (`Federated_Learning_Research_Lab`)

This ledger cleanly distinguishes **(A) Open Literature & Theoretical Gaps** in heterogeneous Federated Learning from **(B) Current Implementation & Experimental Gaps** inside this repository.

---

## Part A — Literature & Methodological Gaps in Heterogeneous FL

1. **Supervision Asymmetry Across "Heterogeneous FL" Baselines:**
   - Existing methods published under heterogeneous FL solve fundamentally different data assumptions: unlabeled public proxies (`FCCL`, `FCCL+`), labeled shared subsets (`FedHARM`), public-data-free correlation matrices (`FedFoA`), or paired synthetic/source domains (`MAPSeg`). Comparing them on a single leaderboard without normalizing for shared labels and bandwidth overstates high-supervision methods.
2. **Non-IID + Covariate Shift Entanglement:**
   - Standard FL benchmarks often study label skew (Dirichlet $\alpha$) or feature domain shift independently. Combined label skew plus channel/modality shift destabilizes batch statistics (`BatchNorm` drift) and amplifies catastrophic forgetting across heterogeneous client capacities (`64-D` to `256-D`).
3. **Lack of Formal Privacy Guarantees on Shared Correlation/Descriptor Payloads:**
   - Neither logit cross-correlation (`FCCL`), instance similarity (`FCCL+`), `1920-D` saliency-ranked feature activations (`FedHARM`), nor upper-triangular $\bar{R}$ (`FedFoA`, where $\bar{R}^\top \bar{R} = Z^\top Z$) incorporates $(\epsilon, \delta)$-differential privacy or cryptographic secure aggregation.
4. **Compute & Communication Scaling on Edge Heterogeneous Backbones:**
   - High-dimensional activation descriptors (`FedHARM` uploading/downloading `(5000, 1920)` tensors per round) can exceed full `FedAvg` parameter traffic on compact CNNs (`SimpleCNN` is only `0.58 MiB` FP32), undermining communication efficiency despite architectural diversity.

---

## Part B — Repository-Specific Experimental & Code Gaps (Honest Inventory)

| Gap ID | Category | Exact Current State | Affected Files / Artifacts | Priority Next Step |
|---|---|---|---|---|
| **GAP-01** | Unexecuted Baseline | **`FedFoA` MNIST pilot is `NOT RUN`** | `src/implementation/fedfoa/fedfoa.py`, `results/real_data_pilot_mnist_v1/` | Run `FedFoA` under matching `seed=42` MNIST `dirichlet(0.5)` protocol + linear probe |
| **GAP-02** | Single-Seed Real Data | MNIST verified at `seed=42` (`n=1`, `rounds=3`) only; no statistical CIs on real data | `results/real_data_pilot_mnist_v1/mnist_pilot_results.json` | Execute `3`- or `5`-seed MNIST/CIFAR-10 benchmarks with Student-$t$ 95% CIs |
| **GAP-03** | Multi-Domain $A_{\text{Inter}}$ | `USPS`, `SVHN`, `CIFAR-10` adapters pass fixture tests (`test_real_dataset_adapters.py`), but real downloads & cross-domain runs are **`NOT RUN`** | `src/datasets/adapters.py`, `src/experiments/real_2d/runner.py` | Stage USPS/SVHN cleanly (`confirm_download=True`) and run `MNIST+USPS+SVHN` |
| **GAP-04** | Proposed Method | `src/implementation/proposed/` is **`NOT IMPLEMENTED`** (design note only) | `src/implementation/proposed/README.md` | Design and test original adaptive hybrid method after `GAP-01..03` close |
| **GAP-05** | FedHARM Scale & Block Heuristic | MNIST used `reduced_scale_full_shared_coverage_variant` (`3` rounds, `1` epoch, `bs=32`, `Adam`, stage-2 repeat heuristic for `SimpleCNN`, zero-padding `< k`) | `src/implementation/fedharm/fedharm.py`, `src/implementation/common/feature_extractor.py` | Benchmark full ECCV 2024 schedule (`10` rounds, `25` epochs, One-Cycle SGD) on GPU |
| **GAP-06** | FCCL+ Deviation | Server averages raw scaled similarity logits $\bar{S}$ before softmax rather than averaging post-softmax $\bar{P}$; lacks explicit `pretrain_intra_teacher` | `src/implementation/fccl_plus/fccl_plus.py` | Add optional post-softmax $\bar{P}$ toggle & ablation |
| **GAP-07** | FedFoA SSL Setup | Uses noise+flip + NT-Xent rather than BYOL momentum encoder; client-side `Tr(|R|)` filter | `src/implementation/fedfoa/fedfoa.py` | Evaluate full BYOL momentum branch on CIFAR-10 |
| **GAP-08** | 3D Medical Segmentation | `MAPSeg` real clinical **`MMWHS_CT_MRI` is `NOT RUN`** (32³ synthetic phantoms only) | `src/implementation/mapseg/mapseg.py`, `src/datasets/catalog.py` | Acquire licensed MMWHS data & execute on GPU (`96^3` volumes) |
| **GAP-09** | Web Archive Sync | `web/frontend/public/research-experiments/` currently holds curated synthetic archives (`31` entries); MNIST pilot JSONs are not yet published via `publish_archives.py` | `src/experiments/publish_archives.py`, `web/frontend/public/research-experiments/archive_manifest.json` | Optionally review & publish validated real-2D archives after `FedFoA` completes |
| **GAP-10** | Privacy Mechanisms | Zero DP-SGD or secure aggregation implemented across all 6 algorithms | All `src/implementation/` & `src/simulation/` modules | Evaluate DP noise vs. utility trade-offs in future extension |
