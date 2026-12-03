# Known Limitations (`FL_Research_Lab`)

1. **Incomplete / Placeholder Algorithms:**
   - `src/implementation/proposed/` is `NOT IMPLEMENTED` (no custom proposed method exists yet).
   - `FedHARM`, `FedFoA`, and `MAPSeg` are `PARTIALLY IMPLEMENTED` (`UNIT TESTED`, with documented adaptations such as `Mini` block zero-padding in FedHARM, lightweight augmentations + NT-Xent in FedFoA, and `32^3` synthetic volumes in MAPSeg).
2. **Unsupported Experiments & Unexecuted Benchmarks (`NOT RUN`):**
   - Multi-seed real-dataset benchmarks (`MNIST`, `USPS`, `SVHN`, `CIFAR10`, `CIFAR100`, `Office31`, `Office-Home`, `MMWHS_CT_MRI`) have **not** been executed (`NOT RUN`).
   - Live web simulator (`POST /api/simulation/start`) executes `FedAvg` / local heterogeneous runs only; `FCCL`/`FCCL+`/`FedHARM`/`FedFoA` are run via Python benchmark/ablation modules (`src/experiments/benchmark/`, `src/experiments/ablation/`).
3. **Dataset Restrictions:**
   - `src/datasets/catalog.py` blocks benchmark downloads unless `confirm_download=True`; `MMWHS_CT_MRI` requires manual licensed access (`PermissionError`).
   - `SyntheticDomainDataset` is a synthetic diagnostic dataset and cannot substitute for standard vision/medical benchmarks.
4. **Computational Limitations:**
   - Current environment runs CPU-only PyTorch (`2.9.1+cpu`), limiting training horizon and volume size (`32^3` instead of `96^3`).
5. **Privacy Assumptions:**
   - None of the implemented algorithms apply $(\epsilon, \delta)$-differential privacy or secure aggregation; FedFoA assumes a trusted server sorting $\bar{R}$ matrices.
6. **Known Minor Software Issues:**
   - `sqlite3.Connection` context managers in `web/backend/database.py` emit `ResourceWarning: unclosed database` during `TestClient` runs (transactions commit, but explicit `contextlib.closing` is recommended).
   - `SimulationRequest.algorithm` (`web/backend/schemas.py`) lists research algorithm names in the Pydantic literal even though `_run_live_simulation` executes `FedAvg`.
