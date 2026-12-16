# Known Limitations (`FL_Research_Lab`)

> For the authoritative root statement of scope and open limitations, see [`LIMITATIONS.md`](../LIMITATIONS.md).

1. **Incomplete / Placeholder Algorithms:**
   - `src/implementation/proposed/` is `NOT IMPLEMENTED` (research design placeholder only).
   - `FedHARM`, `FedFoA`, and `MAPSeg` are `PARTIALLY IMPLEMENTED` (`UNIT TESTED`, with documented adaptations: `SimpleCNN` stage-2 repeat + spatial `< k` zero-padding + reduced-scale schedule in FedHARM; lightweight augmentations + NT-Xent in FedFoA; `32^3` synthetic volumes in MAPSeg).
2. **Real-World Benchmarks & Single-Seed Scope:**
   - **MNIST (`seed=42`, single domain `K=1`):** Executed for `FedAvg` (`0.9736`), `FCCL` (`0.8127`), `FCCL+` (`0.8393`), and `FedHARM` (`0.9724`); **`FedFoA` MNIST remains `NOT RUN`**. Single-seed runs permit **no statistical significance claims**.
   - **Multi-seed Real 2D & Cross-Domain (`USPS`, `SVHN`, `CIFAR-10`, `A_Inter`):** Offline adapters/pipelines pass fixture unit tests, but real benchmark downloads/runs remain **`NOT RUN`**.
   - **Real 3D Clinical Segmentation (`MMWHS_CT_MRI`, 3D Brain MRI):** **`NOT RUN`** (requires licensed manual dataset download and GPU compute for `96^3` volumes).
3. **Dataset Restrictions & Supervision Non-Comparability:**
   - `src/datasets/catalog.py` blocks external dataset downloads unless `confirm_download=True`; `MMWHS_CT_MRI` requires manual licensed access (`PermissionError`).
   - Strictly disjoint 4-way splits (`train`, `proxy`, `val`, `test`) isolate `FCCL`/`FCCL+` (`UnlabeledProxyDataset`, `96` unique MNIST samples) from `FedHARM` (`5,000` **labeled** shared subset iterated per round) and public-data-free `FedFoA`. Cross-group accuracies must not be ranked equivalently.
4. **Computational Limitations:**
   - Current environment runs CPU-only PyTorch (`2.9.1+cpu`), limiting multi-seed 2D horizons and high-resolution 3D volumes (`32^3` instead of `96^3`).
5. **Privacy Assumptions:**
   - None of the implemented algorithms enforce $(\epsilon, \delta)$-differential privacy or secure multiparty aggregation; FedFoA assumes a trusted server sorting $\bar{R}$ matrices.
6. **Public Website Scope:**
   - `web/frontend/` is intentionally **100% static**, displaying verified curated JSON archives without any backend API server or SQLite database.
