# Verified Literature & Paper References (`Federated_Learning_Research_Lab`)

> **Copyright & Git Tracking Policy:** Original publisher PDFs are retained locally under `papers/` for private academic reference and are excluded from Git tracking via `.gitignore` (`papers/**/*.pdf`). This index preserves verified bibliographic metadata, official DOIs / open-access links, methodology summaries, repository module mappings, and documented fidelity gaps without redistributing copyrighted files.

---

## 1. Foundational Baseline — Federated Averaging (`FedAvg`)

- **Title:** Communication-Efficient Learning of Deep Networks from Decentralized Data
- **Authors:** H. Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson, Blaise Agüera y Arcas
- **Venue & Year:** Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS), 2017 (PMLR Vol. 54, pp. 1273–1282)
- **Official Link:** <https://arxiv.org/abs/1602.05629>
- **Repository Mapping:** [`src/simulation/simulator.py`](../src/simulation/simulator.py), [`src/simulation/aggregation.py`](../src/simulation/aggregation.py)
- **Core Methodology:** Iterative round-based server synchronization averaging client model parameters weighted by local sample counts $w^{(t+1)} = \sum_{k} \frac{n_k}{N} w_k^{(t+1)}$ after multiple local SGD steps.
- **Role & Documented Limitations in This Lab:** Strict homogeneous `SimpleCNN` baseline (`check_homogeneous_compatibility` raises `ValueError` for mixed architectures). Achieves `0.9736` accuracy on single-seed MNIST (`seed=42`), yet collapses from `56.5%` to `7.5%` on controlled channel-permuted synthetic domain shift + Dirichlet label skew (`results/domain_shift_investigation.json`).

---

## 2. FCCL — Cross-Correlation Heterogeneous Federated Learning (`CVPR 2022`)

- **Title:** Learn from Others and Be Yourself in Heterogeneous Federated Learning
- **Authors:** Wenke Huang, Mang Ye, Bo Du
- **Venue & Year:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022
- **Official DOI:** <https://doi.org/10.1109/CVPR52688.2022.00990>
- **Local Reference Archive (Untracked):** `papers/01_FCCL/CVPR 2022 Learn_from_Others_and_Be_Yourself_in_Heterogeneous_Federated_Learning_compressed.pdf`
- **Repository Mapping:** [`src/implementation/fccl/fccl.py`](../src/implementation/fccl/fccl.py)
- **Core Methodology:** Computes batch-wise L2-normalized class-logit cross-correlation matrix $M \in \mathbb{R}^{C \times C}$ between client $i$ and mean global consensus $\bar{Z}$ over an unlabeled public proxy (`UnlabeledProxyDataset`), optimizing invariance on diagonal entries $(M_{uu} - 1)^2$ and decorrelation on off-diagonals $\lambda (M_{uv} + 1)^2$, paired with dual intra/inter teacher distillation ($\mathcal{L}_{CE} + \lambda_{Loc}(\mathcal{L}_{Inter} + \mathcal{L}_{Intra})$).
- **Documented Deviations / Limitations:** Executed on `SyntheticDomainDataset` (`5` seeds) and `MNIST` (`seed=42`, `3` rounds, `96` unique unlabeled proxy samples). Real multi-domain cross-domain benchmarks (`MNIST + USPS + SVHN + SYN` for $A_{\text{Inter}}$ and `Office-Home`) remain `NOT RUN`.

---

## 3. FCCL+ — Generalizable Heterogeneous FL (`IEEE TPAMI 2024`)

- **Title:** Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning
- **Authors:** Wenke Huang, Mang Ye, Zekun Shi, Guancheng Wan, Bo Du
- **Venue & Year:** IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), Vol. 46, No. 2, pp. 712–728, 2024 (Early Access 2023)
- **Official DOI:** <https://doi.org/10.1109/TPAMI.2023.3327373>
- **Local Reference Archive (Untracked):** `papers/02_FCCL+/Generalizable_Heterogeneous_Federated_Cross-Correlation_and_Instance_Similarity_Learning_compressed.pdf`
- **Repository Mapping:** [`src/implementation/fccl_plus/fccl_plus.py`](../src/implementation/fccl_plus/fccl_plus.py)
- **Core Methodology:** Extends FCCL with mean-centered FCCM, temperature-scaled instance-level cosine similarity learning (FISL, $\mu=0.02$, $\omega=3.0$) aggregating $(B, B-1)$ similarity matrices without sharing incompatible private feature dimensions (`64-D` to `256-D`), and Federated Non-Target Distillation (FNTD, $\tau=3.0$) against the frozen previous local epoch model $\theta_i^{e-1}$.
- **Documented Deviations / Limitations:** Server averages raw scaled similarity logits $\bar{S}$ and applies `softmax` inside KL (`FCCLPlusServer.aggregate_signals`) rather than averaging post-softmax similarity distributions $\bar{P}$ directly; lacks standalone `pretrain_intra_teacher` helper; MNIST run (`seed=42`) uses asymmetric `weak -> strong` dual proxy augmentations without horizontal flips (`0.8393` acc); multi-domain `A_Inter` remains `NOT RUN`.

---

## 4. FedHARM — Harmonizing Model Architectural Diversity (`ECCV 2024`)

- **Title:** FedHARM: Harmonizing Model Architectural Diversity in Federated Learning
- **Authors:** Anestis Kastellos, Athanasios Psaltis, Charalampos Z. Patrikakis, Petros Daras
- **Venue & Year:** European Conference on Computer Vision (ECCV), 2024
- **Official DOI:** <https://doi.org/10.1007/978-3-031-73036-8_3>
- **Local Reference Archive (Untracked):** `papers/03_FedHARM/eccv 2024 07971_compressed.pdf`
- **Repository Mapping:** [`src/implementation/fedharm/fedharm.py`](../src/implementation/fedharm/fedharm.py), [`src/implementation/common/feature_extractor.py`](../src/implementation/common/feature_extractor.py)
- **Core Methodology:** Extracts canonical `1920-D` activation descriptors by ranking spatial feature activations via softmax gradient saliency $S_j^b = |\partial p_j^c / \partial F_j^b|$ across four architectural stages (`k = 128, 256, 512, 1024`) on a shared labeled subset $C$, synchronizing average client descriptors on the server and optimizing $\alpha \mathcal{L}_{CE} + (1 - \alpha) \mathcal{L}_{COS}$ with persistent dual optimizers.
- **Documented Deviations / Limitations:** Requires a **labeled shared subset** (`5,000` labeled MNIST samples in `proxy_sub`, strictly distinct from `FCCL`/`FCCL+` unlabeled proxies). Task 26 fixed disconnected gradient graphs on `SimpleCNN` and `MobileNetMini`; current implementation still uses heuristic `align_blocks_to_four` for 2-stage `SimpleCNN`, zero-pads small maps `< k`, and runs a reduced-scale schedule (`3` rounds, `1` epoch, `bs=32`, constant `Adam 0.001`) instead of `10` rounds / `25` epochs / One-Cycle SGD.

---

## 5. FedFoA — Feature Correlation-Guided Federated SSL (`IEEE TNNLS 2025`)

- **Title:** Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning
- **Authors:** Yi Liu, Song Guo, Jie Zhang, Yufeng Zhan, Qihua Zhou, Yingchun Wang
- **Venue & Year:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), 2025
- **Official DOI:** <https://doi.org/10.1109/TNNLS.2025.3541642>
- **Local Reference Archive (Untracked):** `papers/04_FedFoA/2025 Feature_Correlation-Guided_Knowledge_Transfer_for_Federated_Self-Supervised_Learning_compressed.pdf`
- **Repository Mapping:** [`src/implementation/fedfoa/fedfoa.py`](../src/implementation/fedfoa/fedfoa.py)
- **Core Methodology:** Public-data-free federated self-supervised learning decomposing batch feature projections via QR factorization ($Z = QR$), uploading round-averaged upper-triangular correlation factors $\bar{R} \in \mathbb{R}^{n \times n}$, filtering peer $\hat{R}$ by Frobenius/trace magnitude $\text{Tr}(|R|)$, computing optimal Procrustes alignment $Q^* = V U^\top$ via $\text{SVD}(\hat{R} Z^\top)$, and minimizing $\mathcal{L}_C + \lambda \|Z - Q^* \hat{R}\|_F$.
- **Documented Deviations / Limitations:** Uses lightweight noise+flip augmentations with NT-Xent (`tau=0.2`) instead of a full BYOL momentum encoder; enforces `batch_size >= feature_dim` (`drop_last=True`); trusts the server to sort uploaded $\bar{R}$ without DP/encryption; **real MNIST (`seed=42`) and CIFAR-10/100 runs remain `NOT RUN`**.

---

## 6. MAPSeg — 3D Masked Autoencoding & Pseudo-Labeling (`CVPR 2024`)

- **Title:** MAPSeg: Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation
- **Authors:** Xuzhe Zhang, Yuhao Wu, Elsa Angelini, Ang Li, Jia Guo, Jerod M. Rasmussen, Thomas G. O'Connor, Pathik D. Wadhwa, Andrea Parolin Jackowski, Hai Li, Jonathan Posner, Andrew F. Laine, Yun Wang
- **Venue & Year:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024
- **Official DOI:** <https://doi.org/10.1109/CVPR52733.2024.00559>
- **Local Reference Archive (Untracked):** `papers/05_MAPSeg/90 2024 MAPSeg_Unified_Unsupervised_Domain_Adaptation_for_Heterogeneous_Medical_Image_Segmentation_Based_on_3D_Masked_Autoencoding_and_Pseudo-Labeling_compressed.pdf`
- **Repository Mapping:** [`src/implementation/mapseg/mapseg.py`](../src/implementation/mapseg/mapseg.py)
- **Core Methodology:** 3D volumetric unsupervised domain adaptation combining 3D patch-masked autoencoding (`70%` mask ratio), Masked Pseudo-Labeling (EMA teacher supervision on unlabeled target scans), and Global-Local Collaboration (`glc_cosine_loss` + hierarchical feature fusion) evaluated with 3D Dice, IoU, HD95, and ASSD.
- **Documented Deviations / Limitations:** Task 13 corrected `masked_mae_loss` (restricted strictly to masked voxels) and fixed `glc_cosine_loss` normalization (`[0, 2]`). Verified only on `32^3` synthetic volumetric phantoms (`SyntheticVolumetricSegDataset`); **real clinical 3D `MMWHS_CT_MRI` and Brain MRI benchmarks remain `NOT RUN`**.
