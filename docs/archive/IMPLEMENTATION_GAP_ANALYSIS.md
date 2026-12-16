# Implementation Gap Analysis (`Phase B`)

Maps each of the 5 target research papers against the actual code currently in `src/implementation/`.

---

## 1. FCCL (CVPR 2022) — *Learn from Others and Be Yourself*
- **Original Paper Methodology:** Pretrains heterogeneous client models $\theta_i^*$ on private domain data; exchanges logits $Z_i$ on unlabeled public data; computes $C \times C$ cross-correlation matrix $M_i$; optimizes $\mathcal{L}_{Col}$ on public data; updates locally via $\mathcal{L}_{CE} + \lambda_{Loc}(\mathcal{L}_{Inter} + \mathcal{L}_{Intra})$ using frozen $\theta_i^{t-1}$ and $\theta_i^*$.
- **Mathematical Objective:**
  $$\mathcal{L}_i^{Col} = \sum_u (1 - M_i^{uu})^2 + \lambda_{Col}\sum_{u \neq v}(1 + M_i^{uv})^2, \quad \mathcal{L}_{loc} = \mathcal{L}_{CE} + \lambda_{Loc}(\mathcal{L}_{Inter} + \mathcal{L}_{Intra})$$
- **Required Inputs & Outputs:** Private labeled dataset $D_i$, shared unlabeled public batch $X_{pub}$; outputs public logits $(B, C)$ and domain-adapted heterogeneous models.
- **Current Implementation:** `src/implementation/fccl/fccl.py` (`cross_correlation_matrix`, `fccl_collaborative_loss`, `fccl_dual_distillation_loss`, `FCCLClient`, `FCCLServer`).
- **Implementation Differences & Missing Components:**
  - Uses `Adam` instantiated per step instead of persistent optimizer across rounds.
  - Not yet wired into `web/backend/services/experiment_service.py` or multi-seed Digits/Office-Home benchmark runner.
- **Required Tests:** `tests/mathematical/test_fccl_and_fccl_plus.py` (executed & passing), plus multi-seed Digits (`MNIST`/`USPS`/`SVHN`) benchmark test.

## 2. FCCL+ (IEEE TPAMI 2024) — *Cross-Correlation & Instance Similarity Learning*
- **Original Paper Methodology:** Mean-centered batch-normalized FCCM + feature-level instance similarity learning (FISL, diagonal removed, temperature $\mu$) + Federated Non-Target Distillation (FNTD, dropping target class $t$).
- **Mathematical Objective:** $\mathcal{L}_{colla} = \mathcal{L}_{FCCM} + \omega \mathcal{L}_{FISL}$, $\mathcal{L}_{local} = \mathcal{L}_{CE} + \mathcal{L}_{FNTD}$.
- **Current Implementation:** `src/implementation/fccl_plus/fccl_plus.py` (`fccm_cross_correlation`, `fccm_loss`, `compute_instance_similarity`, `fisl_loss`, `fntd_loss`, `FCCLPlusClient`, `FCCLPlusServer`).
- **Implementation Differences & Missing Components:**
  - Per-step `Adam` re-instantiation; not yet wired into live web runner or Digits/Office-Home multi-seed benchmark.
- **Required Tests:** `tests/mathematical/test_fccl_and_fccl_plus.py` (executed & passing), plus real-dataset ablation (FCCM vs +FISL vs +FNTD).

## 3. FedHARM (ECCV 2024) — *Harmonizing Model Architectural Diversity*
- **Original Paper Methodology:** Aligns heterogeneous CNNs to 4 canonical stages; extracts Top-$k$ ($128, 256, 512, 1024 \rightarrow 1920$-D) gradient-salient descriptors $|\partial p_j^c / \partial F_j^b|$ on a shared subset; averages descriptors on server; trains with $\alpha \mathcal{L}_{CE} + (1 - \alpha)\mathcal{L}_{COS}$.
- **Current Implementation:** `src/implementation/fedharm/fedharm.py` (`align_blocks_to_four`, `extract_grad_topk_descriptor`, `FedHARMClient`, `FedHARMServer`).
- **Existing Bugs / Gaps:**
  - **Bug (P1):** Line 55 differentiates raw `logits` instead of softmax probabilities `p = F.softmax(logits, dim=1)`.
  - Per-call `Adam` optimizer creation; missing One-Cycle LR scheduler from paper; not wired to CIFAR-10/100 benchmark.
- **Required Tests:** `tests/mathematical/test_fedharm_and_fedfoa.py` (passing) + fix verification for softmax saliency.

## 4. FedFoA (IEEE TNNLS 2025) — *Feature Correlation-Guided FedSSL*
- **Original Paper Methodology:** Public-data-free, label-free FedSSL; factorizes batch features $Z = QR$ ($m \ge n$); shares $R$ anonymously; filters by $\text{Tr}(|R|)$; calibrates via SVD Lemma 1 ($Q^* = V U^\top$ from $\text{SVD}(\hat{R} Z^\top)$); optimizes $\ell_C + \lambda \|Z - Q^* \hat{R}\|_F$.
- **Current Implementation:** `src/implementation/fedfoa/fedfoa.py` (`qr_factorize_features`, `optimal_orthogonal_basis_svd`, `feature_calibration_loss`, `nt_xent_contrastive_loss`, `FedFoAClient`, `FedFoAServer`).
- **Implementation Differences & Missing Components:**
  - Uses lightweight noise+flip augmentations and NT-Xent (`tau=0.2`) rather than full BYOL momentum-encoder + SimCLR augmentations.
  - Requires `batch_size >= feature_dim` (fails if `batch_size=64` with `128-D`/`256-D` backbones unless a `64-D` projection head or larger batch is used).
- **Required Tests:** `tests/mathematical/test_fedharm_and_fedfoa.py` (passing), plus linear-probing evaluation on CIFAR-10.

## 5. MAPSeg (CVPR 2024) — *3D Unified UDA for Medical Segmentation*
- **Original Paper Methodology:** 3D volumetric encoder + 3D MAE (70% sub-patch masking) + 3D Masked Pseudo-Labeling (EMA teacher) + 3D Global-Local Collaboration (GLC) using hybrid CE + Dice + cosine regularization.
- **Current Implementation:** `src/implementation/mapseg/mapseg.py` (`apply_3d_patch_mask`, `Encoder3D`, `MAEDecoder3D`, `SegmentationDecoder3D`, `MAPSegModel`, `hybrid_ce_dice_loss`, `glc_cosine_loss`, `dice_score_3d`, `FedMAPSegClient`, `FedMAPSegServer`).
- **Existing Bugs / Gaps:**
  - **Bug (P1):** `glc_cosine_loss` (line 169) divides by `torch.maximum(norm_loc, norm_glo)` instead of `norm_loc * norm_glo`.
  - Tested on `SyntheticVolumetricSegDataset`; real 3D medical dataset (`MMWHS_CT_MRI`) integration pending.
- **Required Tests:** `tests/mathematical/test_mapseg_3d.py` (passing) + unit test for normalized `glc_cosine_loss` bounds `[0, 2]`.
