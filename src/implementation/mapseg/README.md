# MAPSeg (CVPR 2024)

- **Original Paper:** Xuzhe Zhang, Yuhao Wu, et al., *"MAPSeg: Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation Based on 3D Masked Autoencoding and Pseudo-Labeling"*, CVPR 2024, pp. 5851–5862 (DOI: `10.1109/CVPR52733.2024.00559`).
- **Research Problem:** Volumetric (3D) medical image segmentation under cross-modality, cross-sequence, cross-site, and cross-age domain shifts across centralized, federated, and test-time UDA.
- **Modules Implemented (`src/implementation/mapseg/mapseg.py`):**
  - `apply_3d_patch_mask`: 3D non-overlapping sub-patch masking (70% ratio).
  - `Encoder3D`, `MAEDecoder3D`, `SegmentationDecoder3D`, `MAPSegModel`: 3D-ResNet-like encoder + DeepLabV3-adapted 3D decoder with Global-Local Collaboration (`chi_loc || chi_glo`, §3.4).
  - `hybrid_ce_dice_loss` (Eq. 1), `glc_cosine_loss` (Eq. 4), `update_ema_teacher` (Eq. 3), `FedMAPSegClient`, `FedMAPSegServer`.
- **Known Limitations:** Federated UDA assumes homogeneous 3D architecture (FedAvg on EMA teacher weights $\theta$) and labeled source data on server; real Brain MRI / MMWHS datasets require external access/licensing.
- **Reproduction Status:** `UNIT_TESTED` (3D masking, MAE reconstruction, GLC latent concatenation, CE+Dice loss, EMA teacher, and Fed-MAPSeg aggregation verified on 3D volumetric tensors; real Brain MRI / MMWHS reproduction pending dataset access & GPU).
