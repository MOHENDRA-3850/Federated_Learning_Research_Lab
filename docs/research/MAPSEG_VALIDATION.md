# MAPSeg Scientific Validation Report (`src/implementation/mapseg/mapseg.py`)

**Reference:** *MAPSeg: Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation* (CVPR 2024)  
**Audited Code:** `src/implementation/mapseg/mapseg.py`  
**Real 3D Medical Benchmark Status:** **`NOT RUN`** (no local `MMWHS_CT_MRI` / 3D Brain MRI dataset downloaded; CPU-only environment `torch 2.9.1+cpu`). Code status: **`UNIT_TESTED`** on 3D synthetic volumes (`32^3`).

---

## 1. Independent Verification (Parts A–E)

| Part | Component | Status | Verification Details |
|---|---|---|---|
| **Part A — 3D MAE** | `apply_3d_patch_mask`, `Encoder3D`, `MAEDecoder3D`, `MAPSegModel.forward_mae` | **Verified** | Native 3D `Conv3d` / `ConvTranspose3d` encoder-decoder on `(B, 1, D, H, W)` volumes with `70%` 3D patch masking (`patch_size=8`). Never replaced with 2D classification. |
| **Part B — Masked Pseudo-Labeling** | `FedMAPSegClient.target_adapt_step`, `update_ema_teacher`, `hybrid_ce_dice_loss` | **Verified** | Teacher generates pseudo-labels without gradients (`torch.no_grad`), student trains on `70%`-masked target scans with CE + Soft Dice, and EMA updates teacher (`alpha=0.99/0.999`). |
| **Part C — Global-Local Collaboration** | `MAPSegModel.forward_glc`, `SegmentationDecoder3D`, `glc_cosine_loss` | **Fixed P1 Bug & Verified** | Fixed `glc_cosine_loss` (previously divided by `max(‖u‖, ‖v‖)` instead of `‖u‖·‖v‖`); now uses `F.cosine_similarity` strictly bounded in `[0, 2]`. Center-cropped global representation aligns and fuses `[chi_loc || chi_glo]`. |
| **Part D — Federated UDA** | `FedMAPSegServer.source_train_step`, `aggregate_teachers`, `FedMAPSegClient` | **Verified** | Server trains on labeled source scans (`source_train_step`); client adapts on **unlabeled** target scans (`target_adapt_step` accepts no target labels); server aggregates EMA teacher weights. |
| **Part E — 3D Segmentation Metrics** | `evaluate_segmentation_3d`, `dice_score_3d` | **Verified** | Added Dice mean, IoU mean, per-class Dice, HD95, and ASSD (`1.0 / 1.0 / 0.0 / 0.0` verified on exact match). |

---

## 2. Documented Adaptations & Limitations
- **Real 3D Clinical Experiments:** **`NOT RUN`** (`MMWHS_CT_MRI` requires manual licensed download and GPU compute for `96^3` clinical volumes).
- **Synthetic Unit-Test Volumes:** `SyntheticVolumetricSegDataset` uses `32^3` spherical phantoms purely for unit/mathematical verification.
