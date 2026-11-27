# Research Gap Analysis & Literature Review

**Workspace:** `.`  
**Papers Audited:** FCCL (CVPR 2022), FCCL+ (IEEE TPAMI 2024), FedHARM (ECCV 2024), FedFoA (IEEE TNNLS 2025), MAPSeg (CVPR 2024)  
**Prior-Art Check:** Grounded in 2024–2025 literature on FedSSL, heterogeneous FL, continual FL, and federated medical UDA.

---

## 1. Cross-Paper Structural Gaps Observed in the Five Audited Papers

By comparing the five papers side-by-side, five concrete technical gaps emerge:

1. **Public-Data-Free + Domain-Shift Generalization + Continual Forgetting (FCCL/FCCL+ vs. FedFoA):**
   - **FCCL** and **FCCL+** explicitly address **inter-domain generalization** under domain shift and **catastrophic forgetting**, but both *require* an external unlabeled public dataset $D_0$ (5,000 samples) and *labeled* private data ($D_i$) for $\mathcal{L}_{CE}$ and $\mathcal{L}_{FNTD}$.
   - **FedFoA** eliminates both the public dataset and private labels via QR-based feature correlation transfer, but it is evaluated only on **label-skew / IID** splits of natural images (CIFAR-10/100, MINI-ImageNet) and does **not** address multi-domain feature shift ($P_i(X|Y) \neq P_j(X|Y)$) or continual/inter-domain catastrophic forgetting.

2. **Model Heterogeneity in Federated Unsupervised Domain Adaptation for 3D Segmentation (MAPSeg vs. FCCL+/FedFoA/FedHARM):**
   - **MAPSeg** (Sec. 3.5, p. 5855) solves federated multi-target UDA for 3D medical image segmentation, but its federated extension aggregates EMA teacher weights $\theta$ via **FedAvg**, which strictly requires **homogeneous** 3D-ResNet + DeepLabV3 models across the server and all clinical sites.
   - Conversely, **FCCL**, **FCCL+**, **FedHARM**, and **FedFoA** all support heterogeneous client architectures, but **none** of them are designed or evaluated for dense 2D/3D pixel/voxel-level semantic segmentation or multi-scale volumetric UDA.

3. **Class-Label / Privacy Dependency in Gradient-Based Alignment (FedHARM):**
   - **FedHARM** relies on a shared *labeled* subset $C$ (5,000 samples) from the same task distribution (explicitly acknowledged as a privacy/security limitation in Sec. 5, p. 14) and uses supervised class gradients $\partial p_j^c / \partial F_j^b$ (Eq. 1, p. 6). It cannot operate when clients are unlabeled or when no shared dataset is permitted.

4. **Fixed Projection Dimension & Lightweight Backbone Degradation (FedFoA):**
   - **FedFoA** requires all heterogeneous clients to output the exact same feature projection dimension $n = 256$ so that $R \in \mathbb{R}^{n \times n}$ matrices can be averaged (Sec. IV-A, p. 10551). Furthermore, adding lightweight mobile architectures (MobileNet) to the heterogeneous pool noticeably degrades overall accuracy (Table VIII, p. 10553), and communication scales as $\mathcal{O}(n^2)$.

5. **Source-Domain Forgetting in Asynchronous/Test-Time Adaptation (MAPSeg):**
   - **MAPSeg** reports up to a 5.8% Dice drop on the source domain during test-time UDA (Table 3, p. 5857) because target-only fine-tuning lacks a continual-learning or non-target regularization mechanism (such as FNTD in FCCL+).

---

## 2. Prior-Art & Literature Check (2024–2025)

Before proposing any research opportunity as novel, we verified existing 2024–2025 literature:

- **FedSSL under Domain Shift & Catastrophic Forgetting:**
  - Recent 2024–2025 works already explore divergence-aware FedSSL under non-IID/domain shift and spatio-temporal catastrophic forgetting—including **FedAGC** (asymmetric gradient correction), prompt-based dual knowledge transfer, generative-replay continual FL, and "accurate forgetting" for biased correlations.
  - *Implication:* Simply claiming "FedSSL + catastrophic forgetting" or "FedSSL + domain shift" is **not novel**.
- **Heterogeneous Federated Medical Image Segmentation (UDA / Modality Heterogeneity):**
  - Recent 2024–2025 MICCAI/CVPR/arXiv works address **modality heterogeneity** in federated segmentation using SAM-based modality-specific/agnostic adapters and latent distribution alignment (e.g., Sinkhorn / MMD distances), as well as Transformer meta-attention for UDA.
  - *Implication:* Simply claiming "federated UDA for medical segmentation" or "modality-heterogeneous federated segmentation" is **not novel**.

---

## 3. Viable, Well-Scoped Research Opportunities

Given the prior art above, the most defensible and concrete research opportunities that directly bridge the five audited papers are:

### Opportunity A: Model-Heterogeneous Federated 3D UDA without Public Data
- **Gap:** MAPSeg's federated UDA (Sec. 3.5) assumes homogeneous client models (FedAvg of $\theta$), while FedFoA's QR-based feature-correlation transfer (Sec. III-B–C) enables **public-data-free, label-free, model-heterogeneous** collaboration—but only for global 2D image vectors ($Z \in \mathbb{R}^{m \times n}$).
- **Opportunity:** Extend QR/SVD feature-correlation alignment (FedFoA) to **multi-scale 3D latent representations** (e.g., $\chi_{loc}, \chi_{glo}$ in MAPSeg's GLC module) so that clinical sites with different 3D backbone capacities (e.g., 3D-ResNet18 vs. lightweight 3D-MobileNet/UNet) can collaboratively adapt to unlabeled target domains **without** sharing weights or requiring a public dataset.

### Opportunity B: Public-Data-Free Domain-Shift FedSSL with Continual Regularization
- **Gap:** FCCL+ achieves strong inter-domain generalization and avoids forgetting via FNTD, but requires an external unlabeled public dataset $D_0$ and private labels. FedFoA is public-data-free and label-free, but lacks domain-shift generalization benchmarks and continual-learning regularization.
- **Opportunity:** Investigate whether **FedFoA's trace-filtered QR/SVD calibration** can be combined with **non-target / representation-level continual regularization** (inspired by FCCL+'s FNTD, adapted to self-supervised similarity distributions) under explicit **multi-domain shifts** (e.g., Digits, Office-Home), eliminating $D_0$ while preserving inter-domain performance.

### Opportunity C: Mitigating Source Forgetting in Test-Time 3D Segmentation UDA
- **Gap:** MAPSeg's test-time UDA loses up to 5.8% source Dice (Table 3, p. 5857).
- **Opportunity:** Apply **non-target / class-relation distillation** (analogous to FCCL+'s FNTD, but at the voxel/class-prototype level) between the warm-up source model and the adapting student model during MAPSeg's test-time UDA to retain source-domain performance without source data access.

---

## 4. Workspace Folder Naming Inconsistencies (Task 6)

Inspection of `.` revealed the following naming inconsistencies (no files or folders were renamed, moved, or deleted):

1. **Root-level typos / pluralization mismatches:**
   - `architechture/` — misspelled (`architechture` instead of `architecture`).
   - `documentations/` (pre-existing, empty) vs. `documentation/` (created per Task 4 for `WORKSPACE_VERIFICATION.md`).
2. **Inconsistent naming convention in `papers/`:**
   - `01_FCCL/`, `02_FCCL+/`, `03_FedHARM/` use two-digit numeric prefixes (`01_`, `02_`, `03_`).
   - `FedFOA/` and `MAPSeg/` lack numeric prefixes (`04_`, `05_`).
   - `FedFOA/` uses all-caps `FOA`, whereas the paper's official acronym is **`FedFoA`** (mixed case: *Federated self-supervised learning with Feature-cOrrelation-based Aggregation*).
