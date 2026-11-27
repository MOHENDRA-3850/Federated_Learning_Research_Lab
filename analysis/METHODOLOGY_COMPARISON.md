# Methodology Capability & Mechanism Comparison

**Workspace:** `.`  
**Papers Covered:** FCCL, FCCL+, FedHARM, FedFoA, MAPSeg

---

## 1. Capability Matrix (Task 3 Verification)

| Capability | FCCL (CVPR '22) | FCCL+ (TPAMI '24) | FedHARM (ECCV '24) | FedFoA (TNNLS '25) | MAPSeg (CVPR '24) |
|---|---|---|---|---|---|
| **Heterogeneous Client Architectures** | **Yes** (ResNet, EfficientNet, MobileNet, GoogLeNet; Sec. 4) | **Yes** (ResNet, EfficientNet, MobileNet, GoogLeNet, SimpleCNN; Sec. IV-A) | **Yes** (ResNet18/34/50, EfficientNetB0/B1, MobileNetV3; Sec. 3.2, 4) | **Yes** (ResNet18/34, AlexNet, VGG-9, MobileNet; Sec. IV-A1, V-C) | **No** (Federated UDA uses FedAvg on shared 3D-ResNet + DeepLabV3; Sec. 3.5, 3.7) |
| **Non-IID Data** | **Yes** — Domain shift $P_i(X\|Y) \neq P_j(X\|Y)$ (Digits, Office-Home; Sec. 3, 4) | **Yes** — Domain shift across 4 benchmarks (Digits, Office Caltech, Office31, Office-Home; Sec. IV-A) | **Yes** — IID & Non-IID Dirichlet $\alpha=0.1$ (CIFAR-10/100, MNIST; Sec. 4.1–4.2) | **Yes** — IID & Non-IID class-bounded (4, 6, 8, 10 classes/client; Sec. V-B, Table VII) | **Yes** — Cross-sequence, cross-site, cross-age, cross-modality 3D shifts (Sec. 4.1–4.3) |
| **Public-Data-Free Learning** | **No** (Requires unlabeled public $D_0$, e.g., CIFAR-100/ImageNet; Sec. 3) | **No** (Requires unlabeled public $D_0$; Sec. III) | **No** (Requires 5,000-sample shared subset $C$; Sec. 3.1, 4.1) | **Yes** (Only shares $R$ from local batches; Table I, p. 10548) | **Partial** (No external public dataset, but server requires labeled source scans $D_S$; Sec. 3.5) |
| **Label-Free Learning** | **No** (Requires labeled private data $D_i$ for $\mathcal{L}_{CE}$; Eq. 3) | **No** (Requires labeled private data $D_i$ for $\mathcal{L}_{CE}$; Eq. 9) | **No** (Requires labeled private $D_i$ and shared $C$; Alg. 1) | **Yes** (Fully unsupervised FedSSL on unlabeled clients; Sec. III-A, Table I) | **Partial** (Clients are 100% unlabeled, but server requires labeled source $D_S$; Sec. 3.5) |
| **Feature-Level Knowledge Transfer** | **No** (Logits-only on $D_0$ and $D_i$; Sec. 3.1–3.2) | **Yes** (FISL instance similarity on $H_i = f_i(B_0)$; Sec. III-B, Eq. 3–5) | **Yes** (Gradient-selected 1920-D block features $F_{E_j}^i$; Sec. 3.1–3.2, Eq. 1) | **Yes** (QR factorized $R$ from feature matrix $Z_{t,b}^i$ + SVD calibration; Sec. III-B–C) | **Implicit / Weight-level** (GLC fuses local/global latent features locally; server aggregates $\theta$ via FedAvg) |
| **Logit-Level Knowledge Transfer** | **Yes** (FCCL cross-correlation on $Z_i$ + $\mathcal{L}^{Inter}, \mathcal{L}^{Intra}$; Eq. 1–5) | **Yes** (FCCM cross-correlation on $Z_i$ + FNTD non-target logits KD; Eq. 1–2, 13) | **No** (Classification uses local/shared $\mathcal{L}_{CE}$; server aggregates feature descriptors $F_{E_j}$, Alg. 1) | **No** (No logits/classifiers during FedSSL; linear probe trained only post-hoc, Sec. IV-A) | **Pseudo-label / Weight-level** (EMA teacher generates target pseudo-labels locally; FedAvg aggregates weights) |

---

## 2. Deep-Dive on Mechanism Design Choices

### A. How Heterogeneity is Bridged
1. **Public-Data Output Alignment (FCCL, FCCL+):** Clients never share weights or raw private features. They map a common unlabeled public dataset $D_0$ into a shared output space (class logits $\mathbb{R}^C$ in FCCL/FCCL+, plus $|B_0|\times|B_0|$ pairwise instance similarities in FCCL+).
2. **Gradient-Salient Block Descriptor Alignment (FedHARM):** Maps heterogeneous CNN blocks (4 vs. 7 blocks) to a common 1920-D descriptor via $|\partial p_j^c / \partial F_j^b|$ top-$k$ selection on a shared subset $C$.
3. **Matrix Factorization of Latent Spaces (FedFoA):** Projects heterogeneous backbones into a shared projection dimension $n=256$, factors $Z = QR$, keeps client-specific orthogonal basis $Q$ private, and shares only the upper-triangular cross-feature correlation matrix $R \in \mathbb{R}^{n\times n}$.
4. **Homogeneous Adaptation (MAPSeg):** Does not address model heterogeneity in FL; relies on a uniform 3D-ResNet + DeepLabV3 architecture so that EMA teacher weights $\theta$ can be aggregated via FedAvg.

### B. How Catastrophic Forgetting / Domain Shift is Handled
- **FCCL:** Dual-domain KD ($\mathcal{L}^{Inter}$ from $\theta^{t-1}$ + $\mathcal{L}^{Intra}$ from $\theta^*$).
- **FCCL+:** Disentangles KD into Target vs. Non-Target; keeps only $\mathcal{L}_{FNTD}$ from $\theta^{e-1}$ + $\mathcal{L}_{CE}$ to avoid gradient conflict (Eq. 12, p. 718).
- **FedHARM:** Alternates local private supervised training with shared-subset dual-loss ($\mathcal{L}_{CE} + \mathcal{L}_{COS}$) alignment.
- **FedFoA:** Trace-based peer filtering ($\text{Tr}(\hat{R}) > \text{Tr}(R)$) prevents slow/under-trained clients from degrading representation quality, while $\ell_A$ aligns feature correlation structures.
- **MAPSeg:** 3D multi-scale MAE pretraining + EMA teacher-student masked pseudo-labeling (70% masking) + Global-Local Collaboration (GLC) to anchor predictions to anatomical priors.

### C. Experimental Benchmark Summary (Reported in Papers)
- **FCCL (Table 1–2, pp. 10139–10140):** On Digits (CIFAR-100 public), achieves 33.51% avg inter-domain accuracy (vs. 31.14% FML, 30.43% FedDF) and 88.84%/84.42% on MNIST/USPS intra-domain.
- **FCCL+ (Table I–II, pp. 719, 721):** On Digits (CIFAR-100 public), reaches 50.49% avg inter-domain (+24.81 over BASE) and 90.57% avg intra-domain (+17.43 over BASE).
- **FedHARM (Table 1–2, p. 13):** On CIFAR-10, $\text{FedHARM}_{rem}$ achieves 83.87% (5 clients IID) and 82.91% (5 clients non-IID $\alpha=0.1$).
- **FedFoA (Table II–VI, pp. 10551–10552):** On CIFAR-10 heterogeneous setting, achieves 77.35% mean accuracy (vs. 76.19% FCCL, 75.55% FedDF, 74.41% FedMD). Combined with Orchestra in homogeneous 5-client CIFAR-10, reaches 79.12%.
- **MAPSeg (Table 1–2, 4, pp. 5856–5858):** Centralized brain MRI Dice: 77.7% (X-seq), 73.1% (X-site), 75.2% (X-age); Federated brain MRI Dice: 69.9% (X-seq), 73.6% (X-site), 71.0% (X-age), outperforming FAT (27.6% / 63.8% / 69.0%) and DualAdapt (28.4% / 66.1% / 54.8%). Cardiac CT$\to$MRI Dice: 80.3% (target-label-free validation) / 81.2% (with target val).
