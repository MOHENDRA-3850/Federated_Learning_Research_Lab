# Literature Synthesis: Heterogeneous Federated Learning Paradigms

This survey synthesizes the algorithmic design space across the six federated learning paradigms implemented and audited in `Federated_Learning_Research_Lab`.

---

## 1. Taxonomy of Federated Collaboration Under System & Data Heterogeneity

Classical **FedAvg** (*McMahan et al., AISTATS 2017*) assumes architectural homogeneity: every client trains an identical parameter tensor $\theta \in \mathbb{R}^d$ so weights aggregate elementwise. In practical cross-device or cross-silo deployments, clients possess unequal compute/memory budgets, heterogeneous CNN/encoder capacities, non-IID label distributions ($\text{Dir}(\alpha)$), and covariate domain shifts. Breaking parameter homogeneity forces collaboration into **functional, representational, or correlation spaces**:

| Paradigm | Method | Shared Medium | Supervision of Shared Medium | Server Aggregation | Handles Mixed Architectures? |
|---|---|---|---|---|---|
| Parameter Consensus | **FedAvg** (2017) | Full weights $\theta_k$ | Private labeled data only | Weighted parameter mean | **No** (homogeneous required) |
| Output Correlation KD | **FCCL** (2022) | Public batch logits $Z_k \in \mathbb{R}^{B \times C}$ | **Unlabeled** public proxy | Mean consensus logits $\bar{Z}$ | **Yes** |
| Correlation + Instance Similarity | **FCCL+** (2024) | Public logits $Z_k$ + instance similarity $S_k \in \mathbb{R}^{B \times (B-1)}$ | **Unlabeled** public proxy | Mean $\bar{Z}$ and mean similarity $\bar{S}$ | **Yes** |
| Gradient-Saliency Activation Sync | **FedHARM** (2024) | Canonical `1920-D` descriptors $D_k$ + shared logits | **Labeled** shared subset $C$ | Mean `1920-D` descriptors | **Yes** |
| Subspace Correlation Calibration | **FedFoA** (2025) | Upper-triangular QR factor $\bar{R}_k \in \mathbb{R}^{n \times n}$ | **None** (public-data-free SSL) | Sorted pool ranked by $\text{Tr}(\|\bar{R}\|)$ | **Yes** |
| 3D Masked Self-Supervision + UDA | **MAPSeg** (2024) | 3D EMA teacher weights + global-local features | Labeled source + unlabeled target | Volumetric teacher aggregation | Target domain adaptation (3D) |

---

## 2. Key Conceptual Mechanisms Compared

### 2.1 Logit-Space vs. Feature-Space Knowledge Distillation (`FCCL` & `FCCL+`)
Because heterogeneous models such as `MobileNetMini` (`64-D` penultimate features) and `ResNetMini` (`256-D` penultimate features) cannot align hidden feature dimensions directly, `FCCL` aligns probability/logit columns on a shared unlabeled proxy through a normalized class cross-correlation matrix $M \in \mathbb{R}^{C \times C}$, pushing diagonal agreement toward $1$ and off-diagonal redundancy toward $-1$. `FCCL+` addresses information loss in pure class-level alignment by introducing **Federated Instance Similarity Learning (FISL)**—transferring pairwise $(B \times (B-1))$ inter-sample relations independent of latent dimensionality—and **Federated Non-Target Distillation (FNTD)** to mitigate catastrophic forgetting of private local knowledge.

### 2.2 Architecture Harmonization via Gradient-Weighted Saliency (`FedHARM`)
Rather than discarding intermediate spatial representations, `FedHARM` canonicalizes variable intermediate feature widths into a fixed `1920-D` descriptor by sampling top-$k$ activations (`k = 128, 256, 512, 1024`) ranked by class-probability gradient magnitude $|\partial p_j^c / \partial F_j^b|$ on a shared labeled subset. As uncovered and fixed in Task 26 of this lab, computing true Eq. (1) saliency strictly requires an unbroken autograd graph connecting extracted block feature tensors to output logits; broken intermediate extraction silently degrades gradient ranking into activation-magnitude heuristics.

### 2.3 Public-Data-Free Geometric Subspace Alignment (`FedFoA`)
Public proxy datasets can be unavailable or privacy-sensitive in medical and industrial silos. `FedFoA` eliminates public data altogether: each client computes $Z = Q R$ on self-supervised local projections and transmits only the dimension-invariant correlation factor $\bar{R} \in \mathbb{R}^{n \times n}$ ($Z^\top Z = R^\top R$). Clients align their local basis $Q$ toward stronger peers ($\text{Tr}(|\hat{R}|) > \text{Tr}(|\bar{R}_i|)$) via Orthogonal Procrustes SVD ($Q^* = V U^\top$ from $\hat{R} Z^\top$), enabling geometric transfer at constant $O(n^2)$ upload cost regardless of image sample count.

### 2.4 Volumetric Unsupervised Domain Adaptation (`MAPSeg`)
In 3D medical imaging (`MMWHS` CT/MRI), domain shift stems from imaging physics differences across scanners. `MAPSeg` pairs 3D patch-masked autoencoding (`70%` masking) on unlabeled client volumes with masked EMA pseudo-labeling and Global-Local Collaboration (`GLC`), preserving multi-scale spatial context without requiring pixel-level target annotations.

---

## 3. Synthesis for Future Experimental Design
1. Evaluate communication efficiency jointly alongside **proxy labeling cost** (`0` shared labels in `FCCL`/`FCCL+`/`FedFoA` vs. `5,000` shared labels in `FedHARM`).
2. Enforce strict **four-way deduplicated splits (`train / proxy / val / test`)** so proxy exposure never contaminates validation selection or held-out test metrics.
3. Isolate single-domain convergence from multi-domain transfer by reporting both within-domain $A_{\text{Intra}}$ and cross-domain $A_{\text{Inter}}$ whenever $K \ge 2$.
