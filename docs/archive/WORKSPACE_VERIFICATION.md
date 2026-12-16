# Workspace Verification & Research Analysis Report

**Project Workspace:** `.` (Project Root)  
**Verification Date:** 2026-11-27  
**Scope:** Stage-1 workspace inspection, PDF accessibility verification, paper identification (from PDF content), and independent technical analysis of all five papers. *(Note: Phase 0/1 prototype code, tests, visualizations, and dashboard were implemented in subsequent stages; see `README.md` and `docs/archive/PUBLICATION_ROADMAP.md`.)*

---

## 1. Workspace Inspection Summary

### Directory Structure Found
The root workspace contains the following subdirectories:
- `docs/analysis/` (empty)
- `architechture/` (empty — note spelling in existing folder name)
- `documentations/` (empty — plural; `docs/archive/WORKSPACE_VERIFICATION.md` was created as requested)
- `src/experiments/` (empty)
- `src/implementation/` (empty)
- `papers/` (contains the five paper folders listed below)
- `results/` (empty)

### Paper Folder & PDF Verification Status

| # | Expected Paper | Actual Folder Path | PDF Filename | Size (Bytes) | Accessible & Readable | Status |
|---|---|---|---|---:|---|---|
| 1 | **FCCL** | `papers/01_FCCL/` | `CVPR 2022 Learn_from_Others_and_Be_Yourself_in_Heterogeneous_Federated_Learning_compressed.pdf` | 1,500,274 | Yes (11 pages, OCR + visual verified) | **VERIFIED** |
| 2 | **FCCL+** | `papers/02_FCCL+/` | `Generalizable_Heterogeneous_Federated_Cross-Correlation_and_Instance_Similarity_Learning_compressed.pdf` | 5,432,899 | Yes (17 pages, OCR + visual verified) | **VERIFIED** |
| 3 | **FedHARM** | `papers/03_FedHARM/` | `eccv 2024 07971_compressed.pdf` | 208,565 | Yes (17 pages, OCR + visual verified) | **VERIFIED** |
| 4 | **FedFoA** | `papers/FedFOA/` | `2025 Feature_Correlation-Guided_Knowledge_Transfer_for_Federated_Self-Supervised_Learning_compressed.pdf` | 999,582 | Yes (14 pages, OCR + visual verified) | **VERIFIED** |
| 5 | **MAPSeg** | `papers/MAPSeg/` | `90 2024 MAPSeg_Unified_Unsupervised_Domain_Adaptation_for_Heterogeneous_Medical_Image_Segmentation_Based_on_3D_Masked_Autoencoding_and_Pseudo-Labeling_compressed.pdf` | 322,269 | Yes (12 pages, OCR + visual verified) | **VERIFIED** |

> **Note on Folder Naming:** Folders `01_FCCL`, `02_FCCL+`, and `03_FedHARM` use numeric prefixes, whereas `FedFOA` (capitalized `FOA`) and `MAPSeg` do not. All five folders exist and each contains its exact corresponding PDF.

---

## 2. Independent Paper Identification & Research Analysis

---

### Paper 1: FCCL

#### Identification
- **Exact Title:** *Learn from Others and Be Yourself in Heterogeneous Federated Learning*
- **Authors:** Wenke Huang, Mang Ye\*, Bo Du\* (\*Corresponding Authors)
- **Publication Venue & Year:** 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10133–10143, 2022 (DOI: `10.1109/CVPR52688.2022.00990`)
- **Official Code URL (cited in paper):** `https://github.com/WenkeHuang/FCCL`
- **Abstract (Summary):** Addresses the dual challenges of heterogeneity (non-i.i.d. domain shift and heterogeneous model architectures) and catastrophic forgetting in federated learning. Proposes **FCCL** (Federated Cross-Correlation and Continual Learning), using unlabeled public data to construct a cross-correlation matrix for generalizable representation learning during collaborative updating, and dual-domain knowledge distillation (inter- and intra-domain) during local updating to prevent forgetting without leaking private data.
- **Main Research Objective:** Enable communication among model-heterogeneous clients and learn representations that generalize well across domains (inter-domain) while maintaining strong, stable local performance (intra-domain).

#### Technical Analysis
- **Research Problem:**
  1. *Heterogeneity:* Clients have both **data heterogeneity** (domain shift: $P_i(X|Y) \neq P_j(X|Y)$) and **model heterogeneity** ($\text{Shape}(\theta_i) \neq \text{Shape}(\theta_j)$), making parameter averaging (e.g., FedAvg) impossible.
  2. *Catastrophic Forgetting:* Local supervised fine-tuning on private data causes models to overfit the local domain and forget inter-domain knowledge acquired during collaboration.
- **Proposed Methodology:**
  1. **Federated Cross-Correlation Learning (FCCL, §3.1 — Collaborative Updating):** Clients evaluate unlabeled public data $D_0 = \{X_0\}$ to produce logits $Z_i = f(\theta_i, X_0) \in \mathbb{R}^{N_0 \times C}$. The server computes average logits $\overline{Z} = \frac{1}{K}\sum_i Z_i$. Each client constructs a $C \times C$ cross-correlation matrix $\mathcal{M}_i$ between $Z_i$ and $\overline{Z}$ along the batch dimension and optimizes $\mathcal{L}_i^{Col}$ to correlate identical class dimensions (diagonal $\to +1$) and decorrelate different dimensions (off-diagonal $\to -1$).
  2. **Federated Continual Learning (§3.2 — Local Updating):** Regularizes local Cross-Entropy training $\mathcal{L}_i^{CE}$ with Dual-Domain Knowledge Distillation $\mathcal{L}_i^{Dual} = \mathcal{L}_i^{Inter} + \mathcal{L}_i^{Intra}$, distilling from both the previous round's updated model $\theta_i^{t-1}$ (inter-domain teacher) and an initially pretrained local model $\theta_i^*$ (intra-domain teacher) on private data $X_i$.
- **Model Architecture:**
  - Model-agnostic framework; evaluated with four distinct client architectures: **ResNet**, **EfficientNet**, **MobileNet**, and **GoogLeNet** (plus **ResNet-18** for homogeneous comparison).
- **Mathematical Formulation:**
  - Cross-correlation matrix (Eq. 1):
    $$\mathcal{M}_i^{uv} \triangleq \frac{\sum_b \|Z_i^{b,u}\| \|\overline{Z}^{b,v}\|}{\sqrt{\sum_b \|Z_i^{b,u}\|^2}\sqrt{\sum_b \|\overline{Z}^{b,v}\|^2}}$$
  - Collaborative loss (Eq. 2):
    $$\mathcal{L}_i^{Col} \triangleq \sum_u (1 - \mathcal{M}_i^{uu})^2 + \lambda_{Col} \sum_u \sum_{v \neq u} (1 + \mathcal{M}_i^{uv})^2$$
  - Local supervision & dual-domain distillation (Eqs. 3–7):
    $$\mathcal{L}_i^{CE} = -\mathbf{1}_{Y_i} \log(\text{softmax}(Z_{i,pvt}^{t,im}))$$
    $$\mathcal{L}_i^{Inter} = \sigma(Z_{i,pvt}^{t-1}) \log \frac{\sigma(Z_{i,pvt}^{t-1})}{\sigma(Z_{i,pvt}^{t,im})}, \quad \mathcal{L}_i^{Intra} = \sigma(Z_{i,pvt}^*) \log \frac{\sigma(Z_{i,pvt}^*)}{\sigma(Z_{i,pvt}^{t,im})}$$
    $$\mathcal{L}_i^{Loc} = \mathcal{L}_i^{CE} + \lambda_{Loc}(\mathcal{L}_i^{Inter} + \mathcal{L}_i^{Intra})$$
- **Algorithms:**
  - **Algorithm 1 (The FCCL Framework):** For $t=1..T$: compute $Z_i$ on $X_0$, average $\overline{Z}$ on server ($\mathcal{O}(K)$ server complexity), run parallel collaborative update ($\theta_i^{t,im} \leftarrow \theta_i^{t-1} - \eta \nabla \mathcal{L}_i^{Col}$), then run $E$ local epochs of Federated Continual Learning ($\theta_i^t$).
- **Datasets:**
  - **Digits** (10 classes, 4 domains): MNIST (150), USPS (80), SVHN (5000), SYN (1800).
  - **Office-Home** (65 classes, 4 domains): Art (1400), Clipart (2000), Product (2500), Real World (2000).
  - **Unlabeled Public Data** (5000 samples each): CIFAR-100, ImageNet, Fashion-MNIST.
- **Experimental Setup:**
  - All images resized to $32 \times 32 \times 3$. Adam optimizer, `lr = 0.001`, `batch_size = 512`, $T = 40$ rounds, $\lambda_{Col} = 0.0051$, $\lambda_{Loc} = 1$. Initial/SOLO models pretrained for 50 epochs on private data.
  - Baselines: SOLO, FedMD, FML, RCFL, FedDF, FedMatch (plus FedAvg in homogeneous test).
- **Evaluation Metrics:**
  - Intra-domain accuracy $\mathcal{A}_i^{Intra}$ (Eq. 8), Inter-domain accuracy $\mathcal{A}_i^{Inter}$ (Eq. 9), and average accuracy (Top-1 for Digits, Top-5 for Office-Home).
- **Limitations:**
  - Requires **task consistency** across participants (same output label space $C$; multi-task settings with different logit dimensions or class semantics are not supported, §3.3).
  - Relies on availability of an unlabeled public dataset $D_0$ and a well-pretrained private model $\theta_i^*$.

---

### Paper 2: FCCL+

#### Identification
- **Exact Title:** *Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning*
- **Authors:** Wenke Huang, Mang Ye\* (Senior Member, IEEE), Zekun Shi, Bo Du\* (Senior Member, IEEE) (\*Corresponding Authors)
- **Publication Venue & Year:** IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), Vol. 46, No. 2, February 2024 (Published online 25 October 2023; DOI: `10.1109/TPAMI.2023.3327373`) — Journal extension of CVPR 2022 FCCL.
- **Official Code URL (cited in paper):** `https://github.com/WenkeHuang/FCCL`
- **Abstract (Summary):** Proposes **FCCL+**, extending FCCL with (1) **Federated Instance Similarity Learning (FISL)** to enable feature-level knowledge communication across heterogeneous models via instance similarity distributions on unlabeled public data, and (2) **Federated Non Target Distillation (FNTD)** to disentangle knowledge distillation in local updating, avoiding gradient conflict with ground-truth labels and removing the dependency on a pretrained intra-domain model. Also introduces a unified benchmark across four domain-shift scenarios.
- **Main Research Objective:** Achieve both logits- and feature-level knowledge communication among heterogeneous models without extra shared networks, while eliminating optimization conflicts in local continual learning.

#### Technical Analysis
- **Research Problem:**
  1. Logits-only communication on unlabeled public data operates at a high semantic level and can yield confusing optimization directions when public data classes mismatch private classes; however, raw feature embeddings have incompatible dimensions across heterogeneous models.
  2. Standard KD in local updating creates a gradient conflict between Target Distillation (TD) and Cross-Entropy (Eq. 12), and FCCL's requirement of a well-pretrained $\theta^*$ cannot always be guaranteed.
- **Proposed Methodology:**
  1. **Federated Cross-Correlation Matrix (FCCM, §III-A):** Logits-level correlation/decorrelation on unlabeled public data using mean-subtracted batch normalization $\Phi$.
  2. **Federated Instance Similarity Learning (FISL, §III-B):** Maps public batch $B_0$ to embedding features $H_i = f_i(B_0) \in \mathbb{R}^{|B_0|\times d}$, computes normalized pairwise instance similarity matrix $S_i$, removes the diagonal (self-similarity), and minimizes KL divergence against the server-averaged similarity distribution $\overline{S} = \frac{1}{K}\sum_i S_i$.
  3. **Federated Non Target Distillation (FNTD, §III-C):** Drops the target-class term from $\mathcal{L}_{KD}$ and distills only non-target class relations from the previous round's local model $\theta^{e-1}$, combined with $\mathcal{L}_{CE}$ on private labels.
- **Model Architecture:**
  - Private model $\theta_i = (f_i, \phi_i)$: feature extractor $f_i: \mathcal{X} \to \mathcal{H}$ ($H \in \mathbb{R}^d$) and unified classifier $\phi_i: \mathcal{H} \to \mathcal{Z}$ ($Z \in \mathbb{R}^C$).
  - Evaluated with **ResNet**, **EfficientNet**, **MobileNet**, **GoogLeNet** (plus ResNet10/12/18/34/50, SimpleCNN in ablations; **ResNet12** in homogeneous setting).
- **Mathematical Formulation:**
  - FCCM (Eqs. 1–2): $\mathcal{M}_i^{uv}$ with mean-subtracted batch normalization $\Phi$; $\mathcal{L}_{FCCM}$ with $\lambda = 0.0051$.
  - FISL (Eqs. 3–5):
    $$S_i \triangleq \frac{H_i \cdot H_i^T}{\mu \|H_i\|_2 \|H_i\|_2} \in \mathbb{R}^{|B_0|\times|B_0|} \xrightarrow{\text{remove diag}} \mathbb{R}^{(|B_0|-1)\times(|B_0|-1)}$$
    $$\mathcal{L}_{FISL} = \sigma(\overline{S}, \text{dim}=1)\log\frac{\sigma(\overline{S}, \text{dim}=1)}{\sigma(S_i, \text{dim}=1)}$$
  - Collaborative loss (Eq. 6): $\mathcal{L}_{colla} = \mathcal{L}_{FCCM} + \omega \mathcal{L}_{FISL}$ ($\omega = 3$, $\mu = 0.02$).
  - FNTD (Eqs. 13–14):
    $$\mathcal{L}_{FNTD} = \sum_{u \neq t}^C p_{\mathcal{T}}^u \log\left(\frac{p_{\mathcal{T}}^u}{p_{\mathcal{S}}^u}\right), \quad \mathcal{L}_{local} = \mathcal{L}_{CE} + \mathcal{L}_{FNTD}(\mathcal{T}: \theta^{e-1})$$
    with temperature $\tau = 3$.
  - Includes **Theorem III.1** bounding global risk $\mathcal{L}_{\mathcal{D}}(\frac{1}{K}\sum_i h_{\hat{\mathcal{D}}_i})$ via empirical risk and domain discrepancy $d_{\mathcal{H}\Delta\mathcal{H}}(\mathcal{D}_i, \mathcal{D})$.
- **Algorithms:**
  - **Algorithm 1 (FCCL+):** $E$ communication epochs; compute $H_i, Z_i, S_i$ on $X_0$; server computes $\overline{S}, \overline{Z}$; parallel collaborative update via $\mathcal{L}_{colla}$; local update for $T$ epochs via $\mathcal{L}_{local}$.
- **Datasets:**
  - **Digits** (10 classes), **Office Caltech** (10 classes), **Office31** (31 classes), **Office-Home** (65 classes).
  - Public datasets (5000 samples): CIFAR-100, Tiny-ImageNet, Fashion-MNIST.
- **Experimental Setup:**
  - Images resized to $32 \times 32 \times 3$. Adam optimizer, `lr = 0.001`, batch size 512 (collaborative) / 256 (local), $E = 40$ communication epochs. Strong vs. weak augmentations tested on public data for FISL.
  - Baselines: Heterogeneous (FedMD, FedDF, FedMatch, RHFL, FCCL) and Homogeneous (FedAvg, FedProx, MOON, FedProc, FedRS).
- **Evaluation Metrics:**
  - $\mathcal{A}_i^{Intra}$ (Eq. 21), $\mathcal{A}_i^{Inter}$ (Eq. 22), average accuracy (Top-1 for Digits/Office Caltech; Top-5 for Office31/Office-Home).
- **Limitations:**
  - FISL adds $\mathcal{O}(|B_0|^2)$ communication overhead for the instance similarity matrix (scales quadratically with public batch size).
  - Still requires an unlabeled public dataset $D_0$ and consistent classification categories $C$.

---

### Paper 3: FedHARM

#### Identification
- **Exact Title:** *FedHARM: Harmonizing Model Architectural Diversity in Federated Learning*
- **Authors:** Anestis Kastellos, Athanasions Psaltis, Charalampos Z. Patrikakis, Petros Daras
- **Publication Venue & Year:** 2024 (Springer LNCS format; filename `eccv 2024 07971_compressed.pdf` indicates ECCV 2024, though the PDF page headers do not explicitly print the conference name/year).
- **Official Code URL (cited in paper):** `https://github.com/Kastellos/FedHARM`
- **Abstract (Summary):** Proposes **FedHARM**, a model-agnostic FL framework that enables clients to deploy diverse CNN architectures (ResNet, EfficientNet, MobileNetV3) without weight averaging or modifying network structures. Clients converge on a shared dataset by extracting gradient-based top-$k$ features per block, aligning blocks across architectures, and optimizing a dual Cross-Entropy and Cosine Similarity loss against server-aggregated global descriptors.
- **Main Research Objective:** Harmonize heterogeneous CNN architectures across federated clients via representation-centric aggregation on a shared dataset.

#### Technical Analysis
- **Research Problem:**
  - Clients have diverse computational capabilities and require different CNN architectures, rendering weight averaging (FedAvg) infeasible. Existing distillation/latent-space mapping approaches often require altering client networks or training additional heads.
- **Proposed Methodology:**
  1. **Local & Shared Split (§3.1):** Each client has a private dataset (fully supervised training with $\mathcal{L}_{CE}$), a shared dataset (5,000 images across all clients for hybrid supervised + self-supervised alignment), and a test set.
  2. **Gradient-Based Feature Extraction Module (§3.1):** For each shared image $j$, computes gradients of the predicted class score w.r.t. each block's feature map and selects the top-$k$ features with largest absolute gradients ($k \in \{128, 256, 512, 1024\}$ for blocks 1–4, forming a 1920-D image descriptor).
  3. **Block Alignment & Model-Agnostic Aggregation (§3.2):** Maps 7-block architectures (EfficientNet, MobileNetV3) to 4-block ResNet representations by analyzing angular divergence (cosine similarity) and KL-divergence. The server averages client descriptors $F_{E_j} = \frac{1}{N}\sum_{i=1}^N F_{E_j}^i$, and clients fine-tune on the shared set using a weighted sum of $\mathcal{L}_{CE}$ and $\mathcal{L}_{COS}$.
- **Model Architecture:**
  - $\text{FedHARM}_{res}$: ResNet18, ResNet34, ResNet50.
  - $\text{FedHARM}_{rem}$: ResNet (18/34/50), EfficientNet (B0, B1), MobileNetV3 (Small, Large).
- **Mathematical Formulation:**
  - Gradient-based top-$k$ extraction (Eq. 1):
    $$\text{grad}_j^b = \text{Top}k\left(\left|\frac{\partial p_j^c}{\partial F_j^b}\right|\right), \quad k \in \{128, 256, 512, 1024\},\; b \in \{1, 2, 3, 4\}$$
  - Cosine similarity (Eq. 2) and dual alignment loss (Algorithm 1, line 22):
    $$L \leftarrow \alpha L_{CE}(z_{local}^j, P_j) + (1 - \alpha) L_{COS}(F_{iE}^j, F_E^j)$$
- **Algorithms:**
  - **Algorithm 1 (Federated Learning with Grad-based Feature Extraction):** For $r=1..R$: (1) local supervised training on $D_i$; (2) extract top-$k$ gradient features per block on shared subset $C$; (3) server averages descriptors $F_{E_j}$; (4) clients train $E$ epochs on $C$ with dual loss $L$.
- **Datasets:**
  - **CIFAR-10**, **CIFAR-100**, **MNIST** (IID and non-IID with Dirichlet $\alpha = 0.1$). Shared subset size = 5,000 samples.
- **Experimental Setup:**
  - $R = 10$ rounds, $E = 25$ epochs/round, `batch_size = 128`, Adam optimizer with One-Cycle LR (`max_lr = 0.01`, `min_lr = 0.0001`), client counts $N \in \{5, 10, 20\}$. Augmentations: horizontal/vertical flip, random crop, brightness $\pm 20\%$, Gaussian blur.
  - Baselines: FedCon, PerFCL, MOON, FedSimCLR, FedCA, FedSimSiam.
- **Evaluation Metrics:**
  - Mean classification accuracy (%) across all clients on the test set.
- **Limitations:**
  - Explicitly noted in §5: Sampling a shared dataset with a distribution similar to local data is challenging under privacy constraints and requires security checks.
  - Memory constraints limited exploration to ResNet18/34/50 (§4); on CIFAR-100 with 10/20 clients (and non-IID), reduced data per client degraded performance (§4.2); primary compute cost comes from gradient-based feature extraction (§3.2).

---

### Paper 4: FedFoA

#### Identification
- **Exact Title:** *Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning*
- **Authors:** Yi Liu, Song Guo\* (Fellow, IEEE), Jie Zhang\*, Yufeng Zhan, Qihua Zhou (Member, IEEE), Yingchun Wang (\*Corresponding Authors)
- **Publication Venue & Year:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), Vol. 36, No. 6, June 2025 (Published 3 March 2025; DOI: `10.1109/TNNLS.2025.3541642`)
- **Abstract (Summary):** Proposes **FedFoA** (federated self-supervised learning with feature-correlation-based aggregation) for unlabeled clients with heterogeneous models, without requiring any public dataset or labels. Uses QR decomposition on local feature matrices to extract upper-triangular feature correlation matrices $R$ as the knowledge medium, selects higher-trace $R$ matrices from peers to filter out slow learners, and calibrates local features via an SVD-based closed-form orthogonal basis reconstruction loss.
- **Main Research Objective:** Achieve public-data-free, label-free, and model-heterogeneity-supportive knowledge transfer in Federated Self-Supervised Learning (FedSSL).

#### Technical Analysis
- **Research Problem:**
  - Existing FedSSL methods either require homogeneous model architectures (for parameter aggregation) or rely on an auxiliary public dataset / labeled prototypes, limiting applicability in real-world heterogeneous unlabeled FL.
- **Proposed Methodology:**
  1. **Feature-Correlation Extraction (§III-B):** Client $i$ computes batch feature matrix $Z_{t,b}^i \in \mathbb{R}^{m \times n}$ ($m \gg n$) and applies QR decomposition $F_{qr}(Z_{t,b}^i) \to Q_{t,b}^i, R_{t,b}^i$. Orthogonal basis $Q$ is kept private; upper-triangular $R \in \mathbb{R}^{n \times n}$ captures cross-feature correlations and is averaged over batches into $\overline{R}_t^i$.
  2. **Trace-Guided Selection & Calibration (§III-C, III-D):** After $t_{warm}$ warm-up rounds, clients upload $\overline{R}_t^i$ anonymously to the server, which sorts them by $\text{Tr}(R)$. Each client downloads only matrices with $\text{Tr}(\hat{R}) > \text{Tr}(R_{t,b}^i)$ and averages them into $\hat{R}^i$. Using Lemma 1, client $i$ computes the optimal orthogonal basis $Q^* = V U^\top$ via SVD of $\hat{R}^i (Z^i)^\top$ and minimizes calibration loss $\ell_A(Z^i, \hat{R}^i) = \|Z^i - Q^* \hat{R}^i\|_2$ alongside its SSL loss $\ell_C$.
- **Model Architecture:**
  - Heterogeneous setting: **ResNet-18**, **ResNet-34**, **AlexNet**, **VGG-9** (plus **MobileNet** in 5-model diversity pool). Fixed projection dimension $n = 256$.
  - Homogeneous setting: **ResNet-18** global model.
- **Mathematical Formulation:**
  - QR decomposition (Eq. 4): $Z_{t,b}^i = Q_{t,b}^i R_{t,b}^i$.
  - Optimal basis recreation (Eq. 5, Lemma 1 Eqs. 7–10):
    $$Q^* = \arg\min_{Q: Q^\top Q = I} \|Z^i - Q\hat{R}^i\|_2 = V U^\top, \quad \text{where } U\Sigma V^\top = \text{SVD}(\hat{R}^i (Z^i)^\top)$$
  - Calibration loss & total objective (Eqs. 6, 11):
    $$\ell_A(Z^i, \hat{R}^i) = \|Z^i - Q^* \hat{R}^i\|_2, \quad \ell = \ell_C + \lambda \ell_A$$
- **Algorithms:**
  - **Algorithm 1 (Algorithm of FedFoA):** Per round $t$, each client runs local batches with $\ell_c$, adds $\lambda \ell_A$ after $t_{warm} = 5$, and uploads $\overline{R}_t^i$ round-wise.
  - Time complexity: $\mathcal{O}(\min\{bmn^2 + km^2n, (b+k)mn^2\})$. Communication per round: $\approx \frac{(k+1)n(n+1)}{4}$ elements.
- **Datasets:**
  - **CIFAR-10** ($32\times 32$), **CIFAR-100** ($32\times 32$), **MINI-ImageNet** ($64\times 64$), in IID and Non-IID (class-bounded: 4, 6, 8, 10 classes/client).
- **Experimental Setup:**
  - Built on EasyFL platform. Local SSL: **BYOL**, `batch_size = 500`, projection dim $n = 256$, SGD `lr = 0.032`, `local_epoch = 5`, $T = 100$ rounds (homogeneous), $t_{warm} = 5$, $\lambda = 0.01$.
  - Downstream evaluation: Linear evaluation (single FC layer, 200 epochs, Adam `lr = 0.003`, momentum 0.9, `batch_size = 512`).
  - Baselines: Heterogeneous (BYOL, FedMD, FedDF, FCCL); Homogeneous (FedBYOL, FedU, FedEMA, Orchestra).
- **Evaluation Metrics:**
  - Downstream linear-evaluation accuracy (%), communication cost (MB), and per-iteration runtime.
- **Limitations:**
  - Assumes a trustworthy, non-colluding server to preserve anonymity of $\overline{R}$ (§III-E).
  - Communication cost scales quadratically with projection dimension $n$ ($\mathcal{O}(n^2)$) and linearly with client count $k$ (§V-F).
  - Clients must share a common feature projection dimension $n$ (e.g., 256).
  - Including MobileNet in the heterogeneous model pool reduced overall accuracy (Table VIII).

---

### Paper 5: MAPSeg

#### Identification
- **Exact Title:** *MAPSeg: Unified Unsupervised Domain Adaptation for Heterogeneous Medical Image Segmentation Based on 3D Masked Autoencoding and Pseudo-Labeling*
- **Authors:** Xuzhe Zhang†, Yuhao Wu†, Elsa Angelini, Ang Li, Jia Guo, Jerod M. Rasmussen, Thomas G. O'Connor, Pathik D. Wadhwa, Andrea Parolin Jackowski, Hai Li, Jonathan Posner, Andrew F. Laine‡, Yun Wang‡ (†Co-first, ‡Co-senior)
- **Publication Venue & Year:** 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 5851–5862, 2024 (DOI: `10.1109/CVPR52733.2024.00559`)
- **Official Code URL (cited in paper):** `https://github.com/XuzheZ/MAPSeg/`
- **Abstract (Summary):** Proposes **MAPSeg**, a unified unsupervised domain adaptation (UDA) framework for volumetric (3D) heterogeneous medical image segmentation that handles four domain shifts (cross-modality, cross-sequence, cross-site, cross-age) and operates across centralized, federated, and test-time UDA settings without requiring target-domain labels for model validation.
- **Main Research Objective:** Provide a versatile, privacy-preserving 3D UDA segmentation framework applicable to centralized, federated multi-target, and asynchronous test-time adaptation under diverse medical imaging domain shifts.

#### Technical Analysis
- **Research Problem:**
  - Volumetric medical image segmentation faces severe domain shifts (modality, MRI sequence, scanner/site, subject age) and scarce 3D labels, while HIPAA/GDPR restrict centralized data aggregation. Prior UDA methods often address only a single shift or cannot operate in federated/test-time regimes.
- **Proposed Methodology:**
  1. **3D Multi-Scale Masked Autoencoder (MAE, §3.2):** Jointly pretrains a 3D CNN encoder $g$ on local $96^3$ patches $x$ (sub-patch $8^3$, 70% random masking) and downsampled $96^3$ global scans $X$ (sub-patch $4^3$, 70% masking) using MSE reconstruction on masked regions.
  2. **3D Masked Pseudo-Labeling (MPL, §3.3):** Teacher-student architecture ($f = h \circ g$) where EMA teacher $f_\theta$ generates pseudo-labels on unmasked target images and student $f_\phi$ is trained on masked target/source images.
  3. **3D Global-Local Collaboration (GLC, §3.4):** Concatenates local latent features $\chi_{loc} = g(x)$ with cropped & upsampled global latent features $\chi_{glo} = \text{upsample}(M \odot g(X))$ before the segmentation decoder $h$, regularized by cosine similarity $\mathcal{L}_{cos}$.
  4. **Federated & Test-Time Extensions (§3.5–3.6):** Decomposes centralized loss into server-side supervised loss $\mathcal{L}_s$ (labeled source) and client-side self-supervised loss $\mathcal{L}_u$ (unlabeled target); clients aggregate EMA teacher weights $\theta$ via FedAvg (federated UDA) or fine-tune asynchronously after source warm-up (test-time UDA).
- **Model Architecture:**
  - Encoder $g$: **3D-ResNet-like CNN**.
  - Decoder $h$: Adapted from **DeepLabV3**. Implemented in PyTorch.
- **Mathematical Formulation:**
  - Hybrid CE + Dice loss (Eq. 1):
    $$\mathcal{L}_{seg}(\hat{y}, y) = -\frac{1}{n}\sum_i \sum_j y_{i,j}\log(\hat{y}_{i,j}) - \frac{2\sum y\hat{y} + \epsilon}{\sum y + \sum \hat{y} + \epsilon}$$
  - MPL & EMA (Eqs. 2–3): $\mathcal{L}_{MPL} = \mathcal{L}_{Seg}(f_\phi(x_t^M), f_\theta(x_t)) + \beta \mathcal{L}_{Seg}(f_\phi(x_s^M), y_s)$ ($\beta = 0.5$); $\theta_{t+1} \leftarrow \alpha\theta_t + (1-\alpha)\phi_t$.
  - GLC cosine similarity (Eq. 4): $\mathcal{L}_{cos}(x, X) = 1 - \frac{\chi_{loc}\cdot\chi_{glo}}{\max(\|\chi_{loc}\|_2, \|\chi_{glo}\|_2, \epsilon)}$ ($\gamma = 0.05, \delta = 0.025$).
  - Centralized objective (Eq. 8): $\mathcal{L} = \mathcal{L}_{FSS} + \mathcal{L}_{MPL} + \mathcal{L}_{GLC}$; decomposed into $\mathcal{L}_s$ (Eq. 9) and $\mathcal{L}_u$ (Eq. 10) for federated/test-time UDA.
  - Target-label-free validation score (§3.7): $\text{Score} = \text{Dice}_{Src} - 0.5 \times \overline{\mathcal{L}_{Seg}(f_\phi(x_t^M), f_\theta(x_t))}$ (or $-\overline{\mathcal{L}_{Seg}}$ for federated/test-time UDA).
- **Algorithms:**
  - Three-stage workflow (MAE pretraining $\to$ source warm-up $\to$ MPL+GLC adaptation / FedAvg aggregation of $\theta$). (Note: Detailed Algorithm 1 is referenced in Appendix Sec. 1.2, which is omitted from the 12-page main paper PDF).
- **Datasets:**
  - **Brain MRI:** 2,421 scans (2,306 unannotated for MAE pretraining; 115 annotated across BCP50, ECHO5, MCRIB10 for 7 subcortical structures: HC, AD, CD, PT, PD, TM, AB).
  - **Cardiac CT-MRI (MMWHS 2017):** 40 scans (20 CT, 20 MRI) for 4 structures (AA, LAC, LVC, MYO).
- **Experimental Setup:**
  - Four UDA tasks: Cross-sequence (BCP T1w $\to$ T2w), Cross-site (BCP50 $\to$ MCRIB10 + ECHO5), Cross-age (BCP 12–24m $\to$ 0–6m), Cross-modality (Cardiac CT $\to$ MRI).
  - Federated UDA: Labeled source on server, 2–3 disjoint unlabeled target clients.
  - Baselines: AdvEnt, DAFormer, HRDA, MIC, DAR-UNet (centralized brain); FAT, DualAdapt (federated brain); PnP-AdaNet, SIFA-V1/V2, MPSCL, MA-UDA, SE-ASA, FSUDA-V1/V2, PUFT, SDUDA (cardiac).
- **Evaluation Metrics:**
  - Dice Similarity Coefficient (Dice %, ↑) per anatomical structure and overall average.
- **Limitations:**
  - Test-time UDA exhibits source-domain forgetting (source Dice drops up to 5.8% in cross-site, Table 3).
  - Sensitive to masking patch size (patch size 4 or 16 degrades Dice significantly compared to 8, Fig. 3).
  - Federated UDA assumes model homogeneity (FedAvg on EMA teacher weights $\theta$) and a labeled source dataset hosted on the server.
  - Appendix sections (Sec. 1.1–1.7) referenced for full network configs and federated algorithm pseudocode are not included in this compressed main-paper PDF.
