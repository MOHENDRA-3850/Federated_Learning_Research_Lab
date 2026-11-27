# Comparative Analysis of the Five Federated Learning Papers

**Workspace:** `.`  
**Papers Covered:** FCCL (CVPR 2022), FCCL+ (IEEE TPAMI 2024), FedHARM (ECCV 2024), FedFoA (IEEE TNNLS 2025), MAPSeg (CVPR 2024)  
**Verification Note:** All five papers—including MAPSeg—have been completely read and audited across all pages. All equations, sections, tables, and page numbers below are cited directly from the respective PDFs.

---

## 1. Core Research Objectives

| Paper | Core Research Objective |
|---|---|
| **FCCL** | Enable model-heterogeneous clients under domain shift to communicate via unlabeled public data and learn generalizable representations, while mitigating catastrophic forgetting in local updates to achieve high, stable inter- and intra-domain accuracy (Sec. 1, p. 10134; Sec. 3, pp. 10135–10136). |
| **FCCL+** | Extend FCCL by adding feature-level communication (FISL) alongside logits-level communication (FCCM) on unlabeled public data, and disentangling local knowledge distillation (FNTD) to eliminate gradient conflicts and remove the requirement for a well-pretrained intra-domain teacher $\theta^*$ (Sec. I, pp. 713–714; Sec. III-D, p. 719). |
| **FedHARM** | Harmonize diverse CNN architectures (ResNet, EfficientNet, MobileNetV3) across federated clients without weight averaging or modifying model architectures, by aligning and aggregating gradient-weighted block features on a shared dataset (Sec. 1, pp. 1–3; Sec. 3, pp. 4–5). |
| **FedFoA** | Enable collaborative Federated Self-Supervised Learning (FedSSL) across unlabeled clients with heterogeneous model architectures **without** any public dataset or labels, by exchanging upper-triangular feature correlation matrices $R$ extracted via QR decomposition (Sec. I, p. 10545; Sec. III, pp. 10547–10549). |
| **MAPSeg** | Provide a unified 3D Unsupervised Domain Adaptation (UDA) framework for volumetric medical image segmentation that handles four domain shifts (cross-modality, cross-sequence, cross-site, cross-age) and operates across centralized, federated multi-target, and test-time UDA without target-domain labels for validation (Sec. 1, pp. 5851–5852; Sec. 3, pp. 5853–5856). |

---

## 2. Problem Statements

- **FCCL (Sec. 3, p. 10135):** $K$ participants hold private labeled datasets $D_i = \{(X_i, Y_i)\}$ with **data heterogeneity** (domain shift: $P_i(X|Y) \neq P_j(X|Y)$) and **model heterogeneity** ($\text{Shape}(\theta_i) \neq \text{Shape}(\theta_j)$), plus an unlabeled public dataset $D_0 = \{X_0\}$. Standard parameter averaging fails, and local supervised updates cause catastrophic forgetting of inter-domain knowledge.
- **FCCL+ (Sec. III, p. 715):** Same setup with $\theta_i = (f_i, \phi_i)$ (heterogeneous feature extractor $f_i: \mathcal{X} \to \mathbb{R}^d$, unified classifier $\phi_i: \mathbb{R}^d \to \mathbb{R}^C$). Identifies two deeper issues: (a) logits-only distillation on irrelevant public data $D_0$ operates at too high a semantic level, and (b) standard KD in local updating creates contradictory gradients on the target class $t$ between $\mathcal{L}_{CE}$ and $\mathcal{L}_{TD}$ (Eq. 12, p. 718).
- **FedHARM (Sec. 3, pp. 4–5):** Clients have diverse computational capacities and deploy heterogeneous CNNs (different block counts, e.g., 4 in ResNet vs. 7 in EfficientNet/MobileNetV3). Each client has a private labeled set, a shared labeled subset $C$ (5,000 images), and a test set. Direct weight averaging is impossible, and naive cosine similarity across intermediate blocks collapses to zero (Sec. 3.2, p. 8).
- **FedFoA (Sec. III-A, p. 10547):** $N$ clients with heterogeneous neural networks hold **unlabeled** local datasets $D_i$ (FedSSL). Conventional FedSSL requires homogeneous models (e.g., FedBYOL, FedU, FedEMA) or public datasets/labels (Table I, p. 10548). Goal: calibrate heterogeneous local SSL representations without public data or raw feature sharing.
- **MAPSeg (Sec. 1, pp. 5851–5852; Sec. 3.5, p. 5855):** Volumetric (3D) medical image segmentation under severe domain shifts and scarce annotations. In the **Federated UDA** setting (Sec. 3.5, p. 5855), a central server hosts labeled source-domain scans $D_S$ while distributed clients hold completely unlabeled target-domain scans $D_T^k$ (single-source to multi-target UDA).

---

## 3. Proposed Architectures

| Paper | Client Model Structure | Backbone / Decoder Families Evaluated | Server Role |
|---|---|---|---|
| **FCCL** | Arbitrary heterogeneous classifiers $f(\theta_i, \cdot)$ outputting $C$-dim logits | ResNet, EfficientNet, MobileNet, GoogLeNet (Sec. 4, p. 10138); ResNet-18 for homogeneous test (Sec. 4.1, p. 10139) | Aggregates public logits $\overline{Z} = \frac{1}{K}\sum_i Z_i$ ($\mathcal{O}(K)$ complexity, Sec. 3.3, p. 10138) |
| **FCCL+** | Decomposed $\theta_i = (f_i, \phi_i)$: feature extractor $f_i \to H_i \in \mathbb{R}^d$, classifier $\phi_i \to Z_i \in \mathbb{R}^C$ (Sec. III, p. 715) | ResNet (10/12/18/34/50), EfficientNet, MobileNet, GoogLeNet, SimpleCNN (Sec. IV-A, p. 720; Table X, p. 725) | Averages public logits $\overline{Z}$ and instance similarity matrices $\overline{S}$ (Alg. 1, p. 717) |
| **FedHARM** | Heterogeneous CNNs with block-aligned feature maps + Gradient-based Feature Extraction Module (Sec. 3.1–3.2, pp. 5–11) | $\text{FedHARM}_{res}$: ResNet18/34/50; $\text{FedHARM}_{rem}$: ResNet, EfficientNetB0/B1, MobileNetV3-Small/Large (pp. 8, 10) | Averages 1920-D image descriptors $F_{E_j} = \frac{1}{N}\sum_i F_{E_j}^i$ over shared subset $C$ (Alg. 1, p. 10) |
| **FedFoA** | Heterogeneous SSL encoders (BYOL) with a fixed projection head dimension $n=256$ (Sec. IV-A, pp. 10550–10551) | ResNet-18, ResNet-34, AlexNet, VGG-9, MobileNet (Sec. IV-A1, p. 10550; Sec. V-C, p. 10553) | Stores anonymous $\overline{R}_t^i$ matrices sorted by $\text{Tr}(R)$ (Sec. III-D, p. 10549; Fig. 3, p. 10550) |
| **MAPSeg** | Shared 3D segmentation architecture $f = h \circ g$ (homogeneous in Fed-MAPSeg) (Sec. 3.3, 3.5, 3.7, pp. 5854–5856) | 3D-ResNet-like CNN encoder $g$ + DeepLabV3-adapted segmentation decoder $h$ (Sec. 3.7, p. 5856) | Trains student $f_\phi$ on labeled source data ($\mathcal{L}_s$) and performs FedAvg on client EMA teacher weights $\theta$ (Sec. 3.5, p. 5855) |

---

## 4. Mathematical Formulations

### FCCL
- **Cross-Correlation Matrix (Eq. 1, p. 10136):**
  $$\mathcal{M}_i^{uv} \triangleq \frac{\sum_b \|Z_i^{b,u}\| \|\overline{Z}^{b,v}\|}{\sqrt{\sum_b \|Z_i^{b,u}\|^2}\sqrt{\sum_b \|\overline{Z}^{b,v}\|^2}}$$
- **Collaborative Loss (Eq. 2, p. 10136):**
  $$\mathcal{L}_i^{Col} \triangleq \sum_u (1 - \mathcal{M}_i^{uu})^2 + \lambda_{Col}\sum_u \sum_{v \neq u}(1 + \mathcal{M}_i^{uv})^2$$
- **Local Continual Loss (Eqs. 3–7, pp. 10137–10138):**
  $$\mathcal{L}_i^{Loc} = \mathcal{L}_i^{CE} + \lambda_{Loc}\left(\text{KL}(\sigma(Z_{i,pvt}^{t-1}) \| \sigma(Z_{i,pvt}^{t,im})) + \text{KL}(\sigma(Z_{i,pvt}^*) \| \sigma(Z_{i,pvt}^{t,im}))\right)$$

### FCCL+
- **FCCM (Eqs. 1–2, p. 716):** Same structure as FCCL Eq. 1–2, using mean-subtracted batch normalization $\Phi(\cdot)$ and $\lambda = 0.0051$.
- **FISL (Eqs. 3–5, pp. 716–717):**
  $$S_i \triangleq \frac{H_i \cdot H_i^T}{\mu \|H_i\|_2 \|H_i\|_2} \in \mathbb{R}^{|B_0|\times|B_0|}, \quad S_i \leftarrow S_i[\text{diag removed}] \in \mathbb{R}^{(|B_0|-1)\times(|B_0|-1)}$$
  $$\mathcal{L}_{FISL} = \sigma(\overline{S}, \text{dim}=1)\log\frac{\sigma(\overline{S}, \text{dim}=1)}{\sigma(S_i, \text{dim}=1)}, \quad \mathcal{L}_{colla} = \mathcal{L}_{FCCM} + \omega \mathcal{L}_{FISL}$$
- **FNTD (Eqs. 13–14, p. 718):**
  $$\mathcal{L}_{FNTD} = \sum_{u \neq t}^C p_{\mathcal{T}}^u \log\left(\frac{p_{\mathcal{T}}^u}{p_{\mathcal{S}}^u}\right), \quad \mathcal{L}_{local} = \mathcal{L}_{CE} + \mathcal{L}_{FNTD}(\mathcal{T}: \theta^{e-1})$$

### FedHARM
- **Gradient-Based Feature Extraction (Eq. 1, p. 6):**
  $$\text{grad}_j^b = \text{Top}k\left(\left|\frac{\partial p_j^c}{\partial F_j^b}\right|\right), \quad k \in \{128, 256, 512, 1024\},\; b \in \{1, 2, 3, 4\}$$
- **Dual Alignment Loss on Shared Subset (Eq. 2, p. 8; Alg. 1 line 22, p. 10):**
  $$L \leftarrow \alpha L_{CE}(z_{local}^j, P_j) + (1 - \alpha) L_{COS}(F_{iE}^j, F_E^j), \quad \text{cosine similarity}(A, B) = \frac{A \cdot B}{\|A\|\|B\|}$$

### FedFoA
- **QR Feature Factorization (Eq. 4, p. 10548):** $F_{qr}(Z_{t,b}^i) \to Q_{t,b}^i, R_{t,b}^i$, where $Z_{t,b}^i = Q_{t,b}^i R_{t,b}^i \in \mathbb{R}^{m \times n}$.
- **Optimal Orthogonal Basis (Eq. 5 & Lemma 1 Eqs. 7–10, p. 10549):**
  $$Q^* = \arg\min_{Q: Q^\top Q = I} \|Z^i - Q\hat{R}^i\|_2 = VU^\top, \quad \text{where } U, \Sigma, V = \text{SVD}(\hat{R}^i (Z^i)^\top)$$
- **Calibration & Total SSL Loss (Eqs. 6, 11, p. 10549):**
  $$\ell_A(Z^i, \hat{R}^i) = \|Z^i - Q^*\hat{R}^i\|_2, \quad \ell = \ell_C + \lambda \ell_A$$

### MAPSeg
- **Hybrid Segmentation Loss (Eq. 1, p. 5854):** $\mathcal{L}_{seg}(\hat{y}, y) = -\frac{1}{n}\sum_i \sum_j y_{i,j}\log(\hat{y}_{i,j}) - \frac{2\sum y\hat{y} + \epsilon}{\sum y + \sum \hat{y} + \epsilon}$.
- **MPL & EMA Teacher (Eqs. 2–3, p. 5854):** $\mathcal{L}_{MPL} = \mathcal{L}_{Seg}(f_\phi(x_t^M), f_\theta(x_t)) + \beta \mathcal{L}_{Seg}(f_\phi(x_s^M), y_s)$, $\theta_{t+1} \leftarrow \alpha\theta_t + (1-\alpha)\phi_t$.
- **GLC Cosine Regularization (Eq. 4, p. 5855):** $\mathcal{L}_{cos}(x, X) = 1 - \frac{\chi_{loc}\cdot \chi_{glo}}{\max(\|\chi_{loc}\|_2, \|\chi_{glo}\|_2, \epsilon)}$.
- **Federated Decomposition (Eqs. 9–10, p. 5855):** Server minimizes $\mathcal{L}_s$ (Eq. 9) on labeled source data; each client minimizes $\mathcal{L}_u$ (Eq. 10) on unlabeled target data using EMA teacher pseudo-labels.

---

## 5. Knowledge Transfer Mechanisms

- **FCCL:** Logits-level cross-correlation alignment on unlabeled public data + local logits KD ($\theta^{t-1}$ and $\theta^*$).
- **FCCL+:** Joint logits-level cross-correlation (FCCM) + feature-level instance similarity alignment (FISL) on unlabeled public data + local non-target logits KD (FNTD).
- **FedHARM:** Gradient-weighted block-level feature descriptors (1920-D) extracted on a shared dataset, averaged on the server, and aligned via cosine similarity + cross-entropy.
- **FedFoA:** Cross-feature correlation matrices ($R$ from QR decomposition of local unlabeled batches), filtered by matrix trace ($\text{Tr}(\hat{R}) > \text{Tr}(R)$) and transferred via SVD-based basis reconstruction ($\ell_A$).
- **MAPSeg:** Self-supervised 3D multi-scale MAE pretraining + EMA teacher-student masked pseudo-labeling (MPL) + global-local latent concatenation (GLC) + FedAvg of EMA teacher weights $\theta$ in Federated UDA.

---

## 6. Client–Server Communication

| Paper | What is Communicated | Communication Complexity / Cost |
|---|---|---|
| **FCCL** | Public-data logits $Z_i \in \mathbb{R}^{N_0 \times C}$ (up) and averaged logits $\overline{Z}$ (down) | $\mathcal{O}(K)$ server aggregation; independent of model parameter size (Sec. 3.3, p. 10138) |
| **FCCL+** | Public-data logits $Z_i$ and instance similarity matrices $S_i \in \mathbb{R}^{(|B_0|-1)^2}$ | Adds $\mathcal{O}(\|B_0\|^2)$ per batch for $S_i$ (Sec. III-D, p. 720); 5.13 MB reported in FedFoA Table XI |
| **FedHARM** | 1920-D gradient-selected feature descriptors $F_{E_j}^i$ (up) and averaged $F_{E_j}$ (down) over shared subset $C$ | Mitigated vs. full model weights (Sec. 3.2, p. 11) |
| **FedFoA** | Upper-triangular $R \in \mathbb{R}^{n \times n}$ ($n=256 \Rightarrow 32,896$ nonzeros, 0.28% of ResNet-18 weights) | $\approx \frac{(k+1)n(n+1)}{4}$ elements/round; 0.75 MB (10 clients) to 1.69 MB (25 clients) (Sec. V-F, Table XI, pp. 10554–10555) |
| **MAPSeg (Fed)** | Full 3D segmentation model parameters ($\phi$ / EMA teacher $\theta$) | Standard FedAvg parameter communication (Sec. 3.5, p. 5855) |

---

## 7. Data Requirements

| Paper | Client Private Data | Server / Shared / Public Data |
|---|---|---|
| **FCCL** | Labeled private data $(X_i, Y_i)$ per client | Unlabeled public dataset $D_0$ (5,000 samples: CIFAR-100, ImageNet, or Fashion-MNIST) |
| **FCCL+** | Labeled private data $(X_i, Y_i)$ per client | Unlabeled public dataset $D_0$ (5,000 samples: CIFAR-100, Tiny-ImageNet, or Fashion-MNIST) |
| **FedHARM** | Labeled private subset $D_i$ per client | Shared labeled subset $C$ (5,000 samples from same dataset, e.g., CIFAR-10/100, MNIST) |
| **FedFoA** | **Unlabeled** private data $D_i$ per client | **None** (public-data-free; Table I, p. 10548) |
| **MAPSeg (Fed)** | **Unlabeled** 3D target-domain scans $D_T^k$ per client | **Labeled** 3D source-domain scans $D_S$ on the server (+ optional unannotated scans for MAE pretraining) |

---

## 8. Training Procedures

1. **FCCL (Alg. 1, p. 10138):** Pretrain $\theta_i^*$ (50 epochs) $\to$ for $T=40$ rounds: compute $Z_i$ on $X_0$, average $\overline{Z}$ on server, update $\theta_i^{t,im}$ via $\mathcal{L}_i^{Col}$, then run $E$ local epochs with $\mathcal{L}_i^{Loc}$.
2. **FCCL+ (Alg. 1, p. 717):** No $\theta^*$ pretraining needed $\to$ for $E=40$ rounds: compute $H_i, Z_i, S_i$ on $X_0$, average $\overline{S}, \overline{Z}$, update via $\mathcal{L}_{colla}$, then run $T$ local epochs with $\mathcal{L}_{CE} + \mathcal{L}_{FNTD}$.
3. **FedHARM (Alg. 1, p. 10):** For $R=10$ rounds: (1) local supervised training on $D_i$; (2) extract top-$k$ gradient features on shared subset $C$; (3) server averages $F_{E_j}$; (4) clients train $E=25$ epochs on $C$ with $\alpha L_{CE} + (1-\alpha) L_{COS}$.
4. **FedFoA (Alg. 1, p. 10551):** Warm-up for $t_{warm}=5$ rounds with local BYOL ($\ell_c$) $\to$ for $t > t_{warm}$: compute QR decomposition per batch, download higher-trace $\hat{R}$ matrices from server, compute $Q^* = VU^\top$ via SVD, optimize $\ell_c + \lambda \ell_A$, upload round-averaged $\overline{R}_t^i$.
5. **MAPSeg (Sec. 3.2–3.5, pp. 5854–5855):** (1) Pretrain 3D multi-scale MAE encoder $g$; (2) attach decoder $h$, warm up on source data; (3) in Federated UDA, server optimizes $\mathcal{L}_s$ on source data while clients optimize $\mathcal{L}_u$ on unlabeled target scans and send EMA teacher $\theta$ for FedAvg.

---

## 9. Advantages and Limitations

| Paper | Key Advantages | Key Limitations |
|---|---|---|
| **FCCL** | Model-agnostic ($\mathcal{O}(K)$ server cost); handles domain shift + catastrophic forgetting simultaneously; strong inter- and intra-domain gains. | Requires task consistency (shared label space $C$, Sec. 3.3); needs unlabeled public dataset $D_0$ and pretrained $\theta_i^*$. |
| **FCCL+** | Adds feature-level alignment (FISL) without shared networks; FNTD removes $\theta^*$ requirement and resolves KD gradient conflict; includes generalization bound (Theorem III.1). | $\mathcal{O}(\|B_0\|^2)$ communication overhead for $S_i$; still requires unlabeled public dataset $D_0$ and shared label space $C$. |
| **FedHARM** | Harmonizes diverse CNNs (ResNet, EfficientNet, MobileNetV3) via gradient-salient block features without modifying architectures or sharing weights. | Requires a shared labeled subset $C$ with distribution similar to local data (privacy/security challenge noted in Sec. 5, p. 14); higher compute from gradient extraction; CIFAR-100 drops with 10/20 clients. |
| **FedFoA** | **Public-data-free** and **label-free**; model-heterogeneous; low communication overhead (0.75–1.69 MB); plug-and-play with FedBYOL/FedU/FedEMA/Orchestra. | Assumes trustworthy non-colluding server (Sec. III-E); $\mathcal{O}(n^2)$ communication in projection dim $n$; requires common $n$ across clients; MobileNet degrades heterogeneous pool (Table VIII). |
| **MAPSeg** | Unified centralized/federated/test-time 3D UDA; handles 4 medical domain shifts; no target labels needed for validation (`Score` metric, Sec. 3.7). | Federated UDA uses FedAvg (assumes **homogeneous** 3D-ResNet+DeepLabV3); requires labeled source data on server; test-time UDA shows source forgetting (up to -5.8% Dice, Table 3); sensitive to masking patch size (Fig. 3). |
