# Mathematical Appendix (`FL_Research_Lab`)

Formal notation, objectives, constraints, optimization procedures, pseudocode, and communication protocols for all implemented methods (strictly reflecting actual code).

---

## 1. Notation
- $K$: number of federated clients; $D_k = \{(x_i, y_i)\}_{i=1}^{n_k}$: private local dataset of client $k$.
- $f_k(\cdot; \theta_k) = \phi_k \circ g_k$: client $k$'s model with feature extractor $g_k(x) \in \mathbb{R}^{d_k}$ and classifier head $\phi_k$.
- $X_{pub} \in \mathbb{R}^{B \times C_{in} \times H \times W}$: shared public/probe batch.

---

## 2. FedAvg (`src/simulation/simulator.py`, `src/simulation/aggregation.py`)
- **Objective:** $\min_w \sum_{k=1}^K \frac{n_k}{N} \mathcal{L}_{CE}(w; D_k)$, where $N = \sum_k n_k$.
- **Constraint:** Homogeneous architecture ($w_k$ shapes must match; `fedavg_aggregate` raises `ValueError` otherwise).
- **Communication Protocol:** Each round uploads float parameters + buffers ($|w|$ bytes per client) and broadcasts global $w^{(t+1)}$ to selected clients.
- **Pseudocode:**
  1. Server samples $S_t \subseteq \{1,\dots,K\}$ (`participation_rate`) and broadcasts $w^{(t)}$.
  2. Each $k \in S_t$ runs $E$ local SGD/Adam epochs on $D_k$ and uploads $w_k^{(t+1)}, n_k$.
  3. Server averages float tensors weighted by $n_k / \sum_{j \in S_t} n_j$ and takes element-wise $\max$ of integer buffers.

---

## 3. FCCL (`src/implementation/fccl/fccl.py`)
- **Objective:**
  - Collaborative step on $X_{pub}$:
    $$M_i = \tilde{Z}_i^\top \tilde{\bar{Z}} \in \mathbb{R}^{C \times C}, \quad \mathcal{L}_{Col} = \sum_{u=1}^C (1 - M_i^{uu})^2 + \lambda_{Col} \sum_{u \neq v} (1 + M_i^{uv})^2$$
  - Local continual step on $D_i$:
    $$\mathcal{L}_{loc} = \mathcal{L}_{CE}(Z_i, y) + \lambda_{Loc}\big(\mathrm{KL}(\sigma(Z_i^{t-1}) \parallel \sigma(Z_i)) + \mathrm{KL}(\sigma(Z_i^*) \parallel \sigma(Z_i))\big)$$
- **Communication Protocol:** Clients upload $(B, C)$ logits on $X_{pub}$; server returns mean $\bar{Z} \in \mathbb{R}^{B \times C}$.

---

## 4. FCCL+ (`src/implementation/fccl_plus/fccl_plus.py`)
- **Objective:**
  - Mean-centered FCCM: $\hat{Z}_i = Z_i - \bar{Z}_{i,\text{batch}}$, $\mathcal{L}_{FCCM} = \sum_u (1 - M_{uu})^2 + \lambda \sum_{u \neq v}(1 + M_{uv})^2$.
  - FISL (diagonal removed, $S_i \in \mathbb{R}^{B \times (B-1)}$): $S_i^{pq} = \frac{\langle h_p, h_q \rangle}{\mu \|h_p\|_2 \|h_q\|_2}$ ($p \neq q$), $\mathcal{L}_{FISL} = \mathrm{KL}(\sigma(\bar{S}) \parallel \sigma(S_i))$.
  - FNTD: $\mathcal{L}_{FNTD} = \sum_{u \neq t}^C p_{\mathcal{T}}^u(\tau) \log \frac{p_{\mathcal{T}}^u(\tau)}{p_{\mathcal{S}}^u(\tau)}$.
- **Communication Protocol:** Uploads $(B, C)$ logits + $(B, B-1)$ similarity matrix; server broadcasts $\bar{Z}, \bar{S}$.

---

## 5. FedHARM (`src/implementation/fedharm/fedharm.py`)
- **Objective:**
  - Block alignment to 4 stages $b \in \{1,2,3,4\}$; Top-$k$ ($k_b \in \{128,256,512,1024\}$) selection over $|\partial p_j^c / \partial F_j^b|$ yielding $d_j \in \mathbb{R}^{1920}$.
  - Shared alignment loss: $\mathcal{L} = \alpha \mathcal{L}_{CE}(\phi_j(x), y) + (1 - \alpha)(1 - \cos(d_j, \bar{d}))$.
- **Communication Protocol:** Uploads $(B, 1920)$ descriptors on shared batch; server averages to $\bar{d} \in \mathbb{R}^{B \times 1920}$.

---

## 6. FedFoA (`src/implementation/fedfoa/fedfoa.py`)
- **Objective:**
  - Reduced QR ($m \ge n$): $Z = Q R$, $Q \in \mathbb{R}^{m \times n}$, $R \in \mathbb{R}^{n \times n}$.
  - Lemma 1 SVD calibration: $Q^* = V U^\top$ where $U \Sigma V^\top = \mathrm{SVD}(\hat{R} Z^\top)$, $\mathcal{L}_A = \|Z - Q^* \hat{R}\|_F$.
  - Total SSL loss: $\mathcal{L} = \mathcal{L}_C(\text{NT-Xent}) + \lambda \mathcal{L}_A$.
- **Communication Protocol:** Public-data-free, label-free; uploads $\bar{R} \in \mathbb{R}^{n \times n}$ ($4n^2$ bytes), server sorts descending by $\mathrm{Tr}(|\bar{R}|)$.

---

## 7. MAPSeg (`src/implementation/mapseg/mapseg.py`)
- **Objective:**
  - 3D MAE reconstruction on $70\%$ masked volumes ($32^3$ unit-test volumes).
  - Federated UDA target step: $\mathcal{L}_U = \beta (\mathcal{L}_{CE} + \mathcal{L}_{Dice}) + \delta (1 - \cos(\chi_{loc}, \chi_{glo}))$ with EMA teacher $\theta_{t+1} = \alpha \theta_t + (1 - \alpha)\phi_t$.
- **Communication Protocol:** Clients adapt on unlabeled 3D target scans and upload EMA teacher weights for FedAvg aggregation.
