# FCCL (CVPR 2022)

- **Original Paper:** Wenke Huang, Mang Ye, Bo Du, *"Learn from Others and Be Yourself in Heterogeneous Federated Learning"*, CVPR 2022, pp. 10133–10143 (DOI: `10.1109/CVPR52688.2022.00990`).
- **Research Problem:** Joint data heterogeneity (domain shift $P_i(X|Y) \neq P_j(X|Y)$), model heterogeneity ($\text{Shape}(\theta_i) \neq \text{Shape}(\theta_j)$), and catastrophic forgetting during local updates.
- **Equations Implemented (`src/implementation/fccl/fccl.py`):**
  - Cross-correlation matrix (Eq. 1): $\mathcal{M}_i^{uv} = \frac{\sum_b \|Z_i^{b,u}\| \|\overline{Z}^{b,v}\|}{\sqrt{\sum_b \|Z_i^{b,u}\|^2}\sqrt{\sum_b \|\overline{Z}^{b,v}\|^2}}$
  - Collaborative loss (Eq. 2): $\mathcal{L}_i^{Col} = \sum_u (1 - \mathcal{M}_i^{uu})^2 + \lambda_{Col} \sum_u \sum_{v \neq u} (1 + \mathcal{M}_i^{uv})^2$
  - Local continual loss (Eqs. 3–7): $\mathcal{L}_i^{Loc} = \mathcal{L}_i^{CE} + \lambda_{Loc}(\mathcal{L}_i^{Inter} + \mathcal{L}_i^{Intra})$
- **Tensor Dimensions:** Public logits $Z_i, \overline{Z} \in \mathbb{R}^{B_0 \times C}$, cross-correlation matrix $\mathcal{M}_i \in \mathbb{R}^{C \times C}$.
- **Known Limitations:** Requires consistent class label space $C$ across clients and an unlabeled public dataset $D_0$ plus pretrained $\theta_i^*$.
- **Reproduction Status:** `UNIT_TESTED` (mathematical objectives, tensor shapes, and heterogeneous training loop verified; full Digits/Office-Home benchmark reproduction pending GPU + benchmark download).
