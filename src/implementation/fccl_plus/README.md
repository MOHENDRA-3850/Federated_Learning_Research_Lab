# FCCL+ (IEEE TPAMI 2024)

- **Original Paper:** Wenke Huang, Mang Ye, Zekun Shi, Bo Du, *"Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning"*, IEEE TPAMI, Vol. 46, No. 2, Feb. 2024 (DOI: `10.1109/TPAMI.2023.3327373`).
- **Research Problem:** Overcomes logits-only limitations in FCCL by adding feature-level heterogeneous communication (FISL) and resolving target-class gradient conflict in local distillation (FNTD), removing the dependency on a pretrained intra-domain teacher $\theta^*$.
- **Equations Implemented (`src/implementation/fccl_plus/fccl_plus.py`):**
  - FCCM (Eqs. 1–2): Mean-subtracted batch-normalized cross-correlation $\mathcal{M}_i \in \mathbb{R}^{C \times C}$.
  - FISL (Eqs. 3–5): $S_i = \frac{H_i H_i^T}{\mu \|H_i\|_2 \|H_i\|_2}$ with diagonal removed $\to \mathbb{R}^{B_0 \times (B_0 - 1)}$, KL-aligned to $\overline{S}$.
  - FNTD (Eqs. 13–14): $\mathcal{L}_{FNTD} = \sum_{u \neq t}^C p_{\mathcal{T}}^u \log(p_{\mathcal{T}}^u / p_{\mathcal{S}}^u)$ with $\tau = 3$.
- **Known Limitations:** $\mathcal{O}(|B_0|^2)$ communication for $S_i$ and requires unlabeled public dataset $D_0$.
- **Reproduction Status:** `UNIT_TESTED` (all equations, diagonal removal, non-target masking, and heterogeneous loop verified; full Digits/Office31/Office-Home benchmark reproduction pending GPU + benchmark download).
