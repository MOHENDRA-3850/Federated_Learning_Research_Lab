# FedFoA (IEEE TNNLS 2025)

- **Original Paper:** Yi Liu, Song Guo, Jie Zhang, Yufeng Zhan, Qihua Zhou, Yingchun Wang, *"Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning"*, IEEE TNNLS, Vol. 36, No. 6, June 2025 (DOI: `10.1109/TNNLS.2025.3541642`).
- **Research Problem:** Public-data-free, label-free Federated Self-Supervised Learning across heterogeneous client models.
- **Equations Implemented (`src/implementation/fedfoa/fedfoa.py`):**
  - QR factorization (Eq. 4): $Z_{t,b}^i = Q_{t,b}^i R_{t,b}^i$ (`qr_factorize_features`).
  - Lemma 1 optimal basis (Eqs. 5, 7–10): $Q^* = V U^\top$ from $\text{SVD}(\hat{R}^i (Z^i)^\top)$ (`optimal_orthogonal_basis_svd`).
  - Calibration loss (Eqs. 6, 11): $\ell_A(Z^i, \hat{R}^i) = \|Z^i - Q^* \hat{R}^i\|_2$, $\ell = \ell_C + \lambda \ell_A$.
- **Known Limitations:** Requires clients to share a common projection head dimension $n$ (e.g., $n=256$ or $n=64$ in smoke tests) and batch size $m \ge n$.
- **Reproduction Status:** `UNIT_TESTED` (QR round-trip $Z = QR$, Lemma 1 orthogonality $(Q^*)^\top Q^* = I$, trace filtering, and heterogeneous FedSSL round verified; full CIFAR-10/100/MINI-ImageNet reproduction pending GPU).
