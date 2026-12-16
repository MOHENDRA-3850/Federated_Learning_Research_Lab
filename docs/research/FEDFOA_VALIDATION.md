# FedFoA Scientific Validation Report (`src/implementation/fedfoa/fedfoa.py`)

**Reference:** *Feature Correlation-Guided Knowledge Transfer for Federated Self-Supervised Learning* (IEEE TNNLS 2025)  
**Audited Code:** `src/implementation/fedfoa/fedfoa.py` (`qr_factorize_features`, `optimal_orthogonal_basis_svd`, `feature_calibration_loss`, `nt_xent_contrastive_loss`, `FedFoAClient`, `FedFoAServer`)

---

## 1. Seven-Stage Algorithm Verification
| Stage | Implementation | Verification Outcome |
|---|---|---|
| 1. Feature extraction | `z1, _ = self.model.forward_features(v1)` | **Verified** — extracts `(m, n)` batch projection matrix without sharing labels or public data. |
| 2. QR decomposition ($Z = QR$) | `qr_factorize_features(z1.detach())` | **Verified** — reduced QR (`m >= n`), `Q^T Q = I_n`, upper-triangular `R (n, n)`, finite under rank-deficient inputs. |
| 3. Uploading $R$ matrices | `r_bar` averaged across local batches | **Verified** — uploads `(n, n)` float32 `R_bar` (`4 * n^2` bytes); `bytes_uploaded` recorded. |
| 4. Server trace-based sorting | `FedFoAServer.update_pool` | **Verified** — validates `(n, n)` shapes (`validate_qr_payload`) and sorts descending by `Tr(|R|)`. |
| 5. Selecting & downloading eligible matrices | `better = [r for r in server_r_pool if Tr(|r|) > my_trace]` | **Documented difference:** Server returns the sorted pool and the client filters `Tr(|R|) > Tr(|R_cur|)` locally rather than server-side per-client filtering. |
| 6. Feature calibration | `optimal_orthogonal_basis_svd(z, r_hat)` | **Verified** — computes `SVD(r_hat @ z^T) = U Sigma V^T` and `Q* = V U^T` (`(Q*)^T Q* = I_n`). |
| 7. Calibration loss & backward | `L = L_C + lambda * L_A` | **Verified** — `lam` is configurable; `l_c`, `l_a`, `train_loss`, `bytes_uploaded`, and `bytes_downloaded` are independently measurable; gradients propagate cleanly. |

---

## 2. Privacy & Trust-Boundary Documentation
- **No Differential Privacy Claimed:** FedFoA does **not** implement $(\epsilon, \delta)$-differential privacy or DP-SGD noise mechanisms.
- **Shared Quantities:** Only the round-averaged upper-triangular factor $\bar{R} \in \mathbb{R}^{n \times n}$ (`Z = QR` correlation geometry) is uploaded to the server.
- **Local-Only Quantities:** Raw unlabeled images $X$, orthogonal sample-basis matrices $Q \in \mathbb{R}^{m \times n}$, feature matrices $Z$, and local model parameters $\theta_i$ remain strictly on the client.
- **Trusted-Server Assumption:** Assumes an honest-but-curious / trusted server coordinates pool sorting without collusion to reconstruct client statistics from $\bar{R}^\top \bar{R} = Z^\top Z$.

---

## 3. Known Differences & Remaining Limitations
- Uses lightweight noise+flip augmentations and NT-Xent (`tau=0.2`) rather than the full BYOL momentum-encoder setup.
- Requires `batch_size >= feature_dim` (`m >= n`) for reduced QR.
- Multi-seed CIFAR-10/100 linear-probing reproduction remains pending (`UNIT_TESTED` status).
