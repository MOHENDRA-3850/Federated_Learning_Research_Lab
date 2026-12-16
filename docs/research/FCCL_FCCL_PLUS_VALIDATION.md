# FCCL & FCCL+ Scientific Validation Report

**Audited Files:**
- `src/implementation/fccl/fccl.py` (CVPR 2022: *Learn from Others and Be Yourself in Heterogeneous Federated Learning*)
- `src/implementation/fccl_plus/fccl_plus.py` (IEEE TPAMI 2024: *Generalizable Heterogeneous Federated Cross-Correlation and Instance Similarity Learning*)
- `tests/mathematical/test_fccl_and_fccl_plus.py`
- `tests/mathematical/test_fccl_fccl_plus_audit.py`

---

## 1. Part A — FCCM Verification
| Component | Status | Verification Details |
|---|---|---|
| Batch-wise logit normalization | **Verified** | `cross_correlation_matrix` (FCCL) L2-normalizes along `dim=0`; `fccm_cross_correlation` (FCCL+) subtracts batch mean first (`z - z.mean(dim=0, keepdim=True)`) before L2-normalizing along `dim=0`. |
| Cross-correlation matrix | **Verified** | `zi_n.T @ zb_n` produces exact shape `(C, C)` with entries bounded in `[-1, 1]`. |
| Mean logits across clients | **Verified** | `FCCLServer.aggregate_logits` and `FCCLPlusServer.aggregate_signals` average `(B, C)` client logits cleanly via `torch.stack(...).mean(dim=0)`. |
| Target matrix $M_T = 2I - \mathbf{1}\mathbf{1}^\top$ | **Verified** | `fccl_collaborative_loss` / `fccm_loss` match $\sum (M_{ii} - 1)^2 + \lambda \sum_{i \neq j} (M_{ij} + 1)^2$ to `< 1e-5` precision. |
| Gradient flow & stability | **Verified** | Gradients propagate cleanly to `z_i`; constant columns yield `0.0` without `NaN`/`Inf` thanks to `eps=1e-8`. |

---

## 2. Part B — FISL Verification
| Component | Status | Verification Details |
|---|---|---|
| Public feature extraction | **Verified** | `FCCLPlusClient.compute_public_signals` extracts `(h_i, z_i) = model.forward_features(x_pub)`. |
| Instance-wise similarity | **Verified** | `compute_instance_similarity(h_i, mu=0.02)` normalizes rows, scales by `1/mu`, and masks out the diagonal to return shape `(B, B-1)`. |
| Heterogeneous feature dimensions | **Verified** | Incompatible vectors (`64-D`, `96-D`, `128-D`, `256-D`) are **never averaged**; only `(B, B-1)` similarity matrices are aggregated. |
| **Documented Deviation** | **Noted** | `FCCLPlusServer.aggregate_signals` averages raw scaled similarity logits $\bar{S} = \frac{1}{K}\sum_i S_i$ and `fisl_loss` applies `softmax(s_bar)` inside KL divergence, whereas TPAMI 2024 Eq. 4–5 averages normalized similarity probabilities $\bar{P} = \frac{1}{K}\sum_i \text{softmax}(S_i / \mu)$. |

---

## 3. Part C — FNTD Verification
| Component | Status | Verification Details |
|---|---|---|
| Target / non-target separation | **Verified** | `fntd_loss` computes `softmax(logits / tau)` and masks out the ground-truth index `targets` via `scatter_`, summing KL over the `C - 1` non-target classes. |
| Previous model retention | **Verified** | `self.prev_teacher` is deep-copied with `requires_grad_(False)` and updated at the end of `local_fntd_step`. |
| Private supervision | **Verified** | `local_fntd_step` optimizes `L_CE + L_FNTD` with finite gradients even under scaled logits (`50x`). |
| **Documented Differences / Missing Pieces** | **Noted** | (1) Per-step `Adam` re-instantiation in `collaborative_step` and `local_fntd_step` discards momentum buffers across rounds. (2) `FCCLPlusClient` lacks an explicit `pretrain_intra_teacher` helper (unlike `FCCLClient`). (3) Neither method is yet wired into the live web simulator (`experiment_service.py`) or multi-seed real benchmarks (`Digits`, `Office-Home`). |

---

## 4. Tests Executed & Remaining Limitations
- **Test Commands:**
  - `python -m unittest tests/mathematical/test_fccl_fccl_plus_audit.py tests/mathematical/test_fccl_and_fccl_plus.py -v`
  - `python -m unittest discover -s tests -v`
- **Remaining Limitations:** Multi-seed empirical accuracy reproduction on `MNIST`/`USPS`/`SVHN` and `Office-Home` awaits dataset download confirmation (`Part 7`). Status remains `UNIT_TESTED`.
