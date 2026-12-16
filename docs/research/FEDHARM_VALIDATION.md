# FedHARM Scientific Validation Report (`src/implementation/fedharm/fedharm.py`)

**Reference:** *FedHARM: Harmonizing Model Architectural Diversity in Federated Learning* (ECCV 2024)  
**Audited Code:** `src/implementation/fedharm/fedharm.py`, `src/implementation/common/feature_extractor.py`, `src/experiments/real_2d/runner.py`

---

## 1. Ten-Point Verification Summary
| # | Component | Verification Status | Details |
|---|---|---|---|
| 1 | Different client architectures | **Verified** | Supports `SimpleCNN` (128-D), `ResNetMini` (256-D), `MobileNetMini` (64-D), and `EfficientNetMini` (96-D) with distinct parameter counts (`1,042,960` total on 1-ch MNIST). No `state_dict` averaging is ever performed. |
| 2 | Block feature extraction | **Verified (Repaired)** | `FeatureExtractorWrapper.extract_blocks_and_logits` computes extracted blocks and `logits` in **one single connected forward graph** for `forward_blocks`+`pool` models (`ResNetMini`, `EfficientNetMini`) and `features`+`classifier` models (`SimpleCNN`, `MobileNetMini`). |
| 3 | Representation dimensionality | **Verified** | Top-$k$ (`128, 256, 512, 1024`) yields unified `(B, 1920)` descriptors across all architectures. |
| 4 | Shared dataset processing | **Verified** | `extract_shared_descriptors` (`eval()` mode) and `align_on_shared` (`train()` mode) operate on disjoint `(x_shared, y_shared)` batches with deterministic `round_tf_seed` augmentation parity across both phases. |
| 5 | Local gradient saliency (`Eq. 1`) | **Verified (Repaired)** | `extract_grad_topk_descriptor` computes softmax class probabilities `probs = F.softmax(logits, dim=1)`, differentiates `target_scores = probs.gather(1, y.view(-1, 1)).sum()` via `torch.autograd.grad(target_scores, blocks, retain_graph=True)`, and gathers Top-$k$ activations ranked by $\|\partial p_j^c / \partial F_j^b\|$. Disconnected graphs or non-finite gradients raise an explicit `RuntimeError` naming architecture and block index (no silent `abs(F)` fallback). |
| 6 | Server-side average representation | **Verified** | `FedHARMServer.aggregate_descriptors` validates uniform `(B, 1920)` shapes and averages descriptors (explicitly distinct from FedAvg parameter averaging). |
| 7 | Model-agnostic alignment | **Verified** | Aligns heterogeneous models solely via `(B, 1920)` descriptors and `(B, C)` logits. |
| 8 | Cosine similarity loss (`Eq. 2`) | **Verified** | `l_cos = 1.0 - F.cosine_similarity(desc, global_descriptors.detach(), dim=1).mean()`. |
| 9 | Cross-entropy supervision (`Alg. 1`) | **Verified** | `l_ce = F.cross_entropy(logits, y_shared)` combined as `alpha * l_ce + (1 - alpha) * l_cos`. |
| 10 | Persistent Dual-Optimizer Lifecycle | **Verified** | `FedHARMClient` maintains separate persistent Adam optimizers (`_private_opt_mgr`, `_align_opt_mgr`) via `ManagedOptimizer`, accounted as `4x` parameter bytes in `real_2d` resource estimation. |

---

## 2. Documented Adaptations, BatchNorm Semantics & Remaining Limitations
- **Block-alignment heuristic (`align_blocks_to_four`):** Variable block counts (`n < 4` or `n > 4`) are aligned heuristically rather than via the paper's angular-divergence / KL-divergence block matching. `ResNetMini`, `EfficientNetMini`, and `MobileNetMini` expose 4 stages directly; `SimpleCNN` exposes 2 `ReLU` conv stages, so `align_blocks_to_four` repeats stage 2 (`[b0, b1, b1, b1]`).
- **Zero-padding on small feature maps:** Small spatial stages (`num_avail < k`, e.g., `MobileNetMini` stage 4 on `16x16` USPS inputs) are zero-padded to maintain the `1920-D` canonical descriptor.
- **Train/Eval BatchNorm consideration:** Phase 2 (`extract_shared_descriptors`) sets `model.eval()` so extracted client descriptors reflect frozen BatchNorm statistics without updating running buffers or coupling batch samples through BN stats, whereas Phase 3 (`align_on_shared`) sets `model.train()` so BatchNorm updates normally during dual-loss optimization.
- **Shared Labeled Subset Protocol (PDF Verified):** Per Section 3.1 & Algorithm 1 (`pp. 5–6, 10–11` of the paper PDF), FedHARM genuinely requires a small **labeled shared subset** $C$ carved from the training pool (`5000` samples) for both $\partial p_j^c / \partial F_j^b$ extraction and dual-loss alignment. Real-2D runs supply `(x_shared, y_shared)` strictly from `proxy_sub` (SHA-256 disjoint from `train`, `val`, and `test`).
- **Reduced-Scale Pilot Differences (Not a Full Paper Reproduction):** Real-2D MNIST runs execute a documented `reduced_scale_full_shared_coverage_variant` (`3` rounds, `local_epochs=1`, `align_epochs=1`, `batch_size=32`, constant `Adam lr=0.001`, `allow_horizontal_flip=False`, lightweight mini-CNNs) rather than the paper's `10` rounds, `25` epochs/round, `batch_size=128`, `One-Cycle LR (0.01 -> 0.0001)`, or full ResNet/EfficientNet/MobileNetV3 backbones.
