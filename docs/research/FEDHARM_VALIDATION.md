# FedHARM Scientific Validation Report (`src/implementation/fedharm/fedharm.py`)

**Reference:** *FedHARM: Harmonizing Model Architectural Diversity in Federated Learning* (ECCV 2024)  
**Audited Code:** `src/implementation/fedharm/fedharm.py`, `src/implementation/common/feature_extractor.py`

---

## 1. Ten-Point Verification Summary
| # | Component | Verification Status | Details |
|---|---|---|---|
| 1 | Different client architectures | **Verified** | Supports `ResNetMini` (256-D), `MobileNetMini` (64-D), `EfficientNetMini` (96-D), and `SimpleCNN` (128-D) with distinct parameter counts. No `state_dict` averaging is ever performed. |
| 2 | Block feature extraction | **Verified** | `FeatureExtractorWrapper.extract_blocks` + `align_blocks_to_four` map variable block counts to 4 canonical stages. |
| 3 | Representation dimensionality | **Verified** | Top-$k$ (`128, 256, 512, 1024`) yields unified `(B, 1920)` descriptors across all architectures. |
| 4 | Shared dataset processing | **Verified** | `extract_shared_descriptors` & `align_on_shared` operate on `(x_shared, y_shared)` batches. |
| 5 | Local representation collection | **Verified** | Fixed **P1 bug**: `extract_grad_topk_descriptor` now differentiates softmax probabilities `F.softmax(logits, dim=1)` ($|\partial p_j^c / \partial F_j^b|$) instead of raw logits. |
| 6 | Server-side average representation | **Verified** | `FedHARMServer.aggregate_descriptors` validates uniform `(B, 1920)` shapes and averages descriptors (explicitly distinct from FedAvg parameter averaging). |
| 7 | Model-agnostic alignment | **Verified** | Aligns heterogeneous models solely via `(B, 1920)` descriptors and `(B, C)` logits. |
| 8 | Cosine similarity loss | **Verified** | `l_cos = 1.0 - F.cosine_similarity(desc, global_descriptors, dim=1).mean()`. |
| 9 | Cross-entropy supervision | **Verified** | `l_ce = F.cross_entropy(logits, y_shared)` combined as `alpha * l_ce + (1 - alpha) * l_cos`. |
| 10 | Iterative refinement | **Verified** | Multi-round private training -> shared descriptor aggregation -> dual-loss alignment executes with finite losses. |

---

## 2. Documented Adaptations & Unsupported Paper Details
- **Zero-padding on small feature maps:** Lightweight `Mini` blocks can have `< 1024` flattened elements; `extract_grad_topk_descriptor` pads with zeros when `num_avail < k` to maintain the `1920-D` canonical descriptor.
- **Optimizer & Scheduler:** Uses `Adam` per call rather than the paper's `SGD` + `One-Cycle LR (0.01 -> 0.0001)` over `E=25` epochs.
- **Benchmark Reproduction:** Multi-seed CIFAR-10 / CIFAR-100 / MNIST benchmark runs remain pending dataset download confirmation (`UNIT_TESTED` status).
