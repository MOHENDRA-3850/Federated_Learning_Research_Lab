# FedHARM (ECCV 2024)

- **Original Paper:** Anestis Kastellos, Athanasions Psaltis, Charalampos Z. Patrikakis, Petros Daras, *"FedHARM: Harmonizing Model Architectural Diversity in Federated Learning"*, ECCV 2024 (`https://github.com/Kastellos/FedHARM`).
- **Research Problem:** Harmonizing diverse CNN architectures (e.g., ResNet, EfficientNet, MobileNetV3) without weight averaging or modifying network heads.
- **Equations & Modules Implemented (`src/implementation/fedharm/fedharm.py`):**
  - `extract_grad_topk_descriptor`: Computes $\text{grad}_j^b = \text{Top}k\left(\left|\frac{\partial p_j^c}{\partial F_j^b}\right|\right)$ with $k \in \{128, 256, 512, 1024\}$ across 4 aligned blocks (1920-D descriptor, Eq. 1).
  - `FedHARMServer.aggregate_descriptors`: Averages client descriptors $F_{E_j} = \frac{1}{N}\sum_i F_{E_j}^i$ (Alg. 1, line 15).
  - `FedHARMClient.align_on_shared`: Dual loss $\alpha L_{CE} + (1 - \alpha) L_{COS}$ (Alg. 1, line 22).
- **Known Limitations:** Requires a shared labeled subset $C$ accessible to all clients.
- **Reproduction Status:** `UNIT_TESTED` (1920-D gradient descriptor extraction, block alignment, and dual-loss optimization verified; full CIFAR-10/100 reproduction pending GPU + benchmark download).
