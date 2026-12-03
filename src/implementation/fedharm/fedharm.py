"""FedHARM (ECCV 2024): Gradient-based Top-k feature extraction, block alignment, and aggregation."""

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.implementation.common.feature_extractor import FeatureExtractorWrapper
from src.implementation.common.model_registry import ClientModelProfile

BLOCK_TOP_K: Tuple[int, int, int, int] = (128, 256, 512, 1024)  # sum = 1920


def align_blocks_to_four(blocks: List[torch.Tensor]) -> List[torch.Tensor]:
    """Harmonize variable block counts across architectures to 4 canonical stages (Sec. 3.2)."""
    n = len(blocks)
    if n == 4:
        return blocks
    if n > 4:
        indices = torch.linspace(0, n - 1, steps=4).long().tolist()
        return [blocks[i] for i in indices]
    # Fewer than 4 blocks: repeat last block to preserve 4-stage descriptor alignment
    aligned = list(blocks)
    while len(aligned) < 4:
        aligned.append(blocks[-1])
    return aligned


def extract_grad_topk_descriptor(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    top_k_per_block: Sequence[int] = BLOCK_TOP_K,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradient-based Feature Extraction Module (Eq. 1, Alg. 1 lines 6-12).

    Computes |d(p_c) / d(F^b)| w.r.t. ground-truth class logits, selects Top-k
    salient activations per block, and returns (descriptor [B, 1920], logits [B, C]).
    """
    wrapper = FeatureExtractorWrapper(model)
    blocks = align_blocks_to_four(wrapper.extract_blocks(x))
    for b_feat in blocks:
        b_feat.retain_grad()

    # Forward through classifier head using final block pooled features
    if hasattr(model, "pool"):
        h = torch.flatten(model.pool(blocks[-1]), 1)
        logits = model.classifier(h)
    else:
        _, logits = wrapper.extract_features(x)

    # Target-class softmax probability sum for gradient saliency: |d(p_c) / d(F^b)| (Eq. 1)
    probs = F.softmax(logits, dim=1)
    target_scores = probs.gather(1, y.view(-1, 1)).sum()
    grads = torch.autograd.grad(
        target_scores, blocks, retain_graph=True, allow_unused=True
    )

    batch_size = x.shape[0]
    selected_parts: List[torch.Tensor] = []
    for b_feat, g_map, k in zip(blocks, grads, top_k_per_block):
        if g_map is None:
            flat_feat = b_feat.reshape(batch_size, -1)
            importance = flat_feat.abs()
        else:
            flat_feat = b_feat.reshape(batch_size, -1)
            importance = g_map.reshape(batch_size, -1).abs()

        num_avail = flat_feat.shape[1]
        k_eff = min(k, num_avail)
        _, top_idx = torch.topk(importance, k=k_eff, dim=1)
        picked = torch.gather(flat_feat, dim=1, index=top_idx)
        if k_eff < k:
            pad = torch.zeros((batch_size, k - k_eff), device=x.device, dtype=picked.dtype)
            picked = torch.cat([picked, pad], dim=1)
        selected_parts.append(picked)

    descriptor = torch.cat(selected_parts, dim=1)  # (B, 1920)
    return descriptor, logits


class FedHARMClient:
    """FedHARM client supporting diverse CNNs with local + shared alignment training."""

    def __init__(
        self,
        client_id: int,
        profile: ClientModelProfile,
        private_dataset: Dataset,
        batch_size: int = 32,
        lr: float = 0.001,
        alpha: float = 0.5,
        device: torch.device = torch.device("cpu"),
    ):
        self.client_id = client_id
        self.profile = profile
        self.model = profile.model.to(device)
        self.private_loader = DataLoader(private_dataset, batch_size=batch_size, shuffle=True)
        self.lr = lr
        self.alpha = alpha
        self.device = device

    def local_train_private(self, epochs: int = 1) -> float:
        """Fully supervised local training on private dataset D_i (Alg. 1 lines 3-5)."""
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        total_loss, batches = 0.0, 0
        for _ in range(epochs):
            for x, y in self.private_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x), y)
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                batches += 1
        return total_loss / max(1, batches)

    def extract_shared_descriptors(self, x_shared: torch.Tensor, y_shared: torch.Tensor) -> torch.Tensor:
        """Extract 1920-D gradient-based image descriptors on shared subset C."""
        self.model.eval()
        desc, _ = extract_grad_topk_descriptor(self.model, x_shared.to(self.device), y_shared.to(self.device))
        return desc.detach()

    def align_on_shared(
        self, x_shared: torch.Tensor, y_shared: torch.Tensor, global_descriptors: torch.Tensor
    ) -> float:
        """Dual-loss alignment on shared subset: alpha*L_CE + (1-alpha)*L_COS (Alg. 1 line 22)."""
        self.model.train()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        opt.zero_grad()
        desc, logits = extract_grad_topk_descriptor(self.model, x_shared.to(self.device), y_shared.to(self.device))
        l_ce = F.cross_entropy(logits, y_shared.to(self.device))
        l_cos = 1.0 - F.cosine_similarity(desc, global_descriptors.to(self.device).detach(), dim=1).mean()
        loss = self.alpha * l_ce + (1.0 - self.alpha) * l_cos
        loss.backward()
        opt.step()
        return float(loss.item())


class FedHARMServer:
    """Central server averaging 1920-D gradient-selected descriptors across clients (Alg. 1 lines 13-16)."""

    def aggregate_descriptors(self, client_descriptors: List[torch.Tensor]) -> torch.Tensor:
        """Validate uniform descriptor shapes and compute their sample-unweighted mean."""
        if not client_descriptors:
            raise ValueError("Empty descriptor list.")
        expected = client_descriptors[0].shape
        for i, d in enumerate(client_descriptors):
            if d.shape != expected:
                raise ValueError(f"Client {i} descriptor shape {tuple(d.shape)} != {tuple(expected)}.")
        return torch.stack(client_descriptors, dim=0).mean(dim=0)
