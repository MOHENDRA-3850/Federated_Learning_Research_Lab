"""Unified feature and multi-block extraction interface across heterogeneous backbones."""

from typing import List, Tuple

import torch
import torch.nn as nn


class FeatureExtractorWrapper:
    """Extracts latent embeddings, class logits, and intermediate block maps."""

    def __init__(self, model: nn.Module):
        self.model = model

    def extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (feature_vector [B, D], logits [B, C])."""
        return self.model.forward_features(x)

    def extract_blocks(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return intermediate block feature maps if supported, else pooled stages."""
        if hasattr(self.model, "forward_blocks"):
            return self.model.forward_blocks(x)
        # Fallback for SimpleCNN / MobileNetMini: extract Conv2d/Sequential outputs
        blocks: List[torch.Tensor] = []
        h = x
        if hasattr(self.model, "features"):
            for layer in self.model.features:
                h = layer(h)
                if isinstance(layer, (nn.ReLU, nn.Sequential)):
                    blocks.append(h)
        if not blocks:
            feat, _ = self.extract_features(x)
            blocks.append(feat.unsqueeze(-1).unsqueeze(-1))
        return blocks
