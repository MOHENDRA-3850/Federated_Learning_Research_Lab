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

    def _forward_blocks_and_logits_impl(
        self, x: torch.Tensor, *, need_logits: bool
    ) -> Tuple[List[torch.Tensor], torch.Tensor | None]:
        """Trace intermediate blocks and optionally class logits in a single connected pass."""
        if hasattr(self.model, "forward_blocks_and_logits"):
            blocks, logits = self.model.forward_blocks_and_logits(x)
            return blocks, (logits if need_logits else None)

        if hasattr(self.model, "forward_blocks"):
            blocks = self.model.forward_blocks(x)
            if not need_logits:
                return blocks, None
            if hasattr(self.model, "pool") and hasattr(self.model, "classifier"):
                h = torch.flatten(self.model.pool(blocks[-1]), 1)
                return blocks, self.model.classifier(h)
            raise RuntimeError(
                f"Model '{self.model.__class__.__name__}' defines forward_blocks() but lacks "
                "pool/classifier for connected logit computation."
            )

        blocks: List[torch.Tensor] = []
        h = x
        if hasattr(self.model, "features"):
            for layer in self.model.features:
                h = layer(h)
                if isinstance(layer, (nn.ReLU, nn.Sequential)):
                    blocks.append(h)
            if blocks:
                if not need_logits:
                    return blocks, None
                if not hasattr(self.model, "classifier"):
                    raise RuntimeError(
                        f"Model '{self.model.__class__.__name__}' defines features() but lacks "
                        "classifier for connected logit computation."
                    )
                feat = self.model.projector(h) if hasattr(self.model, "projector") else torch.flatten(h, 1)
                return blocks, self.model.classifier(feat)

        feat, logits = self.extract_features(x)
        blocks = [feat.unsqueeze(-1).unsqueeze(-1)]
        return blocks, (logits if need_logits else None)

    def extract_blocks(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return intermediate block feature maps if supported, else pooled stages."""
        blocks, _ = self._forward_blocks_and_logits_impl(x, need_logits=False)
        return blocks

    def extract_blocks_and_logits(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Return (blocks, logits) computed on ONE connected forward computation graph."""
        blocks, logits = self._forward_blocks_and_logits_impl(x, need_logits=True)
        assert logits is not None
        return blocks, logits
