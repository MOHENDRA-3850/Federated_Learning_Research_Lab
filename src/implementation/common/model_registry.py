"""Architecture registry for genuine model-heterogeneous Federated Learning."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.implementation.common.models import build_model
from src.implementation.common.utils import count_model_bytes


@dataclass
class ClientModelProfile:
    """Complete metadata & module handles for a federated client's architecture."""

    model_name: str
    model: nn.Module
    feature_dim: int
    num_params: int
    trainable_params: int
    macs: int
    memory_mb: float
    checkpoint_path: Optional[str] = None

    @property
    def classifier_head(self) -> nn.Module:
        """Return the client model's final classification head module."""
        return self.model.classifier


def estimate_macs(model: nn.Module, input_shape: Tuple[int, ...] = (1, 3, 32, 32)) -> int:
    """Estimate analytical MACs (Multiply-Accumulate operations) via forward hooks."""
    total_macs = 0
    hooks = []

    def hook_fn(mod: nn.Module, inp: Any, out: Any) -> None:
        nonlocal total_macs
        if isinstance(mod, nn.Conv2d) and isinstance(out, torch.Tensor):
            _, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            c_in_per_group = mod.in_channels // mod.groups
            total_macs += c_out * h_out * w_out * c_in_per_group * k_h * k_w
        elif isinstance(mod, nn.Linear) and isinstance(out, torch.Tensor):
            total_macs += mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*input_shape))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return int(total_macs)


def create_client_profile(
    model_name: str,
    in_channels: int = 3,
    num_classes: int = 10,
    feat_dim: Optional[int] = None,
    checkpoint_path: Optional[str] = None,
) -> ClientModelProfile:
    """Instantiate a model and compute its real parameter, MAC, and memory profile."""
    model = build_model(model_name, in_channels=in_channels, num_classes=num_classes, feat_dim=feat_dim)
    with torch.no_grad():
        feat, _ = model.forward_features(torch.zeros(1, in_channels, 32, 32))
    actual_feat_dim = int(feat.shape[1])
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs = estimate_macs(model, (1, in_channels, 32, 32))
    memory_mb = round(count_model_bytes(model) / (1024 * 1024), 4)
    return ClientModelProfile(
        model_name=model_name,
        model=model,
        feature_dim=actual_feat_dim,
        num_params=num_params,
        trainable_params=trainable_params,
        macs=macs,
        memory_mb=memory_mb,
        checkpoint_path=checkpoint_path,
    )


def check_homogeneous_compatibility(profiles: List[ClientModelProfile]) -> None:
    """Raise ValueError if heterogeneous models are passed to a parameter-averaging method."""
    if not profiles:
        return
    ref_sd = profiles[0].model.state_dict()
    ref_keys = set(ref_sd.keys())
    for idx, prof in enumerate(profiles[1:], start=1):
        sd = prof.model.state_dict()
        if set(sd.keys()) != ref_keys:
            raise ValueError(
                f"Heterogeneous model incompatibility: client 0 ({profiles[0].model_name}) "
                f"vs client {idx} ({prof.model_name}). Standard FedAvg cannot average different architectures."
            )
        for k in ref_keys:
            if sd[k].shape != ref_sd[k].shape:
                raise ValueError(
                    f"Parameter shape mismatch for '{k}': {ref_sd[k].shape} vs {sd[k].shape}"
                )
