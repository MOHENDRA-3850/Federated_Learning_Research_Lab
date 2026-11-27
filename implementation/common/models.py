"""Lightweight heterogeneous CNN architectures for FL simulation."""

from typing import Tuple

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Compact 2-block CNN returning both latent features and class logits."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, feat_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, feat_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.projector(self.features(x))
        logits = self.classifier(h)
        return h, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features(x)
        return logits


class _BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class ResNetMini(nn.Module):
    """4-block residual network for heterogeneous FL experiments."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, feat_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.block1 = _BasicBlock(16, 16, stride=1)
        self.block2 = _BasicBlock(16, 32, stride=2)
        self.block3 = _BasicBlock(32, 64, stride=2)
        self.block4 = _BasicBlock(64, feat_dim, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward_blocks(self, x: torch.Tensor):
        """Return intermediate block feature maps (useful for FedHARM)."""
        x0 = self.stem(x)
        b1 = self.block1(x0)
        b2 = self.block2(b1)
        b3 = self.block3(b2)
        b4 = self.block4(b3)
        return [b1, b2, b3, b4]

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        blocks = self.forward_blocks(x)
        h = torch.flatten(self.pool(blocks[-1]), 1)
        logits = self.classifier(h)
        return h, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features(x)
        return logits


class MobileNetMini(nn.Module):
    """Depthwise-separable lightweight CNN for heterogeneous edge clients."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, feat_dim: int = 128):
        super().__init__()

        def dw_block(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
                nn.BatchNorm2d(c_in),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            dw_block(16, 32, stride=2),
            dw_block(32, 64, stride=2),
            dw_block(64, feat_dim, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.flatten(self.features(x), 1)
        logits = self.classifier(h)
        return h, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features(x)
        return logits


class EfficientNetMini(nn.Module):
    """Lightweight MBConv/SE-inspired architecture with distinct feature dimension (default 96)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, feat_dim: int = 96):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.block1 = self._mbconv(24, 24, expand=2, stride=1)
        self.block2 = self._mbconv(24, 48, expand=2, stride=2)
        self.block3 = self._mbconv(48, 72, expand=2, stride=2)
        self.block4 = self._mbconv(72, feat_dim, expand=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _mbconv(in_c: int, out_c: int, expand: int, stride: int) -> nn.Module:
        mid = in_c * expand
        return nn.Sequential(
            nn.Conv2d(in_c, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward_blocks(self, x: torch.Tensor):
        x0 = self.stem(x)
        b1 = self.block1(x0)
        b2 = self.block2(b1)
        b3 = self.block3(b2)
        b4 = self.block4(b3)
        return [b1, b2, b3, b4]

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        blocks = self.forward_blocks(x)
        h = torch.flatten(self.pool(blocks[-1]), 1)
        logits = self.classifier(h)
        return h, logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_features(x)
        return logits


def build_model(
    name: str,
    in_channels: int = 3,
    num_classes: int = 10,
    feat_dim: int | None = None,
) -> nn.Module:
    """Factory for supported heterogeneous client architectures."""
    defaults = {
        "SimpleCNN": (SimpleCNN, 128),
        "ResNetMini": (ResNetMini, 256),
        "MobileNetMini": (MobileNetMini, 64),
        "EfficientNetMini": (EfficientNetMini, 96),
    }
    if name not in defaults:
        raise ValueError(f"Unknown model '{name}'. Available: {list(defaults.keys())}")
    cls, default_dim = defaults[name]
    return cls(in_channels=in_channels, num_classes=num_classes, feat_dim=feat_dim or default_dim)
