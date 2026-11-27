"""MAPSeg (CVPR 2024): 3D Encoder, MAE Decoder, DeepLab3D GLC Decoder, Losses, and Fed-MAPSeg."""

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from simulation.aggregation import fedavg_aggregate


def apply_3d_patch_mask(
    vol: torch.Tensor, patch_size: int = 8, mask_ratio: float = 0.70
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Randomly mask non-overlapping 3D sub-patches (Sec. 3.2).

    Args:
        vol: Tensor of shape (B, C, D, H, W)
    Returns:
        masked_vol: Tensor of shape (B, C, D, H, W)
        mask: Binary tensor (B, 1, D, H, W) where 1 = masked out, 0 = visible
    """
    b, _, d, h, w = vol.shape
    pd, ph, pw = max(1, d // patch_size), max(1, h // patch_size), max(1, w // patch_size)
    num_patches = pd * ph * pw
    num_mask = max(1, int(round(num_patches * mask_ratio)))

    patch_mask = torch.zeros((b, num_patches), device=vol.device)
    for i in range(b):
        perm = torch.randperm(num_patches, device=vol.device)[:num_mask]
        patch_mask[i, perm] = 1.0

    patch_mask_3d = patch_mask.view(b, 1, pd, ph, pw)
    voxel_mask = F.interpolate(patch_mask_3d, size=(d, h, w), mode="nearest")
    masked_vol = vol * (1.0 - voxel_mask)
    return masked_vol, voxel_mask


class _ResBlock3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_c)
        self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_c)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm3d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class Encoder3D(nn.Module):
    """3D-ResNet-like volumetric encoder g (Sec. 3.7)."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage1 = _ResBlock3D(base_channels, base_channels, stride=2)
        self.stage2 = _ResBlock3D(base_channels, base_channels * 2, stride=2)
        self.out_channels = base_channels * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage2(self.stage1(self.stem(x)))


class MAEDecoder3D(nn.Module):
    """3D MAE reconstruction decoder predicting masked voxels."""

    def __init__(self, latent_channels: int = 32, out_channels: int = 1):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose3d(latent_channels, latent_channels // 2, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(latent_channels // 2, out_channels, 2, stride=2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.up(z)


class SegmentationDecoder3D(nn.Module):
    """DeepLabV3-inspired 3D segmentation decoder accepting [chi_loc || chi_glo] (Sec. 3.4, 3.7)."""

    def __init__(self, latent_channels: int = 32, num_classes: int = 3):
        super().__init__()
        in_c = latent_channels * 2  # concatenation of local & global latent maps
        self.aspp1 = nn.Conv3d(in_c, latent_channels, 1, bias=False)
        self.aspp2 = nn.Conv3d(in_c, latent_channels, 3, padding=2, dilation=2, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv3d(latent_channels * 2, latent_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(latent_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(latent_channels, num_classes, 1),
        )

    def forward(self, fused_latent: torch.Tensor, target_size: Tuple[int, int, int]) -> torch.Tensor:
        a1 = F.relu(self.aspp1(fused_latent), inplace=True)
        a2 = F.relu(self.aspp2(fused_latent), inplace=True)
        out = self.fuse(torch.cat([a1, a2], dim=1))
        return F.interpolate(out, size=target_size, mode="trilinear", align_corners=False)


class MAPSegModel(nn.Module):
    """Complete 3D MAPSeg model f = h o g with MAE pretraining and GLC fusion."""

    def __init__(self, in_channels: int = 1, base_channels: int = 16, num_classes: int = 3):
        super().__init__()
        self.encoder = Encoder3D(in_channels=in_channels, base_channels=base_channels)
        self.mae_decoder = MAEDecoder3D(latent_channels=self.encoder.out_channels, out_channels=in_channels)
        self.seg_decoder = SegmentationDecoder3D(latent_channels=self.encoder.out_channels, num_classes=num_classes)
        self.num_classes = num_classes

    def forward_mae(self, x_masked: torch.Tensor) -> torch.Tensor:
        return self.mae_decoder(self.encoder(x_masked))

    def forward_glc(
        self, x_local: torch.Tensor, x_global: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """3D Global-Local Collaboration (Sec. 3.4): f(x) = h(chi_loc || chi_glo)."""
        chi_loc = self.encoder(x_local)
        if x_global is None:
            chi_glo = chi_loc
        else:
            g_global = self.encoder(x_global)
            # Crop center region matching local FOV and upsample to chi_loc spatial size
            d, h, w = g_global.shape[2:]
            cd, ch, cw = max(1, d // 2), max(1, h // 2), max(1, w // 2)
            sd, sh, sw = (d - cd) // 2, (h - ch) // 2, (w - cw) // 2
            cropped = g_global[:, :, sd : sd + cd, sh : sh + ch, sw : sw + cw]
            chi_glo = F.interpolate(cropped, size=chi_loc.shape[2:], mode="trilinear", align_corners=False)

        logits = self.seg_decoder(torch.cat([chi_loc, chi_glo], dim=1), target_size=x_local.shape[2:])
        return logits, chi_loc, chi_glo

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_glc(x, x)
        return logits


def hybrid_ce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """MAPSeg hybrid Cross-Entropy + Soft Dice Loss (Eq. 1)."""
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = torch.sum(probs * one_hot, dims)
    denom = torch.sum(probs + one_hot, dims)
    dice_loss = -torch.mean((2.0 * inter + eps) / (denom + eps))
    return ce + dice_loss


def glc_cosine_loss(chi_loc: torch.Tensor, chi_glo: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """GLC latent cosine similarity regularization (Eq. 4)."""
    v_loc = chi_loc.flatten(1)
    v_glo = chi_glo.flatten(1)
    denom = torch.clamp(torch.maximum(v_loc.norm(dim=1), v_glo.norm(dim=1)), min=eps)
    cos = torch.sum(v_loc * v_glo, dim=1) / denom
    return torch.mean(1.0 - cos)


def dice_score_3d(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, eps: float = 1e-6) -> float:
    """Compute mean foreground+background 3D Dice score."""
    preds = logits.argmax(dim=1)
    dices = []
    for c in range(num_classes):
        p = (preds == c).float()
        t = (targets == c).float()
        inter = torch.sum(p * t)
        dices.append(float(((2.0 * inter + eps) / (p.sum() + t.sum() + eps)).item()))
    return float(np.mean(dices))


@torch.no_grad()
def update_ema_teacher(teacher: nn.Module, student: nn.Module, alpha: float = 0.999) -> None:
    """EMA teacher update theta_{t+1} <- alpha * theta_t + (1 - alpha) * phi_t (Eq. 3)."""
    for t_p, s_p in zip(teacher.parameters(), student.parameters()):
        t_p.data.mul_(alpha).add_(s_p.data, alpha=1.0 - alpha)


class SyntheticVolumetricSegDataset(Dataset):
    """Lightweight 3D volumetric segmentation dataset (C, D, H, W) for unit tests only."""

    def __init__(self, num_samples: int = 8, volume_size: int = 32, num_classes: int = 3, seed: int = 42):
        rng = np.random.default_rng(seed)
        vols = rng.normal(0.0, 0.2, size=(num_samples, 1, volume_size, volume_size, volume_size)).astype(np.float32)
        masks = np.zeros((num_samples, volume_size, volume_size, volume_size), dtype=np.int64)

        coords = np.ogrid[:volume_size, :volume_size, :volume_size]
        c = volume_size // 2
        r1 = (coords[0] - c) ** 2 + (coords[1] - c) ** 2 + (coords[2] - c) ** 2 <= (volume_size // 4) ** 2
        r2 = (coords[0] - c) ** 2 + (coords[1] - c) ** 2 + (coords[2] - c) ** 2 <= (volume_size // 7) ** 2
        for i in range(num_samples):
            masks[i, r1] = 1
            masks[i, r2] = 2
            vols[i, 0, r1] += 1.0
            vols[i, 0, r2] += 1.2

        self.vols = torch.from_numpy(vols)
        self.masks = torch.from_numpy(masks)

    def __len__(self) -> int:
        return len(self.vols)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.vols[idx], self.masks[idx]


class FedMAPSegClient:
    """Federated UDA client optimizing unlabeled target 3D scans via MPL + GLC (Sec. 3.5, Eq. 10)."""

    def __init__(self, client_id: int, model: MAPSegModel, lr: float = 1e-3, device: torch.device = torch.device("cpu")):
        self.client_id = client_id
        self.student = model.to(device)
        self.teacher = copy.deepcopy(model).to(device).eval()
        self.lr = lr
        self.device = device

    def load_global_teacher(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.teacher.load_state_dict(copy.deepcopy(state_dict))
        self.student.load_state_dict(copy.deepcopy(state_dict))

    def target_adapt_step(self, x_target: torch.Tensor, beta: float = 0.5, delta: float = 0.025) -> Dict[str, object]:
        self.student.train()
        self.teacher.eval()
        x_target = x_target.to(self.device)
        with torch.no_grad():
            pseudo = self.teacher(x_target).argmax(dim=1)
        x_masked, _ = apply_3d_patch_mask(x_target, patch_size=8, mask_ratio=0.70)

        opt = torch.optim.Adam(self.student.parameters(), lr=self.lr)
        opt.zero_grad()
        logits_m, chi_loc, chi_glo = self.student.forward_glc(x_masked, x_target)
        l_u = beta * hybrid_ce_dice_loss(logits_m, pseudo) + delta * glc_cosine_loss(chi_loc, chi_glo)
        l_u.backward()
        opt.step()
        update_ema_teacher(self.teacher, self.student, alpha=0.99)
        return {"loss": float(l_u.item()), "num_samples": x_target.shape[0], "state_dict": copy.deepcopy(self.teacher.state_dict())}


class FedMAPSegServer:
    """Federated UDA server aggregating client EMA teacher weights via FedAvg (Sec. 3.5)."""

    def __init__(self, model: MAPSegModel, device: torch.device = torch.device("cpu")):
        self.model = model.to(device)

    def aggregate_teachers(self, payloads: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        agg = fedavg_aggregate(payloads)
        self.model.load_state_dict(agg)
        return agg
