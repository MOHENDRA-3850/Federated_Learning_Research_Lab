"""MAPSeg (CVPR 2024): 3D Encoder, MAE Decoder, DeepLab3D GLC Decoder, Losses, and Fed-MAPSeg."""

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.implementation.common.utils import ManagedOptimizer
from src.simulation.aggregation import fedavg_aggregate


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
        """Reconstruct masked 3D patches via encoder and MAE decoder."""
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
    """GLC latent cosine similarity regularization: 1 - cos(v_loc, v_glo) in [0, 2] (Eq. 4)."""
    v_loc = chi_loc.flatten(1)
    v_glo = chi_glo.flatten(1)
    cos = F.cosine_similarity(v_loc, v_glo, dim=1, eps=eps)
    return torch.mean(1.0 - cos)


def masked_mae_loss(
    prediction: torch.Tensor, target: torch.Tensor, voxel_mask: torch.Tensor
) -> torch.Tensor:
    """Masked 3D MAE reconstruction MSE computed exclusively over masked voxels (Sec. 3.2).

    Mask polarity convention (matching ``apply_3d_patch_mask``):
        - ``1`` = masked-out voxel (included in MSE reconstruction loss)
        - ``0`` = visible voxel (excluded from loss and gradient)

    Args:
        prediction: Reconstructed volume tensor of shape ``(B, C, D, H, W)``.
        target: Ground-truth volume tensor of shape ``(B, C, D, H, W)``.
        voxel_mask: Binary mask tensor of shape ``(B, 1, D, H, W)`` or ``(B, C, D, H, W)``.
    """
    if prediction.ndim != 5 or target.ndim != 5 or voxel_mask.ndim != 5:
        raise ValueError(
            f"masked_mae_loss requires 5D (B, C, D, H, W) tensors; got "
            f"prediction={tuple(prediction.shape)}, target={tuple(target.shape)}, mask={tuple(voxel_mask.shape)}."
        )
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction shape {tuple(prediction.shape)} != target shape {tuple(target.shape)}."
        )
    b, c, d, h, w = prediction.shape
    if voxel_mask.shape[0] != b or voxel_mask.shape[2:] != (d, h, w) or voxel_mask.shape[1] not in (1, c):
        raise ValueError(
            f"Invalid voxel_mask shape {tuple(voxel_mask.shape)} for prediction shape {tuple(prediction.shape)}; "
            f"expected ({b}, 1|{c}, {d}, {h}, {w})."
        )
    if not torch.isfinite(voxel_mask).all():
        raise ValueError("voxel_mask contains non-finite values.")
    if not torch.all((voxel_mask == 0) | (voxel_mask == 1)):
        raise ValueError("voxel_mask must be strictly binary with values in {0, 1} (1 = masked, 0 = visible).")

    expanded_mask = voxel_mask.expand_as(prediction) if voxel_mask.shape[1] == 1 and c != 1 else voxel_mask
    mask_bool = expanded_mask == 1
    if int(mask_bool.sum().item()) == 0:
        raise ValueError("masked_mae_loss requires at least one masked voxel (mask == 1), got an empty mask.")

    return F.mse_loss(prediction[mask_bool], target[mask_bool], reduction="mean")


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


def _surface_voxels(mask_3d: np.ndarray) -> np.ndarray:
    """Extract surface coordinates of a 3D binary mask via 6-neighbor erosion."""
    if not np.any(mask_3d):
        return np.empty((0, 3), dtype=np.float64)
    padded = np.pad(mask_3d, 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1, 1:-1]
        & padded[:-2, 1:-1, 1:-1] & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1] & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2] & padded[1:-1, 1:-1, 2:]
    )
    surface = mask_3d & (~interior)
    return np.argwhere(surface).astype(np.float64)


def evaluate_segmentation_3d(
    logits: torch.Tensor, targets: torch.Tensor, num_classes: int, eps: float = 1e-6
) -> Dict[str, object]:
    """Compute Dice, per-class Dice, IoU, HD95, and ASSD on 3D volumetric predictions."""
    preds = logits.argmax(dim=1).detach().cpu().numpy()
    targs = targets.detach().cpu().numpy()

    per_class_dice: List[float] = []
    per_class_iou: List[float] = []
    for c in range(num_classes):
        p = (preds == c)
        t = (targs == c)
        inter = float(np.sum(p & t))
        p_sum = float(np.sum(p))
        t_sum = float(np.sum(t))
        union = float(np.sum(p | t))
        per_class_dice.append(round((2.0 * inter + eps) / (p_sum + t_sum + eps), 6))
        per_class_iou.append(round((inter + eps) / (union + eps), 6))

    # Surface metrics (HD95, ASSD) over foreground (class > 0) across batch
    hd95_vals: List[float] = []
    assd_vals: List[float] = []
    for b in range(preds.shape[0]):
        s_p = _surface_voxels(preds[b] > 0)
        s_t = _surface_voxels(targs[b] > 0)
        if len(s_p) > 0 and len(s_t) > 0:
            # Chunked Euclidean distance for memory safety on 3D surfaces
            min_pt = np.empty(len(s_p), dtype=np.float64)
            for i in range(0, len(s_p), 256):
                d_blk = np.sqrt(np.sum((s_p[i : i + 256, None, :] - s_t[None, :, :]) ** 2, axis=-1))
                min_pt[i : i + 256] = d_blk.min(axis=1)
            min_tp = np.empty(len(s_t), dtype=np.float64)
            for j in range(0, len(s_t), 256):
                d_blk = np.sqrt(np.sum((s_t[j : j + 256, None, :] - s_p[None, :, :]) ** 2, axis=-1))
                min_tp[j : j + 256] = d_blk.min(axis=1)
            both = np.concatenate([min_pt, min_tp])
            hd95_vals.append(float(np.percentile(both, 95)))
            assd_vals.append(float((min_pt.mean() + min_tp.mean()) / 2.0))

    return {
        "dice_mean": round(float(np.mean(per_class_dice)), 6),
        "iou_mean": round(float(np.mean(per_class_iou)), 6),
        "per_class_dice": per_class_dice,
        "hd95": round(float(np.mean(hd95_vals)), 6) if hd95_vals else None,
        "assd": round(float(np.mean(assd_vals)), 6) if assd_vals else None,
    }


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
        self._optimizer_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Active Adam optimizer bound to current student parameters."""
        return self._optimizer_mgr.get(self.student)

    def reset_optimizer(self) -> None:
        """Clear local student Adam state (called automatically when global weights overwrite local weights)."""
        self._optimizer_mgr.reset()

    def replace_student_model(self, model: MAPSegModel) -> None:
        """Replace student model safely and rebuild optimizer without stale parameter references."""
        self.student = model.to(self.device)
        self._optimizer_mgr.reset()

    def load_global_teacher(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Synchronize both student and EMA teacher weights from global state and clear stale Adam moments."""
        self.teacher.load_state_dict(copy.deepcopy(state_dict))
        self.student.load_state_dict(copy.deepcopy(state_dict))
        self.reset_optimizer()

    def target_adapt_step(self, x_target: torch.Tensor, beta: float = 0.5, delta: float = 0.025) -> Dict[str, object]:
        """Run one unsupervised target adaptation step via MPL + GLC and update EMA teacher."""
        self.student.train()
        self.teacher.eval()
        x_target = x_target.to(self.device)
        with torch.no_grad():
            pseudo = self.teacher(x_target).argmax(dim=1)
        x_masked, _ = apply_3d_patch_mask(x_target, patch_size=8, mask_ratio=0.70)

        opt = self.optimizer
        opt.zero_grad()
        logits_m, chi_loc, chi_glo = self.student.forward_glc(x_masked, x_target)
        l_u = beta * hybrid_ce_dice_loss(logits_m, pseudo) + delta * glc_cosine_loss(chi_loc, chi_glo)
        l_u.backward()
        opt.step()
        update_ema_teacher(self.teacher, self.student, alpha=0.99)
        return {"loss": float(l_u.item()), "num_samples": x_target.shape[0], "state_dict": copy.deepcopy(self.teacher.state_dict())}


class FedMAPSegServer:
    """Federated UDA server: source-domain supervision + aggregating client EMA teachers (Sec. 3.5)."""

    def __init__(self, model: MAPSegModel, device: torch.device = torch.device("cpu"), lr: float = 1e-3):
        self.model = model.to(device)
        self.lr = lr
        self.device = device
        self._optimizer_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Active server Adam optimizer bound to current global model parameters."""
        return self._optimizer_mgr.get(self.model)

    def reset_optimizer(self) -> None:
        """Clear server Adam state (called automatically when aggregated client teachers overwrite model)."""
        self._optimizer_mgr.reset()

    def source_train_step(self, x_source: torch.Tensor, y_source: torch.Tensor, lr: float | None = None) -> float:
        """Supervised source-domain training on the server (never accesses client target data)."""
        if lr is not None and lr != self.lr:
            self.lr = float(lr)
            self._optimizer_mgr.reset()
        self.model.train()
        x_source, y_source = x_source.to(self.device), y_source.to(self.device)
        opt = self.optimizer
        opt.zero_grad()
        logits, chi_loc, chi_glo = self.model.forward_glc(x_source, x_source)
        loss = hybrid_ce_dice_loss(logits, y_source) + 0.025 * glc_cosine_loss(chi_loc, chi_glo)
        loss.backward()
        opt.step()
        return float(loss.item())

    def aggregate_teachers(self, payloads: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        """Aggregate client EMA teacher parameters via weighted FedAvg and reset server warmup optimizer."""
        agg = fedavg_aggregate(payloads)
        self.model.load_state_dict(agg)
        self.reset_optimizer()
        return agg
