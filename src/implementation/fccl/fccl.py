"""FCCL losses, client, server, and heterogeneous domain-shift training loop (CVPR 2022)."""

import copy
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.implementation.common.knowledge_transfer import validate_logits_payload
from src.implementation.common.model_registry import ClientModelProfile
from src.implementation.common.utils import ManagedOptimizer


def cross_correlation_matrix(z_i: torch.Tensor, z_bar: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute C x C cross-correlation matrix M_i between Z_i and Z_bar along batch dim (Eq. 1)."""
    if z_i.ndim != 2 or z_i.shape != z_bar.shape:
        raise ValueError(f"Expected matching 2D (B, C) logits, got {tuple(z_i.shape)} and {tuple(z_bar.shape)}.")
    z_i_norm = z_i / (torch.norm(z_i, p=2, dim=0, keepdim=True) + eps)
    z_bar_norm = z_bar / (torch.norm(z_bar, p=2, dim=0, keepdim=True) + eps)
    return z_i_norm.T @ z_bar_norm


def fccl_collaborative_loss(
    m_i: torch.Tensor, lambda_col: float = 0.0051
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FCCL collaborative loss (Eq. 2): push diagonal -> +1, off-diagonal -> -1."""
    c = m_i.shape[0]
    diag = torch.diagonal(m_i)
    diag_loss = torch.sum((1.0 - diag) ** 2)
    off_mask = ~torch.eye(c, dtype=torch.bool, device=m_i.device)
    off_diag_loss = torch.sum((1.0 + m_i[off_mask]) ** 2)
    total = diag_loss + lambda_col * off_diag_loss
    return total, diag_loss, off_diag_loss


def fccl_dual_distillation_loss(
    z_cur: torch.Tensor,
    z_prev: torch.Tensor,
    z_pretrained: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Inter-domain (Eq. 4) and Intra-domain (Eq. 5) KL distillation losses."""
    log_p_cur = F.log_softmax(z_cur, dim=1)
    p_prev = F.softmax(z_prev.detach(), dim=1)
    p_star = F.softmax(z_pretrained.detach(), dim=1)
    l_inter = F.kl_div(log_p_cur, p_prev, reduction="batchmean")
    l_intra = F.kl_div(log_p_cur, p_star, reduction="batchmean")
    return l_inter, l_intra


class FCCLClient:
    """FCCL client holding a heterogeneous private model and pretrained intra-domain teacher."""

    def __init__(
        self,
        client_id: int,
        profile: ClientModelProfile,
        train_dataset: Dataset,
        batch_size: int = 32,
        lr: float = 0.001,
        lambda_col: float = 0.0051,
        lambda_loc: float = 1.0,
        device: torch.device = torch.device("cpu"),
    ):
        self.client_id = client_id
        self.profile = profile
        self.model = profile.model.to(device)
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.lr = lr
        self.lambda_col = lambda_col
        self.lambda_loc = lambda_loc
        self.device = device
        self.pretrained_teacher: nn.Module | None = None
        self.prev_teacher: nn.Module | None = None
        self._pretrain_opt_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))
        self._collab_opt_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))
        self._local_opt_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))

    @property
    def pretrain_optimizer(self) -> torch.optim.Optimizer:
        """Active Adam optimizer for supervised intra-domain teacher pretraining."""
        return self._pretrain_opt_mgr.get(self.model)

    @property
    def collab_optimizer(self) -> torch.optim.Optimizer:
        """Persistent Adam optimizer for public cross-correlation collaboration steps."""
        return self._collab_opt_mgr.get(self.model)

    @property
    def local_optimizer(self) -> torch.optim.Optimizer:
        """Persistent Adam optimizer for private continual learning steps."""
        return self._local_opt_mgr.get(self.model)

    def reset_optimizers(self) -> None:
        """Clear accumulated Adam moments across all FCCL training stages."""
        self._pretrain_opt_mgr.reset()
        self._collab_opt_mgr.reset()
        self._local_opt_mgr.reset()

    def replace_model(self, model_or_profile: ClientModelProfile | nn.Module) -> None:
        """Swap local model/profile and reset optimizers so no stale parameter references remain."""
        if isinstance(model_or_profile, ClientModelProfile):
            self.profile = model_or_profile
            self.model = model_or_profile.model.to(self.device)
        else:
            self.model = model_or_profile.to(self.device)
        self.reset_optimizers()

    def pretrain_intra_teacher(self, epochs: int = 2) -> float:
        """Pretrain initial local model theta_i* on private data (Sec. 3.2 & 4)."""
        self.model.train()
        opt = self.pretrain_optimizer
        last_loss = 0.0
        for _ in range(epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                loss = F.cross_entropy(self.model(x), y)
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
        self.pretrained_teacher = copy.deepcopy(self.model).eval()
        self.prev_teacher = copy.deepcopy(self.model).eval()
        for p in self.pretrained_teacher.parameters():
            p.requires_grad_(False)
        for p in self.prev_teacher.parameters():
            p.requires_grad_(False)
        return last_loss

    @torch.no_grad()
    def compute_public_logits(self, x_pub: torch.Tensor) -> torch.Tensor:
        """Compute detached logits on the shared unlabeled public batch."""
        self.model.eval()
        return self.model(x_pub.to(self.device)).detach()

    def collaborative_step(self, x_pub: torch.Tensor, z_bar: torch.Tensor) -> Dict[str, float]:
        """Optimize L_Col on unlabeled public data (Alg. 1, lines 8-12)."""
        self.model.train()
        opt = self.collab_optimizer
        opt.zero_grad()
        z_i = self.model(x_pub.to(self.device))
        m_i = cross_correlation_matrix(z_i, z_bar.to(self.device).detach())
        l_col, l_diag, l_off = fccl_collaborative_loss(m_i, lambda_col=self.lambda_col)
        l_col.backward()
        opt.step()
        return {"l_col": float(l_col.item()), "l_diag": float(l_diag.item()), "l_off": float(l_off.item())}

    def local_continual_step(self, epochs: int = 1) -> float:
        """Federated Continual Learning with L_CE + lambda_Loc * (L_Inter + L_Intra) (Alg. 1, lines 13-22)."""
        if self.pretrained_teacher is None or self.prev_teacher is None:
            raise RuntimeError("Call pretrain_intra_teacher() before local_continual_step().")
        self.model.train()
        opt = self.local_optimizer
        total_loss = 0.0
        batches = 0
        for _ in range(epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                z_cur = self.model(x)
                l_ce = F.cross_entropy(z_cur, y)
                with torch.no_grad():
                    z_prev = self.prev_teacher(x)
                    z_star = self.pretrained_teacher(x)
                l_inter, l_intra = fccl_dual_distillation_loss(z_cur, z_prev, z_star)
                l_loc = l_ce + self.lambda_loc * (l_inter + l_intra)
                l_loc.backward()
                opt.step()
                total_loss += float(l_loc.item())
                batches += 1
        # Update prev_teacher to theta_i^t at end of round
        self.prev_teacher = copy.deepcopy(self.model).eval()
        for p in self.prev_teacher.parameters():
            p.requires_grad_(False)
        return total_loss / max(1, batches)

    @torch.no_grad()
    def evaluate_domain(self, loader: DataLoader) -> float:
        """Evaluate classification accuracy on a held-out domain DataLoader."""
        self.model.eval()
        correct, total = 0, 0
        for x, y in loader:
            preds = self.model(x.to(self.device)).argmax(dim=1).cpu()
            correct += int((preds == y).sum().item())
            total += len(y)
        return correct / max(1, total)


class FCCLServer:
    """Server computing mean logits Z_bar across heterogeneous participants (O(K))."""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def aggregate_logits(self, client_logits: List[torch.Tensor]) -> torch.Tensor:
        """Validate and average heterogeneous clients' public-batch logits."""
        validate_logits_payload(client_logits, expected_classes=self.num_classes)
        return torch.stack(client_logits, dim=0).mean(dim=0)
