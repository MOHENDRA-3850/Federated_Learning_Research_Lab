"""FCCL+ losses, client, and server (IEEE TPAMI 2024): FCCM + FISL + FNTD."""

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.implementation.common.knowledge_transfer import validate_logits_payload
from src.implementation.common.model_registry import ClientModelProfile
from src.implementation.common.utils import ManagedOptimizer


def fccm_cross_correlation(z_i: torch.Tensor, z_bar: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean-subtracted batch-normalized cross-correlation matrix M_i (Eq. 1)."""
    if z_i.ndim != 2 or z_i.shape != z_bar.shape:
        raise ValueError(f"Expected matching 2D (B, C) logits, got {tuple(z_i.shape)} and {tuple(z_bar.shape)}.")
    zi_c = z_i - z_i.mean(dim=0, keepdim=True)
    zb_c = z_bar - z_bar.mean(dim=0, keepdim=True)
    zi_n = zi_c / (torch.norm(zi_c, p=2, dim=0, keepdim=True) + eps)
    zb_n = zb_c / (torch.norm(zb_c, p=2, dim=0, keepdim=True) + eps)
    return zi_n.T @ zb_n


def fccm_loss(m_i: torch.Tensor, lam: float = 0.0051) -> torch.Tensor:
    """FCCM objective (Eq. 2)."""
    c = m_i.shape[0]
    diag = torch.diagonal(m_i)
    off_mask = ~torch.eye(c, dtype=torch.bool, device=m_i.device)
    return torch.sum((1.0 - diag) ** 2) + lam * torch.sum((1.0 + m_i[off_mask]) ** 2)


def compute_instance_similarity(h_i: torch.Tensor, mu: float = 0.02, eps: float = 1e-8) -> torch.Tensor:
    """Compute pairwise instance similarity S_i with diagonal removed (Eqs. 3-4).

    Returns shape (B, B-1) containing off-diagonal cosine similarities scaled by 1/mu.
    """
    b = h_i.shape[0]
    if b < 2:
        raise ValueError("FISL requires batch size >= 2 to remove self-similarity diagonal.")
    h_norm = h_i / (torch.norm(h_i, p=2, dim=1, keepdim=True) + eps)
    sim_full = (h_norm @ h_norm.T) / mu
    off_mask = ~torch.eye(b, dtype=torch.bool, device=h_i.device)
    return sim_full[off_mask].view(b, b - 1)


def fisl_loss(s_i: torch.Tensor, s_bar: torch.Tensor) -> torch.Tensor:
    """Federated Instance Similarity Learning KL loss (Eq. 5)."""
    log_p_i = F.log_softmax(s_i, dim=1)
    p_bar = F.softmax(s_bar.detach(), dim=1)
    return F.kl_div(log_p_i, p_bar, reduction="batchmean")


def fntd_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    targets: torch.Tensor,
    tau: float = 3.0,
) -> torch.Tensor:
    """Federated Non-Target Distillation loss (Eq. 13): drops ground-truth class t to avoid gradient conflict."""
    b, c = z_student.shape
    p_t = F.softmax(z_teacher.detach() / tau, dim=1)
    p_s = F.softmax(z_student / tau, dim=1).clamp_min(1e-8)

    non_target_mask = torch.ones((b, c), dtype=torch.bool, device=z_student.device)
    non_target_mask.scatter_(1, targets.view(-1, 1), False)

    # Sum over non-target classes u != t: sum_{u != t} p_T^u * log(p_T^u / p_S^u)
    p_t_nt = p_t[non_target_mask].view(b, c - 1).clamp_min(1e-8)
    p_s_nt = p_s[non_target_mask].view(b, c - 1)
    kl_nt = torch.sum(p_t_nt * (torch.log(p_t_nt) - torch.log(p_s_nt)), dim=1)
    return kl_nt.mean()


class FCCLPlusClient:
    """FCCL+ client with joint logits+feature collaboration and non-target local distillation."""

    def __init__(
        self,
        client_id: int,
        profile: ClientModelProfile,
        train_dataset: Dataset,
        batch_size: int = 32,
        lr: float = 0.001,
        lam: float = 0.0051,
        mu: float = 0.02,
        omega: float = 3.0,
        tau: float = 3.0,
        device: torch.device = torch.device("cpu"),
    ):
        self.client_id = client_id
        self.profile = profile
        self.model = profile.model.to(device)
        self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        self.lr = lr
        self.lam = lam
        self.mu = mu
        self.omega = omega
        self.tau = tau
        self.device = device
        self.prev_teacher: nn.Module = copy.deepcopy(self.model).eval()
        for p in self.prev_teacher.parameters():
            p.requires_grad_(False)
        self._collab_opt_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))
        self._local_opt_mgr = ManagedOptimizer(lambda params: torch.optim.Adam(params, lr=self.lr))

    @property
    def collab_optimizer(self) -> torch.optim.Optimizer:
        """Persistent Adam optimizer for public FCCM + FISL collaborative alignment."""
        return self._collab_opt_mgr.get(self.model)

    @property
    def local_optimizer(self) -> torch.optim.Optimizer:
        """Persistent Adam optimizer for private CE + FNTD updates."""
        return self._local_opt_mgr.get(self.model)

    def reset_optimizers(self) -> None:
        """Clear accumulated Adam moments across FCCL+ stages."""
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

    @torch.no_grad()
    def compute_public_signals(self, x_pub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract detached public-batch logits and normalized similarity matrix."""
        self.model.eval()
        h_i, z_i = self.model.forward_features(x_pub.to(self.device))
        s_i = compute_instance_similarity(h_i, mu=self.mu)
        return z_i.detach(), s_i.detach()

    def collaborative_step(
        self, x_pub: torch.Tensor, z_bar: torch.Tensor, s_bar: torch.Tensor
    ) -> Dict[str, float]:
        """Optimize joint FCCM + FISL collaborative alignment loss on public probe data."""
        self.model.train()
        opt = self.collab_optimizer
        opt.zero_grad()
        h_i, z_i = self.model.forward_features(x_pub.to(self.device))
        m_i = fccm_cross_correlation(z_i, z_bar.to(self.device))
        l_fccm = fccm_loss(m_i, lam=self.lam)
        s_i = compute_instance_similarity(h_i, mu=self.mu)
        l_fisl = fisl_loss(s_i, s_bar.to(self.device))
        l_colla = l_fccm + self.omega * l_fisl
        l_colla.backward()
        opt.step()
        return {"l_colla": float(l_colla.item()), "l_fccm": float(l_fccm.item()), "l_fisl": float(l_fisl.item())}

    def local_fntd_step(self, epochs: int = 1) -> float:
        """Optimize L_local = L_CE + L_FNTD(T: theta^{e-1}) (Eq. 14)."""
        self.model.train()
        opt = self.local_optimizer
        total_loss, batches = 0.0, 0
        for _ in range(epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                opt.zero_grad()
                z_s = self.model(x)
                with torch.no_grad():
                    z_t = self.prev_teacher(x)
                l_ce = F.cross_entropy(z_s, y)
                l_fntd = fntd_loss(z_s, z_t, y, tau=self.tau)
                loss = l_ce + l_fntd
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                batches += 1

        self.prev_teacher = copy.deepcopy(self.model).eval()
        for p in self.prev_teacher.parameters():
            p.requires_grad_(False)
        return total_loss / max(1, batches)


class FCCLPlusServer:
    """Server computing average logits Z_bar and average similarity matrix S_bar."""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def aggregate_signals(
        self, client_logits: List[torch.Tensor], client_sims: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Validate and average client logits and instance-similarity matrices."""
        validate_logits_payload(client_logits, expected_classes=self.num_classes)
        b = client_sims[0].shape[0]
        for s in client_sims:
            if s.shape != (b, b - 1):
                raise ValueError(f"Expected similarity shape ({b}, {b-1}), got {tuple(s.shape)}")
        return torch.stack(client_logits, dim=0).mean(dim=0), torch.stack(client_sims, dim=0).mean(dim=0)
