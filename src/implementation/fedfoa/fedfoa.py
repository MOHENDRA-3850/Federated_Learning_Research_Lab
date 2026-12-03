"""FedFoA (IEEE TNNLS 2025): QR factorization, trace-based selection, and SVD calibration."""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.implementation.common.knowledge_transfer import validate_qr_payload
from src.implementation.common.model_registry import ClientModelProfile


def qr_factorize_features(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Factorize batch feature matrix Z (m x n, m >= n) into orthogonal Q and upper-triangular R (Eq. 4)."""
    if z.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix (m, n), got {tuple(z.shape)}")
    if z.shape[0] < z.shape[1]:
        raise ValueError(f"FedFoA QR requires batch_size >= proj_dim (got {z.shape[0]} < {z.shape[1]}).")
    q, r = torch.linalg.qr(z, mode="reduced")
    return q, r


def optimal_orthogonal_basis_svd(z: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Lemma 1 (Eqs. 5, 7-10): Q* = argmin_{Q^T Q = I} ||Z - Q R_hat||_2 = V U^T.

    Given Z (m x n) and R_hat (n x n), compute SVD(R_hat @ Z^T) = U Sigma V^T,
    returning Q* = V @ U^T of shape (m, n) satisfying (Q*)^T Q* = I_n.
    """
    target_mat = r_hat.detach() @ z.T  # (n, m)
    u, _, vh = torch.linalg.svd(target_mat, full_matrices=False)  # u: (n,n), vh: (n,m)
    v = vh.T  # (m, n)
    q_star = v @ u.T  # (m, n)
    return q_star


def feature_calibration_loss(z: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """Feature calibration regularization l_A(Z, R_hat) = ||Z - Q* R_hat||_2 (Eq. 6)."""
    q_star = optimal_orthogonal_basis_svd(z, r_hat).detach()
    return torch.linalg.matrix_norm(z - q_star @ r_hat.detach(), ord="fro")


def nt_xent_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """Symmetric two-view contrastive SSL loss l_C (Eq. 3)."""
    z1_n = F.normalize(z1, dim=1)
    z2_n = F.normalize(z2, dim=1)
    b = z1_n.shape[0]
    reps = torch.cat([z1_n, z2_n], dim=0)  # (2b, n)
    sim = (reps @ reps.T) / tau
    mask = torch.eye(2 * b, dtype=torch.bool, device=z1.device)
    sim = sim.masked_fill(mask, -1e9)
    labels = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z1.device)
    return F.cross_entropy(sim, labels)


class FedFoAClient:
    """Public-data-free, label-free heterogeneous FedSSL client using QR/SVD correlation transfer."""

    def __init__(
        self,
        client_id: int,
        profile: ClientModelProfile,
        unlabeled_dataset: Dataset,
        batch_size: int = 64,
        lr: float = 0.032,
        lam: float = 0.01,
        tau: float = 0.2,
        device: torch.device = torch.device("cpu"),
    ):
        self.client_id = client_id
        self.profile = profile
        self.model = profile.model.to(device)
        self.loader = DataLoader(unlabeled_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        self.lr = lr
        self.lam = lam
        self.tau = tau
        self.device = device

    @staticmethod
    def _augment(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v1 = x + 0.08 * torch.randn_like(x)
        v2 = torch.flip(x, dims=[-1]) + 0.08 * torch.randn_like(x)
        return v1, v2

    def local_ssl_epoch(
        self, server_r_pool: List[torch.Tensor] | None = None, warmup: bool = False
    ) -> Dict[str, object]:
        """Run one FedSSL epoch (Alg. 1) and return round-averaged upper-triangular R_bar."""
        self.model.train()
        opt = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9)
        r_accum: torch.Tensor | None = None
        batches = 0
        total_loss = 0.0
        total_lc = 0.0
        total_la = 0.0
        eligible_downloaded = 0

        for x, _ in self.loader:
            x = x.to(self.device)
            v1, v2 = self._augment(x)
            opt.zero_grad()
            z1, _ = self.model.forward_features(v1)
            z2, _ = self.model.forward_features(v2)
            l_c = nt_xent_contrastive_loss(z1, z2, tau=self.tau)

            _, r_cur = qr_factorize_features(z1.detach())
            r_accum = r_cur if r_accum is None else (r_accum + r_cur)

            l_a = torch.tensor(0.0, device=self.device)
            loss = l_c
            if not warmup and server_r_pool:
                my_trace = torch.trace(r_cur.abs())
                better = [r for r in server_r_pool if torch.trace(r.abs()) > my_trace]
                if better:
                    eligible_downloaded = max(eligible_downloaded, len(better))
                    r_hat = torch.stack(better, dim=0).mean(dim=0).to(self.device)
                    l_a = feature_calibration_loss(z1, r_hat)
                    loss = l_c + self.lam * l_a

            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            total_lc += float(l_c.item())
            total_la += float(l_a.item())
            batches += 1

        r_bar = (r_accum / max(1, batches)).detach() if r_accum is not None else torch.zeros(self.profile.feature_dim, self.profile.feature_dim)
        r_bytes = int(r_bar.numel() * r_bar.element_size())
        return {
            "train_loss": total_loss / max(1, batches),
            "l_c": total_lc / max(1, batches),
            "l_a": total_la / max(1, batches),
            "r_bar": r_bar,
            "bytes_uploaded": r_bytes,
            "bytes_downloaded": r_bytes * eligible_downloaded,
        }


class FedFoAServer:
    """Anonymous R-matrix pool sorted by trace Tr(|R|) (Sec. III-D & III-E)."""

    def __init__(self, proj_dim: int):
        self.proj_dim = proj_dim
        self.pool: List[torch.Tensor] = []

    def update_pool(self, r_matrices: List[torch.Tensor]) -> List[torch.Tensor]:
        """Validate client upper-triangular R matrices and sort descending by Tr(|R|)."""
        validate_qr_payload(r_matrices, proj_dim=self.proj_dim)
        self.pool = sorted(r_matrices, key=lambda r: float(torch.trace(r.abs()).item()), reverse=True)
        return self.pool
