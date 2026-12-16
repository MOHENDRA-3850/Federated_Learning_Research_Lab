"""Cross-client knowledge transfer payload validators for heterogeneous FL."""

from typing import List, Sequence, Tuple

import torch


def _qr_tolerances(dtype: torch.dtype, dim_factor: int, scale: float = 1.0) -> Tuple[float, float]:
    """Derive relative and absolute numerical tolerances directly from floating-point machine epsilon."""
    eps = float(torch.finfo(dtype).eps)
    rtol = 16.0 * eps * max(1, dim_factor)
    atol = 16.0 * eps * max(1, dim_factor) * max(1.0, scale)
    return rtol, atol


def validate_logits_payload(logits_list: List[torch.Tensor], expected_classes: int) -> None:
    """Verify all heterogeneous clients output compatible (N_public, C) logit tensors."""
    if not logits_list:
        raise ValueError("Empty logits payload list.")
    n_samples = logits_list[0].shape[0]
    for i, z in enumerate(logits_list):
        if z.ndim != 2 or z.shape != (n_samples, expected_classes):
            raise ValueError(
                f"Client {i} logits shape {tuple(z.shape)} != expected ({n_samples}, {expected_classes})."
            )


def validate_similarity_payload(sim_list: List[torch.Tensor], batch_size: int) -> None:
    """Verify all clients output compatible (B-1, B-1) or (B, B) similarity matrices."""
    if not sim_list:
        raise ValueError("Empty similarity payload list.")
    expected_shape = (batch_size, batch_size)
    for i, s in enumerate(sim_list):
        if s.shape != expected_shape:
            raise ValueError(f"Client {i} similarity shape {tuple(s.shape)} != {expected_shape}.")


def validate_qr_payload(
    r_matrices: Sequence[torch.Tensor],
    proj_dim: int,
    q_matrices: Sequence[torch.Tensor] | None = None,
    z_matrices: Sequence[torch.Tensor] | None = None,
) -> None:
    """Verify FedFoA QR payloads: shape, finiteness, upper-triangularity of R, and optional Q/Z invariants.

    Tolerances scale monotonically with ``torch.finfo(dtype).eps``, matrix dimensions, and matrix scale
    so valid full-rank and rank-deficient QR decompositions pass while malformed or dense payloads fail.
    Rank-deficient ``R`` matrices (with zero trailing diagonal entries) are explicitly permitted because
    reduced Householder QR and SVD Procrustes calibration remain mathematically valid for rank < proj_dim.
    """
    if proj_dim <= 0:
        raise ValueError(f"proj_dim must be > 0, got {proj_dim}.")
    if not r_matrices:
        raise ValueError("Empty QR R-matrix payload list.")
    if z_matrices is not None and q_matrices is None:
        raise ValueError("q_matrices must be provided whenever z_matrices reconstruction is validated.")
    if q_matrices is not None and len(q_matrices) != len(r_matrices):
        raise ValueError(
            f"Mismatched Q and R payload counts: len(q_matrices)={len(q_matrices)} != len(r_matrices)={len(r_matrices)}."
        )
    if z_matrices is not None and len(z_matrices) != len(r_matrices):
        raise ValueError(
            f"Mismatched Z and R payload counts: len(z_matrices)={len(z_matrices)} != len(r_matrices)={len(r_matrices)}."
        )

    for i, r in enumerate(r_matrices):
        if r.ndim != 2 or r.shape != (proj_dim, proj_dim):
            raise ValueError(f"Client {i} R matrix shape {tuple(r.shape)} != ({proj_dim}, {proj_dim}).")
        if not r.is_floating_point():
            raise ValueError(f"Client {i} R matrix must have a floating-point dtype, got {r.dtype}.")
        if not torch.isfinite(r).all():
            raise ValueError(f"Client {i} R matrix contains NaN or Inf values.")

        r_scale = float(r.abs().max().item()) if r.numel() > 0 else 1.0
        _, lower_atol = _qr_tolerances(r.dtype, proj_dim, scale=r_scale)
        lower_sub = torch.tril(r, diagonal=-1)
        max_lower = float(lower_sub.abs().max().item()) if proj_dim > 1 else 0.0
        if max_lower > lower_atol:
            raise ValueError(
                f"Client {i} R matrix is not upper-triangular: max|tril(R, -1)|={max_lower:.3e} > tol={lower_atol:.3e}."
            )

        if q_matrices is not None:
            q = q_matrices[i]
            if q.ndim != 2 or q.shape[1] != proj_dim or q.shape[0] < proj_dim:
                raise ValueError(
                    f"Client {i} Q matrix shape {tuple(q.shape)} invalid for proj_dim={proj_dim} (requires m >= n)."
                )
            if not q.is_floating_point():
                raise ValueError(f"Client {i} Q matrix must have a floating-point dtype, got {q.dtype}.")
            if not torch.isfinite(q).all():
                raise ValueError(f"Client {i} Q matrix contains NaN or Inf values.")

            m = q.shape[0]
            q_scale = float(q.abs().max().item()) if q.numel() > 0 else 1.0
            q_rtol, q_atol = _qr_tolerances(q.dtype, max(m, proj_dim), scale=max(1.0, q_scale ** 2))
            ident = torch.eye(proj_dim, dtype=q.dtype, device=q.device)
            if not torch.allclose(q.T @ q, ident, rtol=q_rtol, atol=q_atol):
                ortho_err = float((q.T @ q - ident).abs().max().item())
                raise ValueError(
                    f"Client {i} Q matrix failed orthogonality (max|Q^T Q - I|={ortho_err:.3e} > atol={q_atol:.3e})."
                )

            if z_matrices is not None:
                z = z_matrices[i]
                if z.ndim != 2 or z.shape != q.shape:
                    raise ValueError(
                        f"Client {i} Z matrix shape {tuple(z.shape)} != Q shape {tuple(q.shape)}."
                    )
                if not z.is_floating_point():
                    raise ValueError(f"Client {i} Z matrix must have a floating-point dtype, got {z.dtype}.")
                if not torch.isfinite(z).all():
                    raise ValueError(f"Client {i} Z matrix contains NaN or Inf values.")

                z_scale = max(
                    1.0,
                    float(z.abs().max().item()) if z.numel() > 0 else 1.0,
                    q_scale * r_scale,
                )
                z_rtol, z_atol = _qr_tolerances(z.dtype, 2 * max(m, proj_dim), scale=z_scale)
                recon = q @ r.to(dtype=z.dtype, device=z.device)
                if not torch.allclose(z, recon, rtol=z_rtol, atol=z_atol):
                    recon_err = float((z - recon).abs().max().item())
                    raise ValueError(
                        f"Client {i} QR reconstruction failed (max|Z - Q R|={recon_err:.3e} > atol={z_atol:.3e})."
                    )
