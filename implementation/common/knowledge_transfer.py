"""Cross-client knowledge transfer payload validators for heterogeneous FL."""

from typing import List

import torch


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


def validate_qr_payload(r_matrices: List[torch.Tensor], proj_dim: int) -> None:
    """Verify all FedFoA R matrices are square (proj_dim, proj_dim) upper-triangular."""
    if not r_matrices:
        raise ValueError("Empty QR R-matrix payload list.")
    for i, r in enumerate(r_matrices):
        if r.shape != (proj_dim, proj_dim):
            raise ValueError(f"Client {i} R matrix shape {tuple(r.shape)} != ({proj_dim}, {proj_dim}).")
