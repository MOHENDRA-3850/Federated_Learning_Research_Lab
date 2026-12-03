"""Modular Federated Learning server with partial participation and checkpointing."""

from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.implementation.common.utils import count_model_bytes, load_checkpoint, save_checkpoint
from src.simulation.aggregation import fedavg_aggregate
from src.simulation.base import BaseClient, BaseServer


class FedAvgServer(BaseServer):
    """Central FL server managing client sampling, FedAvg aggregation, and checkpoints."""

    def __init__(self, global_model: nn.Module, device: torch.device):
        self.global_model = global_model.to(device)
        self.device = device

    def select_clients(
        self,
        clients: Sequence[BaseClient],
        participation_rate: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> List[BaseClient]:
        """Sample a fraction of clients deterministically without replacement."""
        if not (0.0 < participation_rate <= 1.0):
            raise ValueError(f"participation_rate must be in (0, 1], got {participation_rate}")
        k = max(1, int(round(len(clients) * participation_rate)))
        if k >= len(clients):
            return list(clients)
        generator = rng or np.random.default_rng(42)
        chosen_idx = sorted(generator.choice(len(clients), size=k, replace=False).tolist())
        return [clients[i] for i in chosen_idx]

    def aggregate(self, client_payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate non-failed client weights via FedAvg and update global model."""
        valid = [p for p in client_payloads if not p.get("failed", False)]
        if not valid:
            raise RuntimeError("All participating clients failed in this round; cannot aggregate.")

        global_dict = fedavg_aggregate(valid)
        self.global_model.load_state_dict(global_dict)
        return {
            "state_dict": global_dict,
            "participating_clients": len(valid),
            "failed_clients": len(client_payloads) - len(valid),
            "bytes_broadcast": count_model_bytes(self.global_model) * len(client_payloads),
        }

    def save_state(self, path: str, round_idx: int, metadata: Dict[str, Any]) -> None:
        """Persist global model state_dict and metadata to a checkpoint file."""
        save_checkpoint(
            {
                "round": round_idx,
                "model_state_dict": self.global_model.state_dict(),
                **metadata,
            },
            path,
        )

    def restore_state(self, path: str) -> Dict[str, Any]:
        """Restore global model weights from a saved checkpoint file."""
        ckpt = load_checkpoint(path, device=self.device)
        self.global_model.load_state_dict(ckpt["model_state_dict"])
        return ckpt
