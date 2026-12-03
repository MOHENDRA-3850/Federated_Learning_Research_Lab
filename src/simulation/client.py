"""Modular Federated Learning client implementation."""

import copy
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.implementation.common.utils import count_model_bytes, make_generator
from src.simulation.base import BaseClient
from src.simulation.evaluation import evaluate_classifier


class FedAvgClient(BaseClient):
    """FedAvg client performing local supervised training with deterministic DataLoader."""

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_dataset: Dataset,
        batch_size: int = 32,
        lr: float = 0.01,
        optimizer_name: str = "SGD",
        num_classes: int = 10,
        seed: int = 42,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(client_id)
        if len(train_dataset) == 0:
            raise ValueError(f"Client {client_id} received an empty training dataset.")
        self.model = model.to(device)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=make_generator(seed + client_id),
        )
        self.num_samples = len(train_dataset)
        self.lr = lr
        self.optimizer_name = optimizer_name
        self.num_classes = num_classes
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def set_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load global model weights into the local client model."""
        self.model.load_state_dict(copy.deepcopy(state_dict))

    def local_train(self, local_epochs: int = 2, simulate_failure: bool = False) -> Dict[str, Any]:
        """Execute E local epochs on private data and return updated weights + telemetry."""
        import time as _time
        if simulate_failure:
            return {
                "client_id": self.client_id,
                "failed": True,
                "num_samples": self.num_samples,
                "bytes_sent": 0,
                "compute_time_sec": 0.0,
            }

        t0 = _time.perf_counter()
        self.model.train()
        if self.optimizer_name.lower() == "adam":
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        else:
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9)
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        total_batches = 0

        for _ in range(local_epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                loss = self.criterion(logits, y)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss detected on client {self.client_id}: {loss.item()}")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                total_correct += int((logits.argmax(dim=1) == y).sum().item())
                total_seen += len(y)
                total_batches += 1

        del optimizer
        avg_loss = total_loss / max(1, total_batches)
        train_acc = total_correct / max(1, total_seen)
        return {
            "client_id": self.client_id,
            "failed": False,
            "num_samples": self.num_samples,
            "state_dict": copy.deepcopy(self.model.state_dict()),
            "train_loss": avg_loss,
            "train_accuracy": train_acc,
            "bytes_sent": count_model_bytes(self.model),
            "compute_time_sec": round(_time.perf_counter() - t0, 6),
        }

    def evaluate(self, loader: DataLoader) -> Dict[str, Any]:
        """Evaluate the client's local model on the provided DataLoader."""
        return evaluate_classifier(self.model, loader, self.device, num_classes=self.num_classes)
