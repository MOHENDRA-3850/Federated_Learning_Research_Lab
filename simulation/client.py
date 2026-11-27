"""Modular Federated Learning client implementation."""

import copy
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from implementation.common.utils import count_model_bytes, make_generator
from simulation.base import BaseClient
from simulation.evaluation import evaluate_classifier


class FedAvgClient(BaseClient):
    """FedAvg client performing local supervised training with deterministic DataLoader."""

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_dataset: Dataset,
        batch_size: int = 32,
        lr: float = 0.01,
        num_classes: int = 10,
        seed: int = 42,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(client_id)
        self.model = model.to(device)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=make_generator(seed + client_id),
        )
        self.num_samples = len(train_dataset)
        self.lr = lr
        self.num_classes = num_classes
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def set_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(copy.deepcopy(state_dict))

    def local_train(self, local_epochs: int = 2, simulate_failure: bool = False) -> Dict[str, Any]:
        if simulate_failure:
            return {
                "client_id": self.client_id,
                "failed": True,
                "num_samples": self.num_samples,
                "bytes_sent": 0,
            }

        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9)
        total_loss = 0.0
        total_batches = 0

        for _ in range(local_epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(x)
                loss = self.criterion(logits, y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        return {
            "client_id": self.client_id,
            "failed": False,
            "num_samples": self.num_samples,
            "state_dict": copy.deepcopy(self.model.state_dict()),
            "train_loss": avg_loss,
            "bytes_sent": count_model_bytes(self.model),
        }

    def evaluate(self, loader: DataLoader) -> Dict[str, Any]:
        return evaluate_classifier(self.model, loader, self.device, num_classes=self.num_classes)
