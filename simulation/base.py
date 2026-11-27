"""Base abstractions for Federated Learning clients and servers."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseClient(ABC):
    """Abstract FL client interface."""

    def __init__(self, client_id: int):
        self.client_id = client_id

    @abstractmethod
    def local_train(self, **kwargs: Any) -> Dict[str, Any]:
        """Execute local training and return payload + local metrics."""

    @abstractmethod
    def evaluate(self, **kwargs: Any) -> Dict[str, float]:
        """Evaluate local model and return metric dictionary."""


class BaseServer(ABC):
    """Abstract FL server interface."""

    @abstractmethod
    def aggregate(self, client_payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate client payloads and return broadcast state."""
