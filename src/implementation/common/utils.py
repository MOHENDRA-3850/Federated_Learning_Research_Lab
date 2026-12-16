"""Shared utilities for reproducibility, device selection, and checkpointing."""

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch


def set_seed(seed: int = 42, single_thread: bool = True, deterministic_algorithms: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for exact reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if single_thread:
        torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True, warn_only=True)


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states for exact resume."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def make_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded PyTorch Generator for deterministic DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA device if requested and available, otherwise fall back to CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    """Save model/training state dictionary to disk, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)


def load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    """Load a saved checkpoint safely using weights_only=True."""
    return torch.load(path, map_location=device, weights_only=True)


def save_json(data: Dict[str, Any], path: str) -> None:
    """Save experiment metrics or config to a formatted JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def count_model_bytes(model: torch.nn.Module) -> int:
    """Compute total state_dict memory footprint in bytes (parameters + buffers)."""
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


class ManagedOptimizer:
    """Persist an optimizer across local steps while rebuilding safely if model parameters change."""

    def __init__(self, factory: Callable[[List[torch.nn.Parameter]], torch.optim.Optimizer]) -> None:
        self._factory = factory
        self._optimizer: torch.optim.Optimizer | None = None
        self._param_ids: Tuple[int, ...] = ()

    def get(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """Return the active optimizer bound to ``model``, rebuilding if parameter objects changed."""
        params = list(model.parameters())
        param_ids = tuple(id(p) for p in params)
        if self._optimizer is None or param_ids != self._param_ids:
            self._optimizer = self._factory(params)
            self._param_ids = param_ids
        return self._optimizer

    def reset(self) -> None:
        """Clear accumulated optimizer state (e.g., after external global weight replacement)."""
        self._optimizer = None
        self._param_ids = ()
