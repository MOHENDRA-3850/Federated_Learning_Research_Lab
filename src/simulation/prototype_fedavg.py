"""Backward-compatible facade delegating to the modular simulation package."""

from src.simulation.client import FedAvgClient as PrototypeClient
from src.simulation.experiment_runner import main
from src.simulation.server import FedAvgServer as PrototypeServer
from src.simulation.simulator import (
    compute_scientific_matrices,
    extract_client_representations,
    linear_cka,
    run_simulation as run_prototype_simulation,
)

__all__ = [
    "PrototypeClient",
    "PrototypeServer",
    "compute_scientific_matrices",
    "extract_client_representations",
    "linear_cka",
    "run_prototype_simulation",
    "main",
]

if __name__ == "__main__":
    main()
