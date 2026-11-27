"""Backward-compatible facade delegating to the modular simulation package."""

from simulation.client import FedAvgClient as PrototypeClient
from simulation.experiment_runner import main
from simulation.server import FedAvgServer as PrototypeServer
from simulation.simulator import (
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
