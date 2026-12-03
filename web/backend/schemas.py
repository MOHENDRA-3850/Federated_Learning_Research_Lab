"""Pydantic schemas and strict configuration validation for FL_Research_Lab."""

from typing import Literal, Optional
from pydantic import BaseModel, Field

from web.backend.config import DEFAULT_SAMPLES_PER_CLIENT, MAX_CLIENTS, MAX_ROUNDS


class SimulationRequest(BaseModel):
    """Validated payload for triggering a federated simulation job."""

    experiment_name: Optional[str] = Field(default=None, max_length=80)
    algorithm: Literal["FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA"] = "FedAvg"
    num_clients: int = Field(default=4, ge=2, le=MAX_CLIENTS)
    rounds: int = Field(default=5, ge=1, le=MAX_ROUNDS)
    local_epochs: int = Field(default=2, ge=1, le=10)
    batch_size: int = Field(default=32, ge=8, le=256)
    lr: float = Field(default=0.01, gt=0.0, le=1.0)
    optimizer: Literal["SGD", "Adam"] = "SGD"
    partition: Literal["dirichlet", "iid", "quantity_skew"] = "dirichlet"
    dirichlet_alpha: float = Field(default=0.5, gt=0.0, le=10.0)
    quantity_beta: float = Field(default=0.5, gt=0.0, le=10.0)
    use_domain_shift: bool = False
    model_name: Literal["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini", "HeterogeneousMix"] = "SimpleCNN"
    dataset: Literal["SyntheticDomainDataset"] = "SyntheticDomainDataset"
    samples_per_client: int = Field(default=DEFAULT_SAMPLES_PER_CLIENT, ge=20, le=1000)
    seed: int = Field(default=42, ge=0, le=999999)
    instrument: bool = True


class DeleteExperimentRequest(BaseModel):
    """Explicit confirmation schema guarding experiment deletion."""

    confirm: bool = Field(default=False, description="Explicit confirmation required to delete an experiment.")
