"""Offline-first Real-2D Federated Learning & Cross-Domain Experiment Pipeline."""

from src.experiments.real_2d.config import (
    DEFAULT_METHOD_LR,
    METHOD_SUPERVISION_GROUP,
    Real2DExperimentConfig,
    SUPPORTED_PARTITIONS,
    SUPPORTED_PROXY_NORMALIZATION_POLICIES,
    SUPPORTED_REAL_2D_DATASETS,
    SUPPORTED_REAL_2D_METHODS,
    get_real_2d_confirmatory_templates,
)
from src.experiments.real_2d.metrics import (
    aggregate_real_2d_seed_results,
    compute_a_intra_and_a_inter,
    evaluate_cross_domain_matrix,
)
from src.experiments.real_2d.runner import (
    run_real_2d_experiment,
    run_real_2d_multi_seed,
)

__all__ = [
    "DEFAULT_METHOD_LR",
    "METHOD_SUPERVISION_GROUP",
    "Real2DExperimentConfig",
    "SUPPORTED_PARTITIONS",
    "SUPPORTED_REAL_2D_DATASETS",
    "SUPPORTED_REAL_2D_METHODS",
    "aggregate_real_2d_seed_results",
    "compute_a_intra_and_a_inter",
    "evaluate_cross_domain_matrix",
    "get_real_2d_confirmatory_templates",
    "run_real_2d_experiment",
    "run_real_2d_multi_seed",
]
