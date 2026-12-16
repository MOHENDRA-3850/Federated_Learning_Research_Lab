"""Fair multi-method Federated Learning benchmark and Non-IID suite."""

from src.experiments.benchmark.centralized_sanity import run_centralized_synthetic_sanity
from src.experiments.benchmark.runner import (
    COMPARISON_GROUPS,
    METHOD_COMPATIBILITY,
    compute_dataset_fingerprint,
    get_git_commit_hash,
    get_planned_longer_synthetic_config,
    run_benchmark_suite,
    run_non_iid_suite,
)

__all__ = [
    "COMPARISON_GROUPS",
    "METHOD_COMPATIBILITY",
    "compute_dataset_fingerprint",
    "get_git_commit_hash",
    "get_planned_longer_synthetic_config",
    "run_benchmark_suite",
    "run_centralized_synthetic_sanity",
    "run_non_iid_suite",
]
