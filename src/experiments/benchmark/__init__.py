"""Fair multi-method Federated Learning benchmark and Non-IID suite."""

from src.experiments.benchmark.runner import (
    METHOD_COMPATIBILITY,
    compute_dataset_fingerprint,
    get_git_commit_hash,
    run_benchmark_suite,
    run_non_iid_suite,
)

__all__ = [
    "METHOD_COMPATIBILITY",
    "compute_dataset_fingerprint",
    "get_git_commit_hash",
    "run_benchmark_suite",
    "run_non_iid_suite",
]
