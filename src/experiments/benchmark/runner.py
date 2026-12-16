"""Fair baseline comparison and controlled Non-IID benchmark runner (Parts A, C, D, E)."""

import hashlib
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.download import load_synthetic_four_way_splits
from src.datasets.partitioning import build_federated_partitions
from src.experiments.reliability.runner import summarize_metric_series
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, make_generator, save_json, set_seed
from src.implementation.fccl.fccl import FCCLClient, FCCLServer
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient, FCCLPlusServer
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier, evaluate_pooled_classifiers
from src.simulation.server import FedAvgServer

COMPARISON_GROUPS: Dict[str, str] = {
    "FedAvg": "group_a_homogeneous_supervised",
    "FCCL": "group_b_heterogeneous_unlabeled_proxy_kd",
    "FCCL+": "group_b_heterogeneous_unlabeled_proxy_kd",
    "FedHARM": "group_c_heterogeneous_labeled_shared_subset",
    "FedFoA": "group_d_heterogeneous_public_data_free_fedssl",
    "MAPSeg": "group_e_3d_volumetric_uda",
}

METHOD_COMPATIBILITY: Dict[str, Dict[str, Any]] = {
    "FedAvg": {"homogeneous_only": True, "supervision": "supervised", "modality": "2d_image", "comparison_group": COMPARISON_GROUPS["FedAvg"]},
    "FCCL": {"homogeneous_only": False, "supervision": "supervised+public_unlabeled", "modality": "2d_image", "comparison_group": COMPARISON_GROUPS["FCCL"]},
    "FCCL+": {"homogeneous_only": False, "supervision": "supervised+public_unlabeled", "modality": "2d_image", "comparison_group": COMPARISON_GROUPS["FCCL+"]},
    "FedHARM": {"homogeneous_only": False, "supervision": "supervised+shared_labeled", "modality": "2d_image", "comparison_group": COMPARISON_GROUPS["FedHARM"]},
    "FedFoA": {"homogeneous_only": False, "supervision": "self_supervised_linear_probe", "modality": "2d_image", "comparison_group": COMPARISON_GROUPS["FedFoA"]},
    "MAPSeg": {"homogeneous_only": True, "supervision": "3d_federated_uda", "modality": "3d_volumetric", "comparison_group": COMPARISON_GROUPS["MAPSeg"]},
}

DATA_ACCESS_ASSUMPTIONS: Dict[str, Dict[str, Any]] = {
    "FedAvg": {
        "proxy_protocol": "none_parameter_averaging",
        "proxy_labels_available": False,
        "assumption": "Clients train supervised on private partitions; server averages homogeneous weights; validation and test sets stay strictly read-only.",
    },
    "FCCL": {
        "proxy_protocol": "unlabeled_public_proxy",
        "proxy_labels_available": False,
        "assumption": "Clients align logits on an unlabeled public proxy batch strictly disjoint from private train, validation, and held-out test splits.",
    },
    "FCCL+": {
        "proxy_protocol": "unlabeled_public_proxy",
        "proxy_labels_available": False,
        "assumption": "Clients compute cross-correlation (FCCM) and instance similarity (FISL) on an unlabeled public proxy batch disjoint from val/test.",
    },
    "FedHARM": {
        "proxy_protocol": "labeled_shared_subset",
        "proxy_labels_available": True,
        "assumption": "Per Kastellos et al. (ECCV 2024 Sec. 3.1 & Alg. 1), all clients share a small labeled subset C carved from the pool disjoint from val and test.",
    },
    "FedFoA": {
        "proxy_protocol": "public_data_free",
        "proxy_labels_available": False,
        "assumption": "Public-data-free federated SSL exchanging upper-triangular R matrices only; evaluated downstream via linear probing on train_sub.",
    },
    "MAPSeg": {
        "proxy_protocol": "3d_unlabeled_target_uda",
        "proxy_labels_available": False,
        "assumption": "Source server trains on labeled 3D volumes; clients adapt on unlabeled 3D target volumes without target labels.",
    },
}

# Fingerprints of exploratory held-out test splits (num_test=80, test_seed_offset=1000) already inspected
# in Task 7/10 pilots. Confirmatory runs MUST NOT reuse these test splits.
CONFIRMATORY_TEST_SEED_OFFSET = 50000
EXPLORATORY_TEST_FINGERPRINTS: Dict[str, str] = {
    "90c7dadf1482": "Task 10 / rebaseline_proxy_v1 exploratory pilot (seed=42, num_test=80, offset=1000)",
    "955b393d3298": "rebaseline_proxy_v1 exploratory split (seed=123, num_test=80, offset=1000)",
    "bc77be48a67d": "rebaseline_proxy_v1 exploratory split (seed=456, num_test=80, offset=1000)",
    "5819de66cc95": "Historical offset=1000 synthetic test split (seed=789, num_test=80)",
    "b9b9a6327cd0": "Historical offset=1000 synthetic test split (seed=2024, num_test=80)",
}


def build_data_protocol_metadata(
    *,
    dataset_name: str,
    dataset_version: str,
    split_proportions: Dict[str, float],
    split_seed: int,
    partition_method: str,
    method: str,
    sample_counts: Dict[str, int],
    dataset_fingerprint: str,
    test_seed_offset: int = 1000,
    test_split_seed: int | None = None,
    test_dataset_fingerprint: str | None = None,
    evaluation_mode: str = "exploratory",
    test_evaluations_performed: int = 1,
    test_loader_passes: int | None = None,
    test_eval_events: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Build reproducible Part 6 data-protocol and assumption metadata for an experiment."""
    spec = DATA_ACCESS_ASSUMPTIONS[method]
    resolved_test_seed = test_split_seed if test_split_seed is not None else (split_seed + test_seed_offset)
    return {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "split_proportions": split_proportions,
        "split_seed": split_seed,
        "test_seed_offset": test_seed_offset,
        "test_split_seed": resolved_test_seed,
        "partition_method": partition_method,
        "public_proxy_protocol": spec["proxy_protocol"],
        "proxy_labels_available": spec["proxy_labels_available"],
        "sample_counts": sample_counts,
        "dataset_fingerprint": dataset_fingerprint,
        "test_dataset_fingerprint": test_dataset_fingerprint,
        "evaluation_mode": evaluation_mode,
        "test_evaluations_performed": test_evaluations_performed,
        "test_loader_passes": test_loader_passes,
        "test_eval_events": list(test_eval_events) if test_eval_events is not None else [],
        "data_access_assumptions": spec["assumption"],
    }


def get_git_commit_hash() -> str:
    """Return short Git commit hash or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def compute_dataset_fingerprint(dataset: Any, max_items: int = 32) -> str:
    """Compute deterministic SHA-256 fingerprint over sample tensors and labels."""
    h = hashlib.sha256()
    n = min(max_items, len(dataset))
    for i in range(n):
        x, y = dataset[i]
        h.update(x.detach().cpu().numpy().tobytes())
        y_arr = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y, dtype=np.int64)
        h.update(y_arr.tobytes())
    h.update(str(len(dataset)).encode("utf-8"))
    return h.hexdigest()[:12]


class _TrackedTestDataLoader:
    """Instrument held-out test DataLoader iterations and enforce protocol evaluation limits."""

    def __init__(self, loader: DataLoader, max_loader_passes: int, max_eval_events: int):
        self._loader = loader
        self.dataset = loader.dataset
        self.batch_size = loader.batch_size
        self.max_loader_passes = int(max_loader_passes)
        self.max_eval_events = int(max_eval_events)
        self._final_eval_unlocked = False
        self.loader_iterations = 0
        self.eval_events: List[str] = []

    def unlock_final_eval(self) -> None:
        if self.loader_iterations != 0:
            raise RuntimeError(
                f"Held-out test_loader had {self.loader_iterations} unexpected passes before final evaluation."
            )
        self._final_eval_unlocked = True

    def record_eval_event(self, event_name: str, expected_new_passes: int) -> None:
        if not self._final_eval_unlocked:
            raise RuntimeError(f"Attempted test evaluation '{event_name}' before final evaluation stage.")
        if len(self.eval_events) >= self.max_eval_events:
            raise RuntimeError(
                f"Held-out test evaluation count exceeded permitted maximum ({self.max_eval_events}): {self.eval_events}"
            )
        self.eval_events.append(event_name)
        if expected_new_passes < 1:
            raise RuntimeError(f"Expected >= 1 test_loader pass for '{event_name}', got {expected_new_passes}.")

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self):
        if not self._final_eval_unlocked:
            raise RuntimeError("Held-out test_loader accessed before final evaluation stage (possible leakage).")
        if self.loader_iterations >= self.max_loader_passes:
            raise RuntimeError(
                f"Held-out test_loader traversed {self.loader_iterations + 1} times, exceeding "
                f"protocol limit max_loader_passes={self.max_loader_passes}."
            )
        self.loader_iterations += 1
        return iter(self._loader)


def _compute_tensor_fingerprint(t: torch.Tensor) -> str:
    """Compute short deterministic SHA-256 fingerprint for a proxy batch tensor."""
    h = hashlib.sha256()
    h.update(t.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(tuple(t.shape)).encode("utf-8"))
    return h.hexdigest()[:12]


def _build_proxy_round_schedule(
    proxy_sub: Any,
    batch_size: int,
    rounds: int,
    seed: int,
) -> tuple[List[torch.Tensor], List[Dict[str, Any]], Dict[str, Any], int]:
    """Build deterministic cyclic mini-batch proxy schedule covering the separated pool across rounds."""
    n_proxy = len(proxy_sub)
    if n_proxy < 2:
        raise ValueError(f"Unlabeled proxy pool requires >= 2 samples, got {n_proxy}.")
    bs = max(2, min(batch_size, n_proxy))
    source_indices = [int(i) for i in proxy_sub.source_indices]
    if rounds <= 0:
        return (
            [],
            [],
            {
                "sampling_policy": "deterministic_cyclic_mini_batch",
                "pool_size": n_proxy,
                "per_round_batch_size": bs,
                "unique_samples_covered": 0,
                "coverage_fraction": 0.0,
            },
            0,
        )

    gen = torch.Generator().manual_seed(int(seed) + 700)
    perm = torch.randperm(n_proxy, generator=gen).tolist()
    batches: List[torch.Tensor] = []
    schedule: List[Dict[str, Any]] = []
    covered_positions: set[int] = set()
    for r_idx in range(rounds):
        rel_positions = [perm[(r_idx * bs + j) % n_proxy] for j in range(bs)]
        covered_positions.update(rel_positions)
        x_pub_r = torch.stack([proxy_sub[pos] for pos in rel_positions], dim=0)
        batches.append(x_pub_r)
        schedule.append(
            {
                "round": r_idx,
                "proxy_batch_size": bs,
                "source_indices": [source_indices[pos] for pos in rel_positions],
                "batch_fingerprint": _compute_tensor_fingerprint(x_pub_r),
            }
        )
    unique_proxy_bytes = sum(int(proxy_sub[pos].numel() * proxy_sub[pos].element_size()) for pos in sorted(covered_positions))
    coverage = {
        "sampling_policy": "deterministic_cyclic_mini_batch",
        "pool_size": n_proxy,
        "per_round_batch_size": bs,
        "unique_samples_covered": len(covered_positions),
        "coverage_fraction": round(len(covered_positions) / n_proxy, 6),
        "perm_seed": int(seed) + 700,
    }
    return batches, schedule, coverage, unique_proxy_bytes


def _eval_client_list(clients: List[Any], test_loader: DataLoader | _TrackedTestDataLoader, device: torch.device, num_classes: int = 10) -> Dict[str, Any]:
    return evaluate_pooled_classifiers([c.model for c in clients], test_loader, device, num_classes=num_classes)


class _LinearProbeClassifier(torch.nn.Module):
    """Frozen SSL encoder paired with its trained downstream linear classification head."""

    def __init__(self, encoder: torch.nn.Module, head: torch.nn.Linear):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h, _ = self.encoder.forward_features(x)
        return self.head(h)


def _fit_and_eval_linear_probe(
    model: torch.nn.Module,
    train_ds: Subset,
    val_loader: DataLoader | None,
    test_loader: DataLoader | None,
    device: torch.device,
    num_classes: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit a linear probe deterministically on frozen SSL features and evaluate requested splits once."""
    model.eval()
    probe_gen = make_generator(seed)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=probe_gen)
    probe: torch.nn.Linear | None = None
    opt: torch.optim.Adam | None = None
    fork_devices = [device] if device.type == "cuda" else []
    t_probe0 = time.perf_counter()
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        for _ in range(3):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                with torch.no_grad():
                    h, _ = model.forward_features(x)
                if probe is None:
                    probe = torch.nn.Linear(h.shape[1], num_classes).to(device)
                    opt = torch.optim.Adam(probe.parameters(), lr=0.01)
                assert opt is not None
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(probe(h), y)
                loss.backward()
                opt.step()
    if probe is None:
        raise ValueError("Cannot fit FedFoA linear probe on an empty training split.")
    probe_train_time_sec = time.perf_counter() - t_probe0

    probed_model = _LinearProbeClassifier(model, probe).to(device)
    t_ev0 = time.perf_counter()
    val_metrics = evaluate_classifier(probed_model, val_loader, device, num_classes=num_classes) if val_loader is not None else None
    test_metrics = evaluate_classifier(probed_model, test_loader, device, num_classes=num_classes) if test_loader is not None else None
    eval_time_sec = time.perf_counter() - t_ev0
    return {
        "probed_model": probed_model,
        "probe_seed": int(seed),
        "val_accuracy": val_metrics["accuracy"] if val_metrics is not None else None,
        "test_accuracy": test_metrics["accuracy"] if test_metrics is not None else None,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "probe_train_time_sec": probe_train_time_sec,
        "eval_time_sec": eval_time_sec,
    }


def _linear_probe_accuracy(
    model: torch.nn.Module,
    train_ds: Subset,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
    seed: int = 42,
) -> float:
    """Evaluate frozen self-supervised encoder via a linear classifier head."""
    return float(
        _fit_and_eval_linear_probe(model, train_ds, None, test_loader, device, num_classes=num_classes, seed=seed)[
            "test_accuracy"
        ]
    )


def _run_single_method_seed(
    method: str,
    seed: int,
    partition: str,
    use_domain_shift: bool,
    rounds: int,
    num_clients: int,
    samples_per_client: int,
    dirichlet_alpha: float,
    heterogeneous: bool,
    local_epochs: int = 1,
    batch_size: int = 32,
    test_seed_offset: int | None = None,
    confirmatory: bool = False,
) -> Dict[str, Any]:
    set_seed(seed, single_thread=False)
    device = get_device(prefer_gpu=False)
    exp_id = f"bench_{method.lower().replace('+', 'plus')}_{partition}_s{seed}_{uuid.uuid4().hex[:6]}"
    t0 = time.perf_counter()

    if method == "FedAvg" and heterogeneous:
        return {
            "experiment_id": exp_id,
            "method": method,
            "seed": seed,
            "status": "skipped_incompatible",
            "reason": "FedAvg requires homogeneous state_dict structures and cannot aggregate heterogeneous models.",
            "metrics": None,
        }

    if method == "MAPSeg":
        return {
            "experiment_id": exp_id,
            "method": method,
            "seed": seed,
            "status": "skipped_incompatible",
            "reason": "MAPSeg is a 3D volumetric segmentation UDA method, not compatible with 2D classification benchmarks.",
            "metrics": None,
        }

    val_ratio = 0.2
    proxy_ratio = 0.1
    resolved_test_seed_offset = (
        test_seed_offset
        if test_seed_offset is not None
        else (CONFIRMATORY_TEST_SEED_OFFSET if confirmatory else 1000)
    )
    total_pool = int(round((num_clients * samples_per_client) / (1.0 - val_ratio - proxy_ratio)))
    proxy_labeled = method == "FedHARM"
    train_sub, proxy_sub, val_sub, test_ds = load_synthetic_four_way_splits(
        num_train_pool=total_pool,
        num_test=80,
        val_ratio=val_ratio,
        proxy_ratio=proxy_ratio,
        num_classes=10,
        in_channels=3,
        image_size=32,
        seed=seed,
        proxy_labeled=proxy_labeled,
        test_seed_offset=resolved_test_seed_offset,
    )
    fp = compute_dataset_fingerprint(train_sub)
    test_fp = compute_dataset_fingerprint(test_ds)
    if confirmatory and test_fp in EXPLORATORY_TEST_FINGERPRINTS:
        raise ValueError(
            f"Refusing to reuse exploratory pilot test split {test_fp} "
            f"({EXPLORATORY_TEST_FINGERPRINTS[test_fp]}) in a confirmatory run."
        )
    test_evaluations_performed = 0
    parts = build_federated_partitions(
        train_sub, num_clients=num_clients, partition=partition,
        alpha=dirichlet_alpha, use_domain_shift=use_domain_shift, seed=seed,
    )
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    raw_test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    # Every method evaluates held-out test_loader via strictly 1 final evaluation event:
    # - FedAvg: 1 global consensus model pass (client-wise diagnostics run on val_loader)
    # - Heterogeneous methods: 1 pooled evaluation event across num_clients distinct client models
    permitted_eval_events = 1
    permitted_loader_passes = 1 if method == "FedAvg" else num_clients
    test_loader = _TrackedTestDataLoader(
        raw_test_loader,
        max_loader_passes=permitted_loader_passes,
        max_eval_events=permitted_eval_events,
    )

    hetero_names = ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
    model_list = [hetero_names[i % len(hetero_names)] if heterogeneous else "SimpleCNN" for i in range(num_clients)]

    upload_bytes = 0
    download_bytes = 0
    proxy_provisioning_bytes = 0
    shared_subset_provisioning_bytes = 0
    selection_metadata_bytes = 0
    upload_transmissions = 0
    download_transmissions = 0
    metadata_transmissions = 0
    num_transmissions = 0
    train_time_sec = 0.0
    ssl_train_time_sec = 0.0
    probe_train_time_sec = 0.0
    eval_time_sec = 0.0
    comm_agg_time_sec = 0.0
    curve: List[float] = []
    client_profiles: List[Dict[str, Any]] = []
    final_val_acc: float | None = None
    global_model_metrics: Dict[str, Any] | None = None
    pooled_metrics: Dict[str, Any] | None = None
    optimizer_label = ""
    learning_rate_val = 0.0
    effective_batch_sizes: List[int] = []
    batches_executed_per_client: List[int] = []
    eval_methodology = ""
    comm_assumptions = ""
    proxy_schedule: List[Dict[str, Any]] = []
    proxy_coverage: Dict[str, Any] | None = None
    protocol_fidelity: Dict[str, Any] | None = None

    def _collect_profiles(client_objs: List[Any], names: List[str]) -> List[Dict[str, Any]]:
        out_p = []
        for idx, c in enumerate(client_objs):
            if hasattr(c, "profile"):
                prof = c.profile
                out_p.append({
                    "client_id": idx,
                    "model_name": prof.model_name,
                    "num_params": prof.num_params,
                    "feature_dim": prof.feature_dim,
                })
            else:
                n_params = sum(p.numel() for p in c.model.parameters())
                with torch.no_grad():
                    feat, _ = c.model.forward_features(torch.zeros(1, 3, 32, 32, device=device))
                out_p.append({
                    "client_id": idx,
                    "model_name": names[idx],
                    "num_params": int(n_params),
                    "feature_dim": int(feat.shape[1]),
                })
        return out_p

    if method == "FedAvg":
        srv = FedAvgServer(build_model("SimpleCNN"), device=device)
        clients = [FedAvgClient(i, build_model("SimpleCNN"), parts[i], batch_size=batch_size, lr=0.01, seed=seed, device=device) for i in range(num_clients)]
        client_profiles = _collect_profiles(clients, model_list)
        optimizer_label = "SGD(momentum=0.9)"
        learning_rate_val = 0.01
        effective_batch_sizes = [min(batch_size, len(p)) for p in parts]
        batches_executed_per_client = [len(c.train_loader) * local_epochs * rounds for c in clients]
        eval_methodology = "global_consensus_test_eval_with_per_client_val_diagnostic"
        comm_assumptions = "Algorithmic bytes count full SimpleCNN state_dict uploads and broadcasts every round; no proxy dataset is used."
        for _ in range(rounds):
            gw = srv.global_model.state_dict()
            payloads = []
            t_tr = time.perf_counter()
            for c in clients:
                c.set_weights(gw)
                p = c.local_train(local_epochs=local_epochs)
                upload_bytes += p["bytes_sent"]
                upload_transmissions += 1
                num_transmissions += 1
                payloads.append(p)
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            agg = srv.aggregate(payloads)
            download_bytes += agg["bytes_broadcast"]
            download_transmissions += num_clients
            num_transmissions += num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_ev = time.perf_counter()
            curve.append(evaluate_classifier(srv.global_model, val_loader, device)["accuracy"])
            eval_time_sec += time.perf_counter() - t_ev
        t_ev = time.perf_counter()
        test_loader.unlock_final_eval()
        passes_before = test_loader.loader_iterations
        test_m = evaluate_classifier(srv.global_model, test_loader, device)
        test_loader.record_eval_event("global_model_eval", test_loader.loader_iterations - passes_before)
        global_model_metrics = test_m
        primary_metrics = test_m
        final_acc = test_m["accuracy"]
        macro_f1 = test_m["macro_f1"]
        # Diagnostic client-wise inspection strictly uses validation data, never held-out test data
        per_client = _eval_client_list(clients, val_loader, device)
        per_client["evaluation_split"] = "val"
        eval_time_sec += time.perf_counter() - t_ev
        final_val_acc = curve[-1] if curve else None

    elif method == "FCCL":
        proxy_batches, proxy_schedule, proxy_coverage, unique_proxy_bytes = _build_proxy_round_schedule(
            proxy_sub, batch_size=batch_size, rounds=rounds, seed=seed
        )
        proxy_provisioning_bytes = int(unique_proxy_bytes) * num_clients
        srv = FCCLServer(num_classes=10)
        clients = [FCCLClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        client_profiles = _collect_profiles(clients, model_list)
        optimizer_label = "Adam"
        learning_rate_val = 0.001
        effective_batch_sizes = [min(batch_size, len(p)) for p in parts]
        batches_executed_per_client = [len(c.train_loader) * local_epochs * rounds for c in clients]
        eval_methodology = "heterogeneous_per_client_and_pooled_predictions"
        comm_assumptions = "Algorithmic bytes count deterministic per-round proxy logits (B x C float32) uploaded/broadcast per round; unique unlabeled proxy images distributed once to clients are accounted separately in proxy_provisioning_bytes."
        t_tr = time.perf_counter()
        for c in clients:
            c.pretrain_intra_teacher(epochs=1)
        train_time_sec += time.perf_counter() - t_tr
        for r_idx in range(rounds):
            x_pub = proxy_batches[r_idx]
            t_tr = time.perf_counter()
            sigs = [c.compute_public_logits(x_pub) for c in clients]
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            upload_bytes += sum(int(s.numel() * s.element_size()) for s in sigs)
            z_bar = srv.aggregate_logits(sigs)
            download_bytes += int(z_bar.numel() * z_bar.element_size()) * num_clients
            upload_transmissions += num_clients
            download_transmissions += num_clients
            num_transmissions += 2 * num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_tr = time.perf_counter()
            for c in clients:
                c.collaborative_step(x_pub, z_bar)
                c.local_continual_step(epochs=local_epochs)
            train_time_sec += time.perf_counter() - t_tr
            t_ev = time.perf_counter()
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
            eval_time_sec += time.perf_counter() - t_ev
        t_ev = time.perf_counter()
        test_loader.unlock_final_eval()
        passes_before = test_loader.loader_iterations
        per_client = _eval_client_list(clients, test_loader, device)
        test_loader.record_eval_event("pooled_clients_eval", test_loader.loader_iterations - passes_before)
        per_client["evaluation_split"] = "test"
        pooled_metrics = per_client["pooled_metrics"]
        primary_metrics = pooled_metrics
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = pooled_metrics["macro_f1"]
        eval_time_sec += time.perf_counter() - t_ev
        final_val_acc = curve[-1] if curve else None

    elif method == "FCCL+":
        proxy_batches, proxy_schedule, proxy_coverage, unique_proxy_bytes = _build_proxy_round_schedule(
            proxy_sub, batch_size=batch_size, rounds=rounds, seed=seed
        )
        proxy_provisioning_bytes = int(unique_proxy_bytes) * num_clients
        srv = FCCLPlusServer(num_classes=10)
        clients = [FCCLPlusClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        client_profiles = _collect_profiles(clients, model_list)
        optimizer_label = "Adam"
        learning_rate_val = 0.001
        effective_batch_sizes = [min(batch_size, len(p)) for p in parts]
        batches_executed_per_client = [len(c.train_loader) * local_epochs * rounds for c in clients]
        eval_methodology = "heterogeneous_per_client_and_pooled_predictions"
        comm_assumptions = "Algorithmic bytes count deterministic per-round proxy logits and off-diagonal similarity matrices uploaded/broadcast per round; unique unlabeled proxy images distributed once to clients are accounted separately in proxy_provisioning_bytes."
        for r_idx in range(rounds):
            x_pub = proxy_batches[r_idx]
            t_tr = time.perf_counter()
            sigs = [c.compute_public_signals(x_pub) for c in clients]
            train_time_sec += time.perf_counter() - t_tr
            t_ag = time.perf_counter()
            logits_list = [s[0] for s in sigs]
            sims_list = [s[1] for s in sigs]
            upload_bytes += sum(int(l.numel() * 4 + s.numel() * 4) for l, s in sigs)
            z_bar, s_bar = srv.aggregate_signals(logits_list, sims_list)
            download_bytes += int(z_bar.numel() * 4 + s_bar.numel() * 4) * num_clients
            upload_transmissions += num_clients
            download_transmissions += num_clients
            num_transmissions += 2 * num_clients
            comm_agg_time_sec += time.perf_counter() - t_ag
            t_tr = time.perf_counter()
            for c in clients:
                c.collaborative_step(x_pub, z_bar, s_bar)
                c.local_fntd_step(epochs=local_epochs)
            train_time_sec += time.perf_counter() - t_tr
            t_ev = time.perf_counter()
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
            eval_time_sec += time.perf_counter() - t_ev
        t_ev = time.perf_counter()
        test_loader.unlock_final_eval()
        passes_before = test_loader.loader_iterations
        per_client = _eval_client_list(clients, test_loader, device)
        test_loader.record_eval_event("pooled_clients_eval", test_loader.loader_iterations - passes_before)
        per_client["evaluation_split"] = "test"
        pooled_metrics = per_client["pooled_metrics"]
        primary_metrics = pooled_metrics
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = pooled_metrics["macro_f1"]
        eval_time_sec += time.perf_counter() - t_ev
        final_val_acc = curve[-1] if curve else None

    elif method == "FedHARM":
        n_shared = len(proxy_sub)
        harm_bs = max(2, min(batch_size, n_shared))
        if n_shared > 2 and (n_shared % harm_bs == 1):
            harm_bs = max(2, harm_bs - 1)
        shared_loader = DataLoader(proxy_sub, batch_size=harm_bs, shuffle=False)
        shared_batches = [(xb, yb) for xb, yb in shared_loader]
        align_epochs = local_epochs
        shared_source_indices = [int(i) for i in proxy_sub.indices]
        shared_batch_sizes = [int(xb.shape[0]) for xb, _ in shared_batches]
        if rounds > 0:
            shared_subset_provisioning_bytes = (
                sum(int(xb.numel() * xb.element_size()) + int(yb.numel() * yb.element_size()) for xb, yb in shared_batches)
                * num_clients
            )
            proxy_schedule = [
                {
                    "round": r_idx,
                    "batch_sizes": shared_batch_sizes,
                    "source_indices": shared_source_indices,
                    "samples_processed_for_descriptors": n_shared,
                    "align_epochs": align_epochs,
                }
                for r_idx in range(rounds)
            ]
        proxy_coverage = {
            "sampling_policy": "full_shared_subset_every_round",
            "pool_size": n_shared,
            "shared_batch_size": harm_bs,
            "shared_batches_per_round": len(shared_batches),
            "unique_samples_covered": n_shared if rounds > 0 else 0,
            "coverage_fraction": 1.0 if rounds > 0 else 0.0,
            "align_epochs_per_round": align_epochs,
        }
        total_grad_descriptor_kernel_calls = (1 + align_epochs) * rounds * len(shared_batches) * num_clients
        total_grad_descriptor_kernel_sample_passes = (1 + align_epochs) * rounds * n_shared * num_clients
        protocol_fidelity = {
            "status": "reduced_scale_full_shared_coverage_variant",
            "paper_reference": "Kastellos et al., ECCV 2024 (FedHARM)",
            "shared_subset_size": n_shared,
            "batch_sizes_per_round": shared_batch_sizes,
            "private_epochs_per_round": local_epochs,
            "align_epochs_per_round": align_epochs,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "lr_schedule": "constant_lr_0.001",
            "full_subset_coverage": rounds > 0,
            "call_accounting": {
                "client_rounds": rounds * num_clients,
                "shared_batches_per_round": len(shared_batches),
                "descriptor_upload_calls": rounds * len(shared_batches) * num_clients,
                "descriptor_upload_sample_passes": rounds * n_shared * num_clients,
                "alignment_calls": rounds * align_epochs * len(shared_batches) * num_clients,
                "alignment_sample_passes": rounds * align_epochs * n_shared * num_clients,
                "total_grad_descriptor_kernel_calls": total_grad_descriptor_kernel_calls,
                "total_grad_descriptor_kernel_sample_passes": total_grad_descriptor_kernel_sample_passes,
            },
            "faithful_elements": [
                "Labeled shared subset C disjoint from private train, val, and test",
                "All |C| shared samples participate in Top-k gradient descriptor extraction and alignment every round",
                "Gradient Top-k=(128, 256, 512, 1024) -> 1920-D descriptor & dual alpha*L_CE + (1-alpha)*L_COS objective",
            ],
            "reduced_scale_deviations": [
                f"Shared subset size {n_shared} vs paper C=5000",
                f"Mini-batch size {harm_bs} vs paper 128",
                f"Private/alignment epochs per round {local_epochs}/{align_epochs} vs paper 25",
                "Fixed Adam lr=0.001 vs paper Adam with One-Cycle LR (0.01 -> 0.0001)",
            ],
        }
        srv = FedHARMServer()
        clients = [FedHARMClient(i, create_client_profile(model_list[i]), parts[i], batch_size=batch_size, device=device) for i in range(num_clients)]
        client_profiles = _collect_profiles(clients, model_list)
        optimizer_label = "Adam"
        learning_rate_val = 0.001
        effective_batch_sizes = [min(batch_size, len(p)) for p in parts]
        batches_executed_per_client = [
            (len(c.private_loader) * local_epochs + len(shared_batches) * align_epochs) * rounds
            for c in clients
        ]
        eval_methodology = "heterogeneous_per_client_and_pooled_predictions"
        comm_assumptions = "Algorithmic bytes count Top-k gradient descriptors across the full shared subset (all |C| samples x 1920 float32) uploaded/broadcast every round; full labeled shared subset C distributed once is accounted separately in shared_subset_provisioning_bytes."
        for _ in range(rounds):
            t_tr = time.perf_counter()
            for c in clients:
                c.local_train_private(epochs=local_epochs)
            round_g_descs: List[torch.Tensor] = []
            for x_b, y_b in shared_batches:
                descs_b = [c.extract_shared_descriptors(x_b, y_b) for c in clients]
                train_time_sec += time.perf_counter() - t_tr
                t_ag = time.perf_counter()
                upload_bytes += sum(int(d.numel() * d.element_size()) for d in descs_b)
                g_desc_b = srv.aggregate_descriptors(descs_b)
                download_bytes += int(g_desc_b.numel() * g_desc_b.element_size()) * num_clients
                upload_transmissions += num_clients
                download_transmissions += num_clients
                num_transmissions += 2 * num_clients
                comm_agg_time_sec += time.perf_counter() - t_ag
                round_g_descs.append(g_desc_b)
                t_tr = time.perf_counter()
            for _ in range(align_epochs):
                for (x_b, y_b), g_desc_b in zip(shared_batches, round_g_descs):
                    for c in clients:
                        c.align_on_shared(x_b, y_b, g_desc_b)
            train_time_sec += time.perf_counter() - t_tr
            t_ev = time.perf_counter()
            curve.append(_eval_client_list(clients, val_loader, device)["mean_client_accuracy"])
            eval_time_sec += time.perf_counter() - t_ev
        t_ev = time.perf_counter()
        test_loader.unlock_final_eval()
        passes_before = test_loader.loader_iterations
        per_client = _eval_client_list(clients, test_loader, device)
        test_loader.record_eval_event("pooled_clients_eval", test_loader.loader_iterations - passes_before)
        per_client["evaluation_split"] = "test"
        pooled_metrics = per_client["pooled_metrics"]
        primary_metrics = pooled_metrics
        final_acc = per_client["mean_client_accuracy"]
        macro_f1 = pooled_metrics["macro_f1"]
        eval_time_sec += time.perf_counter() - t_ev
        final_val_acc = curve[-1] if curve else None

    elif method == "FedFoA":
        proj_dim = 32
        ssl_bs = max(batch_size, proj_dim)
        srv = FedFoAServer(proj_dim=proj_dim)
        clients = [FedFoAClient(i, create_client_profile(model_list[i], feat_dim=proj_dim), parts[i], batch_size=ssl_bs, device=device) for i in range(num_clients)]
        client_profiles = _collect_profiles(clients, model_list)
        optimizer_label = "SGD(momentum=0.9)"
        learning_rate_val = 0.032
        effective_batch_sizes = [c.effective_batch_size for c in clients]
        batches_executed_per_client = [0 for _ in clients]
        eval_methodology = "frozen_ssl_encoder_plus_supervised_linear_probe_per_client_and_pooled"
        comm_assumptions = (
            "Public-data-free (0 provisioning bytes); algorithmic bytes count actual non-zero upper-triangular R "
            "(proj_dim x proj_dim float32) matrices uploaded and trace-filtered R matrices downloaded. "
            "Each client's own Tr(|R|) comparison scalar is computed locally and never transmitted; "
            "selection_metadata_bytes (4 * len(pool) bytes/client per non-warmup round) models the pool trace-scalar broadcast "
            "required when clients pull only eligible higher-trace R matrices rather than the entire pool."
        )
        pool = None
        for r_idx in range(rounds):
            r_mats = []
            t_tr = time.perf_counter()
            for idx, c in enumerate(clients):
                out = c.local_ssl_epoch(server_r_pool=pool, warmup=(r_idx == 0))
                upload_bytes += int(out["bytes_uploaded"])
                download_bytes += int(out["bytes_downloaded"])
                selection_metadata_bytes += int(out["selection_metadata_bytes"])
                if int(out["selection_metadata_bytes"]) > 0:
                    metadata_transmissions += 1
                upload_transmissions += int(out["r_uploaded_count"])
                download_transmissions += int(out["r_downloaded_count"])
                num_transmissions += int(out["r_uploaded_count"]) + int(out["r_downloaded_count"])
                batches_executed_per_client[idx] += int(out["batches_executed"])
                r_mats.append(out["r_bar"])
            elapsed_ssl = time.perf_counter() - t_tr
            ssl_train_time_sec += elapsed_ssl
            train_time_sec += elapsed_ssl
            t_ag = time.perf_counter()
            pool = srv.update_pool(r_mats)
            comm_agg_time_sec += time.perf_counter() - t_ag
        probe_res = [
            _fit_and_eval_linear_probe(c.model, train_sub, val_loader, None, device, seed=seed + idx)
            for idx, c in enumerate(clients)
        ]
        probe_train_time_sec = sum(float(p["probe_train_time_sec"]) for p in probe_res)
        eval_time_sec += sum(float(p["eval_time_sec"]) for p in probe_res)
        t_pool_ev = time.perf_counter()
        test_loader.unlock_final_eval()
        passes_before = test_loader.loader_iterations
        probed_models = [p["probed_model"] for p in probe_res]
        per_client = evaluate_pooled_classifiers(probed_models, test_loader, device, num_classes=10)
        test_loader.record_eval_event("pooled_clients_eval", test_loader.loader_iterations - passes_before)
        per_client["evaluation_split"] = "test"
        for cid, pr in enumerate(probe_res):
            per_client["per_client"][cid]["val_accuracy"] = pr["val_accuracy"]
            per_client["per_client"][cid]["val_macro_f1"] = pr["val_metrics"]["macro_f1"]
        eval_time_sec += time.perf_counter() - t_pool_ev
        pooled_metrics = per_client["pooled_metrics"]
        primary_metrics = pooled_metrics
        final_acc = per_client["mean_client_accuracy"]
        final_val_acc = round(float(np.mean([p["val_accuracy"] for p in probe_res])), 6)
        macro_f1 = pooled_metrics["macro_f1"]
    else:
        raise ValueError(f"Unknown method: {method}")

    test_evaluations_performed = len(test_loader.eval_events)
    test_loader_passes = test_loader.loader_iterations
    if test_evaluations_performed != permitted_eval_events or test_loader_passes != permitted_loader_passes:
        raise RuntimeError(
            f"Held-out test evaluation protocol mismatch for {method}: "
            f"events={test_evaluations_performed} (expected {permitted_eval_events}), "
            f"passes={test_loader_passes} (expected {permitted_loader_passes})."
        )

    one_time_provisioning_bytes = proxy_provisioning_bytes + shared_subset_provisioning_bytes
    bytes_transferred = upload_bytes + download_bytes
    actual_control_metadata_bytes = 0
    modeled_control_metadata_bytes = int(selection_metadata_bytes)
    total_comm_shared_data_local_bytes = int(bytes_transferred + actual_control_metadata_bytes)
    total_comm_shared_data_local_with_modeled_control_bytes = int(
        bytes_transferred + actual_control_metadata_bytes + modeled_control_metadata_bytes
    )
    total_comm_server_provisioned_bytes = int(
        bytes_transferred + actual_control_metadata_bytes + one_time_provisioning_bytes + modeled_control_metadata_bytes
    )
    total_network_comm_bytes = total_comm_server_provisioned_bytes
    total_with_provisioning_bytes = total_comm_server_provisioned_bytes
    communication_detail = {
        "scope": "aggregate_all_clients_all_rounds",
        "algo_upload_bytes": int(upload_bytes),
        "algo_download_bytes": int(download_bytes),
        "algo_total_bytes": int(bytes_transferred),
        "per_round_algo_avg_bytes": round(bytes_transferred / rounds, 2) if rounds > 0 else 0.0,
        "per_client_algo_avg_bytes": round(bytes_transferred / num_clients, 2) if num_clients > 0 else 0.0,
        "actual_control_metadata_bytes": actual_control_metadata_bytes,
        "modeled_control_metadata_bytes": modeled_control_metadata_bytes,
        "local_metadata_computation": (
            "client_my_trace_scalar_local_only" if method == "FedFoA" else "none"
        ),
        "proxy_provisioning_bytes": int(proxy_provisioning_bytes),
        "shared_subset_provisioning_bytes": int(shared_subset_provisioning_bytes),
        "one_time_provisioning_bytes": int(one_time_provisioning_bytes),
        "selection_metadata_bytes": int(selection_metadata_bytes),
        "total_comm_shared_data_local_bytes": total_comm_shared_data_local_bytes,
        "total_comm_shared_data_local_with_modeled_control_bytes": total_comm_shared_data_local_with_modeled_control_bytes,
        "total_comm_server_provisioned_bytes": total_comm_server_provisioned_bytes,
        "total_network_comm_bytes": int(total_network_comm_bytes),
        "total_comm_with_provisioning_bytes": int(total_with_provisioning_bytes),
        "upload_transmissions": int(upload_transmissions),
        "download_transmissions": int(download_transmissions),
        "metadata_transmissions": int(metadata_transmissions),
        "num_transmissions": int(num_transmissions),
        "client_participation": {
            "selected_per_round": num_clients,
            "total_clients": num_clients,
            "participation_rate": 1.0,
        },
        "rounds": rounds,
        "assumptions": comm_assumptions,
    }

    evaluation_mode = "confirmatory" if confirmatory else "exploratory"
    data_protocol = build_data_protocol_metadata(
        dataset_name="SyntheticDomainDataset",
        dataset_version="1.0_synthetic",
        split_proportions={"train": 0.7, "proxy": proxy_ratio, "val": val_ratio},
        split_seed=seed,
        partition_method=partition,
        method=method,
        sample_counts={
            "train": len(train_sub),
            "proxy": len(proxy_sub) if method in ("FCCL", "FCCL+", "FedHARM") else 0,
            "val": len(val_sub),
            "test": len(test_ds),
        },
        dataset_fingerprint=fp,
        test_seed_offset=resolved_test_seed_offset,
        test_split_seed=seed + resolved_test_seed_offset,
        test_dataset_fingerprint=test_fp,
        evaluation_mode=evaluation_mode,
        test_evaluations_performed=test_evaluations_performed,
        test_loader_passes=test_loader_passes,
        test_eval_events=test_loader.eval_events,
    )
    return {
        "experiment_id": exp_id,
        "method": method,
        "comparison_group": COMPARISON_GROUPS[method],
        "protocol_fidelity": protocol_fidelity["status"] if protocol_fidelity is not None else None,
        "protocol_fidelity_details": protocol_fidelity,
        "seed": seed,
        "status": "completed",
        "evaluation_mode": evaluation_mode,
        "git_commit": get_git_commit_hash(),
        "dataset_fingerprint": fp,
        "test_dataset_fingerprint": test_fp,
        "test_evaluations_performed": test_evaluations_performed,
        "test_loader_passes": test_loader_passes,
        "test_eval_events": list(test_loader.eval_events),
        "data_protocol": data_protocol,
        "fairness_metadata": {
            "comparison_group": COMPARISON_GROUPS[method],
            "model_architectures": model_list,
            "parameter_counts": [p["num_params"] for p in client_profiles],
            "optimizer": optimizer_label,
            "learning_rate": learning_rate_val,
            "local_epochs": local_epochs,
            "effective_batch_sizes": effective_batch_sizes,
            "samples_per_client_actual": [len(p) for p in parts],
            "batches_executed_per_client": batches_executed_per_client,
            "proxy_protocol": data_protocol["public_proxy_protocol"],
            "proxy_sample_count": data_protocol["sample_counts"]["proxy"],
            "proxy_labels_available": data_protocol["proxy_labels_available"],
            "proxy_schedule": proxy_schedule,
            "proxy_coverage": proxy_coverage,
            "protocol_fidelity": protocol_fidelity,
            "communication_assumptions": comm_assumptions,
            "evaluation_methodology": eval_methodology,
        },
        "config": {
            "partition": partition,
            "use_domain_shift": use_domain_shift,
            "rounds": rounds,
            "local_epochs": local_epochs,
            "num_clients": num_clients,
            "samples_per_client": samples_per_client,
            "heterogeneous": heterogeneous,
            "models": model_list,
            "client_profiles": client_profiles,
        },
        "metrics": {
            "final_accuracy": round(float(final_acc), 6),
            "final_val_accuracy": round(float(final_val_acc), 6) if final_val_acc is not None else None,
            "macro_f1": primary_metrics["macro_f1"],
            "weighted_f1": primary_metrics["weighted_f1"],
            "balanced_accuracy": primary_metrics["balanced_accuracy"],
            "per_class_precision": primary_metrics["per_class_precision"],
            "per_class_recall": primary_metrics["per_class_recall"],
            "per_class_f1": primary_metrics["per_class_f1"],
            "confusion_matrix": primary_metrics["confusion_matrix"],
            "pred_hist": primary_metrics["pred_hist"],
            "true_hist": primary_metrics["true_hist"],
            "ece": primary_metrics["ece"],
            "brier_score": primary_metrics["brier_score"],
            "global_model_metrics": global_model_metrics,
            "pooled_metrics": pooled_metrics,
            "mean_client_macro_f1": per_client.get("mean_client_macro_f1"),
            "upload_bytes": int(upload_bytes),
            "download_bytes": int(download_bytes),
            "comm_bytes": int(bytes_transferred),
            "proxy_provisioning_bytes": int(proxy_provisioning_bytes),
            "shared_subset_provisioning_bytes": int(shared_subset_provisioning_bytes),
            "one_time_provisioning_bytes": int(one_time_provisioning_bytes),
            "selection_metadata_bytes": int(selection_metadata_bytes),
            "total_network_comm_bytes": int(total_network_comm_bytes),
            "total_comm_with_provisioning_bytes": int(total_with_provisioning_bytes),
            "communication": communication_detail,
            "upload_mb": round(upload_bytes / (1024 * 1024), 6),
            "download_mb": round(download_bytes / (1024 * 1024), 6),
            "comm_mb": round(bytes_transferred / (1024 * 1024), 6),
            "train_time_sec": round(train_time_sec, 4),
            "ssl_train_time_sec": round(ssl_train_time_sec, 4) if method == "FedFoA" else None,
            "probe_train_time_sec": round(probe_train_time_sec, 4) if method == "FedFoA" else None,
            "eval_time_sec": round(eval_time_sec, 4),
            "comm_agg_time_sec": round(comm_agg_time_sec, 4),
            "runtime_sec": round(time.perf_counter() - t0, 4),
            "val_curve": [round(float(v), 4) for v in curve],
            "per_client": per_client,
        },
    }


def run_benchmark_suite(
    methods: Sequence[str] = ("FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA"),
    seeds: Sequence[int] = (42, 123, 456),
    partition: str = "dirichlet",
    use_domain_shift: bool = False,
    rounds: int = 2,
    local_epochs: int = 1,
    num_clients: int = 4,
    samples_per_client: int = 48,
    heterogeneous: bool = True,
    output_path: str | None = None,
    confirmatory: bool = False,
    test_seed_offset: int | None = None,
) -> Dict[str, Any]:
    """Run fair multi-seed comparison across compatible methods."""
    records: List[Dict[str, Any]] = []
    summary_by_method: Dict[str, Any] = {}
    for method in methods:
        m_runs = [
            _run_single_method_seed(
                method=method, seed=s, partition=partition, use_domain_shift=use_domain_shift,
                rounds=rounds, num_clients=num_clients, samples_per_client=samples_per_client,
                dirichlet_alpha=0.5, heterogeneous=heterogeneous, local_epochs=local_epochs,
                confirmatory=confirmatory, test_seed_offset=test_seed_offset,
            )
            for s in seeds
        ]
        records.extend(m_runs)
        completed = [r for r in m_runs if r["status"] == "completed"]
        if completed:
            method_summary: Dict[str, Any] = {
                "status": "completed",
                "comparison_group": COMPARISON_GROUPS[method],
                "protocol_fidelity": completed[0].get("protocol_fidelity"),
                "protocol_fidelity_details": completed[0].get("protocol_fidelity_details"),
                "accuracy": summarize_metric_series([r["metrics"]["final_accuracy"] for r in completed]),
                "val_accuracy": summarize_metric_series([r["metrics"]["final_val_accuracy"] for r in completed if r["metrics"].get("final_val_accuracy") is not None])
                if any(r["metrics"].get("final_val_accuracy") is not None for r in completed) else None,
                "macro_f1": summarize_metric_series([r["metrics"]["macro_f1"] for r in completed if r["metrics"].get("macro_f1") is not None])
                if any(r["metrics"].get("macro_f1") is not None for r in completed) else None,
                "weighted_f1": summarize_metric_series([r["metrics"]["weighted_f1"] for r in completed]),
                "balanced_accuracy": summarize_metric_series([r["metrics"]["balanced_accuracy"] for r in completed]),
                "algo_upload_bytes": summarize_metric_series([r["metrics"]["upload_bytes"] for r in completed]),
                "algo_download_bytes": summarize_metric_series([r["metrics"]["download_bytes"] for r in completed]),
                "algo_total_bytes": summarize_metric_series([r["metrics"]["comm_bytes"] for r in completed]),
                "one_time_provisioning_bytes": summarize_metric_series([r["metrics"]["one_time_provisioning_bytes"] for r in completed]),
                "selection_metadata_bytes": summarize_metric_series([r["metrics"]["selection_metadata_bytes"] for r in completed]),
                "total_network_comm_bytes": summarize_metric_series([r["metrics"]["total_network_comm_bytes"] for r in completed]),
                "total_comm_with_provisioning_bytes": summarize_metric_series([r["metrics"]["total_comm_with_provisioning_bytes"] for r in completed]),
                "upload_mb": summarize_metric_series([r["metrics"]["upload_mb"] for r in completed]),
                "download_mb": summarize_metric_series([r["metrics"]["download_mb"] for r in completed]),
                "comm_mb": summarize_metric_series([r["metrics"]["comm_mb"] for r in completed]),
                "train_time_sec": summarize_metric_series([r["metrics"]["train_time_sec"] for r in completed]),
                "eval_time_sec": summarize_metric_series([r["metrics"]["eval_time_sec"] for r in completed]),
                "comm_agg_time_sec": summarize_metric_series([r["metrics"]["comm_agg_time_sec"] for r in completed]),
                "runtime_sec": summarize_metric_series([r["metrics"]["runtime_sec"] for r in completed]),
                "data_protocol": completed[0].get("data_protocol"),
                "fairness_metadata": completed[0].get("fairness_metadata"),
                "client_profiles": completed[0]["config"].get("client_profiles"),
            }
            summary_by_method[method] = method_summary
        else:
            summary_by_method[method] = {
                "status": m_runs[0]["status"],
                "comparison_group": COMPARISON_GROUPS.get(method, "unknown"),
                "reason": m_runs[0].get("reason", ""),
            }

    grouped_summaries: Dict[str, Dict[str, Any]] = {}
    for m_name, m_sum in summary_by_method.items():
        grp = m_sum.get("comparison_group", COMPARISON_GROUPS.get(m_name, "unknown"))
        grouped_summaries.setdefault(grp, {})[m_name] = m_sum

    payload = {
        "suite": "fair_baseline_comparison",
        "evaluation_mode": "confirmatory" if confirmatory else "exploratory",
        "test_seed_offset": test_seed_offset if test_seed_offset is not None else (CONFIRMATORY_TEST_SEED_OFFSET if confirmatory else 1000),
        "git_commit": get_git_commit_hash(),
        "seeds": list(seeds),
        "comparison_groups_note": "Methods are separated by supervision, proxy-access, and architecture compatibility; avoid direct cross-group ranking without matched conditions.",
        "comparison_groups": grouped_summaries,
        "summary_by_method": summary_by_method,
        "runs": records,
    }
    if output_path:
        save_json(payload, output_path)
    return payload


def run_non_iid_suite(
    method: str = "FCCL+",
    seeds: Sequence[int] = (42, 123),
    rounds: int = 2,
    num_clients: int = 4,
    samples_per_client: int = 48,
    output_path: str | None = None,
) -> Dict[str, Any]:
    """Run controlled IID, label_skew, quantity_skew, and domain_shift regimes (never conflating them)."""
    regimes = [
        ("iid", "iid", False),
        ("label_skew", "dirichlet", False),
        ("quantity_skew", "quantity_skew", False),
        ("domain_shift", "iid", True),
    ]
    results: Dict[str, Any] = {}
    for label, part, d_shift in regimes:
        runs = [
            _run_single_method_seed(
                method=method, seed=s, partition=part, use_domain_shift=d_shift,
                rounds=rounds, num_clients=num_clients, samples_per_client=samples_per_client,
                dirichlet_alpha=0.5, heterogeneous=True,
            )
            for s in seeds
        ]
        results[label] = {
            "partition": part,
            "use_domain_shift": d_shift,
            "accuracy": summarize_metric_series([r["metrics"]["final_accuracy"] for r in runs]),
            "runs": runs,
        }
    payload = {"suite": "controlled_non_iid", "method": method, "git_commit": get_git_commit_hash(), "regimes": results}
    if output_path:
        save_json(payload, output_path)
    return payload


def get_planned_longer_synthetic_config() -> Dict[str, Any]:
    """Return the frozen confirmatory 5-seed synthetic FL benchmark configuration (not executed yet)."""
    return {
        "name": "longer_synthetic_fl_confirmatory_v1",
        "status": "frozen_pending_execution",
        "confirmatory": True,
        "seeds": (42, 123, 456, 789, 2024),
        "partition": "dirichlet",
        "dirichlet_alpha": 0.5,
        "use_domain_shift": False,
        "num_clients": 4,
        "samples_per_client": 96,  # total_train=384, min_client_samples >= 41 > proj_dim=32 across all 5 seeds
        "total_pool": 549,
        "val_ratio": 0.2,
        "proxy_ratio": 0.1,
        "num_test": 80,
        "test_seed_offset": CONFIRMATORY_TEST_SEED_OFFSET,
        "rounds": 10,
        "local_epochs": 2,
        "batch_size": 32,
        "fedfoa_proj_dim": 32,
        "architectures": {
            "homogeneous_group_a": ("SimpleCNN", "SimpleCNN", "SimpleCNN", "SimpleCNN"),
            "heterogeneous_groups_bcd": ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"),
        },
        "method_hyperparameters": {
            "FedAvg": {"optimizer": "SGD", "momentum": 0.9, "lr": 0.01, "batch_size": 32, "local_epochs": 2, "proxy": "none", "client_diagnostic_split": "val"},
            "FCCL": {"optimizer": "Adam", "lr": 0.001, "batch_size": 32, "proxy_batch_size": 32, "proxy_sampling": "deterministic_cyclic_mini_batch", "local_epochs": 2, "pretrain_epochs": 1, "lambda_col": 0.0051, "lambda_loc": 1.0, "recommended_pool_scale_for_disjoint_batches": ">=160"},
            "FCCL+": {"optimizer": "Adam", "lr": 0.001, "batch_size": 32, "proxy_batch_size": 32, "proxy_sampling": "deterministic_cyclic_mini_batch", "local_epochs": 2, "lam": 0.0051, "mu": 0.02, "omega": 3.0, "tau": 3.0, "recommended_pool_scale_for_disjoint_batches": ">=160"},
            "FedHARM": {"optimizer": "Adam", "lr": 0.001, "batch_size": 32, "shared_batch_size": 32, "shared_sampling": "full_shared_subset_every_round", "shared_align_epochs": 2, "local_epochs": 2, "alpha": 0.5, "top_k_per_block": (128, 256, 512, 1024), "top_k_total": 1920, "protocol_fidelity": "reduced_scale_full_shared_coverage_variant"},
            "FedFoA": {"optimizer": "SGD", "momentum": 0.9, "lr": 0.032, "ssl_batch_size": 32, "proj_dim": 32, "tau": 0.2, "lam": 0.01, "linear_probe_epochs": 3, "linear_probe_lr": 0.01, "linear_probe_optimizer": "Adam"},
        },
        "data_protocol": {
            "four_way_split": {"train_ratio": 0.7, "proxy_ratio": 0.1, "val_ratio": 0.2, "test_split": "independent_seed_plus_50000"},
            "sample_counts": {"train": 384, "proxy": 55, "val": 110, "test": 80},
            "exploratory_prior_pilots": {
                "task_10_seed42": {
                    "status": "exploratory_only",
                    "test_seed_offset": 1000,
                    "test_split_seed": 1042,
                    "test_dataset_fingerprint": "90c7dadf1482",
                },
                "forbidden_test_fingerprints": dict(EXPLORATORY_TEST_FINGERPRINTS),
            },
            "val_selection_rule": "Freeze all hyperparameters from prior validation metrics only; zero tuning against test metrics; evaluate confirmatory test split once per (method, seed).",
        },
        "groups": {
            "group_a_homogeneous_supervised": {"methods": ("FedAvg",), "heterogeneous": False},
            "group_b_heterogeneous_unlabeled_proxy_kd": {"methods": ("FCCL", "FCCL+"), "heterogeneous": True},
            "group_c_heterogeneous_labeled_shared_subset": {"methods": ("FedHARM",), "heterogeneous": True},
            "group_d_heterogeneous_public_data_free_fedssl": {"methods": ("FedFoA",), "heterogeneous": True},
        },
        "output_dir": "results/rebaseline_proxy_v2",
    }


get_frozen_confirmatory_benchmark_config = get_planned_longer_synthetic_config
