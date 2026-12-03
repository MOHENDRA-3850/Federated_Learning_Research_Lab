"""Experiment lifecycle, background execution, pagination, reproduction, and deletion service."""

import ctypes
import gc
import hashlib
import json
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import HTTPException
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions, compute_class_histogram
from src.implementation.common.data import SyntheticDomainDataset
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, save_checkpoint, save_json, set_seed
from src.implementation.fccl.fccl import FCCLClient, FCCLServer
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient, FCCLPlusServer
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.simulation.client import FedAvgClient
from src.simulation.communication import CommunicationTracker
from src.simulation.evaluation import evaluate_classifier
from src.simulation.server import FedAvgServer
from src.simulation.simulator import extract_client_representations
from src.visualization.matrices import compute_scientific_matrices as compute_matrix_bundle
from web.backend.config import EXP_DIR, RESULTS_DIR, safe_resolve
from web.backend.database import (
    create_experiment_record,
    delete_experiment_record,
    get_experiment_record,
    log_experiment,
    update_experiment_record,
)
from web.backend.schemas import SimulationRequest

_sim_lock = threading.Lock()
_sim_stop_event = threading.Event()
_sim_thread: Optional[threading.Thread] = None
_sim_state: Dict[str, Any] = {
    "status": "idle",
    "experiment_id": None,
    "current_round": 0,
    "total_rounds": 0,
    "active_clients": 0,
    "progress_pct": 0.0,
    "message": "Ready to launch simulation.",
    "config": None,
    "history": [],
    "error": None,
    "result_file": None,
}


def list_experiment_files() -> List[Path]:
    """List saved experiment result JSON files sorted newest-first."""
    if not RESULTS_DIR.exists():
        return []
    return sorted(RESULTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def list_experiments(
    search: str = "",
    algorithm: str = "",
    partition: str = "",
    dataset: str = "",
    seed: Optional[int] = None,
    sort_by: str = "newest",
    page: int = 1,
    page_size: int = 25,
) -> Dict[str, Any]:
    """Filter, sort, and paginate recorded experiments from SQLite and results/."""
    rows: List[Dict[str, Any]] = []
    for p in list_experiment_files():
        if p.name in {"domain_shift_investigation.json"}:
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            if "history" not in d:
                continue
            hist = d.get("history", [])
            last = hist[-1] if hist else {}
            cfg = d.get("config", {})
            algo = cfg.get("algorithm", "FedAvg")
            ds_name = cfg.get("dataset", "SyntheticDomainDataset")
            exp_seed = int(cfg.get("seed", 42))
            part = d.get("partition_type", cfg.get("partition", "unknown"))
            name = d.get("experiment_name", p.stem)
            if search and search.lower() not in name.lower() and search.lower() not in p.stem.lower():
                continue
            if algorithm and algorithm.lower() != algo.lower():
                continue
            if dataset and dataset.lower() != ds_name.lower():
                continue
            if seed is not None and exp_seed != seed:
                continue
            if partition and partition.lower() not in part.lower():
                continue

            rows.append(
                {
                    "experiment_id": p.stem,
                    "filename": p.name,
                    "experiment_name": name,
                    "algorithm": algo,
                    "dataset": cfg.get("dataset", "SyntheticDomainDataset"),
                    "device": d.get("device", "cpu"),
                    "model_name": cfg.get("model_name", "SimpleCNN"),
                    "num_clients": cfg.get("num_clients", 0),
                    "rounds": len(hist),
                    "seed": cfg.get("seed", 42),
                    "partition": part,
                    "use_domain_shift": cfg.get("use_domain_shift", False),
                    "final_accuracy": d.get("final_accuracy", last.get("test_accuracy", 0.0)),
                    "macro_f1": d.get("final_test_metrics", {}).get("macro_f1", last.get("macro_f1", 0.0)),
                    "final_train_loss": last.get("train_loss", 0.0),
                    "total_upload_mb": d.get("total_upload_mb", 0.0),
                    "total_broadcast_mb": d.get("total_broadcast_mb", 0.0),
                    "total_comm_mb": d.get("total_comm_mb", 0.0),
                    "total_time_sec": d.get("total_time_sec", 0.0),
                    "checkpoint_file": Path(cfg.get("checkpoint_path", "")).name or None,
                    "status": "completed",
                    "mtime": p.stat().st_mtime,
                }
            )
        except Exception:
            continue

    if sort_by == "accuracy_desc":
        rows.sort(key=lambda r: r["final_accuracy"], reverse=True)
    elif sort_by == "accuracy_asc":
        rows.sort(key=lambda r: r["final_accuracy"])
    elif sort_by == "comm_asc":
        rows.sort(key=lambda r: r["total_comm_mb"])
    else:
        rows.sort(key=lambda r: r["mtime"], reverse=True)

    total = len(rows)
    start_idx = max(0, (page - 1) * page_size)
    paged = rows[start_idx : start_idx + page_size]
    for r in paged:
        r.pop("mtime", None)
    return {"experiments": paged, "total": total, "page": page, "page_size": page_size}


def _trim_process_memory() -> None:
    """Release Python objects and ask glibc on Linux containers to return freed heap pages."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _run_live_simulation(req: SimulationRequest, exp_id: str) -> None:
    global _sim_state
    try:
        set_seed(req.seed, single_thread=True)
        device = get_device(prefer_gpu=True)
        if device.type == "cpu" and hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = False
        log_experiment(exp_id, f"Initialized {req.algorithm} ({req.model_name}) on {device} (seed={req.seed}).")

        in_channels, num_classes, image_size = 3, 10, 32
        val_ratio = 0.2
        total_pool = int(round((req.num_clients * req.samples_per_client) / (1.0 - val_ratio)))
        train_sub, val_sub, test_ds = load_synthetic_splits(
            num_train_pool=total_pool,
            num_test=200,
            val_ratio=val_ratio,
            num_classes=num_classes,
            in_channels=in_channels,
            image_size=image_size,
            seed=req.seed,
        )
        val_loader = DataLoader(val_sub, batch_size=req.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=req.batch_size, shuffle=False)

        client_datasets = build_federated_partitions(
            train_sub,
            num_clients=req.num_clients,
            partition=req.partition,
            alpha=req.dirichlet_alpha,
            beta=req.quantity_beta,
            use_domain_shift=req.use_domain_shift,
            seed=req.seed,
        )
        class_histograms = {
            f"client_{cid}": compute_class_histogram(client_datasets[cid], num_classes)
            for cid in range(req.num_clients)
        }

        hetero_cycle = ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
        model_names_per_client = [
            hetero_cycle[cid % len(hetero_cycle)] if req.model_name == "HeterogeneousMix" else req.model_name
            for cid in range(req.num_clients)
        ]

        comm = CommunicationTracker()
        history: List[Dict[str, Any]] = []
        client_history: List[Dict[str, Any]] = []
        best_val_acc = -1.0
        best_state_dict = None
        best_round = 0
        matrix_bundle: Dict[str, Any] = {}
        start_t = time.perf_counter()
        final_test_metrics: Dict[str, Any] = {}

        if req.algorithm == "FedAvg":
            base_model_name = req.model_name
            global_model = build_model(base_model_name, in_channels=in_channels, num_classes=num_classes)
            server = FedAvgServer(global_model, device=device)
            # Share one worker model across sequential clients to minimize peak RAM on cloud containers.
            worker_model = build_model(base_model_name, in_channels=in_channels, num_classes=num_classes)
            clients = [
                FedAvgClient(
                    client_id=cid,
                    model=worker_model,
                    train_dataset=client_datasets[cid],
                    batch_size=req.batch_size,
                    lr=req.lr,
                    optimizer_name=req.optimizer,
                    num_classes=num_classes,
                    seed=req.seed,
                    device=device,
                )
                for cid in range(req.num_clients)
            ]

            for r in range(1, req.rounds + 1):
                if _sim_stop_event.is_set():
                    with _sim_lock:
                        _sim_state["status"] = "stopped"
                        _sim_state["message"] = f"Stopped by user at round {r - 1}."
                    update_experiment_record(exp_id, status="stopped")
                    log_experiment(exp_id, f"Stopped by user at round {r - 1}.")
                    return

                r_start = time.perf_counter()
                global_weights = server.global_model.state_dict()
                payloads = []
                last_round_feats = []
                for idx, client in enumerate(clients):
                    if _sim_stop_event.is_set():
                        with _sim_lock:
                            _sim_state["status"] = "stopped"
                            _sim_state["message"] = f"Stopped by user during round {r}."
                        update_experiment_record(exp_id, status="stopped")
                        log_experiment(exp_id, f"Stopped by user during round {r} (client {idx + 1}/{len(clients)}).")
                        return
                    client.set_weights(global_weights)
                    p = client.local_train(local_epochs=req.local_epochs)
                    c_eval = client.evaluate(val_loader)
                    if req.instrument and r == req.rounds:
                        last_round_feats.append(extract_client_representations([client], val_loader, device)[0])
                    client_history.append(
                        {
                            "round": r,
                            "client_id": client.client_id,
                            "num_samples": client.num_samples,
                            "train_loss": round(p["train_loss"], 4),
                            "train_accuracy": round(p.get("train_accuracy", 0.0), 4),
                            "local_val_accuracy": round(c_eval["accuracy"], 4),
                            "local_test_accuracy": None,
                            "local_val_loss": round(c_eval["loss"], 4),
                        }
                    )
                    payloads.append(p)
                    _trim_process_memory()
                    step_pct = round((((r - 1) + (idx + 1) / len(clients)) / req.rounds) * 100.0, 1)
                    with _sim_lock:
                        _sim_state["current_round"] = r
                        _sim_state["progress_pct"] = step_pct
                        _sim_state["message"] = (
                            f"Round {r}/{req.rounds} — Client {idx + 1}/{len(clients)} "
                            f"(loss={p['train_loss']:.3f}, val_acc={c_eval['accuracy']*100:.1f}%)"
                        )

                if req.instrument and r == req.rounds and last_round_feats:
                    matrix_bundle = compute_matrix_bundle(np.stack(last_round_feats, axis=0))
                    del last_round_feats

                agg = server.aggregate(payloads)
                up_bytes = sum(p["bytes_sent"] for p in payloads)
                down_bytes = agg["bytes_broadcast"]
                avg_loss = sum(p["train_loss"] for p in payloads) / max(1, len(payloads))
                payloads.clear()
                _trim_process_memory()
                comm_rec = comm.record_round(r, up_bytes, down_bytes)

                val_m = evaluate_classifier(server.global_model, val_loader, device, num_classes=num_classes)
                if val_m["accuracy"] > best_val_acc:
                    best_val_acc = val_m["accuracy"]
                    best_state_dict = {k: v.clone() for k, v in server.global_model.state_dict().items()}
                    best_round = r

                row = {
                    "round": r,
                    "train_loss": round(avg_loss, 4),
                    "val_accuracy": round(val_m["accuracy"], 4),
                    "val_loss": round(val_m["loss"], 4),
                    "test_accuracy": None,
                    "test_loss": None,
                    "macro_f1": round(val_m["macro_f1"], 4),
                    **{k: v for k, v in comm_rec.items() if k != "round"},
                    "round_time_sec": round(time.perf_counter() - r_start, 4),
                }
                history.append(row)
                log_experiment(exp_id, f"Round {r}/{req.rounds}: loss={row['train_loss']}, val_acc={row['val_accuracy']:.4f}")

                with _sim_lock:
                    _sim_state["current_round"] = r
                    _sim_state["progress_pct"] = round((r / req.rounds) * 100.0, 1)
                    _sim_state["history"] = list(history)
                    _sim_state["message"] = f"Round {r}/{req.rounds} — Val Acc: {row['val_accuracy']*100:.1f}%"

            if best_state_dict is not None:
                server.global_model.load_state_dict(best_state_dict)
            final_test_metrics = evaluate_classifier(server.global_model, test_loader, device, num_classes=num_classes)
            ckpt_model_name = base_model_name
            ckpt_state = server.global_model.state_dict()
        else:
            x_pub, y_pub = next(iter(val_loader))
            if req.algorithm == "FCCL":
                srv = FCCLServer(num_classes=num_classes)
                clients = [
                    FCCLClient(cid, create_client_profile(model_names_per_client[cid], in_channels=in_channels, num_classes=num_classes), client_datasets[cid], batch_size=req.batch_size, lr=req.lr, device=device)
                    for cid in range(req.num_clients)
                ]
                for c in clients:
                    c.pretrain_intra_teacher(epochs=1)
            elif req.algorithm == "FCCL+":
                srv = FCCLPlusServer(num_classes=num_classes)
                clients = [
                    FCCLPlusClient(cid, create_client_profile(model_names_per_client[cid], in_channels=in_channels, num_classes=num_classes), client_datasets[cid], batch_size=req.batch_size, lr=req.lr, device=device)
                    for cid in range(req.num_clients)
                ]
            elif req.algorithm == "FedHARM":
                srv = FedHARMServer()
                clients = [
                    FedHARMClient(cid, create_client_profile(model_names_per_client[cid], in_channels=in_channels, num_classes=num_classes), client_datasets[cid], batch_size=req.batch_size, lr=req.lr, device=device)
                    for cid in range(req.num_clients)
                ]
            elif req.algorithm == "FedFoA":
                proj_dim = 32
                ssl_bs = max(req.batch_size, proj_dim)
                srv = FedFoAServer(proj_dim=proj_dim)
                clients = [
                    FedFoAClient(cid, create_client_profile(model_names_per_client[cid], in_channels=in_channels, num_classes=num_classes, feat_dim=proj_dim), client_datasets[cid], batch_size=ssl_bs, lr=req.lr, device=device)
                    for cid in range(req.num_clients)
                ]
            else:
                raise ValueError(f"Unsupported algorithm: {req.algorithm}")

            fedfoa_pool = None
            for r in range(1, req.rounds + 1):
                if _sim_stop_event.is_set():
                    with _sim_lock:
                        _sim_state["status"] = "stopped"
                        _sim_state["message"] = f"Stopped by user at round {r - 1}."
                    update_experiment_record(exp_id, status="stopped")
                    return

                r_start = time.perf_counter()
                up_bytes, down_bytes = 0, 0
                avg_loss = 0.0

                if req.algorithm == "FCCL":
                    sigs = [c.compute_public_logits(x_pub) for c in clients]
                    up_bytes = sum(int(s.numel() * s.element_size()) for s in sigs)
                    z_bar = srv.aggregate_logits(sigs)
                    down_bytes = int(z_bar.numel() * z_bar.element_size()) * req.num_clients
                    losses = []
                    for c in clients:
                        col_m = c.collaborative_step(x_pub, z_bar)
                        l1 = float(col_m["l_col"] if isinstance(col_m, dict) else col_m)
                        l2 = float(c.local_continual_step(epochs=req.local_epochs))
                        losses.append(0.5 * (l1 + l2))
                    avg_loss = sum(losses) / max(1, len(losses))
                elif req.algorithm == "FCCL+":
                    sigs = [c.compute_public_signals(x_pub) for c in clients]
                    logits_list = [s[0] for s in sigs]
                    sims_list = [s[1] for s in sigs]
                    up_bytes = sum(int(lg.numel() * 4 + sm.numel() * 4) for lg, sm in sigs)
                    z_bar, s_bar = srv.aggregate_signals(logits_list, sims_list)
                    down_bytes = int(z_bar.numel() * 4 + s_bar.numel() * 4) * req.num_clients
                    losses = []
                    for c in clients:
                        col_m = c.collaborative_step(x_pub, z_bar, s_bar)
                        l1 = float(col_m["l_colla"] if isinstance(col_m, dict) else col_m)
                        l2 = float(c.local_fntd_step(epochs=req.local_epochs))
                        losses.append(0.5 * (l1 + l2))
                    avg_loss = sum(losses) / max(1, len(losses))
                elif req.algorithm == "FedHARM":
                    losses = []
                    for c in clients:
                        losses.append(float(c.local_train_private(epochs=req.local_epochs)))
                    descs = [c.extract_shared_descriptors(x_pub, y_pub) for c in clients]
                    up_bytes = sum(int(d.numel() * d.element_size()) for d in descs)
                    g_desc = srv.aggregate_descriptors(descs)
                    down_bytes = int(g_desc.numel() * g_desc.element_size()) * req.num_clients
                    for c in clients:
                        c.align_on_shared(x_pub, y_pub, g_desc)
                    avg_loss = sum(losses) / max(1, len(losses))
                elif req.algorithm == "FedFoA":
                    r_mats = []
                    losses = []
                    for c in clients:
                        out = c.local_ssl_epoch(server_r_pool=fedfoa_pool, warmup=(r == 1))
                        up_bytes += int(out["bytes_uploaded"])
                        down_bytes += int(out["bytes_downloaded"])
                        losses.append(float(out.get("train_loss", 0.0)))
                        r_mats.append(out["r_bar"])
                    fedfoa_pool = srv.update_pool(r_mats)
                    avg_loss = sum(losses) / max(1, len(losses))

                comm_rec = comm.record_round(r, up_bytes, down_bytes)

                val_accs, val_losses, val_f1s = [], [], []
                for idx, c in enumerate(clients):
                    c_val = evaluate_classifier(c.model, val_loader, device, num_classes=num_classes)
                    val_accs.append(c_val["accuracy"])
                    val_losses.append(c_val["loss"])
                    val_f1s.append(c_val["macro_f1"])
                    client_history.append(
                        {
                            "round": r,
                            "client_id": idx,
                            "num_samples": len(client_datasets[idx]),
                            "train_loss": round(avg_loss, 4),
                            "local_val_accuracy": round(c_val["accuracy"], 4),
                            "local_test_accuracy": None,
                            "local_val_loss": round(c_val["loss"], 4),
                        }
                    )

                mean_val_acc = float(np.mean(val_accs))
                mean_val_loss = float(np.mean(val_losses))
                mean_val_f1 = float(np.mean(val_f1s))
                if mean_val_acc > best_val_acc:
                    best_val_acc = mean_val_acc
                    best_round = r

                row = {
                    "round": r,
                    "train_loss": round(avg_loss, 4),
                    "val_accuracy": round(mean_val_acc, 4),
                    "val_loss": round(mean_val_loss, 4),
                    "test_accuracy": None,
                    "test_loss": None,
                    "macro_f1": round(mean_val_f1, 4),
                    **{k: v for k, v in comm_rec.items() if k != "round"},
                    "round_time_sec": round(time.perf_counter() - r_start, 4),
                }
                history.append(row)
                log_experiment(exp_id, f"[{req.algorithm}] Round {r}/{req.rounds}: loss={row['train_loss']}, val_acc={row['val_accuracy']:.4f}")
                with _sim_lock:
                    _sim_state["current_round"] = r
                    _sim_state["progress_pct"] = round((r / req.rounds) * 100.0, 1)
                    _sim_state["history"] = list(history)
                    _sim_state["message"] = f"[{req.algorithm}] Round {r}/{req.rounds} — Mean Val Acc: {mean_val_acc*100:.1f}%"

            # Final held-out test evaluation aggregated across client models
            test_evals = [evaluate_classifier(c.model, test_loader, device, num_classes=num_classes) for c in clients]
            final_test_metrics = {
                "accuracy": round(float(np.mean([m["accuracy"] for m in test_evals])), 4),
                "loss": round(float(np.mean([m["loss"] for m in test_evals])), 4),
                "balanced_accuracy": round(float(np.mean([m["balanced_accuracy"] for m in test_evals])), 4),
                "macro_precision": round(float(np.mean([m["macro_precision"] for m in test_evals])), 4),
                "macro_recall": round(float(np.mean([m["macro_recall"] for m in test_evals])), 4),
                "macro_f1": round(float(np.mean([m["macro_f1"] for m in test_evals])), 4),
            }
            ckpt_model_name = model_names_per_client[0]
            ckpt_state = clients[0].model.state_dict()

        cfg_dump = req.model_dump()
        cfg_hash = hashlib.sha1(json.dumps(cfg_dump, sort_keys=True).encode()).hexdigest()[:6]
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = f"exp_{req.algorithm.lower().replace('+', 'plus')}_{req.model_name.lower()}_{req.partition}_r{req.rounds}_{cfg_hash}_{ts}"
        out_name = f"{stem}.json"
        ckpt_name = f"{stem}.pt"

        result_payload: Dict[str, Any] = {
            "experiment_id": exp_id,
            "experiment_name": req.experiment_name or stem,
            "device": str(device),
            "partition_type": "label_skew_non_iid" if req.partition == "dirichlet" else req.partition,
            "metadata": {
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "config_hash": cfg_hash,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            "config": cfg_dump,
            "class_histograms": class_histograms,
            "best_val_round": best_round,
            "best_val_accuracy": round(best_val_acc, 4),
            "final_test_metrics": final_test_metrics,
            "final_accuracy": round(final_test_metrics["accuracy"], 4),
            "total_time_sec": round(time.perf_counter() - start_t, 4),
            **comm.summary(),
            "history": history,
            "client_history": client_history,
        }
        if matrix_bundle:
            result_payload["matrices"] = {
                k: [[None if np.isnan(x) else round(float(x), 4) for x in row] for row in v]
                for k, v in matrix_bundle["matrices"].items()
            }
            result_payload["matrix_validity_masks"] = {
                k: mv.tolist() for k, mv in matrix_bundle["validity_masks"].items()
            }
            result_payload["matrix_metadata"] = matrix_bundle["metadata"]

        save_json(result_payload, str(RESULTS_DIR / out_name))
        save_checkpoint(
            {
                "round": len(history),
                "model_name": ckpt_model_name,
                "config": cfg_dump,
                "model_state_dict": ckpt_state,
            },
            str(EXP_DIR / ckpt_name),
        )

        update_experiment_record(
            exp_id,
            status="completed",
            result_file=out_name,
            checkpoint_file=ckpt_name,
            matrix_metadata=matrix_bundle.get("metadata") if matrix_bundle else None,
        )
        log_experiment(exp_id, f"Completed. Test acc={result_payload['final_accuracy']:.4f}. Saved {out_name}.")

        with _sim_lock:
            _sim_state["status"] = "completed"
            _sim_state["result_file"] = out_name
            _sim_state["message"] = f"Completed {req.rounds} rounds ({out_name})."
    except Exception as exc:
        log_experiment(exp_id, f"Error: {exc}")
        update_experiment_record(exp_id, status="error", error_log=str(exc))
        with _sim_lock:
            _sim_state["status"] = "error"
            _sim_state["error"] = str(exc)
            _sim_state["message"] = f"Simulation error: {exc}"
    finally:
        _trim_process_memory()


def start_simulation(req: SimulationRequest) -> Dict[str, Any]:
    """Validate configuration and launch a background federated simulation thread."""
    global _sim_thread
    if req.algorithm == "FedAvg" and req.model_name == "HeterogeneousMix":
        raise HTTPException(
            status_code=400,
            detail="FedAvg requires homogeneous model architectures and cannot run with HeterogeneousMix.",
        )
    with _sim_lock:
        if _sim_state["status"] == "running":
            raise HTTPException(status_code=409, detail="A simulation is already running.")
        exp_id = f"exp_{uuid.uuid4().hex[:8]}"
        env_meta = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
        }
        create_experiment_record(
            exp_id=exp_id,
            name=req.experiment_name or f"{req.algorithm}_{req.model_name}_{req.partition}",
            algorithm=req.algorithm,
            dataset=req.dataset,
            model_name=req.model_name,
            seed=req.seed,
            config=req.model_dump(),
            environment=env_meta,
            status="running",
        )
        _sim_stop_event.clear()
        _sim_state.update(
            {
                "status": "running",
                "experiment_id": exp_id,
                "current_round": 0,
                "total_rounds": req.rounds,
                "active_clients": req.num_clients,
                "progress_pct": 0.0,
                "message": f"Starting {exp_id}: {req.algorithm} ({req.model_name}, {req.num_clients} clients)...",
                "config": req.model_dump(),
                "history": [],
                "error": None,
                "result_file": None,
            }
        )
        _sim_thread = threading.Thread(target=_run_live_simulation, args=(req, exp_id), daemon=True)
        _sim_thread.start()
        return dict(_sim_state)


def stop_simulation() -> Dict[str, Any]:
    """Signal an active background simulation to stop after the current step."""
    with _sim_lock:
        if _sim_state["status"] != "running":
            return dict(_sim_state)
        _sim_stop_event.set()
        _sim_state["message"] = "Stop requested — halting after current step..."
        return dict(_sim_state)


def get_simulation_status() -> Dict[str, Any]:
    """Return a snapshot of the live simulation progress state."""
    with _sim_lock:
        return dict(_sim_state)


def reproduce_experiment(experiment_id: str) -> Dict[str, Any]:
    """Re-run an existing experiment from its stored configuration."""
    target = safe_resolve(RESULTS_DIR, f"{experiment_id}.json")
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)
    cfg = data.get("config", {})
    req = SimulationRequest(
        experiment_name=f"{data.get('experiment_name', experiment_id)}_repro",
        algorithm=cfg.get("algorithm", "FedAvg"),
        num_clients=int(cfg.get("num_clients", 4)),
        rounds=int(cfg.get("rounds", 5)),
        local_epochs=int(cfg.get("local_epochs", 2)),
        batch_size=int(cfg.get("batch_size", 32)),
        lr=float(cfg.get("lr", 0.01)),
        optimizer=cfg.get("optimizer", "SGD"),
        partition=cfg.get("partition", "dirichlet"),
        dirichlet_alpha=float(cfg.get("dirichlet_alpha", 0.5)),
        use_domain_shift=bool(cfg.get("use_domain_shift", False)),
        model_name=cfg.get("model_name", "SimpleCNN"),
        dataset=cfg.get("dataset", "SyntheticDomainDataset"),
        samples_per_client=int(cfg.get("samples_per_client", 200)),
        seed=int(cfg.get("seed", 42)),
    )
    return start_simulation(req)


def delete_experiment(experiment_id: str, confirm: bool) -> Dict[str, Any]:
    """Delete a non-baseline experiment record and result JSON when confirmed."""
    if not confirm:
        raise HTTPException(status_code=400, detail="Explicit confirmation (confirm=true) is required.")
    if experiment_id in {"prototype_run", "prototype_instrumented_run", "exp_proto_001", "exp_proto_inst_002"}:
        raise HTTPException(status_code=403, detail="Baseline reference experiments cannot be deleted.")
    rec = get_experiment_record(experiment_id)
    deleted_db = delete_experiment_record(experiment_id)
    json_path = RESULTS_DIR / f"{experiment_id}.json"
    deleted_file = False
    if json_path.exists() and json_path.is_file():
        json_path.unlink()
        deleted_file = True
    if not deleted_db and not deleted_file and not rec:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    return {"deleted": True, "experiment_id": experiment_id}
