"""Ablation runners for FCCL+, FedFoA, FedHARM, and MAPSeg (Part B & Part E)."""

import copy
import time
import uuid
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_four_way_splits, load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.experiments.benchmark.runner import (
    _eval_client_list,
    _fit_and_eval_linear_probe,
    _linear_probe_accuracy,
    build_data_protocol_metadata,
    compute_dataset_fingerprint,
    get_git_commit_hash,
)
from src.simulation.evaluation import evaluate_pooled_classifiers
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.utils import get_device, save_json, set_seed
from src.implementation.fccl_plus.fccl_plus import (
    FCCLPlusClient,
    FCCLPlusServer,
    compute_instance_similarity,
    fccm_cross_correlation,
    fccm_loss,
    fisl_loss,
    fntd_loss,
)
from src.implementation.fedfoa.fedfoa import (
    FedFoAClient,
    FedFoAServer,
    feature_calibration_loss,
    nt_xent_contrastive_loss,
    qr_factorize_features,
)
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer, extract_grad_topk_descriptor
from src.implementation.mapseg.mapseg import (
    FedMAPSegClient,
    FedMAPSegServer,
    MAPSegModel,
    SyntheticVolumetricSegDataset,
    apply_3d_patch_mask,
    evaluate_segmentation_3d,
    glc_cosine_loss,
    hybrid_ce_dice_loss,
    masked_mae_loss,
    update_ema_teacher,
)


def _record(
    method: str,
    variant: str,
    seed: int,
    fp: str,
    cfg: Dict[str, Any],
    metrics: Dict[str, Any],
    data_protocol: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    out = {
        "experiment_id": f"ablate_{method.lower().replace('+', 'plus')}_{variant}_s{seed}_{uuid.uuid4().hex[:6]}",
        "method": method,
        "variant": variant,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "dataset_fingerprint": fp,
        "config": cfg,
        "metrics": metrics,
        "status": "completed",
    }
    if data_protocol is not None:
        out["data_protocol"] = data_protocol
    return out


def run_fccl_plus_ablation(seed: int = 42, rounds: int = 2, samples_per_client: int = 40) -> List[Dict[str, Any]]:
    """Run FCCL+ ablations: full, without_fccm, without_fisl, without_fntd, without_private_ce."""
    variants = ["full_fccl_plus", "without_fccm", "without_fisl", "without_fntd", "without_private_ce"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        device = get_device(prefer_gpu=False)
        train_sub, proxy_sub, val_sub, test_ds = load_synthetic_four_way_splits(
            num_train_pool=120, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=seed, proxy_labeled=False
        )
        fp = compute_dataset_fingerprint(train_sub)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="dirichlet", seed=seed)
        x_pub = next(iter(DataLoader(proxy_sub, batch_size=min(16, len(proxy_sub)), shuffle=False)))
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        srv = FCCLPlusServer(num_classes=10)
        clients = [
            FCCLPlusClient(0, create_client_profile("SimpleCNN"), parts[0], batch_size=16, device=device),
            FCCLPlusClient(1, create_client_profile("MobileNetMini"), parts[1], batch_size=16, device=device),
        ]
        for _ in range(rounds):
            sigs = [c.compute_public_signals(x_pub) for c in clients]
            z_bar, s_bar = srv.aggregate_signals([s[0] for s in sigs], [s[1] for s in sigs])
            for c in clients:
                # Collaborative step ablation
                if not (var == "without_fccm" and var == "without_fisl"):
                    opt = torch.optim.Adam(c.model.parameters(), lr=c.lr)
                    c.model.train()
                    opt.zero_grad()
                    h_i, z_i = c.model.forward_features(x_pub.to(device))
                    loss_c = torch.tensor(0.0, device=device)
                    if var != "without_fccm":
                        loss_c = loss_c + fccm_loss(fccm_cross_correlation(z_i, z_bar.to(device)), lam=c.lam)
                    if var != "without_fisl":
                        loss_c = loss_c + c.omega * fisl_loss(compute_instance_similarity(h_i, mu=c.mu), s_bar.to(device))
                    loss_c.backward()
                    opt.step()
                # Local step ablation
                opt_l = torch.optim.Adam(c.model.parameters(), lr=c.lr)
                c.model.train()
                for x, y in c.train_loader:
                    x, y = x.to(device), y.to(device)
                    opt_l.zero_grad()
                    z_s = c.model(x)
                    with torch.no_grad():
                        z_t = c.prev_teacher(x)
                    loss_l = torch.tensor(0.0, device=device)
                    if var != "without_private_ce":
                        loss_l = loss_l + F.cross_entropy(z_s, y)
                    if var != "without_fntd":
                        loss_l = loss_l + fntd_loss(z_s, z_t, y, tau=c.tau)
                    loss_l.backward()
                    opt_l.step()
                c.prev_teacher = copy.deepcopy(c.model).eval()
        m = _eval_client_list(clients, test_loader, device)
        proto = build_data_protocol_metadata(
            dataset_name="SyntheticDomainDataset",
            dataset_version="1.0_synthetic",
            split_proportions={"train": 0.7, "proxy": 0.1, "val": 0.2},
            split_seed=seed,
            partition_method="dirichlet",
            method="FCCL+",
            sample_counts={"train": len(train_sub), "proxy": len(proxy_sub), "val": len(val_sub), "test": len(test_ds)},
            dataset_fingerprint=fp,
        )
        out.append(_record("FCCL+", var, seed, fp, {"rounds": rounds, "variant": var}, {"accuracy": m["mean_client_accuracy"]}, data_protocol=proto))
    return out


def run_fedfoa_ablation(seed: int = 42, rounds: int = 2) -> List[Dict[str, Any]]:
    """Run FedFoA ablations: contrastive_only, calibration_only, full, lambda sweep, client count sweep."""
    configs = [
        ("contrastive_only", True, False, 0.01, 2),
        ("calibration_only", False, True, 0.01, 2),
        ("full_fedfoa", True, True, 0.01, 2),
        ("lambda_0.1", True, True, 0.1, 2),
        ("clients_3", True, True, 0.01, 3),
    ]
    out: List[Dict[str, Any]] = []
    for var, use_lc, use_la, lam, k in configs:
        set_seed(seed, single_thread=False)
        device = get_device(prefer_gpu=False)
        train_sub, val_sub, test_ds = load_synthetic_splits(num_train_pool=k * 50, num_test=40, val_ratio=0.2, seed=seed)
        fp = compute_dataset_fingerprint(train_sub)
        parts = build_federated_partitions(train_sub, num_clients=k, partition="iid", seed=seed)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        srv = FedFoAServer(proj_dim=32)
        clients = [FedFoAClient(i, create_client_profile("SimpleCNN", feat_dim=32), parts[i], batch_size=32, lam=lam, device=device) for i in range(k)]
        pool = None
        for r_idx in range(rounds):
            r_mats = []
            for c in clients:
                c.model.train()
                opt = torch.optim.SGD(c.model.parameters(), lr=c.lr, momentum=0.9)
                r_acc = None
                batches = 0
                for x, _ in c.loader:
                    v1, v2 = c._augment(x.to(device))
                    opt.zero_grad()
                    z1, _ = c.model.forward_features(v1)
                    z2, _ = c.model.forward_features(v2)
                    _, r_cur = qr_factorize_features(z1.detach())
                    r_acc = r_cur if r_acc is None else (r_acc + r_cur)
                    loss = torch.tensor(0.0, device=device)
                    if use_lc:
                        loss = loss + nt_xent_contrastive_loss(z1, z2, tau=c.tau)
                    if use_la and pool:
                        r_hat = torch.stack(pool, dim=0).mean(dim=0).to(device)
                        loss = loss + lam * feature_calibration_loss(z1, r_hat)
                    if not use_lc and not (use_la and pool):
                        loss = nt_xent_contrastive_loss(z1, z2, tau=c.tau)
                    loss.backward()
                    opt.step()
                    batches += 1
                if batches == 0 or r_acc is None:
                    raise RuntimeError(f"FedFoA ablation client {c.client_id} executed 0 batches.")
                r_mats.append((r_acc / batches).detach())
            pool = srv.update_pool(r_mats)
        probe_res = [
            _fit_and_eval_linear_probe(
                c.model, train_sub, DataLoader(val_sub, batch_size=32, shuffle=False), None, device, seed=seed + idx
            )
            for idx, c in enumerate(clients)
        ]
        probed_eval = evaluate_pooled_classifiers([p["probed_model"] for p in probe_res], test_loader, device, num_classes=10)
        pooled = probed_eval["pooled_metrics"]
        probe_acc = probed_eval["mean_client_accuracy"]
        proto = build_data_protocol_metadata(
            dataset_name="SyntheticDomainDataset",
            dataset_version="1.0_synthetic",
            split_proportions={"train": 0.8, "proxy": 0.0, "val": 0.2},
            split_seed=seed,
            partition_method="iid",
            method="FedFoA",
            sample_counts={"train": len(train_sub), "proxy": 0, "val": len(val_sub), "test": len(test_ds)},
            dataset_fingerprint=fp,
        )
        out.append(
            _record(
                "FedFoA",
                var,
                seed,
                fp,
                {
                    "use_lc": use_lc,
                    "use_la": use_la,
                    "lam": lam,
                    "clients": k,
                    "effective_batch_sizes": [c.effective_batch_size for c in clients],
                    "proj_dim": 32,
                },
                {
                    "linear_probe_accuracy": round(probe_acc, 6),
                    "macro_f1": pooled["macro_f1"],
                    "weighted_f1": pooled["weighted_f1"],
                    "confusion_matrix": pooled["confusion_matrix"],
                    "pooled_metrics": pooled,
                    "per_client": probed_eval["per_client"],
                },
                data_protocol=proto,
            )
        )
    return out


def run_fedharm_ablation(seed: int = 42, rounds: int = 2) -> List[Dict[str, Any]]:
    """Run FedHARM ablations: without_alignment, without_iterative_refinement, cosine_only, full_fedharm."""
    variants = ["without_alignment", "without_iterative_refinement", "cosine_only", "full_fedharm"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        device = get_device(prefer_gpu=False)
        train_sub, proxy_sub, val_sub, test_ds = load_synthetic_four_way_splits(
            num_train_pool=136, num_test=40, val_ratio=0.2, proxy_ratio=0.1, seed=seed, proxy_labeled=True
        )
        fp = compute_dataset_fingerprint(train_sub)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="dirichlet", seed=seed)
        x_s, y_s = next(iter(DataLoader(proxy_sub, batch_size=min(8, len(proxy_sub)), shuffle=False)))
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        srv = FedHARMServer()
        clients = [
            FedHARMClient(0, create_client_profile("ResNetMini"), parts[0], alpha=0.0 if var == "cosine_only" else 0.5, device=device),
            FedHARMClient(1, create_client_profile("MobileNetMini"), parts[1], alpha=0.0 if var == "cosine_only" else 0.5, device=device),
        ]
        eff_rounds = 1 if var == "without_iterative_refinement" else rounds
        for _ in range(eff_rounds):
            for c in clients:
                c.local_train_private(epochs=1)
            if var != "without_alignment":
                g_desc = srv.aggregate_descriptors([c.extract_shared_descriptors(x_s, y_s) for c in clients])
                for c in clients:
                    c.align_on_shared(x_s, y_s, g_desc)
        m = _eval_client_list(clients, test_loader, device)
        proto = build_data_protocol_metadata(
            dataset_name="SyntheticDomainDataset",
            dataset_version="1.0_synthetic",
            split_proportions={"train": 0.7, "proxy": 0.1, "val": 0.2},
            split_seed=seed,
            partition_method="dirichlet",
            method="FedHARM",
            sample_counts={"train": len(train_sub), "proxy": len(proxy_sub), "val": len(val_sub), "test": len(test_ds)},
            dataset_fingerprint=fp,
        )
        out.append(_record("FedHARM", var, seed, fp, {"rounds": eff_rounds, "variant": var}, {"accuracy": m["mean_client_accuracy"]}, data_protocol=proto))
    return out


def run_mapseg_ablation(seed: int = 42) -> List[Dict[str, Any]]:
    """Run 3D MAPSeg component smoke ablation recording parameter & prediction deltas."""
    variants = ["without_mae", "without_mpl", "without_glc", "full_mapseg"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        ds = SyntheticVolumetricSegDataset(num_samples=2, volume_size=32, num_classes=3, seed=seed)
        vols = torch.stack([ds[i][0] for i in range(2)], dim=0)
        masks = torch.stack([ds[i][1] for i in range(2)], dim=0)
        fp = compute_dataset_fingerprint(ds)
        model = MAPSegModel(in_channels=1, base_channels=8, num_classes=3)
        init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            init_preds = model(vols).argmax(dim=1)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        mae_steps = 0 if var == "without_mae" else 1
        mpl_steps = 0 if var == "without_mpl" else 1
        if var != "without_mae":
            opt.zero_grad()
            masked, voxel_mask = apply_3d_patch_mask(vols, patch_size=8, mask_ratio=0.70)
            masked_mae_loss(model.forward_mae(masked), vols, voxel_mask).backward()
            opt.step()
        client = FedMAPSegClient(0, model)
        if var != "without_mpl":
            opt.zero_grad()
            with torch.no_grad():
                pseudo = client.teacher(vols).argmax(dim=1)
            x_in, _ = apply_3d_patch_mask(vols, patch_size=8, mask_ratio=0.70)
            logits_m, chi_loc, chi_glo = client.student.forward_glc(x_in, vols)
            loss = 0.5 * hybrid_ce_dice_loss(logits_m, pseudo)
            if var != "without_glc":
                loss = loss + 0.025 * glc_cosine_loss(chi_loc, chi_glo)
            loss.backward()
            opt.step()
            update_ema_teacher(client.teacher, client.student)
        with torch.no_grad():
            teacher_logits = client.teacher(vols)
            student_logits = client.student(vols)
            teacher_preds = teacher_logits.argmax(dim=1)
            student_preds = student_logits.argmax(dim=1)
            seg_m = evaluate_segmentation_3d(teacher_logits, masks, num_classes=3)
            student_delta = max(
                float((p - init_state[n]).abs().max().item())
                for n, p in client.student.named_parameters()
            )
            teacher_delta = max(
                float((p - init_state[n]).abs().max().item())
                for n, p in client.teacher.named_parameters()
            )
            ts_diff_frac = float((teacher_preds != student_preds).float().mean().item())
            flipped_voxels = int((teacher_preds != init_preds).sum().item())
        proto = build_data_protocol_metadata(
            dataset_name="SyntheticVolumetricSegDataset",
            dataset_version="1.0_synthetic_3d",
            split_proportions={"train": 1.0, "proxy": 0.0, "val": 0.0},
            split_seed=seed,
            partition_method="synthetic_3d_uda",
            method="MAPSeg",
            sample_counts={"train": len(ds), "proxy": 0, "val": 0, "test": 0},
            dataset_fingerprint=fp,
        )
        ablation_cfg = {
            "volume_size": 32,
            "variant": var,
            "is_smoke_only": True,
            "mae_steps": mae_steps,
            "mpl_steps": mpl_steps,
            "source_warmup_steps": 0,
            "ema_alpha": 0.999,
            "glc_enabled": var != "without_glc",
        }
        out.append(
            _record(
                "MAPSeg",
                var,
                seed,
                fp,
                ablation_cfg,
                {
                    "dice_mean": seg_m["dice_mean"],
                    "iou_mean": seg_m["iou_mean"],
                    "student_param_delta": round(student_delta, 6),
                    "teacher_param_delta": round(teacher_delta, 6),
                    "teacher_student_pred_diff_fraction": round(ts_diff_frac, 6),
                    "teacher_flipped_voxels_from_init": flipped_voxels,
                    "ablation_config": ablation_cfg,
                },
                data_protocol=proto,
            )
        )
    return out


def run_all_ablations(seed: int = 42, output_path: str | None = None) -> Dict[str, Any]:
    """Run all 4 method ablation suites and optionally save JSON."""
    payload = {
        "suite": "ablation_studies",
        "git_commit": get_git_commit_hash(),
        "seed": seed,
        "fccl_plus": run_fccl_plus_ablation(seed=seed),
        "fedfoa": run_fedfoa_ablation(seed=seed),
        "fedharm": run_fedharm_ablation(seed=seed),
        "mapseg": run_mapseg_ablation(seed=seed),
    }
    if output_path:
        save_json(payload, output_path)
    return payload
