"""Ablation runners for FCCL+, FedFoA, FedHARM, and MAPSeg (Part B & Part E)."""

import copy
import time
import uuid
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.experiments.benchmark.runner import (
    _eval_client_list,
    _linear_probe_accuracy,
    compute_dataset_fingerprint,
    get_git_commit_hash,
)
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
    update_ema_teacher,
)


def _record(method: str, variant: str, seed: int, fp: str, cfg: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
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


def run_fccl_plus_ablation(seed: int = 42, rounds: int = 2, samples_per_client: int = 40) -> List[Dict[str, Any]]:
    """Run FCCL+ ablations: full, without_fccm, without_fisl, without_fntd, without_private_ce."""
    variants = ["full_fccl_plus", "without_fccm", "without_fisl", "without_fntd", "without_private_ce"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        device = get_device(prefer_gpu=False)
        train_sub, val_sub, test_ds = load_synthetic_splits(num_train_pool=100, num_test=40, val_ratio=0.2, seed=seed)
        fp = compute_dataset_fingerprint(train_sub)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="dirichlet", seed=seed)
        x_pub, _ = next(iter(DataLoader(val_sub, batch_size=16, shuffle=False)))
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
        out.append(_record("FCCL+", var, seed, fp, {"rounds": rounds, "variant": var}, {"accuracy": m["mean_client_accuracy"]}))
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
        train_sub, _, test_ds = load_synthetic_splits(num_train_pool=k * 50, num_test=40, val_ratio=0.2, seed=seed)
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
                r_mats.append((r_acc / max(1, batches)).detach())
            pool = srv.update_pool(r_mats)
        probe_acc = float(np.mean([_linear_probe_accuracy(c.model, train_sub, test_loader, device) for c in clients]))
        out.append(_record("FedFoA", var, seed, fp, {"use_lc": use_lc, "use_la": use_la, "lam": lam, "clients": k}, {"linear_probe_accuracy": round(probe_acc, 6)}))
    return out


def run_fedharm_ablation(seed: int = 42, rounds: int = 2) -> List[Dict[str, Any]]:
    """Run FedHARM ablations: without_alignment, without_iterative_refinement, cosine_only, full_fedharm."""
    variants = ["without_alignment", "without_iterative_refinement", "cosine_only", "full_fedharm"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        device = get_device(prefer_gpu=False)
        train_sub, val_sub, test_ds = load_synthetic_splits(num_train_pool=120, num_test=40, val_ratio=0.2, seed=seed)
        fp = compute_dataset_fingerprint(train_sub)
        parts = build_federated_partitions(train_sub, num_clients=2, partition="dirichlet", seed=seed)
        x_s, y_s = next(iter(DataLoader(val_sub, batch_size=8, shuffle=False)))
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
        out.append(_record("FedHARM", var, seed, fp, {"rounds": eff_rounds, "variant": var}, {"accuracy": m["mean_client_accuracy"]}))
    return out


def run_mapseg_ablation(seed: int = 42) -> List[Dict[str, Any]]:
    """Run 3D MAPSeg ablations: without_mae, without_mpl, without_glc, full_mapseg."""
    variants = ["without_mae", "without_mpl", "without_glc", "full_mapseg"]
    out: List[Dict[str, Any]] = []
    for var in variants:
        set_seed(seed, single_thread=False)
        ds = SyntheticVolumetricSegDataset(num_samples=2, volume_size=32, num_classes=3, seed=seed)
        vols = torch.stack([ds[i][0] for i in range(2)], dim=0)
        masks = torch.stack([ds[i][1] for i in range(2)], dim=0)
        fp = compute_dataset_fingerprint(ds)
        model = MAPSegModel(in_channels=1, base_channels=8, num_classes=3)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        if var != "without_mae":
            opt.zero_grad()
            masked, _ = apply_3d_patch_mask(vols, patch_size=8, mask_ratio=0.70)
            F.mse_loss(model.forward_mae(masked), vols).backward()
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
            seg_m = evaluate_segmentation_3d(client.teacher(vols), masks, num_classes=3)
        out.append(_record("MAPSeg", var, seed, fp, {"volume_size": 32, "variant": var}, {"dice_mean": seg_m["dice_mean"], "iou_mean": seg_m["iou_mean"]}))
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
