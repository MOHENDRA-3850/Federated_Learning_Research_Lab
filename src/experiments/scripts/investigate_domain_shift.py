"""Controlled investigation of the ~7% domain-shift accuracy failure (Part 8).

Runs controlled experiments isolating:
1. No domain shift (IID, no shift)
2. Mild domain shift (small bias/contrast, no channel permutation)
3. Moderate domain shift (full bias/contrast, no channel permutation)
4. Strong domain shift (full bias/contrast + channel permutation)
5. Label-skew only (Dirichlet alpha=0.5, no domain shift)
6. Domain-shift only (IID + full domain shift)
7. Combined label and domain shift (Dirichlet alpha=0.5 + full domain shift)
Plus diagnostic ablations on SNR (signal_amp vs noise_scale), rounds, and lr.
"""

from pathlib import Path
from typing import Any, Dict, List
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions, compute_class_histogram
from src.implementation.common.data import SyntheticDomainDataset, apply_domain_shift_tensor
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, save_json, set_seed
from src.simulation.client import FedAvgClient
from src.simulation.evaluation import evaluate_classifier
from src.simulation.server import FedAvgServer
from src.visualization.theme import SCIENTIFIC_COLORS as C, SERIES_PALETTE, apply_scientific_theme, save_figure, style_axes


class CustomShiftSubset(Dataset):
    """Applies configurable contrast, bias, and optional channel permutation."""

    def __init__(
        self,
        subset: Subset,
        domain_id: int,
        contrast_scale: float = 0.15,
        bias_scale: float = 0.25,
        permute_channels: bool = True,
    ):
        self.subset = subset
        self.domain_id = domain_id
        self.contrast_scale = contrast_scale
        self.bias_scale = bias_scale
        self.permute_channels = permute_channels

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        img, label = self.subset[idx]
        if self.domain_id <= 0:
            return img, label
        c = img.shape[0]
        contrast = 1.0 + self.contrast_scale * ((self.domain_id % 3) - 1)
        bias = self.bias_scale * (self.domain_id % 4)
        if self.permute_channels:
            perm = torch.tensor(np.roll(np.arange(c), self.domain_id % c), dtype=torch.long)
            img = img.index_select(dim=0, index=perm)
        return img * contrast + bias, label


def run_controlled_case(
    name: str,
    partition: str = "iid",
    alpha: float = 0.5,
    contrast_scale: float = 0.0,
    bias_scale: float = 0.0,
    permute_channels: bool = False,
    rounds: int = 5,
    local_epochs: int = 2,
    lr: float = 0.01,
    signal_amp: float = 0.65,
    noise_scale: float = 1.0,
    label_noise: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one controlled FedAvg domain-shift/partition diagnostic case."""
    set_seed(seed, single_thread=False)
    print(f"Running {name}...", flush=True)
    device = get_device(prefer_gpu=False)
    num_clients, num_classes = 4, 10
    samples_per_client, val_ratio = 200, 0.2
    total_pool = int(round((num_clients * samples_per_client) / (1.0 - val_ratio)))

    full_train = SyntheticDomainDataset(
        num_samples=total_pool, num_classes=num_classes, in_channels=3, image_size=32,
        noise_scale=noise_scale, signal_amp=signal_amp, label_noise=label_noise, seed=seed,
    )
    test_ds = SyntheticDomainDataset(
        num_samples=200, num_classes=num_classes, in_channels=3, image_size=32,
        noise_scale=noise_scale, signal_amp=signal_amp, label_noise=label_noise, seed=seed + 1000,
    )
    rng = np.random.default_rng(seed)
    indices = np.arange(total_pool)
    rng.shuffle(indices)
    val_size = int(round(total_pool * val_ratio))
    val_sub = Subset(full_train, indices[:val_size].tolist())
    train_sub = Subset(full_train, indices[val_size:].tolist())

    val_loader = DataLoader(val_sub, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    base_parts = build_federated_partitions(
        train_sub, num_clients=num_clients, partition=partition, alpha=alpha,
        use_domain_shift=False, seed=seed,
    )
    client_datasets = [
        CustomShiftSubset(
            base_parts[cid], domain_id=cid, contrast_scale=contrast_scale,
            bias_scale=bias_scale, permute_channels=permute_channels,
        )
        for cid in range(num_clients)
    ]

    # Build domain-matched test loaders for intra/inter domain evaluation
    domain_test_loaders = [
        DataLoader(
            CustomShiftSubset(test_ds, domain_id=cid, contrast_scale=contrast_scale,
                              bias_scale=bias_scale, permute_channels=permute_channels),
            batch_size=32, shuffle=False,
        )
        for cid in range(num_clients)
    ]

    server = FedAvgServer(build_model("SimpleCNN", in_channels=3, num_classes=num_classes), device=device)
    clients = [
        FedAvgClient(
            client_id=cid,
            model=build_model("SimpleCNN", in_channels=3, num_classes=num_classes),
            train_dataset=client_datasets[cid],
            batch_size=32, lr=lr, num_classes=num_classes, seed=seed, device=device,
        )
        for cid in range(num_clients)
    ]

    round_accs: List[float] = []
    round_losses: List[float] = []
    per_client_final: List[Dict[str, float]] = []

    for r in range(1, rounds + 1):
        gw = server.global_model.state_dict()
        payloads = []
        for c in clients:
            c.set_weights(gw)
            p = c.local_train(local_epochs=local_epochs)
            payloads.append(p)
            if r == rounds:
                intra = c.evaluate(domain_test_loaders[c.client_id])["accuracy"]
                inter = float(np.mean([
                    c.evaluate(domain_test_loaders[j])["accuracy"]
                    for j in range(num_clients) if j != c.client_id
                ]))
                unshifted = c.evaluate(test_loader)["accuracy"]
                per_client_final.append({
                    "client_id": c.client_id,
                    "train_loss": round(p["train_loss"], 4),
                    "intra_domain_acc": round(intra, 4),
                    "inter_domain_acc": round(inter, 4),
                    "unshifted_test_acc": round(unshifted, 4),
                })
        server.aggregate(payloads)
        vm = evaluate_classifier(server.global_model, val_loader, device, num_classes=num_classes)
        round_accs.append(round(vm["accuracy"], 4))
        round_losses.append(round(vm["loss"], 4))

    tm = evaluate_classifier(server.global_model, test_loader, device, num_classes=num_classes)
    cm = np.array(tm["confusion_matrix"])
    pred_counts = cm.sum(axis=0).tolist()
    return {
        "name": name,
        "config": {
            "partition": partition, "alpha": alpha,
            "contrast_scale": contrast_scale, "bias_scale": bias_scale,
            "permute_channels": permute_channels,
            "rounds": rounds, "local_epochs": local_epochs, "lr": lr,
            "signal_amp": signal_amp, "noise_scale": noise_scale, "label_noise": label_noise,
        },
        "round_val_accs": round_accs,
        "round_val_losses": round_losses,
        "final_test_accuracy": round(tm["accuracy"], 4),
        "final_test_loss": round(tm["loss"], 4),
        "final_macro_f1": round(tm["macro_f1"], 4),
        "predicted_class_counts": pred_counts,
        "per_client_final": per_client_final,
    }


def main() -> None:
    """Run all domain-shift diagnostic ablations, save JSON, and plot comparison figures."""
    cases = [
        run_controlled_case("1_no_shift_iid", partition="iid", contrast_scale=0.0, bias_scale=0.0, permute_channels=False),
        run_controlled_case("2_mild_shift_iid", partition="iid", contrast_scale=0.05, bias_scale=0.10, permute_channels=False),
        run_controlled_case("3_moderate_shift_iid", partition="iid", contrast_scale=0.15, bias_scale=0.25, permute_channels=False),
        run_controlled_case("4_strong_shift_perm_iid", partition="iid", contrast_scale=0.15, bias_scale=0.25, permute_channels=True),
        run_controlled_case("5_label_skew_only", partition="dirichlet", alpha=0.5, contrast_scale=0.0, bias_scale=0.0, permute_channels=False),
        run_controlled_case("6_domain_shift_only", partition="iid", contrast_scale=0.15, bias_scale=0.25, permute_channels=True),
        run_controlled_case("7_combined_skew_and_shift", partition="dirichlet", alpha=0.5, contrast_scale=0.15, bias_scale=0.25, permute_channels=True),
        # Diagnostic SNR / training-horizon ablations
        run_controlled_case("8_diag_no_shift_12rounds", partition="iid", contrast_scale=0.0, bias_scale=0.0, permute_channels=False, rounds=12, lr=0.01),
        run_controlled_case("9_diag_high_snr_no_shift", partition="iid", contrast_scale=0.0, bias_scale=0.0, permute_channels=False, rounds=8, signal_amp=2.0, noise_scale=0.5),
        run_controlled_case("10_diag_high_snr_with_perm", partition="iid", contrast_scale=0.15, bias_scale=0.25, permute_channels=True, rounds=8, signal_amp=2.0, noise_scale=0.5),
        run_controlled_case("11_diag_high_snr_combined_skew_shift", partition="dirichlet", alpha=0.5, contrast_scale=0.15, bias_scale=0.25, permute_channels=True, rounds=8, signal_amp=2.0, noise_scale=0.5),
    ]

    out_path = Path("results/domain_shift_investigation.json")
    save_json({"cases": cases}, out_path)

    # Plot controlled comparison
    apply_scientific_theme()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    core = cases[:7]
    names = ["No Shift\n(IID)", "Mild\nShift", "Moderate\nShift", "Strong\n(+Perm)", "Label Skew\nOnly", "Domain Shift\nOnly", "Combined\nSkew+Shift"]
    accs = [c["final_test_accuracy"] * 100.0 for c in core]

    style_axes(axes[0], grid_axis="y")
    x = np.arange(len(core))
    bars = axes[0].bar(x, accs, width=0.55, color=C["blue"], alpha=0.9, label="Test Accuracy (%)")
    axes[0].axhline(10.0, color=C["amber"], linestyle="--", linewidth=1.2, label="Random Chance (10%)")
    for b, v in zip(bars, accs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, max(30.0, max(accs) + 8.0))
    axes[0].set_title("Controlled Regimes (signal_amp=0.65, 5 rounds)", fontweight="bold", loc="left")
    axes[0].legend(loc="upper right", fontsize=8)

    style_axes(axes[1], grid_axis="y")
    diag = cases[7:]
    d_names = ["No Shift\n12 Rnds\n(amp=0.65)", "High SNR\nNo Shift\n(amp=2.0)", "High SNR\n+Perm\n(amp=2.0)", "High SNR\nCombined\n(amp=2.0)"]
    d_accs = [c["final_test_accuracy"] * 100.0 for c in diag]
    x2 = np.arange(len(diag))
    bars2 = axes[1].bar(x2, d_accs, width=0.5, color=C["teal"], alpha=0.9, label="Test Accuracy (%)")
    axes[1].axhline(10.0, color=C["amber"], linestyle="--", linewidth=1.2, label="Random Chance (10%)")
    for b, v in zip(bars2, d_accs):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(d_names, fontsize=8)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("Diagnostic Ablation: SNR & Channel Permutation", fontweight="bold", loc="left")
    axes[1].legend(loc="upper right", fontsize=8)

    save_figure(fig, Path("results/figures/domain_shift_failure_investigation.png"), "domain_shift_investigation.json")

    for c in cases:
        print(f"{c['name']}: acc={c['final_test_accuracy']:.4f}, loss={c['final_test_loss']:.4f}, f1={c['final_macro_f1']:.4f}, preds={c['predicted_class_counts']}")


if __name__ == "__main__":
    main()
