"""Generate Nature / IEEE-grade 300-DPI scientific figures and CSV exports from real data."""

import argparse
import csv
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.implementation.common.data import SyntheticDomainDataset
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, load_checkpoint
from src.visualization.theme import (
    CMAP_DIVERGING,
    CMAP_SEQUENTIAL,
    SCIENTIFIC_COLORS as C,
    SERIES_PALETTE,
    apply_scientific_theme,
    save_figure,
    style_axes,
)

FIG_DIR = Path("results/figures")
CSV_DIR = Path("results/csv")


def generate_static_graphs(result_path: str = "results/prototype_run.json", prefix: str = "") -> List[Path]:
    """Generate publication-grade 300-DPI PNG charts from a real experiment JSON."""
    apply_scientific_theme()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "history" not in data or not data["history"]:
        return []
    history = data["history"]
    rounds = [h["round"] for h in history]
    has_round_test = all(h.get("test_accuracy") is not None for h in history)
    eval_acc = [
        (h["test_accuracy"] if has_round_test else h.get("val_accuracy", 0.0)) * 100.0
        for h in history
    ]
    eval_acc_label = "Global Test Accuracy" if has_round_test else "Global Validation Accuracy"
    train_loss = [h["train_loss"] for h in history]
    eval_loss = [
        (h["test_loss"] if has_round_test and h.get("test_loss") is not None else h.get("val_loss", 0.0))
        for h in history
    ]
    eval_loss_label = "Global Test Loss" if has_round_test else "Global Validation Loss"
    up_mb = [h.get("upload_mb", h["round_comm_mb"] * 0.5) for h in history]
    down_mb = [h.get("broadcast_mb", h["round_comm_mb"] * 0.5) for h in history]
    cum_comm_mb = np.cumsum([u + d for u, d in zip(up_mb, down_mb)]).tolist()
    round_time = [h["round_time_sec"] for h in history]
    src_name = Path(result_path).name
    model_name = data.get("config", {}).get("model_name", "SimpleCNN")
    part_name = data.get("partition_type", data.get("config", {}).get("partition", ""))

    created: List[Path] = []

    # 1. Global Accuracy vs Communication Rounds
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axes(ax, grid_axis="y")
    ax.plot(rounds, eval_acc, marker="o", markersize=6, linewidth=2.0, color=C["blue"], label=eval_acc_label)
    for x, y in zip(rounds, eval_acc):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color=C["text"])
    ax.set_title(f"{eval_acc_label} vs. Rounds ({model_name}, {part_name})", fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(rounds)
    ax.set_ylim(0, max(105, max(eval_acc) + 12))
    ax.legend(loc="upper left")
    p1 = FIG_DIR / f"{prefix}accuracy_curve.png"
    save_figure(fig, p1, src_name)
    created.append(p1)

    # 2. Training & Evaluation Loss
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axes(ax, grid_axis="y")
    ax.plot(rounds, train_loss, marker="o", markersize=5.5, linewidth=2.0, color=C["blue"], label="Avg Client Train Loss")
    ax.plot(rounds, eval_loss, marker="s", markersize=5.5, linewidth=2.0, linestyle="--", color=C["teal"], label=eval_loss_label)
    ax.set_title("Training and Evaluation Loss Convergence", fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xticks(rounds)
    ax.legend(loc="best")
    p2 = FIG_DIR / f"{prefix}train_test_loss_curve.png"
    save_figure(fig, p2, src_name)
    created.append(p2)

    # 3. Communication Cost (Upload vs Broadcast + Cumulative)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axes(ax, grid_axis="y")
    ax.bar(rounds, up_mb, width=0.45, color=C["blue"], label="Client Upload (MB)")
    ax.bar(rounds, down_mb, bottom=up_mb, width=0.45, color=C["teal"], label="Server Broadcast (MB)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(C["border"])
    ax2.plot(rounds, cum_comm_mb, marker="D", markersize=5, linewidth=1.8, color=C["text"], label="Cumulative Total (MB)")
    ax2.set_ylabel("Cumulative Volume (MB)", color=C["text"])
    ax.set_title("Communication Cost Analysis (Upload vs. Broadcast)", fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Per-Round Volume (MB)")
    ax.set_xticks(rounds)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2)
    p3 = FIG_DIR / f"{prefix}communication_cost.png"
    save_figure(fig, p3, src_name)
    created.append(p3)

    # 4. Round Execution Time
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axes(ax, grid_axis="y")
    mean_t = float(np.mean(round_time))
    bars = ax.bar(rounds, round_time, width=0.48, color=C["blue"], alpha=0.88, label="Round Duration (s)")
    ax.axhline(mean_t, color=C["text_muted"], linestyle="--", linewidth=1.4, label=f"Mean: {mean_t:.2f} s")
    for bar, val in zip(bars, round_time):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(round_time) * 0.02, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8.5, color=C["text"])
    ax.set_title(f"Wall-Clock Execution Time per Round ({data.get('device', 'cpu').upper()})", fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Time (seconds)")
    ax.set_xticks(rounds)
    ax.set_ylim(0, max(round_time) * 1.18)
    ax.legend(loc="upper right")
    p4 = FIG_DIR / f"{prefix}round_execution_time.png"
    save_figure(fig, p4, src_name)
    created.append(p4)

    # 5. Client-wise Accuracy, Client-wise Loss, Intra/Inter Domain, & Class Distribution (if instrumented)
    ch = data.get("client_history", [])
    if ch:
        c_ids = sorted({c["client_id"] for c in ch})

        # Client-wise Accuracy
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        style_axes(ax, grid_axis="y")
        for idx, cid in enumerate(c_ids):
            rows = [c for c in ch if c["client_id"] == cid]
            y_vals = [
                (r.get("local_val_accuracy") if r.get("local_val_accuracy") is not None else r.get("local_test_accuracy", 0.0)) * 100.0
                for r in rows
            ]
            ax.plot([r["round"] for r in rows], y_vals,
                    marker="o", markersize=5, linewidth=1.8, color=SERIES_PALETTE[idx % len(SERIES_PALETTE)],
                    label=f"Client {cid+1} (n={rows[0]['num_samples']})")
        ax.set_title("Client-Wise Local Accuracy Across Rounds", fontweight="bold", loc="left", pad=10)
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(rounds)
        ax.legend(loc="best", ncol=2)
        p_cacc = FIG_DIR / f"{prefix}client_wise_accuracy.png"
        save_figure(fig, p_cacc, src_name)
        created.append(p_cacc)

        # Client-wise Loss
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        style_axes(ax, grid_axis="y")
        for idx, cid in enumerate(c_ids):
            rows = [c for c in ch if c["client_id"] == cid]
            ax.plot([r["round"] for r in rows], [r["train_loss"] for r in rows],
                    marker="s", markersize=5, linewidth=1.8, color=SERIES_PALETTE[idx % len(SERIES_PALETTE)],
                    label=f"Client {cid+1}")
        ax.set_title("Client-Wise Training Loss Across Rounds", fontweight="bold", loc="left", pad=10)
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_xticks(rounds)
        ax.legend(loc="best", ncol=2)
        p_closs = FIG_DIR / f"{prefix}client_wise_loss.png"
        save_figure(fig, p_closs, src_name)
        created.append(p_closs)

        if any("intra_domain_accuracy" in c for c in ch):
            last_r = max(c["round"] for c in ch)
            f_rows = [c for c in ch if c["round"] == last_r]
            c_labels = [f"Client {c['client_id']+1}" for c in f_rows]
            intra = [c["intra_domain_accuracy"] * 100 for c in f_rows]
            inter = [c["inter_domain_accuracy"] * 100 for c in f_rows]
            x = np.arange(len(c_labels))
            fig, ax = plt.subplots(figsize=(6.8, 4.4))
            style_axes(ax, grid_axis="y")
            ax.bar(x - 0.18, intra, width=0.35, color=C["blue"], label="Intra-Domain (%)")
            ax.bar(x + 0.18, inter, width=0.35, color=C["teal"], label="Inter-Domain (%)")
            ax.set_title("Intra-Domain vs. Inter-Domain Accuracy (Final Round)", fontweight="bold", loc="left", pad=10)
            ax.set_xticks(x)
            ax.set_xticklabels(c_labels)
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, max(max(intra), max(inter), 20) + 12)
            ax.legend(loc="upper right")
            p_dom = FIG_DIR / f"{prefix}intra_vs_inter_domain.png"
            save_figure(fig, p_dom, src_name)
            created.append(p_dom)

    hists = data.get("class_histograms")
    if hists:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        style_axes(ax, grid_axis="y")
        classes = np.arange(len(next(iter(hists.values()))))
        bottom = np.zeros(len(classes))
        for idx, (ckey, counts) in enumerate(hists.items()):
            arr = np.array(counts, dtype=float)
            ax.bar(classes, arr, bottom=bottom, width=0.65,
                   color=SERIES_PALETTE[idx % len(SERIES_PALETTE)], label=ckey.replace("_", " ").title())
            bottom += arr
        ax.set_title("Client-Wise Class Distribution (Dirichlet Label-Skew)", fontweight="bold", loc="left", pad=10)
        ax.set_xlabel("Class Index")
        ax.set_ylabel("Sample Count")
        ax.set_xticks(classes)
        ax.legend(loc="upper right", ncol=2)
        p_hist = FIG_DIR / f"{prefix}client_class_distribution.png"
        save_figure(fig, p_hist, src_name)
        created.append(p_hist)

    return created


def _plot_heatmap(
    matrix: np.ndarray,
    title: str,
    labels: List[str],
    out_path: Path,
    cmap,
    source_label: str,
    annotate: bool = True,
    highlight_diag: bool = True,
) -> None:
    apply_scientific_theme()
    arr = np.asarray(matrix, dtype=float)
    masked = np.ma.masked_invalid(arr)
    if masked.count() == 0:
        vmin, vmax = -1.0, 1.0
    else:
        vmin = float(masked.min())
        vmax = float(masked.max())
        if np.isclose(vmin, vmax):
            vmin -= 1e-3
            vmax += 1e-3

    cmap_copy = cmap.copy() if hasattr(cmap, "copy") else cmap
    if hasattr(cmap_copy, "set_bad"):
        cmap_copy.set_bad(color="#E2E8F0")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(masked, cmap=cmap_copy, vmin=vmin, vmax=vmax, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_edgecolor(C["border"])

    ax.set_title(title, fontweight="bold", loc="left", pad=12)
    if labels:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_yticklabels(labels)

    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color=C["bg"], linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    if highlight_diag and matrix.shape[0] <= 12:
        for i in range(min(matrix.shape)):
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=C["text"], linewidth=1.6))

    mid = (vmin + vmax) / 2.0
    if annotate and matrix.shape[0] <= 10:
        fmt = "{:.0f}" if np.issubdtype(matrix.dtype, np.integer) else "{:.3f}"
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                if not np.isfinite(val):
                    ax.text(j, i, "N/A", ha="center", va="center", color=C["text_muted"], fontsize=8.0, fontweight="semibold")
                else:
                    txt_color = "#FFFFFF" if val > mid else C["text"]
                    ax.text(j, i, fmt.format(val), ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="semibold")

    save_figure(fig, out_path, source_label)


def generate_matrix_heatmaps(
    npz_path: str = "results/matrices/prototype_instrumented_matrices.npz",
) -> List[Path]:
    """Generate 300-DPI scientific matrix heatmaps from real client feature representations."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(npz_path)
    k = data["client_cosine_similarity"].shape[0]
    client_labels = [f"Client {i+1}" for i in range(k)]

    created: List[Path] = []
    if "client_linear_cka" in data:
        p_cka = FIG_DIR / "client_linear_cka_matrix.png"
        _plot_heatmap(data["client_linear_cka"], "Client Representation Similarity (Linear CKA)",
                      client_labels, p_cka, CMAP_SEQUENTIAL, Path(npz_path).name)
        created.append(p_cka)

    p1 = FIG_DIR / "client_feature_correlation_matrix.png"
    _plot_heatmap(data["client_feature_correlation"], "Client Feature Cross-Correlation (Centered)",
                  client_labels, p1, CMAP_DIVERGING, Path(npz_path).name)
    created.append(p1)

    p2 = FIG_DIR / "client_cosine_similarity_matrix.png"
    _plot_heatmap(data["client_cosine_similarity"], "Client Cosine Similarity (Centered Deviations)",
                  client_labels, p2, CMAP_DIVERGING, Path(npz_path).name)
    created.append(p2)

    d = data["feature_dimension_correlation"].shape[0]
    dim_labels = [f"d{i}" if i % 4 == 0 else "" for i in range(d)]
    p3 = FIG_DIR / "feature_correlation_heatmap.png"
    _plot_heatmap(data["feature_dimension_correlation"], f"Latent Feature-Dimension Correlation ({d}x{d})",
                  dim_labels, p3, CMAP_DIVERGING, Path(npz_path).name, annotate=False, highlight_diag=False)
    created.append(p3)

    # Real Confusion Matrix from saved checkpoint
    ckpt_path = Path("results/checkpoints/prototype_instrumented_checkpoint.pt")
    if ckpt_path.exists():
        device = get_device(prefer_gpu=False)
        ckpt = load_checkpoint(str(ckpt_path), device=device)
        cfg = ckpt.get("config", {})
        model = build_model(ckpt.get("model_name", "SimpleCNN"),
                            in_channels=int(cfg.get("input_channels", 3)),
                            num_classes=int(cfg.get("num_classes", 10))).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        test_ds = SyntheticDomainDataset(
            num_samples=int(cfg.get("test_samples", 200)),
            num_classes=int(cfg.get("num_classes", 10)),
            in_channels=int(cfg.get("input_channels", 3)),
            image_size=int(cfg.get("image_size", 32)),
            seed=int(cfg.get("seed", 42)) + 1000,
        )
        loader = DataLoader(test_ds, batch_size=64, shuffle=False)
        cm = np.zeros((10, 10), dtype=int)
        with torch.no_grad():
            for x, y in loader:
                preds = model(x.to(device)).argmax(dim=1).cpu().numpy()
                for t, p in zip(y.numpy(), preds):
                    cm[int(t), int(p)] += 1
        p_cm = FIG_DIR / "confusion_matrix.png"
        _plot_heatmap(cm, "Confusion Matrix (Saved Checkpoint on Test Set)",
                      [f"C{i}" for i in range(10)], p_cm, CMAP_SEQUENTIAL, ckpt_path.name,
                      annotate=True, highlight_diag=True)
        created.append(p_cm)

    return created


def export_all_csvs(
    proto_path: str = "results/prototype_run.json",
    inst_path: str = "results/prototype_instrumented_run.json",
    npz_path: str = "results/matrices/prototype_instrumented_matrices.npz",
) -> List[Path]:
    """Export round, client, and similarity matrix metrics to CSV under results/csv/."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []
    round_fields = [
        "round", "train_loss", "test_accuracy", "test_loss",
        "upload_mb", "broadcast_mb", "round_comm_mb", "round_time_sec",
    ]

    with open(proto_path, "r", encoding="utf-8") as f:
        proto = json.load(f)
    p_round = CSV_DIR / "prototype_round_metrics.csv"
    with open(p_round, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=round_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(proto["history"])
    created.append(p_round)

    with open(inst_path, "r", encoding="utf-8") as f:
        inst = json.load(f)
    p_inst_round = CSV_DIR / "prototype_instrumented_round_metrics.csv"
    with open(p_inst_round, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=round_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(inst["history"])
    created.append(p_inst_round)

    p_client = CSV_DIR / "prototype_client_metrics.csv"
    client_fields = list(inst["client_history"][0].keys()) if inst.get("client_history") else []
    with open(p_client, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=client_fields)
        writer.writeheader()
        writer.writerows(inst["client_history"])
    created.append(p_client)

    mats = np.load(npz_path)
    for key in mats.files:
        arr = mats[key]
        out_csv = CSV_DIR / f"{key}_matrix.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index"] + [f"col_{j}" for j in range(arr.shape[1])])
            for i, row in enumerate(arr):
                writer.writerow([f"row_{i}"] + [round(float(v), 6) for v in row])
        created.append(out_csv)

    return created


def main() -> None:
    """CLI entrypoint to regenerate scientific PNG/SVG/PDF figures and CSV tables."""
    parser = argparse.ArgumentParser(description="Generate Nature/IEEE 300-DPI scientific plots and CSVs")
    parser.add_argument("--result", type=str, default="results/prototype_run.json")
    parser.add_argument("--all", action="store_true", help="Generate plots for all results/*.json files")
    args = parser.parse_args()

    figs: List[Path] = []
    if args.all:
        for p in sorted(Path("results").glob("*.json")):
            prefix = "" if p.name == "prototype_run.json" else f"{p.stem}_"
            figs.extend(generate_static_graphs(str(p), prefix=prefix))
    else:
        figs.extend(generate_static_graphs(args.result))

    mat_figs = generate_matrix_heatmaps()
    csvs = export_all_csvs()
    print(f"Generated {len(figs) + len(mat_figs)} PNG figures (300 DPI) and {len(csvs)} CSV files.")


if __name__ == "__main__":
    main()
