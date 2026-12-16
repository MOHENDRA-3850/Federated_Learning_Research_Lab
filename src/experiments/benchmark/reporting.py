"""Benchmark & ablation Markdown + 300-DPI PNG/SVG/PDF report generator (Part D)."""

from pathlib import Path
from typing import Any, Dict, List

from src.visualization.scientific_plots import plot_bar_comparison


def render_benchmark_markdown(bench: Dict[str, Any], non_iid: Dict[str, Any], ablations: Dict[str, Any]) -> str:
    """Render Markdown comparison & ablation tables strictly from real experiment outputs."""
    lines = [
        "# Research Benchmarks & Ablation Studies (`FL_Research_Lab`)",
        "",
        f"- **Git Commit:** `{bench.get('git_commit', 'unknown')}`",
        f"- **Seeds:** `{bench.get('seeds', [])}`",
        "- **Dataset:** `SyntheticDomainDataset` (2D benchmarks) and `SyntheticVolumetricSegDataset` (3D MAPSeg ablation). Real external datasets (`MNIST`, `CIFAR10`, `MMWHS_CT_MRI`) remain `NOT RUN` pending download confirmation.",
        "",
        "## 1. Fair Baseline Comparison (Part A)",
        "| Method | Status | Accuracy (Mean ± Std) | 95% CI | Comm (MB) | Runtime (s) | Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for method, row in bench.get("summary_by_method", {}).items():
        if row.get("status") != "completed":
            lines.append(f"| {method} | `{row.get('status')}` | N/A | N/A | N/A | N/A | {row.get('reason', '')} |")
        else:
            acc = row["accuracy"]
            comm = row["comm_mb"]
            rt = row["runtime_sec"]
            std_str = f"{acc['std']*100:.2f}%" if acc.get("std") is not None else "N/A"
            ci_str = f"±{acc['ci95']*100:.2f}%" if acc.get("ci95") is not None else "N/A (n=1)"
            note = row.get("protocol_fidelity") or "—"
            lines.append(
                f"| {method} | `completed` | {acc['mean']*100:.2f}% ± {std_str} | {ci_str} | {comm['mean']:.4f} | {rt['mean']:.2f} | {note} |"
            )

    # Preserve method protocol-fidelity details (explicitly flagging reduced-scale variants vs paper specs)
    for method, row in bench.get("summary_by_method", {}).items():
        pf = row.get("protocol_fidelity")
        pfd = row.get("protocol_fidelity_details")
        if pf and pfd:
            lines.extend([
                "",
                f"### Protocol Identity & Fidelity (`{method}`)",
                f"- **Protocol Fidelity:** `{pf}` (reduced-scale synthetic variant, NOT a full-scale paper reproduction)",
                f"- **Shared Subset Size:** `{pfd.get('shared_subset_size')}` | **Batch Sizes / Round:** `{pfd.get('batch_sizes_per_round')}` | **Full-Subset Coverage:** `{pfd.get('full_subset_coverage')}`",
                f"- **Epochs / Round (Private / Align):** `{pfd.get('private_epochs_per_round')}` / `{pfd.get('align_epochs_per_round')}` | **Optimizer:** `{pfd.get('optimizer')}` | **LR:** `{pfd.get('learning_rate')}` (`{pfd.get('lr_schedule')}`)",
                f"- **Deviations from ECCV 2024 Paper:** {'; '.join(pfd.get('reduced_scale_deviations', []))}",
            ])

    lines.extend([
        "",
        f"## 2. Controlled Non-IID Regimes (`{non_iid.get('method', '')}` — Part C)",
        "| Regime | Partition | Domain Shift | Accuracy (Mean ± Std) | 95% CI |",
        "|---|---|---|---:|---:|",
    ])
    for name, reg in non_iid.get("regimes", {}).items():
        acc = reg["accuracy"]
        std_str = f"{acc['std']*100:.2f}%" if acc.get("std") is not None else "N/A"
        ci_str = f"±{acc['ci95']*100:.2f}%" if acc.get("ci95") is not None else "N/A (n=1)"
        lines.append(f"| {name} | `{reg['partition']}` | `{reg['use_domain_shift']}` | {acc['mean']*100:.2f}% ± {std_str} | {ci_str} |")

    lines.extend(["", "## 3. Ablation Studies (Part B)"])
    for key, title in [("fccl_plus", "FCCL+"), ("fedfoa", "FedFoA (Linear Probe)"), ("fedharm", "FedHARM"), ("mapseg", "MAPSeg (3D Dice)")]:
        lines.extend([f"### {title}", "| Variant | Metric | Value | Experiment ID |", "|---|---|---:|---|"])
        for r in ablations.get(key, []):
            m_name, m_val = next(iter(r["metrics"].items()))
            lines.append(f"| `{r['variant']}` | `{m_name}` | {m_val} | `{r['experiment_id']}` |")
        lines.append("")

    return "\n".join(lines)


def generate_benchmark_figures(bench: Dict[str, Any], ablations: Dict[str, Any], fig_dir: Path) -> List[Path]:
    """Export 300-DPI PNG/SVG/PDF comparison and ablation bar charts."""
    created: List[Path] = []
    comp_methods = [m for m, r in bench.get("summary_by_method", {}).items() if r.get("status") == "completed"]
    if comp_methods:
        accs = [bench["summary_by_method"][m]["accuracy"]["mean"] * 100.0 for m in comp_methods]
        paths = plot_bar_comparison(
            categories=comp_methods,
            series={"Accuracy (%)": accs},
            ylabel="Accuracy (%)",
            title="Heterogeneous FL Benchmark Comparison (Mean Across Seeds)",
            out_path=fig_dir / "benchmark_comparison.png",
            source_label="benchmark_suite.json",
        )
        if paths:
            created.extend(paths)

    fccl_rows = ablations.get("fccl_plus", [])
    if fccl_rows:
        paths = plot_bar_comparison(
            categories=[r["variant"] for r in fccl_rows],
            series={"FCCL+": [r["metrics"]["accuracy"] * 100.0 for r in fccl_rows]},
            ylabel="Accuracy (%)",
            title="FCCL+ Ablation Study",
            out_path=fig_dir / "ablation_fccl_plus.png",
            source_label="ablation_studies.json",
        )
        if paths:
            created.extend(paths)
    return created
