"""Structured scientific research report generator (Part 11.9) from real experiment JSONs."""

import json
from pathlib import Path
from typing import Any, Dict


def generate_markdown_report(result: Dict[str, Any]) -> str:
    """Render a reproducible Markdown research report strictly from stored experiment data."""
    exp_name = result.get("experiment_name", "unnamed_experiment")
    cfg = result.get("config", {})
    meta = result.get("metadata", {})
    test_m = result.get("final_test_metrics", {})
    history = result.get("history", [])

    lines = [
        f"# Research Experiment Report: `{exp_name}`",
        "",
        "## 1. Reproducibility Metadata",
        f"- **Timestamp (UTC):** {meta.get('timestamp_utc', 'N/A')}",
        f"- **Config Hash:** `{meta.get('config_hash', 'N/A')}`",
        f"- **Device:** `{result.get('device', 'N/A')}`",
        f"- **Python / PyTorch / NumPy:** `{meta.get('python_version', 'N/A')}` / `{meta.get('torch_version', 'N/A')}` / `{meta.get('numpy_version', 'N/A')}`",
        "",
        "## 2. Dataset & Configuration",
        f"- **Partition Type:** `{result.get('partition_type', cfg.get('partition', 'N/A'))}`",
        f"- **Model:** `{cfg.get('model_name', 'N/A')}` | **Clients:** {cfg.get('num_clients', 'N/A')} | **Rounds:** {cfg.get('rounds', 'N/A')} | **Local Epochs:** {cfg.get('local_epochs', 'N/A')}",
        f"- **Seed:** {cfg.get('seed', 'N/A')} | **LR:** {cfg.get('lr', 'N/A')} | **Batch Size:** {cfg.get('batch_size', 'N/A')}",
        f"- **Domain Shift Enabled:** `{cfg.get('use_domain_shift', False)}`",
        "",
        "## 3. Held-Out Test Results",
        f"- **Final Test Accuracy:** {test_m.get('accuracy', result.get('final_accuracy', 'N/A'))}",
        f"- **Macro F1-Score:** {test_m.get('macro_f1', 'N/A')}",
        f"- **Balanced Accuracy:** {test_m.get('balanced_accuracy', 'N/A')}",
        f"- **Best Validation Round:** {result.get('best_val_round', 'N/A')} (Val Acc: {result.get('best_val_accuracy', 'N/A')})",
        f"- **Total Communication (MB):** {result.get('total_comm_mb', 'N/A')} | **Wall-Clock Time (s):** {result.get('total_time_sec', 'N/A')}",
        "",
        "## 4. Round-by-Round Metrics",
        "| Round | Train Loss | Val Acc | Val Loss | Macro F1 | Comm (MB) | Time (s) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in history:
        lines.append(
            f"| {h.get('round')} | {h.get('train_loss')} | {h.get('val_accuracy')} | "
            f"{h.get('val_loss')} | {h.get('macro_f1', 'N/A')} | {h.get('round_comm_mb', 'N/A')} | {h.get('round_time_sec', 'N/A')} |"
        )

    lines.extend([
        "",
        "## 5. Limitations & Provenance",
        "- All metrics above are read directly from the saved experiment artifact without interpolation or fabrication.",
        f"- Matrix artifact: `{result.get('matrix_file', 'Not generated')}`",
    ])
    return "\n".join(lines)


def write_report_from_json(result_path: Path, out_path: Path) -> Path:
    """Read an experiment JSON file and write its Markdown report."""
    with open(result_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(generate_markdown_report(data), encoding="utf-8")
    return out_path
