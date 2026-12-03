"""Complete reproducibility, checkpoint resume, environment check, and artifact export."""

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.implementation.common.utils import capture_rng_state, restore_rng_state, save_json
from src.simulation.simulator import run_simulation
from src.visualization.reports import generate_markdown_report


def get_git_commit_sha() -> str:
    """Return the current HEAD commit SHA or 'unknown' outside a Git repository."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _get_sklearn_version() -> str:
    try:
        return importlib.metadata.version("scikit-learn")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def check_environment_compatibility() -> Dict[str, Any]:
    """Verify minimum Python and library versions required by pyproject.toml / requirements.txt."""
    py_ver = sys.version_info[:2]
    issues: List[str] = []
    if py_ver < (3, 10):
        issues.append(f"Python >= 3.10 required, found {sys.version.split()[0]}")
    return {
        "compatible": len(issues) == 0,
        "issues": issues,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "sklearn_version": _get_sklearn_version(),
    }


def collect_environment_manifest() -> Dict[str, Any]:
    """Capture full software, hardware, and Git environment metadata."""
    compat = check_environment_compatibility()
    return {
        **compat,
        "git_commit_sha": get_git_commit_sha(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_cores": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }


def save_resumable_checkpoint(
    path: Path,
    round_idx: int,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full resumable training state: model, optimizer, scheduler, and RNG states."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "round": round_idx,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": capture_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_resumable_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: torch.device = torch.device("cpu"),
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore model, optimizer, scheduler, and RNG state from a resumable checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


def export_artifact_bundle(result: Dict[str, Any], export_dir: Path, checkpoint_path: Optional[Path] = None) -> Dict[str, str]:
    """Export config, metrics CSV, history JSON, checkpoint, environment manifest, and research report."""
    export_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = export_dir / "config.json"
    hist_path = export_dir / "training_history.json"
    csv_path = export_dir / "metrics.csv"
    env_path = export_dir / "environment_manifest.json"
    rep_path = export_dir / "research_report.md"

    save_json(result.get("config", {}), str(cfg_path))
    save_json(result, str(hist_path))
    save_json(collect_environment_manifest(), str(env_path))
    rep_path.write_text(generate_markdown_report(result), encoding="utf-8")

    history = result.get("history", [])
    if history:
        fields = list(history[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)
    else:
        csv_path.write_text("", encoding="utf-8")

    exported = {
        "config": str(cfg_path),
        "history_json": str(hist_path),
        "metrics_csv": str(csv_path),
        "environment_manifest": str(env_path),
        "research_report": str(rep_path),
    }
    if checkpoint_path and checkpoint_path.exists():
        dst_ckpt = export_dir / checkpoint_path.name
        if checkpoint_path.resolve() != dst_ckpt.resolve():
            shutil.copy2(checkpoint_path, dst_ckpt)
        exported["checkpoint"] = str(dst_ckpt)
    return exported


def reproduce_from_saved_result(result_path: Path, export_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Rerun a recorded experiment from its saved configuration and compare reproduced accuracy."""
    with open(result_path, "r", encoding="utf-8") as f:
        original = json.load(f)
    cfg = dict(original["config"])
    if export_dir:
        cfg["results_path"] = str(export_dir / "reproduced_result.json")
        cfg["checkpoint_path"] = str(export_dir / "reproduced_checkpoint.pt")
    else:
        cfg.pop("results_path", None)
        cfg.pop("checkpoint_path", None)

    reproduced = run_simulation(cfg, instrument=bool(original.get("client_history")))
    bundle = None
    if export_dir:
        ckpt_p = Path(cfg["checkpoint_path"]) if cfg.get("checkpoint_path") else None
        bundle = export_artifact_bundle(reproduced, export_dir, checkpoint_path=ckpt_p)

    return {
        "original_accuracy": original.get("final_accuracy"),
        "reproduced_accuracy": reproduced.get("final_accuracy"),
        "exact_match": original.get("final_accuracy") == reproduced.get("final_accuracy"),
        "reproduced": reproduced,
        "exported_bundle": bundle,
    }


def main() -> None:
    """CLI entrypoint to reproduce a saved experiment and optionally export a bundle."""
    parser = argparse.ArgumentParser(description="Reproduce a recorded FL_Research_Lab experiment")
    parser.add_argument("--from-result", type=str, required=True, help="Path to saved experiment JSON")
    parser.add_argument("--export-dir", type=str, default=None, help="Optional directory to export artifact bundle")
    args = parser.parse_args()

    out = reproduce_from_saved_result(
        Path(args.from_result),
        export_dir=Path(args.export_dir) if args.export_dir else None,
    )
    print(
        f"Original acc={out['original_accuracy']}, Reproduced acc={out['reproduced_accuracy']}, "
        f"exact_match={out['exact_match']}"
    )


if __name__ == "__main__":
    main()
