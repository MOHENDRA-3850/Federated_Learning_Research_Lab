"""Report generation, matrix inspection, and confusion-matrix evaluation service."""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from fastapi import HTTPException
from torch.utils.data import DataLoader

from src.implementation.common.data import SyntheticDomainDataset
from src.implementation.common.models import build_model
from src.implementation.common.utils import get_device, load_checkpoint
from src.visualization.reports import generate_markdown_report
from web.backend.config import EXP_DIR, RESULTS_DIR, safe_resolve
from web.backend.database import get_experiment_record


def load_json_safe(path: Path) -> Dict[str, Any]:
    """Load a JSON file or raise HTTP 404 when absent."""
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path.name}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_saved_confusion_matrix() -> Dict[str, Any]:
    """Evaluate the saved prototype checkpoint on the held-out test split."""
    ckpt_path = EXP_DIR / "prototype_instrumented_checkpoint.pt"
    if not ckpt_path.exists():
        ckpt_path = EXP_DIR / "prototype_checkpoint.pt"
    if not ckpt_path.exists():
        raise HTTPException(status_code=404, detail="No saved model checkpoint found.")

    device = get_device(prefer_gpu=False)
    ckpt = load_checkpoint(str(ckpt_path), device=device)
    cfg = ckpt.get("config", {})
    model_name = ckpt.get("model_name", cfg.get("model_name", "SimpleCNN"))
    num_classes = int(cfg.get("num_classes", 10))
    in_channels = int(cfg.get("input_channels", 3))
    image_size = int(cfg.get("image_size", 32))
    test_samples = int(cfg.get("test_samples", 200))
    seed = int(cfg.get("seed", 42))

    model = build_model(model_name, in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = SyntheticDomainDataset(
        num_samples=test_samples,
        num_classes=num_classes,
        in_channels=in_channels,
        image_size=image_size,
        seed=seed + 1000,
    )
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(dim=1).cpu().numpy()
            for t, p in zip(y.numpy(), preds):
                cm[int(t), int(p)] += 1

    return {
        "checkpoint": ckpt_path.name,
        "model_name": model_name,
        "labels": [f"Class {i}" for i in range(num_classes)],
        "matrix": cm.tolist(),
        "accuracy": float(np.trace(cm) / max(1, cm.sum())),
    }


def get_experiment_report_markdown(experiment_id: str) -> Dict[str, Any]:
    """Render a Markdown research report for a completed experiment JSON."""
    rec = get_experiment_record(experiment_id)
    if rec and rec.get("result_file"):
        target = safe_resolve(RESULTS_DIR, str(rec["result_file"]))
    else:
        target = safe_resolve(RESULTS_DIR, f"{experiment_id}.json")
    data = load_json_safe(target)
    return {
        "experiment_id": experiment_id,
        "markdown": generate_markdown_report(data),
    }
