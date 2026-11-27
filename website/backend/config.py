"""Environment-driven configuration and safe path resolution for FL_Research_Lab backend."""

import os
from pathlib import Path
from typing import List

from fastapi import HTTPException

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results"
CSV_DIR = RESULTS_DIR / "csv"
FIG_DIR = BASE_DIR / "visualization" / "figures"
EXP_DIR = BASE_DIR / "experiments"
FRONTEND_DIR = BASE_DIR / "website" / "frontend"
DB_PATH = RESULTS_DIR / "experiments.db"

DEFAULT_SAMPLES_PER_CLIENT = 200
MAX_CLIENTS = int(os.getenv("FL_LAB_MAX_CLIENTS", "12"))
MAX_ROUNDS = int(os.getenv("FL_LAB_MAX_ROUNDS", "50"))
API_TOKEN = os.getenv("FL_LAB_API_TOKEN", "").strip()
CORS_ORIGINS: List[str] = [
    origin.strip()
    for origin in os.getenv(
        "FL_LAB_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",")
    if origin.strip()
]


def safe_resolve(base_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly inside base_dir, blocking path traversal."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved) or not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return target
