"""Environment-driven configuration and safe path resolution for FL_Research_Lab backend."""

import os
from pathlib import Path
from typing import List

from fastapi import HTTPException

BASE_DIR = Path(__file__).resolve().parents[2]
_DATA_DIR_RAW = os.getenv("FL_LAB_DATA_DIR", "").strip()
DATA_DIR = Path(_DATA_DIR_RAW).resolve() if _DATA_DIR_RAW else None

RESULTS_DIR = (DATA_DIR / "results") if DATA_DIR else (BASE_DIR / "results")
CSV_DIR = RESULTS_DIR / "csv"
FIG_DIR = BASE_DIR / "results" / "figures"
EXP_DIR = (DATA_DIR / "checkpoints") if DATA_DIR else (BASE_DIR / "results" / "checkpoints")
FRONTEND_DIR = BASE_DIR / "web" / "legacy_frontend" / "website"

_DB_PATH_RAW = os.getenv("FL_LAB_DB_PATH", "").strip()
DB_PATH = Path(_DB_PATH_RAW).resolve() if _DB_PATH_RAW else (RESULTS_DIR / "experiments.db")

BASELINE_RESULTS_DIR = BASE_DIR / "results"
BASELINE_EXP_DIR = BASE_DIR / "results" / "checkpoints"

DEFAULT_SAMPLES_PER_CLIENT = 200
MAX_CLIENTS = int(os.getenv("FL_LAB_MAX_CLIENTS", "12"))
MAX_ROUNDS = int(os.getenv("FL_LAB_MAX_ROUNDS", "50"))
API_TOKEN = os.getenv("FL_LAB_API_TOKEN", "").strip()
CORS_ORIGINS: List[str] = [
    origin.strip()
    for origin in os.getenv(
        "FL_LAB_CORS_ORIGINS",
        "https://federated-learning.netlify.app,http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip() and origin.strip() != "*"
]
CORS_ORIGIN_REGEX: str = os.getenv("FL_LAB_CORS_ORIGIN_REGEX", r"^https://.*\.netlify\.app$")


def safe_resolve(base_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly inside base_dir, blocking path traversal."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    base_resolved = base_dir.resolve()
    target = (base_resolved / filename).resolve()
    if not target.is_relative_to(base_resolved) or not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return target
