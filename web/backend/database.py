"""SQLite persistent experiment registry & provenance store (Part 14)."""

from contextlib import closing
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from web.backend.config import (
    BASELINE_EXP_DIR,
    BASELINE_RESULTS_DIR,
    CSV_DIR,
    DATA_DIR,
    DB_PATH,
    EXP_DIR,
    RESULTS_DIR,
)


def _bootstrap_persistent_storage() -> None:
    """When FL_LAB_DATA_DIR is set (e.g. Render Persistent Disk), seed missing baseline files."""
    if not DATA_DIR:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "benchmarks").mkdir(parents=True, exist_ok=True)

    for src in BASELINE_RESULTS_DIR.glob("*.json"):
        dst = RESULTS_DIR / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    for src in (BASELINE_RESULTS_DIR / "benchmarks").glob("*.json"):
        dst = RESULTS_DIR / "benchmarks" / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    for src in (BASELINE_RESULTS_DIR / "csv").glob("*.csv"):
        dst = CSV_DIR / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    for src in BASELINE_EXP_DIR.glob("*.pt"):
        dst = EXP_DIR / src.name
        if not dst.exists():
            shutil.copy2(src, dst)


def init_db() -> None:
    """Create SQLite tables if missing and register existing verified JSON artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    _bootstrap_persistent_storage()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                algorithm_version TEXT NOT NULL DEFAULT '1.0',
                dataset TEXT NOT NULL,
                model_name TEXT NOT NULL,
                seed INTEGER NOT NULL DEFAULT 42,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                environment_json TEXT,
                matrix_metadata_json TEXT,
                result_file TEXT,
                checkpoint_file TEXT,
                error_log TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL,
                ts TEXT NOT NULL,
                message TEXT NOT NULL
            )
            """
        )
        # Ensure columns exist on older DB schemas
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
        for col, ddl in [
            ("algorithm_version", "TEXT NOT NULL DEFAULT '1.0'"),
            ("seed", "INTEGER NOT NULL DEFAULT 42"),
            ("environment_json", "TEXT"),
            ("matrix_metadata_json", "TEXT"),
            ("error_log", "TEXT"),
        ]:
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {col} {ddl}")

        for fname, exp_id in [
            ("prototype_run.json", "exp_proto_001"),
            ("prototype_instrumented_run.json", "exp_proto_inst_002"),
        ]:
            fpath = RESULTS_DIR / fname
            if fpath.exists():
                cur = conn.execute(
                    "SELECT 1 FROM experiments WHERE experiment_id = ?", (exp_id,)
                ).fetchone()
                if not cur:
                    with open(fpath, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    now = datetime.now(timezone.utc).isoformat()
                    cfg = d.get("config", {})
                    conn.execute(
                        """
                        INSERT INTO experiments
                        (experiment_id, name, algorithm, algorithm_version, dataset, model_name, seed, status, config_json, environment_json, result_file, checkpoint_file, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            exp_id,
                            d.get("experiment_name", fname),
                            "FedAvg",
                            "1.0",
                            cfg.get("dataset", "SyntheticDomainDataset"),
                            cfg.get("model_name", "SimpleCNN"),
                            int(cfg.get("seed", 42)),
                            "completed",
                            json.dumps(cfg),
                            json.dumps(d.get("metadata", {})),
                            fname,
                            Path(cfg.get("checkpoint_path", "")).name or None,
                            now,
                            now,
                        ),
                    )
        conn.commit()


def log_experiment(exp_id: str, msg: str) -> None:
    """Append a timestamped log line for an experiment."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            "INSERT INTO experiment_logs (experiment_id, ts, message) VALUES (?, ?, ?)",
            (exp_id, now, msg),
        )
        conn.commit()


def create_experiment_record(
    exp_id: str,
    name: str,
    algorithm: str,
    dataset: str,
    model_name: str,
    seed: int,
    config: Dict[str, Any],
    environment: Dict[str, Any],
    status: str = "running",
) -> None:
    """Insert a new experiment provenance record into SQLite."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            INSERT INTO experiments
            (experiment_id, name, algorithm, algorithm_version, dataset, model_name, seed, status, config_json, environment_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                exp_id, name, algorithm, "1.0", dataset, model_name, seed, status,
                json.dumps(config), json.dumps(environment), now, now,
            ),
        )
        conn.commit()


def update_experiment_record(
    exp_id: str,
    status: str,
    result_file: Optional[str] = None,
    checkpoint_file: Optional[str] = None,
    matrix_metadata: Optional[Dict[str, Any]] = None,
    error_log: Optional[str] = None,
) -> None:
    """Update status, output artifact paths, or error metadata for an experiment."""
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            UPDATE experiments
            SET status = ?,
                result_file = COALESCE(?, result_file),
                checkpoint_file = COALESCE(?, checkpoint_file),
                matrix_metadata_json = COALESCE(?, matrix_metadata_json),
                error_log = COALESCE(?, error_log),
                updated_at = ?
            WHERE experiment_id = ?
            """,
            (
                status,
                result_file,
                checkpoint_file,
                json.dumps(matrix_metadata) if matrix_metadata is not None else None,
                error_log,
                now,
                exp_id,
            ),
        )
        conn.commit()


def get_experiment_record(exp_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single experiment metadata row by experiment_id."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM experiments WHERE experiment_id = ?", (exp_id,)).fetchone()
    return dict(row) if row else None


def get_experiment_logs(exp_id: str) -> List[Dict[str, str]]:
    """Return chronological log messages recorded for an experiment."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT ts, message FROM experiment_logs WHERE experiment_id = ? ORDER BY id ASC",
            (exp_id,),
        ).fetchall()
    return [{"ts": r[0], "message": r[1]} for r in rows]


def delete_experiment_record(exp_id: str) -> bool:
    """Delete an experiment record and its associated logs from SQLite."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        cur = conn.execute("DELETE FROM experiments WHERE experiment_id = ?", (exp_id,))
        conn.execute("DELETE FROM experiment_logs WHERE experiment_id = ?", (exp_id,))
        conn.commit()
        return cur.rowcount > 0
