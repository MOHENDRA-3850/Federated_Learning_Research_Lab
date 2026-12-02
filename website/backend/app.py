"""Modular FastAPI application entrypoint for FL_Research_Lab (Part 13)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("TORCH_DISABLE_MKLDNN", "1")

from contextlib import closing
import csv
import io
import sqlite3
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from experiments.reproducibility import collect_environment_manifest

from website.backend.config import (
    API_TOKEN,
    CORS_ORIGIN_REGEX,
    CORS_ORIGINS,
    CSV_DIR,
    DATA_DIR,
    DB_PATH,
    EXP_DIR,
    FIG_DIR,
    FRONTEND_DIR,
    RESULTS_DIR,
    safe_resolve,
)
from website.backend.database import get_experiment_logs, get_experiment_record, init_db
from website.backend.schemas import DeleteExperimentRequest, SimulationRequest
from website.backend.security import check_rate_limit, require_control_auth
from website.backend.services.experiment_service import (
    delete_experiment,
    get_simulation_status,
    list_experiment_files,
    list_experiments,
    reproduce_experiment,
    start_simulation,
    stop_simulation,
)
from website.backend.services.registry_service import (
    REGISTERED_MODELS,
    get_system_architecture_map,
    get_system_compute_info,
    inspect_pytorch_model,
    list_datasets_info,
    list_models_info,
    list_research_methods,
)
from website.backend.services.report_service import (
    evaluate_saved_confusion_matrix,
    get_experiment_report_markdown,
    load_json_safe,
)

init_db()

app = FastAPI(
    title="FL_Research_Lab",
    version="4.0.0",
    description="Modular Federated Learning Research Platform API with SQLite provenance and real PyTorch introspection.",
)
_REQUIRED_CORS_ORIGINS = [
    "https://federated-learning.netlify.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_ALLOWED_ORIGINS = list(
    dict.fromkeys([*_REQUIRED_CORS_ORIGINS, *(o for o in CORS_ORIGINS if o != "*")])
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "database": DB_PATH.exists(),
        "workspace": "FL_Research_Lab",
        "version": "4.0.0",
        "auth_required": False,
        "delete_protected": bool(API_TOKEN),
        "persistent_storage": bool(DATA_DIR),
        "storage_mode": "persistent_disk" if DATA_DIR else "local_ephemeral",
    }


@app.get("/api/experiments/prototype")
def get_prototype_results() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "prototype_run.json")


@app.get("/api/experiments/instrumented")
def get_instrumented_results() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "prototype_instrumented_run.json")


@app.get("/api/analysis/domain-shift")
def get_domain_shift_investigation() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "domain_shift_investigation.json")


@app.get("/api/downloads/list")
def list_downloads() -> Dict[str, Any]:
    return {
        "csv": sorted([p.name for p in CSV_DIR.glob("*.csv")]) if CSV_DIR.exists() else [],
        "json": sorted([p.name for p in RESULTS_DIR.glob("*.json")]) if RESULTS_DIR.exists() else [],
        "png": sorted([p.name for p in FIG_DIR.glob("*.png")]) if FIG_DIR.exists() else [],
        "svg": sorted([p.name for p in FIG_DIR.glob("*.svg")]) if FIG_DIR.exists() else [],
        "pdf": sorted([p.name for p in FIG_DIR.glob("*.pdf")]) if FIG_DIR.exists() else [],
        "checkpoints": sorted([p.name for p in EXP_DIR.glob("*.pt")]) if EXP_DIR.exists() else [],
    }


@app.get("/api/downloads/csv/{filename}")
def download_csv(filename: str) -> FileResponse:
    return FileResponse(path=safe_resolve(CSV_DIR, filename), media_type="text/csv", filename=filename)


@app.get("/api/downloads/json/{filename}")
def download_json(filename: str) -> FileResponse:
    return FileResponse(path=safe_resolve(RESULTS_DIR, filename), media_type="application/json", filename=filename)


@app.get("/api/downloads/png/{filename}")
def download_png(filename: str) -> FileResponse:
    return FileResponse(path=safe_resolve(FIG_DIR, filename), media_type="image/png", filename=filename)


@app.get("/api/downloads/svg/{filename}")
def download_svg(filename: str) -> FileResponse:
    return FileResponse(path=safe_resolve(FIG_DIR, filename), media_type="image/svg+xml", filename=filename)


@app.get("/api/downloads/checkpoint/{filename}")
def download_checkpoint(filename: str) -> FileResponse:
    return FileResponse(path=safe_resolve(EXP_DIR, filename), media_type="application/octet-stream", filename=filename)


@app.get("/api/overview")
@app.get("/api/project/overview")
def get_overview() -> Dict[str, Any]:
    exp_files = list_experiment_files()
    with closing(sqlite3.connect(DB_PATH)) as conn:
        rows = conn.execute("SELECT status FROM experiments").fetchall()
    completed = sum(1 for (s,) in rows if s == "completed")
    active = sum(1 for (s,) in rows if s == "running")

    primary_path = RESULTS_DIR / "prototype_instrumented_run.json"
    if not primary_path.exists() and exp_files:
        primary_path = exp_files[0]
    primary = load_json_safe(primary_path) if primary_path.exists() else {}
    p_hist = primary.get("history", [])
    p_last = p_hist[-1] if p_hist else {}
    methods = list_research_methods()

    return {
        "registered_algorithms": len(methods),
        "implemented_algorithms": sum(1 for m in methods if m["implemented"]),
        "available_datasets": len(list_datasets_info()),
        "total_experiments": max(len(exp_files), len(rows)),
        "completed_experiments": completed,
        "active_experiments": active,
        "available_checkpoints": len(list(EXP_DIR.glob("*.pt"))) if EXP_DIR.exists() else 0,
        "active_clients": primary.get("config", {}).get("num_clients", 4),
        "current_round": p_last.get("round", 0),
        "global_accuracy": primary.get("final_accuracy", p_last.get("test_accuracy", 0.0)),
        "train_loss": p_last.get("train_loss", 0.0),
        "test_loss": p_last.get("test_loss", 0.0),
        "comm_overhead_mb": primary.get("total_comm_mb", 0.0),
        "upload_mb": primary.get("total_upload_mb", 0.0),
        "broadcast_mb": primary.get("total_broadcast_mb", 0.0),
        "execution_time_sec": primary.get("total_time_sec", 0.0),
        "device": primary.get("device", get_system_compute_info()["selected_device"]),
        "artifacts": {
            "png": len(list(FIG_DIR.glob("*.png"))) if FIG_DIR.exists() else 0,
            "svg": len(list(FIG_DIR.glob("*.svg"))) if FIG_DIR.exists() else 0,
            "csv": len(list(CSV_DIR.glob("*.csv"))) if CSV_DIR.exists() else 0,
            "checkpoints": len(list(EXP_DIR.glob("*.pt"))) if EXP_DIR.exists() else 0,
        },
        "latest_experiment": primary_path.name if primary_path.exists() else "Not available",
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    return {"models": list_models_info()}


@app.get("/api/models/{model_id}/architecture")
def get_model_architecture(model_id: str) -> Dict[str, Any]:
    if model_id not in REGISTERED_MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found in registry.")
    return inspect_pytorch_model(model_id)


@app.get("/api/algorithms")
@app.get("/api/methods")
def get_research_methods() -> Dict[str, Any]:
    methods = list_research_methods()
    return {"methods": methods, "algorithms": methods}


@app.get("/api/datasets")
def get_datasets() -> Dict[str, Any]:
    return {"datasets": list_datasets_info()}


@app.get("/api/experiments")
@app.get("/api/experiments/history")
def get_experiments(
    search: str = Query(default=""),
    algorithm: str = Query(default=""),
    partition: str = Query(default=""),
    dataset: str = Query(default=""),
    seed: Optional[int] = Query(default=None),
    sort_by: str = Query(default="newest"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
) -> Dict[str, Any]:
    return list_experiments(
        search=search, algorithm=algorithm, partition=partition,
        dataset=dataset, seed=seed, sort_by=sort_by, page=page, page_size=page_size,
    )


def _resolve_experiment_json_path(experiment_id: str) -> Any:
    """Resolve by SQLite result_file first (UUID experiment_id), then fallback to <stem>.json."""
    rec = get_experiment_record(experiment_id)
    if rec and rec.get("result_file"):
        return safe_resolve(RESULTS_DIR, str(rec["result_file"]))
    return safe_resolve(RESULTS_DIR, f"{experiment_id}.json")


@app.get("/api/experiments/{experiment_id}/csv")
def export_experiment_csv(experiment_id: str) -> StreamingResponse:
    data = load_json_safe(_resolve_experiment_json_path(experiment_id))
    history = data.get("history", [])
    buf = io.StringIO()
    if history:
        writer = csv.DictWriter(buf, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{experiment_id}_metrics.csv"'},
    )


@app.get("/api/benchmarks/suite")
def get_benchmark_suite() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "benchmarks" / "benchmark_suite.json")


@app.get("/api/benchmarks/ablations")
def get_ablation_studies() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "benchmarks" / "ablation_studies.json")


@app.get("/api/benchmarks/non-iid")
def get_non_iid_suite() -> Dict[str, Any]:
    return load_json_safe(RESULTS_DIR / "benchmarks" / "non_iid_suite.json")


@app.get("/api/reproducibility/manifest")
def get_reproducibility_manifest() -> Dict[str, Any]:
    return collect_environment_manifest()


@app.get("/api/experiments/confusion")
def get_confusion_matrix() -> Dict[str, Any]:
    return evaluate_saved_confusion_matrix()


@app.get("/api/experiments/{experiment_id}/metrics")
def get_experiment_metrics(experiment_id: str) -> Dict[str, Any]:
    return load_json_safe(_resolve_experiment_json_path(experiment_id))


@app.get("/api/experiments/{experiment_id}/report")
def get_experiment_report(experiment_id: str) -> Dict[str, Any]:
    return get_experiment_report_markdown(experiment_id)


@app.get("/api/experiments/{experiment_id}/logs")
def get_logs(experiment_id: str) -> Dict[str, Any]:
    return {"experiment_id": experiment_id, "logs": get_experiment_logs(experiment_id)}


@app.post("/api/experiments/{experiment_id}/reproduce")
def post_reproduce(experiment_id: str, request: Request) -> Dict[str, Any]:
    check_rate_limit(request)
    return reproduce_experiment(experiment_id)


@app.delete("/api/experiments/{experiment_id}", dependencies=[Depends(require_control_auth)])
def delete_exp(experiment_id: str, body: DeleteExperimentRequest) -> Dict[str, Any]:
    return delete_experiment(experiment_id, confirm=body.confirm)


@app.post("/api/simulation/start")
def post_start_simulation(req: SimulationRequest, request: Request) -> Dict[str, Any]:
    check_rate_limit(request)
    return start_simulation(req)


@app.post("/api/simulation/stop")
def post_stop_simulation(request: Request) -> Dict[str, Any]:
    check_rate_limit(request)
    return stop_simulation()


@app.get("/api/simulation/status")
def get_sim_status() -> Dict[str, Any]:
    return get_simulation_status()


@app.get("/api/system/compute")
def get_system_compute() -> Dict[str, Any]:
    return get_system_compute_info()


@app.get("/api/system/architecture")
def get_system_architecture() -> Dict[str, Any]:
    return {"components": get_system_architecture_map()}
