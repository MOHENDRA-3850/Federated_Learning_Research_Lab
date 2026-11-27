# Deployment & Security Guide (`FL_Research_Lab`)

## 1. Local Development (Windows PowerShell)
```powershell
# Activate virtual environment (if used) and install dependencies
pip install -r requirements.txt

# Run the backend & frontend locally (single-user local mode)
uvicorn website.backend.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## 2. Environment Variables for Production / Public Deployment
Never expose mutating simulation/delete endpoints publicly without setting `FL_LAB_API_TOKEN`:

| Variable | Default | Description |
|---|---|---|
| `FL_LAB_API_TOKEN` | `""` (disabled locally) | When non-empty, requires `X-API-Key` header on `POST` / `DELETE` endpoints |
| `FL_LAB_CORS_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated allowed CORS origins |
| `FL_LAB_MAX_CLIENTS` | `12` | Upper bound on simulated clients per request |
| `FL_LAB_MAX_ROUNDS` | `50` | Upper bound on communication rounds per request |

```powershell
$env:FL_LAB_API_TOKEN = "replace-with-strong-random-secret"
$env:FL_LAB_CORS_ORIGINS = "https://fl-lab.example.com"
uvicorn website.backend.app:app --host 127.0.0.1 --port 8000 --workers 1
```

## 3. Security Controls Implemented
- **Path Traversal Guard:** `website/backend/config.py` (`safe_resolve`) blocks `..`, `/`, `\`, and resolves strictly inside allowed artifact directories.
- **No Arbitrary Code Execution:** Only validated Pydantic `SimulationRequest` parameters are accepted (`website/backend/schemas.py`).
- **Rate Limiting & Auth:** `website/backend/security.py` enforces sliding-window rate limits (`check_rate_limit`) and optional API key checks (`require_control_auth`).
- **Deletion Protection:** Baseline reference runs cannot be deleted (`403`), and other runs require explicit `{"confirm": true}` (`400` otherwise).
- **Dataset Download Guard:** `datasets/catalog.py` blocks benchmark downloads unless `confirm_download=True`.

## 4. Backup & Reverse Proxy
- Back up `results/experiments.db`, `results/*.json`, and `experiments/*.pt` regularly.
- Place Nginx or Caddy in front of Uvicorn (`127.0.0.1:8000`) with TLS/HTTPS termination.
