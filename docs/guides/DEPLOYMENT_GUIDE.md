# Static Deployment Guide (`FL_Research_Lab`)

`FL_Research_Lab` separates offline Python research execution from a **100% static Vite + React + Three.js public showcase** (`web/frontend/`). No runtime API server, container host, or SQLite database is required.

## 1. Local Python Research Environment (Windows PowerShell)
```powershell
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 2. Publishing Verified Experiments to the Static Archive
New experiment JSON outputs live in `results/` or `results/benchmarks/`. Audit and publish eligible runs offline without leaving temporary checkpoints or raw data in the website folder:

```powershell
# Inspect candidates safely (dry-run by default; detects duplicates & conflicts)
python -m src.experiments.publish_archives

# Copy explicitly verified new JSON archives and regenerate archive_manifest.json
python -m src.experiments.publish_archives --publish --regenerate-manifest
```

## 3. Building & Previewing the Static Website Locally
```powershell
npm --prefix web/frontend install
npm --prefix web/frontend run build
npm --prefix web/frontend run preview
```

- `npm run prebuild` executes `node web/frontend/scripts/generateArchiveManifest.mjs` to index `web/frontend/public/research-experiments/*.json`.
- `npm run build` outputs the standalone static bundle into `web/frontend/dist/`.

## 4. Netlify Hosting Configuration
Root `netlify.toml` configures static builds directly from `web/frontend`:
- **Base directory:** `web/frontend`
- **Build command:** `npm run build`
- **Publish directory:** `dist`
- **SPA Redirect:** `/* -> /index.html` (`200`)
