# Contributing to `FL_Research_Lab`

## Scientific & Engineering Standards
1. **Truthful Status Labels:** Never mark a method `REPRODUCED` or `EXPERIMENTALLY VALIDATED` without multi-seed benchmark runs; use `UNIT TESTED`, `PARTIALLY IMPLEMENTED`, or `NOT RUN` accurately.
2. **Split Hygiene:** Never train or tune hyperparameters on the held-out test set. Never copy validation metrics into `test_accuracy` / `test_loss` fields.
3. **No Fabricated Metrics:** Never generate synthetic/placeholder accuracy numbers or hide negative results.
4. **Tests Required:** Every change must pass the full suite from the repository root before opening a PR:
   ```powershell
   python -m unittest discover -s tests -v
   ```
5. **Module & Artifact Layout:** Keep core research packages under `src/` (`src.datasets`, `src.implementation`, `src.simulation`, `src.experiments`, `src.visualization`), generated outputs under `results/`, web platform code under `web/`, and reference PDFs under `papers/` read-only.
6. **Security:** Do not commit `.env`, API keys, tokens, build caches (`.vite/`, `dist/`, `node_modules/`), or unrequested large raw datasets.
7. **Docstrings & Clean Changes:** Add concise docstrings to new public classes/functions and keep algorithm/scientific code covered by mathematical or invariant tests.
