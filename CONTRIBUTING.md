# Contributing to `FL_Research_Lab`

## Scientific & Engineering Standards
1. **Truthful Status Labels:** Never mark a method `REPRODUCED` or `EXPERIMENTALLY VALIDATED` without multi-seed benchmark runs; use `UNIT TESTED`, `PARTIALLY IMPLEMENTED`, or `NOT RUN` accurately.
2. **Split Hygiene:** Never train or tune hyperparameters on the held-out test set. Never copy validation metrics into `test_accuracy` / `test_loss` fields.
3. **No Fabricated Metrics:** Never generate synthetic/placeholder accuracy numbers or hide negative results.
4. **Tests Required:** Every change must pass the full suite before opening a PR:
   ```powershell
   python -m unittest discover -s tests -v
   ```
5. **Security:** Do not commit `.env`, API keys, tokens, or large raw datasets. Keep `papers/` PDFs read-only.
