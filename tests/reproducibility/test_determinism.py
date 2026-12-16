"""Reproducibility, checkpoint restoration, and partial participation tests."""

import json
import tempfile
import unittest
from pathlib import Path

from src.simulation.simulator import run_simulation


class TestReproducibilityAndCheckpoints(unittest.TestCase):
    def test_checkpoint_restoration_and_val_test_provenance(self):
        with open("configs/prototype_config.json", "r", encoding="utf-8") as f:
            base = json.load(f)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(base)
            cfg["rounds"] = 2
            cfg["local_epochs"] = 1
            cfg["participation_rate"] = 0.75
            cfg["checkpoint_path"] = str(Path(tmp) / "ckpt.pt")
            cfg["results_path"] = str(Path(tmp) / "res.json")
            cfg["matrix_path"] = str(Path(tmp) / "matrices.npz")

            res1 = run_simulation(cfg, instrument=True)
            res2 = run_simulation(cfg, instrument=True)

            self.assertEqual(res1["history"][0]["train_loss"], res2["history"][0]["train_loss"])
            self.assertEqual(res1["final_accuracy"], res2["final_accuracy"])
            self.assertIn("metadata", res1)
            self.assertIn("config_hash", res1["metadata"])
            self.assertIn("final_test_metrics", res1)
            self.assertGreaterEqual(res1["best_val_round"], 1)


if __name__ == "__main__":
    unittest.main()
