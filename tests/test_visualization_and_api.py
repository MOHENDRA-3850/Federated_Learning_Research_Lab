"""Validation tests for generated PNG figures, CSV exports, and FastAPI endpoints."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import matplotlib.image as mpimg
from fastapi.testclient import TestClient

from simulation.prototype_fedavg import run_prototype_simulation
from visualization.generate_plots import export_all_csvs, generate_matrix_heatmaps, generate_static_graphs
from website.backend.app import app


class TestVisualizationAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure artifacts exist if test is run in a clean environment
        if not Path("results/prototype_run.json").exists():
            with open("configs/prototype_config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            run_prototype_simulation(cfg, instrument=False)
        if not Path("results/prototype_instrumented_run.json").exists():
            with open("configs/prototype_config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg["results_path"] = "results/prototype_instrumented_run.json"
            cfg["checkpoint_path"] = "experiments/prototype_instrumented_checkpoint.pt"
            run_prototype_simulation(cfg, instrument=True)
        if not Path("visualization/figures/accuracy_curve.png").exists():
            generate_static_graphs()
            generate_matrix_heatmaps()
            export_all_csvs()

    def test_png_files_exist_and_open(self):
        expected_pngs = [
            "visualization/figures/accuracy_curve.png",
            "visualization/figures/train_test_loss_curve.png",
            "visualization/figures/communication_cost.png",
            "visualization/figures/round_execution_time.png",
            "visualization/figures/client_feature_correlation_matrix.png",
            "visualization/figures/client_cosine_similarity_matrix.png",
            "visualization/figures/client_linear_cka_matrix.png",
            "visualization/figures/feature_correlation_heatmap.png",
        ]
        for path_str in expected_pngs:
            p = Path(path_str)
            self.assertTrue(p.exists(), f"Missing PNG: {path_str}")
            self.assertGreater(p.stat().st_size, 1000, f"Empty PNG: {path_str}")
            img = mpimg.imread(p)
            self.assertGreater(img.shape[0], 100)
            self.assertGreater(img.shape[1], 100)

    def test_csv_files_exist_and_parse(self):
        expected_csvs = [
            "results/csv/prototype_round_metrics.csv",
            "results/csv/prototype_instrumented_round_metrics.csv",
            "results/csv/prototype_client_metrics.csv",
            "results/csv/client_cosine_similarity_matrix.csv",
            "results/csv/client_linear_cka_matrix.csv",
            "results/csv/client_feature_correlation_matrix.csv",
            "results/csv/feature_dimension_correlation_matrix.csv",
        ]
        for path_str in expected_csvs:
            p = Path(path_str)
            self.assertTrue(p.exists(), f"Missing CSV: {path_str}")
            with open(p, "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertGreater(len(rows), 1, f"CSV has no data rows: {path_str}")

    def test_fastapi_endpoints_and_path_traversal_guard(self):
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)

        ov = client.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertGreaterEqual(ov.json()["total_experiments"], 2)

        cm = client.get("/api/experiments/confusion")
        self.assertEqual(cm.status_code, 200)
        self.assertEqual(len(cm.json()["matrix"]), 10)

        methods = client.get("/api/methods")
        self.assertEqual(methods.status_code, 200)
        self.assertEqual(len(methods.json()["methods"]), 6)

        models = client.get("/api/models")
        self.assertEqual(models.status_code, 200)
        self.assertEqual(len(models.json()["models"]), 4)

        arch = client.get("/api/models/EfficientNetMini/architecture")
        self.assertEqual(arch.status_code, 200)
        self.assertEqual(arch.json()["feature_dim"], 96)

        ds = client.get("/api/datasets")
        self.assertEqual(ds.status_code, 200)
        self.assertEqual(ds.json()["datasets"][0]["id"], "SyntheticDomainDataset")
        self.assertGreaterEqual(len(ds.json()["datasets"]), 9)

        comp = client.get("/api/system/compute")
        self.assertEqual(comp.status_code, 200)
        self.assertIn("pytorch_version", comp.json())

        sys_arch = client.get("/api/system/architecture")
        self.assertEqual(sys_arch.status_code, 200)
        self.assertGreaterEqual(len(sys_arch.json()["components"]), 10)

        rep = client.get("/api/experiments/prototype_run/report")
        self.assertEqual(rep.status_code, 200)
        self.assertIn("Reproducibility Metadata", rep.json()["markdown"])

        dsi = client.get("/api/analysis/domain-shift")
        self.assertEqual(dsi.status_code, 200)
        self.assertGreaterEqual(len(dsi.json()["cases"]), 7)

        # Delete without explicit confirm=true must be rejected (400)
        self.assertEqual(client.request("DELETE", "/api/experiments/exp_missing", json={"confirm": False}).status_code, 400)

        # Path traversal must be blocked (400 or 404)
        self.assertIn(client.get("/api/downloads/csv/..%2Fprototype_run.json").status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
