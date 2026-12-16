"""Pure scientific visualization, CSV export, and Markdown report tests (no API dependency)."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import matplotlib.image as mpimg

from src.visualization import generate_plots
from src.visualization.reports import generate_markdown_report, write_report_from_json


class TestVisualizationAndReports(unittest.TestCase):
    def test_committed_png_figures_exist_and_open(self):
        expected_pngs = [
            "results/figures/accuracy_curve.png",
            "results/figures/train_test_loss_curve.png",
            "results/figures/communication_cost.png",
            "results/figures/round_execution_time.png",
            "results/figures/client_feature_correlation_matrix.png",
            "results/figures/client_cosine_similarity_matrix.png",
            "results/figures/client_linear_cka_matrix.png",
            "results/figures/feature_correlation_heatmap.png",
        ]
        for path_str in expected_pngs:
            p = Path(path_str)
            self.assertTrue(p.exists(), f"Missing PNG: {path_str}")
            self.assertGreater(p.stat().st_size, 1000, f"Empty PNG: {path_str}")
            img = mpimg.imread(p)
            self.assertGreater(img.shape[0], 100)
            self.assertGreater(img.shape[1], 100)

    def test_committed_csv_exports_exist_and_parse(self):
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

    def test_markdown_report_generation_from_result_json(self):
        src_json = Path("results/prototype_run.json")
        self.assertTrue(src_json.exists(), "Baseline prototype_run.json is required")
        data = json.loads(src_json.read_text(encoding="utf-8"))

        md = generate_markdown_report(data)
        for heading in (
            "## 1. Reproducibility Metadata",
            "## 2. Dataset & Configuration",
            "## 3. Held-Out Test Results",
            "## 4. Round-by-Round Metrics",
            "## 5. Limitations & Provenance",
        ):
            self.assertIn(heading, md)
        self.assertIn(data["experiment_name"], md)
        self.assertIn(str(data["final_accuracy"]), md)

        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "reports" / "proto_report.md"
            written = write_report_from_json(src_json, out_md)
            self.assertTrue(written.exists())
            self.assertEqual(written.read_text(encoding="utf-8"), md)

    def test_offline_plot_and_csv_generation_isolated(self):
        orig_fig_dir = generate_plots.FIG_DIR
        orig_csv_dir = generate_plots.CSV_DIR
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            generate_plots.FIG_DIR = tmp_path / "figures"
            generate_plots.CSV_DIR = tmp_path / "csv"
            try:
                figs = generate_plots.generate_static_graphs("results/prototype_run.json")
                mats = generate_plots.generate_matrix_heatmaps()
                csvs = generate_plots.export_all_csvs()
                self.assertGreaterEqual(len(figs), 4)
                self.assertGreaterEqual(len(mats), 3)
                self.assertGreaterEqual(len(csvs), 7)
                for path in figs + mats + csvs:
                    self.assertTrue(path.exists(), f"Missing isolated output: {path}")
            finally:
                generate_plots.FIG_DIR = orig_fig_dir
                generate_plots.CSV_DIR = orig_csv_dir


if __name__ == "__main__":
    unittest.main()
