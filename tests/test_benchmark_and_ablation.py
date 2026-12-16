"""End-to-end tests for fair benchmark comparison, Non-IID regimes, and ablation suites."""

import tempfile
import unittest
from pathlib import Path

from src.experiments.ablation import run_all_ablations
from src.experiments.benchmark import METHOD_COMPATIBILITY, run_benchmark_suite, run_non_iid_suite
from src.experiments.benchmark.reporting import generate_benchmark_figures, render_benchmark_markdown


class TestBenchmarkAndAblation(unittest.TestCase):
    def test_method_compatibility_and_fair_comparison_runner(self):
        self.assertTrue(METHOD_COMPATIBILITY["FedAvg"]["homogeneous_only"])
        self.assertEqual(METHOD_COMPATIBILITY["MAPSeg"]["modality"], "3d_volumetric")

        # Heterogeneous run: FedAvg and MAPSeg must be explicitly marked skipped_incompatible
        bench = run_benchmark_suite(
            methods=("FedAvg", "FCCL", "FCCL+", "FedHARM", "FedFoA", "MAPSeg"),
            seeds=(42,),
            partition="dirichlet",
            rounds=1,
            num_clients=2,
            samples_per_client=36,
            heterogeneous=True,
        )
        self.assertEqual(bench["summary_by_method"]["FedAvg"]["status"], "skipped_incompatible")
        self.assertEqual(bench["summary_by_method"]["MAPSeg"]["status"], "skipped_incompatible")
        for m in ("FCCL", "FCCL+", "FedHARM", "FedFoA"):
            self.assertEqual(bench["summary_by_method"][m]["status"], "completed")

        # Homogeneous FedAvg baseline run
        homo = run_benchmark_suite(
            methods=("FedAvg",),
            seeds=(42, 123),
            partition="iid",
            rounds=1,
            num_clients=2,
            samples_per_client=24,
            heterogeneous=False,
        )
        self.assertEqual(homo["summary_by_method"]["FedAvg"]["status"], "completed")
        self.assertEqual(homo["summary_by_method"]["FedAvg"]["accuracy"]["n"], 2)

    def test_controlled_non_iid_regimes_and_all_four_ablations(self):
        non_iid = run_non_iid_suite(method="FCCL+", seeds=(42,), rounds=1, num_clients=2, samples_per_client=32)
        self.assertEqual(set(non_iid["regimes"].keys()), {"iid", "label_skew", "quantity_skew", "domain_shift"})
        self.assertFalse(non_iid["regimes"]["label_skew"]["use_domain_shift"])
        self.assertTrue(non_iid["regimes"]["domain_shift"]["use_domain_shift"])

        ablations = run_all_ablations(seed=42)
        self.assertEqual(len(ablations["fccl_plus"]), 5)
        self.assertEqual(len(ablations["fedfoa"]), 5)
        self.assertEqual(len(ablations["fedharm"]), 4)
        self.assertEqual(len(ablations["mapseg"]), 4)

        md = render_benchmark_markdown(
            {"git_commit": "test", "seeds": [42], "summary_by_method": {}},
            non_iid,
            ablations,
        )
        self.assertIn("Controlled Non-IID Regimes", md)
        self.assertIn("MAPSeg (3D Dice)", md)

        with tempfile.TemporaryDirectory() as tmp:
            figs = generate_benchmark_figures({"summary_by_method": {}}, ablations, Path(tmp))
            self.assertTrue(any(p.suffix == ".png" for p in figs))
            self.assertTrue(any(p.suffix == ".svg" for p in figs))


if __name__ == "__main__":
    unittest.main()
