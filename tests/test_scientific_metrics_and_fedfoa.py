"""Task 9 scientific correctness, Student-t CI, FedFoA batch safety, metrics, and comm accounting tests."""

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t as student_t
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.download import load_synthetic_four_way_splits
from src.datasets.partitioning import build_federated_partitions
from src.experiments.ablation.runner import run_fedfoa_ablation, run_mapseg_ablation
from src.experiments.benchmark.centralized_sanity import run_centralized_synthetic_sanity
from src.experiments.benchmark.reporting import render_benchmark_markdown
from src.experiments.benchmark.runner import (
    CONFIRMATORY_TEST_SEED_OFFSET,
    EXPLORATORY_TEST_FINGERPRINTS,
    _TrackedTestDataLoader,
    _run_single_method_seed,
    compute_dataset_fingerprint,
    get_frozen_confirmatory_benchmark_config,
    get_planned_longer_synthetic_config,
    run_benchmark_suite,
)
from src.experiments.reliability.runner import summarize_metric_series
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.simulation.evaluation import compute_classification_metrics_from_arrays, evaluate_pooled_classifiers


def _dummy_dataset(n: int, num_classes: int = 10, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.arange(n, dtype=torch.long) % num_classes
    return TensorDataset(x, y)


class TestTask9ScientificMetricsAndFedFoA(unittest.TestCase):
    def test_student_t_confidence_intervals_across_sample_sizes(self):
        # n = 0 must raise explicit ValueError
        with self.assertRaises(ValueError):
            summarize_metric_series([])

        # n = 1: mean valid, dispersion & CI fields explicitly None (not zero!)
        s1 = summarize_metric_series([0.42])
        self.assertEqual(s1["n"], 1)
        self.assertEqual(s1["df"], 0)
        self.assertEqual(s1["mean"], 0.42)
        self.assertIsNone(s1["std"])
        self.assertIsNone(s1["se"])
        self.assertIsNone(s1["t_crit"])
        self.assertIsNone(s1["ci95"])
        self.assertIsNone(s1["ci95_lower"])
        self.assertIsNone(s1["ci95_upper"])
        self.assertEqual(s1["ci_method"], "undefined_n1")

        # n = 2 (df=1), n = 3 (df=2), n = 5 (df=4), including unclamped bounds (<0 and >1)
        for vals in ([0.1, 0.2], [0.85, 0.99], [0.1, 0.1, 0.1125], [0.4, 0.5, 0.6, 0.55, 0.45]):
            out = summarize_metric_series(vals)
            n = len(vals)
            df = n - 1
            arr = np.asarray(vals, dtype=np.float64)
            sd = float(np.std(arr, ddof=1))
            se = sd / math.sqrt(n)
            t_expected = float(student_t.ppf(0.975, df=df))
            ci_expected = t_expected * se
            self.assertEqual(out["n"], n)
            self.assertEqual(out["df"], df)
            self.assertAlmostEqual(out["t_crit"], t_expected, places=5)
            self.assertAlmostEqual(out["se"], se, places=5)
            self.assertAlmostEqual(out["ci95"], ci_expected, places=5)
            self.assertAlmostEqual(out["ci95_lower"], float(arr.mean()) - ci_expected, places=5)
            self.assertAlmostEqual(out["ci95_upper"], float(arr.mean()) + ci_expected, places=5)
            self.assertEqual(out["ci_method"], "student_t_95")
        # Explicit verify CIs are not clamped to [0, 1]
        self.assertLess(summarize_metric_series([0.1, 0.2])["ci95_lower"], 0.0)
        self.assertGreater(summarize_metric_series([0.85, 0.99])["ci95_upper"], 1.0)

    def test_fedfoa_minimum_batch_handling_and_zero_batch_protection(self):
        proj_dim = 16
        # Case A: Client size below projection dimension must raise ValueError
        p_small = create_client_profile("SimpleCNN", feat_dim=proj_dim)
        with self.assertRaises(ValueError):
            FedFoAClient(0, p_small, _dummy_dataset(proj_dim - 1), batch_size=proj_dim)

        # Case B: batch_size < proj_dim must raise ValueError
        with self.assertRaises(ValueError):
            FedFoAClient(0, p_small, _dummy_dataset(40), batch_size=proj_dim - 1)

        # Case C: Client size below requested batch_size (20 < 32), but >= proj_dim (16) -> adapts to 20
        c_adapt = FedFoAClient(0, create_client_profile("SimpleCNN", feat_dim=proj_dim), _dummy_dataset(20), batch_size=32)
        self.assertEqual(c_adapt.effective_batch_size, 20)
        res_adapt = c_adapt.local_ssl_epoch(warmup=True)
        self.assertEqual(res_adapt["batches_executed"], 1)
        self.assertEqual(res_adapt["effective_batch_size"], 20)
        self.assertEqual(res_adapt["sample_count"], 20)
        self.assertEqual(res_adapt["proj_dim"], proj_dim)
        self.assertGreater(float(res_adapt["r_bar"].abs().sum().item()), 0.0)

        # Case D: Exactly one valid batch (n == proj_dim == batch_size)
        c_exact = FedFoAClient(1, create_client_profile("MobileNetMini", feat_dim=proj_dim), _dummy_dataset(proj_dim, seed=1), batch_size=proj_dim)
        res_exact = c_exact.local_ssl_epoch(warmup=True)
        self.assertEqual(res_exact["batches_executed"], 1)
        self.assertEqual(res_exact["r_bar"].shape, (proj_dim, proj_dim))

        # Case E: Consistent R-factor dimensions accepted by FedFoAServer & zero-batch guard if loader bypassed
        srv = FedFoAServer(proj_dim=proj_dim)
        pool = srv.update_pool([res_adapt["r_bar"], res_exact["r_bar"]])
        self.assertEqual(len(pool), 2)
        c_adapt.loader = DataLoader(_dummy_dataset(proj_dim), batch_size=proj_dim + 1, drop_last=True)
        with self.assertRaises(RuntimeError):
            c_adapt.local_ssl_epoch(warmup=True)

    def test_pooled_vs_per_client_metrics_differ_under_specialization(self):
        class _ConstHead(torch.nn.Module):
            def __init__(self, target_cls: int):
                super().__init__()
                self.target_cls = target_cls

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                logits = torch.full((x.shape[0], 3), -10.0)
                logits[:, self.target_cls] = 10.0
                return logits

        ds = TensorDataset(torch.zeros(6, 3, 4, 4), torch.tensor([0, 0, 1, 1, 2, 2]))
        dl = DataLoader(ds, batch_size=6, shuffle=False)
        out = evaluate_pooled_classifiers(
            [_ConstHead(0), _ConstHead(1), _ConstHead(2)], dl, torch.device("cpu"), num_classes=3
        )
        # Per-client each predicts 1/3 classes -> per-client F1 for predicted class = 2*(1/3*1)/(4/3)=0.5 -> macro F1 = 0.5/3 = 0.166667
        self.assertAlmostEqual(out["mean_client_macro_f1"], 0.166667, places=5)
        # Pooled confusion matrix across all 3 models has precision=1/3, recall=1/3 across ALL 3 classes -> macro_f1 = 0.333333
        self.assertAlmostEqual(out["pooled_metrics"]["macro_f1"], 0.333333, places=5)
        self.assertEqual(out["pooled_metrics"]["pred_hist"], [6, 6, 6])
        self.assertEqual(out["pooled_metrics"]["true_hist"], [6, 6, 6])

    def test_complete_classification_metrics_comm_bytes_and_fairness_metadata(self):
        # Test FedAvg (homogeneous), FCCL+ (unlabeled proxy), FedHARM (labeled shared), FedFoA (FedSSL + probe)
        fedavg_run = _run_single_method_seed(
            method="FedAvg", seed=42, partition="iid", use_domain_shift=False,
            rounds=1, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=False,
        )
        fccl_run = _run_single_method_seed(
            method="FCCL+", seed=42, partition="iid", use_domain_shift=False,
            rounds=1, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
        )
        harm_run = _run_single_method_seed(
            method="FedHARM", seed=42, partition="iid", use_domain_shift=False,
            rounds=1, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
        )
        foa_run = _run_single_method_seed(
            method="FedFoA", seed=42, partition="iid", use_domain_shift=False,
            rounds=2, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
        )

        # Verify full metrics + JSON serializability across all 4 methods (no None macro_f1 for FedFoA!)
        for run in (fedavg_run, fccl_run, harm_run, foa_run):
            serialized = json.dumps(run)
            self.assertGreater(len(serialized), 100)
            m = run["metrics"]
            for key in (
                "accuracy" if "accuracy" in m else "final_accuracy",
                "macro_f1",
                "weighted_f1",
                "balanced_accuracy",
                "per_class_precision",
                "per_class_recall",
                "per_class_f1",
                "confusion_matrix",
                "pred_hist",
                "true_hist",
                "ece",
                "brier_score",
            ):
                if key == "accuracy":
                    continue
                self.assertIsNotNone(m[key], f"{run['method']} had None for {key}")
            self.assertEqual(len(m["confusion_matrix"]), 10)
            self.assertEqual(sum(m["pred_hist"]), sum(m["true_hist"]))
            self.assertIn("fairness_metadata", run)
            self.assertIn("communication", m)

        # FedFoA separate timing + no empty zero uploads + round-level control metadata
        self.assertIsNotNone(foa_run["metrics"]["ssl_train_time_sec"])
        self.assertIsNotNone(foa_run["metrics"]["probe_train_time_sec"])
        self.assertEqual(foa_run["metrics"]["upload_bytes"], 2 * 2 * (32 * 32 * 4))
        self.assertEqual(foa_run["metrics"]["one_time_provisioning_bytes"], 0)
        # Round 0 warmup has 0 metadata; Round 1 non-warmup has 2 clients * (4 bytes * pool size 2) = 16 bytes
        self.assertEqual(foa_run["metrics"]["selection_metadata_bytes"], 2 * 4 * 2)
        self.assertEqual(
            foa_run["metrics"]["total_network_comm_bytes"],
            foa_run["metrics"]["comm_bytes"] + foa_run["metrics"]["selection_metadata_bytes"],
        )
        self.assertEqual(foa_run["metrics"]["communication"]["scope"], "aggregate_all_clients_all_rounds")
        self.assertIn("pooled_metrics", foa_run["metrics"])

        # Zero-message edge cases: rounds=0 sends 0 bytes, and FedFoA warmup round downloads 0 bytes
        zero_run = _run_single_method_seed(
            method="FedAvg", seed=42, partition="iid", use_domain_shift=False,
            rounds=0, num_clients=2, samples_per_client=20, dirichlet_alpha=0.5, heterogeneous=False,
        )
        self.assertEqual(zero_run["metrics"]["upload_bytes"], 0)
        self.assertEqual(zero_run["metrics"]["download_bytes"], 0)
        self.assertEqual(zero_run["metrics"]["comm_bytes"], 0)
        self.assertEqual(zero_run["metrics"]["total_network_comm_bytes"], 0)
        self.assertEqual(zero_run["metrics"]["communication"]["num_transmissions"], 0)

        c_wu = FedFoAClient(0, create_client_profile("SimpleCNN", feat_dim=16), _dummy_dataset(32), batch_size=16)
        wu_out = c_wu.local_ssl_epoch(server_r_pool=[torch.eye(16)], warmup=True)
        self.assertEqual(wu_out["bytes_downloaded"], 0)
        self.assertEqual(wu_out["selection_metadata_bytes"], 0)
        self.assertEqual(wu_out["r_downloaded_count"], 0)

        # Render markdown must handle n=1 CI safely (ci95=None, std=None)
        bench_n1 = run_benchmark_suite(
            methods=("FedAvg",), seeds=(42,), partition="iid", rounds=1, num_clients=2, samples_per_client=24, heterogeneous=False
        )
        md = render_benchmark_markdown(bench_n1, {"method": "FedAvg", "regimes": {}}, {})
        self.assertIn("N/A (n=1)", md)

        # Proxy provisioning strictly separated from algorithmic bytes
        self.assertGreater(fccl_run["metrics"]["proxy_provisioning_bytes"], 0)
        self.assertEqual(fccl_run["metrics"]["shared_subset_provisioning_bytes"], 0)
        self.assertEqual(
            fccl_run["metrics"]["total_comm_with_provisioning_bytes"],
            fccl_run["metrics"]["comm_bytes"] + fccl_run["metrics"]["proxy_provisioning_bytes"],
        )

        self.assertEqual(harm_run["metrics"]["proxy_provisioning_bytes"], 0)
        self.assertGreater(harm_run["metrics"]["shared_subset_provisioning_bytes"], 0)
        self.assertEqual(
            harm_run["metrics"]["total_comm_with_provisioning_bytes"],
            harm_run["metrics"]["comm_bytes"] + harm_run["metrics"]["shared_subset_provisioning_bytes"],
        )

        # Comparison groups preserved separately in benchmark suite
        bench = run_benchmark_suite(
            methods=("FedAvg", "FCCL+", "FedFoA"),
            seeds=(42,),
            partition="iid",
            rounds=1,
            num_clients=2,
            samples_per_client=36,
            heterogeneous=True,
        )
        self.assertIn("comparison_groups", bench)
        self.assertIn("group_d_heterogeneous_public_data_free_fedssl", bench["comparison_groups"])
        self.assertIn("group_b_heterogeneous_unlabeled_proxy_kd", bench["comparison_groups"])

    def test_centralized_sanity_baseline_val_only_selection_and_artifacts_intact(self):
        # Verify validation-based selection & single test evaluation
        eval_calls = {"val": 0, "test": 0}
        from src.experiments.benchmark import centralized_sanity as cs_mod

        orig_eval = cs_mod.evaluate_classifier

        def spy_eval(model, loader, device, num_classes=10):
            if len(loader.dataset) == 55:
                eval_calls["val"] += 1
            elif len(loader.dataset) == 80:
                eval_calls["test"] += 1
            return orig_eval(model, loader, device, num_classes=num_classes)

        with tempfile.TemporaryDirectory() as tmp, patch.object(cs_mod, "evaluate_classifier", spy_eval):
            out_file = Path(tmp) / "sanity.json"
            res = run_centralized_synthetic_sanity(
                seed=42, epochs=5, output_path=str(out_file)
            )
            self.assertTrue(out_file.exists())

        self.assertEqual(eval_calls["val"], 5)
        self.assertEqual(eval_calls["test"], 1)
        self.assertEqual(res["selection_summary"]["test_evaluations_performed"], 1)
        self.assertEqual(res["data_protocol"]["sample_counts"]["train"], 192)
        self.assertEqual(res["data_protocol"]["sample_counts"]["proxy_held_unused"], 27)
        self.assertEqual(res["data_protocol"]["sample_counts"]["val"], 55)
        self.assertEqual(res["data_protocol"]["sample_counts"]["test"], 80)
        self.assertIn("confusion_matrix", res["test_metrics"])
        self.assertIn("macro_f1", res["test_metrics"])
        self.assertIn("pred_hist", res["test_metrics"])

        # MAPSeg ablation records diagnostic deltas
        map_res = run_mapseg_ablation(seed=42)
        for item in map_res:
            self.assertIn("student_param_delta", item["metrics"])
            self.assertIn("teacher_param_delta", item["metrics"])
            self.assertIn("teacher_student_pred_diff_fraction", item["metrics"])
            self.assertIn("ablation_config", item["metrics"])

        # Historical artifacts must still exist cleanly
        for rel in (
            "results/benchmarks/benchmark_suite.json",
            "results/benchmarks/ablation_studies.json",
            "results/rebaseline_proxy_v1/heterogeneous_benchmark_dirichlet_s3.json",
            "results/checkpoints/prototype_checkpoint.pt",
            "web/frontend/public/research-experiments/archive_manifest.json",
        ):
            p = Path(rel)
            self.assertTrue(p.exists(), f"Missing preserved artifact: {rel}")
            self.assertGreater(len(hashlib.sha256(p.read_bytes()).hexdigest()), 0)

    def test_classification_metric_edge_cases_deterministic_toy_arrays(self):
        # Case (a) & (b): Class 1 in y_true but absent in y_pred; Class 2 absent from both
        probs_single = np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.3, 0.1]])
        labels_two = np.array([0, 0, 1, 1])
        m1 = compute_classification_metrics_from_arrays(probs_single, labels_two, avg_loss=0.5, num_classes=3)
        self.assertEqual(m1["averaging_policy"], "present_union_zero_division_0")
        self.assertEqual(len(m1["confusion_matrix"]), 3)
        self.assertEqual(m1["per_class_precision"], [0.5, None, None])
        self.assertEqual(m1["per_class_recall"], [1.0, 0.0, None])
        self.assertEqual(m1["per_class_f1"], [round(2 * 2 / 6, 6), 0.0, None])
        self.assertAlmostEqual(m1["balanced_accuracy"], 0.5, places=6)
        self.assertAlmostEqual(m1["macro_precision"], 0.25, places=6)
        self.assertAlmostEqual(m1["weighted_precision"], 0.25, places=6)
        self.assertAlmostEqual(m1["macro_recall"], 0.5, places=6)
        self.assertAlmostEqual(m1["macro_f1"], round((2 / 3) / 2.0, 6), places=6)
        self.assertAlmostEqual(m1["weighted_f1"], round((2 / 3) * 0.5, 6), places=6)
        self.assertIsNone(m1["roc_auc_ovr"])  # missing class 2 -> explicitly None

        # Case (c): Class 1 present only in predictions (false alarm), Class 2 absent from both
        probs_false_alarm = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
        labels_all_zero = np.array([0, 0])
        m_fa = compute_classification_metrics_from_arrays(probs_false_alarm, labels_all_zero, avg_loss=0.8, num_classes=3)
        self.assertEqual(m_fa["per_class_precision"], [1.0, 0.0, None])
        self.assertEqual(m_fa["per_class_recall"], [0.5, None, None])
        self.assertEqual(m_fa["per_class_f1"], [round(2 / 3, 6), 0.0, None])
        self.assertAlmostEqual(m_fa["macro_precision"], 0.5, places=6)
        self.assertAlmostEqual(m_fa["macro_recall"], 0.25, places=6)
        self.assertAlmostEqual(m_fa["balanced_accuracy"], 0.5, places=6)
        self.assertAlmostEqual(m_fa["weighted_precision"], 1.0, places=6)
        self.assertAlmostEqual(m_fa["weighted_recall"], 0.5, places=6)

        # Complete disjoint mismatch (labels all class 0, predictions all class 1, class 2 absent)
        probs_disjoint = np.array([[0.1, 0.9, 0.0], [0.2, 0.8, 0.0]])
        labels_zeros = np.array([0, 0])
        m2 = compute_classification_metrics_from_arrays(probs_disjoint, labels_zeros, avg_loss=1.5, num_classes=3)
        self.assertEqual(m2["accuracy"], 0.0)
        self.assertEqual(m2["balanced_accuracy"], 0.0)
        self.assertEqual(m2["per_class_precision"], [None, 0.0, None])
        self.assertEqual(m2["per_class_recall"], [0.0, None, None])
        self.assertEqual(m2["per_class_f1"], [0.0, 0.0, None])
        self.assertEqual(m2["macro_precision"], 0.0)
        self.assertEqual(m2["weighted_precision"], 0.0)
        self.assertEqual(m2["weighted_f1"], 0.0)
        self.assertIsNone(m2["roc_auc_ovr"])

        # Case (d): Complete single-class collapse across all 3 true classes
        probs_collapse3 = np.array(
            [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.9, 0.05, 0.05], [0.85, 0.1, 0.05], [0.75, 0.15, 0.1]]
        )
        labels_three_balanced = np.array([0, 0, 1, 1, 2, 2])
        mc = compute_classification_metrics_from_arrays(probs_collapse3, labels_three_balanced, avg_loss=1.1, num_classes=3)
        self.assertEqual(mc["per_class_precision"], [round(1.0 / 3.0, 6), None, None])
        self.assertAlmostEqual(mc["macro_precision"], 1.0 / 9.0, places=6)
        self.assertAlmostEqual(mc["weighted_precision"], 1.0 / 9.0, places=6)
        self.assertAlmostEqual(mc["macro_recall"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(mc["balanced_accuracy"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(mc["macro_f1"], 1.0 / 6.0, places=6)
        self.assertAlmostEqual(mc["weighted_f1"], 1.0 / 6.0, places=6)

        # Well-separated 3-class probs -> ROC-AUC=1.0, known ECE and Brier
        probs_perfect = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        labels_three = np.array([0, 1, 2])
        m3 = compute_classification_metrics_from_arrays(probs_perfect, labels_three, avg_loss=0.223, num_classes=3)
        self.assertEqual(m3["accuracy"], 1.0)
        self.assertEqual(m3["roc_auc_ovr"], 1.0)
        self.assertAlmostEqual(m3["ece"], 0.2, places=6)
        # Brier per sample: (0.8-1)^2 + 0.1^2 + 0.1^2 = 0.04 + 0.01 + 0.01 = 0.06
        self.assertAlmostEqual(m3["brier_score"], 0.06, places=6)

    def test_confirmatory_test_isolation_rejects_exploratory_pilot_fingerprints(self):
        with self.assertRaises(ValueError):
            _run_single_method_seed(
                method="FedAvg", seed=42, partition="iid", use_domain_shift=False,
                rounds=1, num_clients=2, samples_per_client=24, dirichlet_alpha=0.5,
                heterogeneous=False, confirmatory=True, test_seed_offset=1000,
            )

        res = _run_single_method_seed(
            method="FedAvg", seed=42, partition="iid", use_domain_shift=False,
            rounds=1, num_clients=2, samples_per_client=24, dirichlet_alpha=0.5,
            heterogeneous=False, confirmatory=True,
        )
        self.assertEqual(res["evaluation_mode"], "confirmatory")
        self.assertEqual(res["test_evaluations_performed"], 1)
        self.assertEqual(res["test_loader_passes"], 1)
        self.assertEqual(res["test_eval_events"], ["global_model_eval"])
        self.assertEqual(res["metrics"]["per_client"]["evaluation_split"], "val")
        self.assertEqual(res["data_protocol"]["test_seed_offset"], CONFIRMATORY_TEST_SEED_OFFSET)
        self.assertEqual(res["data_protocol"]["test_split_seed"], 42 + CONFIRMATORY_TEST_SEED_OFFSET)
        self.assertNotIn(res["test_dataset_fingerprint"], EXPLORATORY_TEST_FINGERPRINTS)

        # Explicitly verify separated communication totals (local shared data vs server provisioned)
        foa_comm = _run_single_method_seed(
            method="FedFoA", seed=42, partition="iid", use_domain_shift=False,
            rounds=2, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )
        comm_info = foa_comm["metrics"]["communication"]
        self.assertEqual(foa_comm["test_evaluations_performed"], 1)
        self.assertEqual(foa_comm["test_loader_passes"], 2)
        self.assertEqual(comm_info["actual_control_metadata_bytes"], 0)
        self.assertGreater(comm_info["modeled_control_metadata_bytes"], 0)
        self.assertEqual(comm_info["local_metadata_computation"], "client_my_trace_scalar_local_only")
        self.assertEqual(comm_info["total_comm_shared_data_local_bytes"], comm_info["algo_total_bytes"])
        self.assertEqual(
            comm_info["total_comm_shared_data_local_with_modeled_control_bytes"],
            comm_info["algo_total_bytes"] + comm_info["modeled_control_metadata_bytes"],
        )

        fccl_comm = _run_single_method_seed(
            method="FCCL+", seed=42, partition="iid", use_domain_shift=False,
            rounds=1, num_clients=2, samples_per_client=24, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )
        fccl_info = fccl_comm["metrics"]["communication"]
        self.assertEqual(fccl_info["actual_control_metadata_bytes"], 0)
        self.assertEqual(fccl_info["modeled_control_metadata_bytes"], 0)
        self.assertEqual(fccl_info["total_comm_shared_data_local_bytes"], fccl_info["algo_total_bytes"])
        self.assertEqual(
            fccl_info["total_comm_server_provisioned_bytes"],
            fccl_info["algo_total_bytes"] + fccl_info["one_time_provisioning_bytes"],
        )

        # Zero test-loader premature access & over-evaluation guard
        tracked = _TrackedTestDataLoader(DataLoader(_dummy_dataset(8), batch_size=4), max_loader_passes=1, max_eval_events=1)
        with self.assertRaises(RuntimeError):
            next(iter(tracked))
        tracked.unlock_final_eval()
        list(iter(tracked))
        tracked.record_eval_event("final_eval", 1)
        with self.assertRaises(RuntimeError):
            next(iter(tracked))
        with self.assertRaises(RuntimeError):
            tracked.record_eval_event("extra_eval", 1)

        frozen = get_frozen_confirmatory_benchmark_config()
        self.assertTrue(frozen["confirmatory"])
        self.assertEqual(frozen["test_seed_offset"], CONFIRMATORY_TEST_SEED_OFFSET)
        self.assertIn("90c7dadf1482", frozen["data_protocol"]["exploratory_prior_pilots"]["forbidden_test_fingerprints"])
        # Confirmatory test splits for all 5 frozen seeds differ from every exploratory pilot fingerprint
        for s in frozen["seeds"]:
            _, _, _, tds = load_synthetic_four_way_splits(
                num_train_pool=frozen["total_pool"], num_test=frozen["num_test"],
                val_ratio=frozen["val_ratio"], proxy_ratio=frozen["proxy_ratio"],
                seed=s, test_seed_offset=frozen["test_seed_offset"],
            )
            self.assertNotIn(compute_dataset_fingerprint(tds), EXPLORATORY_TEST_FINGERPRINTS)

    def test_planned_longer_synthetic_config_is_feasible_across_five_seeds(self):
        cfg = get_planned_longer_synthetic_config()
        self.assertGreaterEqual(len(cfg["seeds"]), 5)
        for seed in cfg["seeds"]:
            total_pool = int(round((cfg["num_clients"] * cfg["samples_per_client"]) / (1.0 - cfg["val_ratio"] - cfg["proxy_ratio"])))
            tr, _, _, _ = load_synthetic_four_way_splits(
                num_train_pool=total_pool, num_test=cfg["num_test"], val_ratio=cfg["val_ratio"], proxy_ratio=cfg["proxy_ratio"], seed=seed
            )
            parts = build_federated_partitions(
                tr, num_clients=cfg["num_clients"], partition=cfg["partition"], alpha=cfg["dirichlet_alpha"], seed=seed
            )
            self.assertTrue(all(len(p) >= cfg["fedfoa_proj_dim"] for p in parts))

    def test_held_out_test_loader_evaluated_strictly_once_per_final_configuration(self):
        from src.experiments.benchmark import runner as bm_runner
        from src.simulation import evaluation as sim_eval

        orig_collect = sim_eval._collect_classifier_outputs
        test_pass_counts = {"FedAvg": 0, "FCCL+": 0, "FedFoA": 0}

        def spy_collect(model, loader, device):
            # Test split in _run_single_method_seed always has num_test=80
            if len(loader.dataset) == 80:
                spy_collect.active_hits += 1
            return orig_collect(model, loader, device)

        spy_collect.active_hits = 0
        with patch.object(sim_eval, "_collect_classifier_outputs", spy_collect):
            # FedAvg global model is evaluated 1x + per_client 2 clients evaluated 1x each -> test global consensus separately
            bm_runner._run_single_method_seed(
                method="FedFoA", seed=42, partition="iid", use_domain_shift=False,
                rounds=2, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
            )
            test_pass_counts["FedFoA"] = spy_collect.active_hits

            spy_collect.active_hits = 0
            bm_runner._run_single_method_seed(
                method="FCCL+", seed=42, partition="iid", use_domain_shift=False,
                rounds=2, num_clients=2, samples_per_client=36, dirichlet_alpha=0.5, heterogeneous=True,
            )
            test_pass_counts["FCCL+"] = spy_collect.active_hits

        # With num_clients=2, heterogeneous models evaluate held-out test set strictly 1x per client (2 passes),
        # while FedAvg evaluates global consensus model 1x on test and client diagnostics on val.
        self.assertEqual(test_pass_counts["FedFoA"], 2)
        self.assertEqual(test_pass_counts["FCCL+"], 2)

        with patch.object(sim_eval, "_collect_classifier_outputs", spy_collect):
            spy_collect.active_hits = 0
            fedavg_ev = bm_runner._run_single_method_seed(
                method="FedAvg", seed=42, partition="iid", use_domain_shift=False,
                rounds=1, num_clients=3, samples_per_client=24, dirichlet_alpha=0.5, heterogeneous=False,
            )
            test_pass_counts["FedAvg"] = spy_collect.active_hits
        self.assertEqual(test_pass_counts["FedAvg"], 1)
        self.assertEqual(fedavg_ev["test_evaluations_performed"], 1)
        self.assertEqual(fedavg_ev["test_loader_passes"], 1)
        self.assertEqual(fedavg_ev["metrics"]["per_client"]["evaluation_split"], "val")

    def test_fccl_fccl_plus_deterministic_proxy_coverage_and_fedharm_full_shared_subset(self):
        from src.implementation.fedharm.fedharm import FedHARMClient

        # FCCL and FCCL+ over 55-sample proxy pool (4 clients x 96 samples) reach 100% proxy coverage within 2+ rounds
        fccl_r1 = _run_single_method_seed(
            method="FCCL", seed=42, partition="dirichlet", use_domain_shift=False,
            rounds=2, local_epochs=1, num_clients=4, samples_per_client=96, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )
        plus_r1 = _run_single_method_seed(
            method="FCCL+", seed=42, partition="dirichlet", use_domain_shift=False,
            rounds=2, local_epochs=1, num_clients=4, samples_per_client=96, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )
        plus_r1_repeat = _run_single_method_seed(
            method="FCCL+", seed=42, partition="dirichlet", use_domain_shift=False,
            rounds=2, local_epochs=1, num_clients=4, samples_per_client=96, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )
        plus_s123 = _run_single_method_seed(
            method="FCCL+", seed=123, partition="dirichlet", use_domain_shift=False,
            rounds=2, local_epochs=1, num_clients=4, samples_per_client=96, dirichlet_alpha=0.5,
            heterogeneous=True, confirmatory=True,
        )

        # Comparable deterministic schedule across FCCL and FCCL+ on same seed; distinct batches across rounds & seeds
        cov_fccl = fccl_r1["fairness_metadata"]["proxy_coverage"]
        sched_fccl = fccl_r1["fairness_metadata"]["proxy_schedule"]
        sched_plus = plus_r1["fairness_metadata"]["proxy_schedule"]
        self.assertEqual(cov_fccl["pool_size"], 55)
        self.assertEqual(cov_fccl["unique_samples_covered"], 55)
        self.assertEqual(cov_fccl["coverage_fraction"], 1.0)
        self.assertEqual(sched_fccl, sched_plus)
        self.assertEqual(sched_plus, plus_r1_repeat["fairness_metadata"]["proxy_schedule"])
        self.assertNotEqual(sched_fccl[0]["batch_fingerprint"], sched_fccl[1]["batch_fingerprint"])
        self.assertNotEqual(sched_fccl[0]["source_indices"], plus_s123["fairness_metadata"]["proxy_schedule"][0]["source_indices"])

        # FedHARM covers all 55 shared samples in every round and invokes descriptor kernel in BOTH extract + align phases
        from collections import Counter
        from src.experiments.benchmark.runner import _build_proxy_round_schedule
        from src.implementation.fedharm import fedharm as fedharm_mod

        orig_extract = FedHARMClient.extract_shared_descriptors
        orig_align = FedHARMClient.align_on_shared
        orig_kernel = fedharm_mod.extract_grad_topk_descriptor
        counts = {
            "extract_calls": 0, "extract_samples": 0,
            "align_calls": 0, "align_samples": 0,
            "kernel_calls": 0, "kernel_samples": 0,
        }

        def spy_extract(self_c, x_s, y_s):
            counts["extract_calls"] += 1
            counts["extract_samples"] += int(x_s.shape[0])
            return orig_extract(self_c, x_s, y_s)

        def spy_align(self_c, x_s, y_s, g_d):
            counts["align_calls"] += 1
            counts["align_samples"] += int(x_s.shape[0])
            return orig_align(self_c, x_s, y_s, g_d)

        def spy_kernel(model, x_k, y_k, *args, **kwargs):
            counts["kernel_calls"] += 1
            counts["kernel_samples"] += int(x_k.shape[0])
            return orig_kernel(model, x_k, y_k, *args, **kwargs)

        with patch.object(FedHARMClient, "extract_shared_descriptors", spy_extract), \
             patch.object(FedHARMClient, "align_on_shared", spy_align), \
             patch.object(fedharm_mod, "extract_grad_topk_descriptor", spy_kernel):
            harm_res = _run_single_method_seed(
                method="FedHARM", seed=42, partition="dirichlet", use_domain_shift=False,
                rounds=2, local_epochs=2, num_clients=4, samples_per_client=96, dirichlet_alpha=0.5,
                heterogeneous=True, confirmatory=True,
            )

        # 2 rounds x 2 batches (32 + 23 = 55) x 4 clients = 16 extract calls (440 sample-passes)
        self.assertEqual(counts["extract_calls"], 16)
        self.assertEqual(counts["extract_samples"], 440)
        # 2 rounds x 2 align epochs x 2 batches x 4 clients = 32 align calls (880 sample-passes)
        self.assertEqual(counts["align_calls"], 32)
        self.assertEqual(counts["align_samples"], 880)
        # Total underlying gradient-descriptor kernel calls = 16 + 32 = 48 (1320 sample-passes)
        self.assertEqual(counts["kernel_calls"], 48)
        self.assertEqual(counts["kernel_samples"], 1320)

        pfd = harm_res["protocol_fidelity_details"]
        ca = pfd["call_accounting"]
        self.assertEqual(harm_res["protocol_fidelity"], "reduced_scale_full_shared_coverage_variant")
        self.assertEqual(pfd["status"], "reduced_scale_full_shared_coverage_variant")
        self.assertEqual(ca["client_rounds"], 8)
        self.assertEqual(ca["shared_batches_per_round"], 2)
        self.assertEqual(ca["descriptor_upload_calls"], 16)
        self.assertEqual(ca["descriptor_upload_sample_passes"], 440)
        self.assertEqual(ca["alignment_calls"], 32)
        self.assertEqual(ca["alignment_sample_passes"], 880)
        self.assertEqual(ca["total_grad_descriptor_kernel_calls"], 48)
        self.assertEqual(ca["total_grad_descriptor_kernel_sample_passes"], 1320)
        self.assertTrue(pfd["full_subset_coverage"])
        self.assertEqual(pfd["lr_schedule"], "constant_lr_0.001")
        self.assertEqual(harm_res["test_evaluations_performed"], 1)
        self.assertEqual(harm_res["test_loader_passes"], 4)

        # Verify summary_by_method & render_benchmark_markdown preserve FedHARM protocol_fidelity metadata
        harm_suite = run_benchmark_suite(
            methods=("FedHARM",), seeds=(42,), partition="dirichlet", rounds=1,
            num_clients=4, samples_per_client=96, heterogeneous=True, confirmatory=True,
        )
        self.assertEqual(harm_suite["summary_by_method"]["FedHARM"]["protocol_fidelity"], "reduced_scale_full_shared_coverage_variant")
        md_harm = render_benchmark_markdown(harm_suite, {"method": "FedHARM", "regimes": {}}, {})
        self.assertIn("reduced_scale_full_shared_coverage_variant", md_harm)
        self.assertIn("constant_lr_0.001", md_harm)
        self.assertIn("Shared subset size 55 vs paper C=5000", md_harm)

        # Verify 10-round proxy schedule fairness across all 5 frozen seeds
        frozen = get_frozen_confirmatory_benchmark_config()
        for fs in frozen["seeds"]:
            _, pr_f, _, _ = load_synthetic_four_way_splits(
                num_train_pool=frozen["total_pool"], num_test=frozen["num_test"],
                val_ratio=frozen["val_ratio"], proxy_ratio=frozen["proxy_ratio"],
                seed=fs, proxy_labeled=False, test_seed_offset=frozen["test_seed_offset"],
            )
            _, sched10, cov10, _ = _build_proxy_round_schedule(pr_f, frozen["batch_size"], frozen["rounds"], fs)
            all_i = [idx for r in sched10 for idx in r["source_indices"]]
            self.assertEqual(len(all_i), 320)
            self.assertEqual(cov10["unique_samples_covered"], 55)
            self.assertTrue(all(len(r["source_indices"]) == len(set(r["source_indices"])) for r in sched10))
            cnts = Counter(all_i)
            self.assertEqual(min(cnts.values()), 5)
            self.assertEqual(max(cnts.values()), 6)
            overlaps = [len(set(sched10[i]["source_indices"]) & set(sched10[i + 1]["source_indices"])) for i in range(9)]
            self.assertEqual(overlaps, [9] * 9)


if __name__ == "__main__":
    unittest.main()
