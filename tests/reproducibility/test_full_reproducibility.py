"""Tests for RNG state restore, optimizer/scheduler resume, env manifest, artifact export, and experiment reproduction."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.experiments.reproducibility import (
    check_environment_compatibility,
    collect_environment_manifest,
    load_resumable_checkpoint,
    reproduce_from_saved_result,
    save_resumable_checkpoint,
)
from src.implementation.common.utils import capture_rng_state, restore_rng_state, set_seed


class TestFullReproducibility(unittest.TestCase):
    def test_rng_capture_and_restore_determinism(self):
        set_seed(123)
        state = capture_rng_state()
        a_py, a_np, a_th = random.random(), float(np.random.rand()), float(torch.rand(1).item())

        restore_rng_state(state)
        b_py, b_np, b_th = random.random(), float(np.random.rand()), float(torch.rand(1).item())
        self.assertEqual(a_py, b_py)
        self.assertEqual(a_np, b_np)
        self.assertEqual(a_th, b_th)

    def test_resumable_checkpoint_restores_model_optimizer_scheduler_and_rng(self):
        set_seed(999)
        x = torch.randn(4, 8)
        y = torch.randn(4, 2)

        # Baseline uninterrupted 2-step run
        set_seed(77)
        m_full = torch.nn.Linear(8, 2)
        opt_full = torch.optim.SGD(m_full.parameters(), lr=0.1, momentum=0.9)
        sch_full = torch.optim.lr_scheduler.StepLR(opt_full, step_size=1, gamma=0.5)
        for _ in range(2):
            opt_full.zero_grad()
            torch.nn.functional.mse_loss(m_full(x), y).backward()
            opt_full.step()
            sch_full.step()

        # Interrupted 1-step -> save -> load -> resume 1-step run
        set_seed(77)
        m_res = torch.nn.Linear(8, 2)
        opt_res = torch.optim.SGD(m_res.parameters(), lr=0.1, momentum=0.9)
        sch_res = torch.optim.lr_scheduler.StepLR(opt_res, step_size=1, gamma=0.5)
        opt_res.zero_grad()
        torch.nn.functional.mse_loss(m_res(x), y).backward()
        opt_res.step()
        sch_res.step()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "resume.pt"
            save_resumable_checkpoint(ckpt, round_idx=1, model=m_res, optimizer=opt_res, scheduler=sch_res)

            m_new = torch.nn.Linear(8, 2)
            opt_new = torch.optim.SGD(m_new.parameters(), lr=0.1, momentum=0.9)
            sch_new = torch.optim.lr_scheduler.StepLR(opt_new, step_size=1, gamma=0.5)
            loaded = load_resumable_checkpoint(ckpt, m_new, optimizer=opt_new, scheduler=sch_new)
            self.assertEqual(loaded["round"], 1)

            opt_new.zero_grad()
            torch.nn.functional.mse_loss(m_new(x), y).backward()
            opt_new.step()
            sch_new.step()

            for k, v in m_full.state_dict().items():
                self.assertTrue(torch.allclose(v, m_new.state_dict()[k], atol=1e-6))
            self.assertAlmostEqual(sch_full.get_last_lr()[0], sch_new.get_last_lr()[0], places=7)

    def test_environment_manifest_and_reproduce_completed_experiment_with_bundle(self):
        compat = check_environment_compatibility()
        self.assertTrue(compat["compatible"])
        manifest = collect_environment_manifest()
        self.assertIn("git_commit_sha", manifest)
        self.assertIn("torch_version", manifest)

        res_path = Path("results/prototype_run.json")
        if res_path.exists():
            with tempfile.TemporaryDirectory() as tmp:
                out = reproduce_from_saved_result(res_path, export_dir=Path(tmp) / "bundle")
                self.assertTrue(out["exact_match"])
                bundle = out["exported_bundle"]
                for key in ("config", "history_json", "metrics_csv", "environment_manifest", "research_report", "checkpoint"):
                    self.assertTrue(Path(bundle[key]).exists(), f"Missing exported artifact: {key}")


if __name__ == "__main__":
    unittest.main()
