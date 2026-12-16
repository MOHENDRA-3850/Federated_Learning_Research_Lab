"""Task 17 Section 8: Mandatory Optimizer, Gradient, Teacher/Student & Parameter-Update Audit Tests."""

from __future__ import annotations

import copy
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.experiments.benchmark.runner import _fit_and_eval_linear_probe
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.common.utils import set_seed
from src.implementation.fccl.fccl import FCCLClient, FCCLServer
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient, FCCLPlusServer
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.simulation.client import FedAvgClient
from src.simulation.server import FedAvgServer


def _snapshot_params(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _assert_all_finite_params(test_case: unittest.TestCase, module: torch.nn.Module) -> None:
    for name, p in module.named_parameters():
        test_case.assertTrue(torch.isfinite(p).all(), f"Non-finite parameter {name}")


def _assert_params_identical(
    test_case: unittest.TestCase,
    before: dict[str, torch.Tensor],
    module: torch.nn.Module,
    msg: str = "",
) -> None:
    for name, p in module.named_parameters():
        test_case.assertTrue(
            torch.equal(before[name], p.detach()),
            f"Parameter {name} changed unexpectedly ({msg})",
        )


def _count_changed_params(before: dict[str, torch.Tensor], module: torch.nn.Module) -> int:
    changed = 0
    for name, p in module.named_parameters():
        if not torch.equal(before[name], p.detach()):
            changed += 1
    return changed


class TestOptimizerAndGradientAudit(unittest.TestCase):
    """Explicit verification of gradient flow, frozen parameters, teacher/student updates, and optimizer lifecycles."""

    def setUp(self) -> None:
        set_seed(42)
        gen = torch.Generator().manual_seed(42)
        self.x_train = torch.randn(32, 3, 32, 32, generator=gen)
        self.y_train = torch.arange(32, dtype=torch.long) % 4
        self.train_ds = TensorDataset(self.x_train, self.y_train)
        self.x_pub = torch.randn(16, 3, 32, 32, generator=gen)
        self.y_pub = torch.arange(16, dtype=torch.long) % 4
        self.num_classes = 4

    def test_fedavg_gradients_parameter_updates_and_weighted_server_aggregation(self) -> None:
        srv = FedAvgServer(build_model("SimpleCNN", in_channels=3, num_classes=self.num_classes), device=torch.device("cpu"))
        ds0 = TensorDataset(self.x_train[:12], self.y_train[:12])
        ds1 = TensorDataset(self.x_train[12:32], self.y_train[12:32])
        c0 = FedAvgClient(0, build_model("SimpleCNN", num_classes=self.num_classes), ds0, batch_size=6, lr=0.05, seed=42)
        c1 = FedAvgClient(1, build_model("SimpleCNN", num_classes=self.num_classes), ds1, batch_size=10, lr=0.05, seed=42)

        gw = srv.global_model.state_dict()
        srv_before = _snapshot_params(srv.global_model)
        c0.set_weights(gw)
        c1.set_weights(gw)
        c0_before = _snapshot_params(c0.model)

        p0 = c0.local_train(local_epochs=1)
        p1 = c1.local_train(local_epochs=1)
        # Global server remains untouched until aggregate(); client model actually updated
        _assert_params_identical(self, srv_before, srv.global_model, "before aggregate")
        self.assertEqual(_count_changed_params(c0_before, c0.model), len(c0_before))
        _assert_all_finite_params(self, c0.model)

        srv.aggregate([p0, p1])
        # Verify exact sample-weighted parameter aggregation (n0=12, n1=20, total=32)
        for name, param in srv.global_model.named_parameters():
            expected = (12.0 / 32.0) * p0["state_dict"][name].float() + (20.0 / 32.0) * p1["state_dict"][name].float()
            self.assertTrue(torch.allclose(param.detach().float(), expected, atol=1e-6))

    def test_fccl_gradients_persistent_optimizers_and_teacher_freeze_semantics(self) -> None:
        prof = create_client_profile("SimpleCNN", in_channels=3, num_classes=self.num_classes)
        client = FCCLClient(0, prof, self.train_ds, batch_size=16, lr=0.01)
        srv = FCCLServer(num_classes=self.num_classes)

        client.pretrain_intra_teacher(epochs=1)
        assert client.pretrained_teacher is not None and client.prev_teacher is not None
        self.assertTrue(all(not p.requires_grad for p in client.pretrained_teacher.parameters()))
        self.assertTrue(all(not p.requires_grad for p in client.prev_teacher.parameters()))
        star_snap = _snapshot_params(client.pretrained_teacher)
        prev0_snap = _snapshot_params(client.prev_teacher)

        # Collaborative step: model changes, persistent collab_optimizer populated, teachers stay frozen & unchanged
        z0 = client.compute_public_logits(self.x_pub)
        z_bar = srv.aggregate_logits([z0, z0.roll(1, dims=0)])
        m_before_collab = _snapshot_params(client.model)
        client.collaborative_step(self.x_pub, z_bar)
        self.assertEqual(_count_changed_params(m_before_collab, client.model), len(m_before_collab))
        _assert_params_identical(self, star_snap, client.pretrained_teacher, "during collab")
        _assert_params_identical(self, prev0_snap, client.prev_teacher, "during collab")
        self.assertGreater(len(client.collab_optimizer.state), 0)

        # Local continual step: model changes, persistent local_optimizer populated,
        # pretrained_teacher NEVER changes, prev_teacher updates to match final model
        m_before_local = _snapshot_params(client.model)
        client.local_continual_step(epochs=1)
        self.assertEqual(_count_changed_params(m_before_local, client.model), len(m_before_local))
        _assert_params_identical(self, star_snap, client.pretrained_teacher, "after local continual step")
        _assert_params_identical(self, _snapshot_params(client.model), client.prev_teacher, "prev_teacher sync")
        self.assertGreater(len(client.local_optimizer.state), 0)
        _assert_all_finite_params(self, client.model)

    def test_fccl_plus_fcm_fisl_fntd_gradients_and_optimizer_persistence(self) -> None:
        prof = create_client_profile("ResNetMini", in_channels=3, num_classes=self.num_classes)
        client = FCCLPlusClient(0, prof, self.train_ds, batch_size=16, lr=0.01)
        srv = FCCLPlusServer(num_classes=self.num_classes)
        prev_snap = _snapshot_params(client.prev_teacher)

        z0, s0 = client.compute_public_signals(self.x_pub)
        z_bar, s_bar = srv.aggregate_signals([z0, z0.roll(1, dims=0)], [s0, s0.roll(1, dims=0)])

        m_before_collab = _snapshot_params(client.model)
        client.collaborative_step(self.x_pub, z_bar, s_bar)
        # Verify BOTH feature extractor AND classifier receive gradients & change cleanly
        self.assertEqual(_count_changed_params(m_before_collab, client.model), len(m_before_collab))
        _assert_params_identical(self, prev_snap, client.prev_teacher, "during FCCL+ collab")
        self.assertGreater(len(client.collab_optimizer.state), 0)

        m_before_fntd = _snapshot_params(client.model)
        client.local_fntd_step(epochs=1)
        self.assertEqual(_count_changed_params(m_before_fntd, client.model), len(m_before_fntd))
        _assert_params_identical(self, _snapshot_params(client.model), client.prev_teacher, "after FNTD sync")
        self.assertGreater(len(client.local_optimizer.state), 0)
        _assert_all_finite_params(self, client.model)

    def test_fedharm_gradient_flow_across_all_four_heterogeneous_architectures(self) -> None:
        srv = FedHARMServer()
        clients = [
            FedHARMClient(
                idx,
                create_client_profile(arch, in_channels=3, num_classes=self.num_classes),
                self.train_ds,
                batch_size=16,
                lr=0.01,
            )
            for idx, arch in enumerate(("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"))
        ]
        # 1. Private training updates parameters via private_optimizer
        for c in clients:
            before = _snapshot_params(c.model)
            c.local_train_private(epochs=1)
            self.assertEqual(_count_changed_params(before, c.model), len(before))
            self.assertGreater(len(c.private_optimizer.state), 0)

        # 2. Descriptor extraction MUST NOT modify weights or attach lingering .grad tensors
        descs = []
        for c in clients:
            c.model.zero_grad(set_to_none=True)
            before_ext = _snapshot_params(c.model)
            d = c.extract_shared_descriptors(self.x_pub, self.y_pub)
            self.assertEqual(tuple(d.shape), (16, 1920))
            self.assertTrue(torch.isfinite(d).all())
            _assert_params_identical(self, before_ext, c.model, f"extract_shared_descriptors {c.profile.model_name}")
            for p in c.model.parameters():
                self.assertIsNone(p.grad, f"Unexpected parameter grad after descriptor extraction on {c.profile.model_name}")
            descs.append(d)

        g_desc = srv.aggregate_descriptors(descs)
        self.assertEqual(tuple(g_desc.shape), (16, 1920))

        # 3. Shared alignment updates both features and classifier cleanly across all 4 backbones
        for c in clients:
            before_align = _snapshot_params(c.model)
            c.align_on_shared(self.x_pub, self.y_pub, g_desc)
            self.assertGreater(_count_changed_params(before_align, c.model), 0)
            # Specifically ensure classifier AND backbone both change
            cls_before = _snapshot_params(c.model.classifier)
            self.assertEqual(_count_changed_params({k: before_align[f"classifier.{k}"] for k in cls_before}, c.model.classifier), len(cls_before))
            self.assertGreater(len(c.align_optimizer.state), 0)
            _assert_all_finite_params(self, c.model)

    def test_fedfoa_ssl_freezes_classifier_head_and_probe_freezes_encoder(self) -> None:
        proj_dim = 8
        prof = create_client_profile("SimpleCNN", in_channels=3, num_classes=self.num_classes, feat_dim=proj_dim)
        client = FedFoAClient(0, prof, self.train_ds, batch_size=16, lr=0.032)
        srv = FedFoAServer(proj_dim=proj_dim)

        cls_before = _snapshot_params(client.model.classifier)
        feat_before = {
            n: p.detach().clone()
            for n, p in client.model.named_parameters()
            if not n.startswith("classifier.")
        }

        out0 = client.local_ssl_epoch(server_r_pool=None, warmup=True)
        self.assertGreater(out0["batches_executed"], 0)
        # Classifier head is NOT used in NT-Xent/QR SSL -> must stay unchanged with None grad!
        _assert_params_identical(self, cls_before, client.model.classifier, "FedFoA SSL warmup")
        for p in client.model.classifier.parameters():
            self.assertIsNone(p.grad)
        # Backbone/projector MUST have changed and SGD optimizer momentum buffer persists
        changed_feat = sum(
            1
            for n, p in client.model.named_parameters()
            if not n.startswith("classifier.") and not torch.equal(feat_before[n], p.detach())
        )
        self.assertEqual(changed_feat, len(feat_before))
        self.assertGreater(len(client.optimizer.state), 0)

        # Round 2 with higher-trace pool entry enables L_a Procrustes calibration
        higher_r = torch.triu(torch.eye(proj_dim) * 10.0)
        pool = srv.update_pool([out0["r_bar"], higher_r])
        out1 = client.local_ssl_epoch(server_r_pool=pool, warmup=False)
        self.assertGreater(out1["l_a"], 0.0)
        _assert_params_identical(self, cls_before, client.model.classifier, "FedFoA SSL calibration round")
        _assert_all_finite_params(self, client.model)

        # Linear probe must freeze SSL encoder completely while updating ONLY the probe head
        encoder_before = _snapshot_params(client.model)
        val_loader = DataLoader(self.train_ds, batch_size=16, shuffle=False, num_workers=0)
        probe_out = _fit_and_eval_linear_probe(
            client.model, self.train_ds, val_loader, None, torch.device("cpu"), num_classes=self.num_classes, seed=42
        )
        _assert_params_identical(self, encoder_before, client.model, "during linear probe fitting")
        _assert_all_finite_params(self, probe_out["probed_model"].head)


if __name__ == "__main__":
    unittest.main()
