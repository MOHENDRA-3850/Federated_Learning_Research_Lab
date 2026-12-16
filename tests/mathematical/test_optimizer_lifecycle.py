"""Optimizer lifecycle regression tests across FCCL, FCCL+, FedHARM, FedFoA, MAPSeg, and FedAvg."""

import unittest

import torch

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.model_registry import create_client_profile
from src.implementation.fccl.fccl import FCCLClient
from src.implementation.fccl_plus.fccl_plus import FCCLPlusClient
from src.implementation.fedfoa.fedfoa import FedFoAClient, FedFoAServer
from src.implementation.fedharm.fedharm import FedHARMClient, FedHARMServer
from src.implementation.mapseg.mapseg import FedMAPSegClient, FedMAPSegServer, MAPSegModel
from src.simulation.client import FedAvgClient


def _param_ids(model: torch.nn.Module):
    return [id(p) for p in model.parameters()]


def _opt_param_ids(opt: torch.optim.Optimizer):
    return [id(p) for group in opt.param_groups for p in group["params"]]


def _adam_step_sum(opt: torch.optim.Optimizer) -> int:
    return sum(int(state.get("step", 0)) for state in opt.state.values())


class TestOptimizerLifecycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train_sub, _, _ = load_synthetic_splits(num_train_pool=200, num_test=40, val_ratio=0.2, seed=42)
        cls.parts_2d = build_federated_partitions(train_sub, num_clients=2, partition="iid", seed=42)

    def test_fccl_objective_scoped_persistence_isolation_and_replacement(self):
        c0 = FCCLClient(0, create_client_profile("SimpleCNN"), self.parts_2d[0], batch_size=32)
        c1 = FCCLClient(1, create_client_profile("MobileNetMini"), self.parts_2d[1], batch_size=32)

        self.assertIsNot(c0.collab_optimizer, c0.local_optimizer)
        self.assertIsNot(c0.collab_optimizer, c0.pretrain_optimizer)
        self.assertIsNot(c0.collab_optimizer, c1.collab_optimizer)

        c0.pretrain_intra_teacher(epochs=1)
        x_pub = torch.randn(8, 3, 32, 32)
        z_bar = torch.randn(8, 10)

        collab_opt_id = id(c0.collab_optimizer)
        local_opt_id = id(c0.local_optimizer)

        c0.collaborative_step(x_pub, z_bar)
        step_after_c1 = _adam_step_sum(c0.collab_optimizer)
        self.assertGreater(step_after_c1, 0)
        self.assertGreater(len(c0.collab_optimizer.state), 0)

        c0.local_continual_step(epochs=1)
        step_after_l1 = _adam_step_sum(c0.local_optimizer)
        self.assertGreater(step_after_l1, 0)

        # Round 2 reuses the exact same optimizer instances and increments Adam steps
        c0.collaborative_step(x_pub, z_bar)
        self.assertEqual(id(c0.collab_optimizer), collab_opt_id)
        self.assertGreater(_adam_step_sum(c0.collab_optimizer), step_after_c1)

        c0.local_continual_step(epochs=1)
        self.assertEqual(id(c0.local_optimizer), local_opt_id)
        self.assertGreater(_adam_step_sum(c0.local_optimizer), step_after_l1)
        self.assertEqual(_opt_param_ids(c0.local_optimizer), _param_ids(c0.model))

        # Intentional model replacement discards stale parameter references
        new_profile = create_client_profile("ResNetMini")
        c0.replace_model(new_profile)
        self.assertNotEqual(id(c0.collab_optimizer), collab_opt_id)
        self.assertEqual(len(c0.collab_optimizer.state), 0)
        self.assertEqual(_opt_param_ids(c0.collab_optimizer), _param_ids(new_profile.model))

    def test_fccl_plus_persistence_and_replacement(self):
        c0 = FCCLPlusClient(0, create_client_profile("ResNetMini"), self.parts_2d[0], batch_size=32)
        c1 = FCCLPlusClient(1, create_client_profile("EfficientNetMini"), self.parts_2d[1], batch_size=32)

        self.assertIsNot(c0.collab_optimizer, c0.local_optimizer)
        self.assertIsNot(c0.local_optimizer, c1.local_optimizer)

        collab_id = id(c0.collab_optimizer)
        local_id = id(c0.local_optimizer)
        x_pub = torch.randn(8, 3, 32, 32)
        z_bar = torch.randn(8, 10)
        s_bar = torch.randn(8, 7)

        c0.collaborative_step(x_pub, z_bar, s_bar)
        c1_steps = _adam_step_sum(c0.collab_optimizer)
        c0.local_fntd_step(epochs=1)
        l1_steps = _adam_step_sum(c0.local_optimizer)

        c0.collaborative_step(x_pub, z_bar, s_bar)
        c0.local_fntd_step(epochs=1)
        self.assertEqual(id(c0.collab_optimizer), collab_id)
        self.assertEqual(id(c0.local_optimizer), local_id)
        self.assertGreater(_adam_step_sum(c0.collab_optimizer), c1_steps)
        self.assertGreater(_adam_step_sum(c0.local_optimizer), l1_steps)
        self.assertEqual(_opt_param_ids(c0.local_optimizer), _param_ids(c0.model))

        c0.replace_model(create_client_profile("SimpleCNN"))
        self.assertEqual(_opt_param_ids(c0.collab_optimizer), _param_ids(c0.model))
        self.assertEqual(len(c0.collab_optimizer.state), 0)

    def test_fedharm_private_and_align_persistence(self):
        c0 = FedHARMClient(0, create_client_profile("ResNetMini"), self.parts_2d[0], batch_size=32)
        c1 = FedHARMClient(1, create_client_profile("MobileNetMini"), self.parts_2d[1], batch_size=32)
        self.assertIsNot(c0.private_optimizer, c0.align_optimizer)
        self.assertIsNot(c0.align_optimizer, c1.align_optimizer)

        priv_id = id(c0.private_optimizer)
        align_id = id(c0.align_optimizer)
        x_s = torch.randn(8, 3, 32, 32)
        y_s = torch.randint(0, 10, (8,))
        g_desc = FedHARMServer().aggregate_descriptors([c0.extract_shared_descriptors(x_s, y_s)])

        c0.local_train_private(epochs=1)
        p1 = _adam_step_sum(c0.private_optimizer)
        c0.align_on_shared(x_s, y_s, g_desc)
        a1 = _adam_step_sum(c0.align_optimizer)

        c0.local_train_private(epochs=1)
        c0.align_on_shared(x_s, y_s, g_desc)
        self.assertEqual(id(c0.private_optimizer), priv_id)
        self.assertEqual(id(c0.align_optimizer), align_id)
        self.assertGreater(_adam_step_sum(c0.private_optimizer), p1)
        self.assertGreater(_adam_step_sum(c0.align_optimizer), a1)
        self.assertEqual(_opt_param_ids(c0.align_optimizer), _param_ids(c0.model))

    def test_fedfoa_sgd_momentum_persistence_and_isolation(self):
        p0 = create_client_profile("ResNetMini", feat_dim=32)
        p1 = create_client_profile("MobileNetMini", feat_dim=32)
        c0 = FedFoAClient(0, p0, self.parts_2d[0], batch_size=32)
        c1 = FedFoAClient(1, p1, self.parts_2d[1], batch_size=32)
        self.assertIsNot(c0.optimizer, c1.optimizer)

        opt_id = id(c0.optimizer)
        out0 = c0.local_ssl_epoch(warmup=True)
        self.assertGreater(len(c0.optimizer.state), 0)
        buf_after_r1 = next(iter(c0.optimizer.state.values()))["momentum_buffer"].clone()

        pool = FedFoAServer(proj_dim=32).update_pool([out0["r_bar"]])
        c0.local_ssl_epoch(server_r_pool=pool, warmup=False)
        self.assertEqual(id(c0.optimizer), opt_id)
        buf_after_r2 = next(iter(c0.optimizer.state.values()))["momentum_buffer"]
        self.assertFalse(torch.allclose(buf_after_r1, buf_after_r2))
        self.assertEqual(_opt_param_ids(c0.optimizer), _param_ids(c0.model))

        c0.replace_model(create_client_profile("EfficientNetMini", feat_dim=32))
        self.assertNotEqual(id(c0.optimizer), opt_id)
        self.assertEqual(_opt_param_ids(c0.optimizer), _param_ids(c0.model))
        self.assertEqual(len(c0.optimizer.state), 0)

    def test_mapseg_local_persistence_and_global_sync_reset(self):
        srv = FedMAPSegServer(MAPSegModel(in_channels=1, base_channels=4, num_classes=3))
        c0 = FedMAPSegClient(0, MAPSegModel(in_channels=1, base_channels=4, num_classes=3))
        x_src = torch.randn(1, 1, 32, 32, 32)
        y_src = torch.randint(0, 3, (1, 32, 32, 32))
        x_tgt = torch.randn(1, 1, 32, 32, 32)

        # Consecutive server warmup steps reuse server optimizer
        srv_opt_id = id(srv.optimizer)
        srv.source_train_step(x_src, y_src)
        s1 = _adam_step_sum(srv.optimizer)
        srv.source_train_step(x_src, y_src)
        self.assertEqual(id(srv.optimizer), srv_opt_id)
        self.assertGreater(_adam_step_sum(srv.optimizer), s1)

        # Consecutive local target adaptation steps reuse student optimizer
        c0.load_global_teacher(srv.model.state_dict())
        cli_opt_id = id(c0.optimizer)
        c0.target_adapt_step(x_tgt)
        c1 = _adam_step_sum(c0.optimizer)
        p_out = c0.target_adapt_step(x_tgt)
        self.assertEqual(id(c0.optimizer), cli_opt_id)
        self.assertGreater(_adam_step_sum(c0.optimizer), c1)
        self.assertEqual(_opt_param_ids(c0.optimizer), _param_ids(c0.student))

        # Global synchronization overwrites weights -> resets stale local & server optimizer states
        agg = srv.aggregate_teachers([p_out])
        self.assertEqual(len(srv.optimizer.state), 0)
        c0.load_global_teacher(agg)
        self.assertEqual(len(c0.optimizer.state), 0)

        # Intentional student model replacement binds to new parameters cleanly
        other_model = MAPSegModel(in_channels=1, base_channels=4, num_classes=3)
        c0.replace_student_model(other_model)
        self.assertEqual(_opt_param_ids(c0.optimizer), _param_ids(other_model))

    def test_fedavg_resets_optimizer_each_round_across_weight_sync(self):
        p = create_client_profile("SimpleCNN")
        c = FedAvgClient(0, p.model, self.parts_2d[0], batch_size=32)
        self.assertFalse(hasattr(c, "optimizer"))
        res = c.local_train(local_epochs=1)
        self.assertFalse(res["failed"])
        self.assertFalse(hasattr(c, "optimizer"))


if __name__ == "__main__":
    unittest.main()
