"""Independent FedHARM (ECCV 2024) validation tests: extraction, aggregation, dual-loss, refinement."""

import unittest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.download import load_synthetic_splits
from src.datasets.partitioning import build_federated_partitions
from src.implementation.common.feature_extractor import FeatureExtractorWrapper
from src.implementation.common.model_registry import create_client_profile
from src.implementation.common.models import build_model
from src.implementation.fedharm.fedharm import (
    BLOCK_TOP_K,
    FedHARMClient,
    FedHARMServer,
    align_blocks_to_four,
    extract_grad_topk_descriptor,
)


class _DisconnectedBlocksModel(nn.Module):
    """Test fixture whose forward_blocks_and_logits breaks gradient connectivity."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.classifier = nn.Linear(8, 10)

    def forward_blocks_and_logits(self, x: torch.Tensor):
        b0 = F.relu(self.conv(x))
        # Deliberately break autograd link from extracted blocks to logits
        pooled = F.adaptive_avg_pool2d(b0.detach(), (1, 1)).flatten(1)
        logits = self.classifier(pooled)
        return [b0, b0, b0, b0], logits


class _ZeroGradLogitsModel(nn.Module):
    """Test fixture producing non-requires_grad logits."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)

    def forward_blocks_and_logits(self, x: torch.Tensor):
        b0 = F.relu(self.conv(x))
        logits = torch.zeros((x.shape[0], 10), dtype=x.dtype, device=x.device)
        return [b0, b0, b0, b0], logits


class TestFedHARMAudit(unittest.TestCase):
    def test_feature_extraction_and_dimension_consistency_across_heterogeneous_models(self):
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 1, 2, 3])
        for m_name in ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"):
            prof = create_client_profile(m_name, in_channels=3, num_classes=10)
            desc, logits = extract_grad_topk_descriptor(prof.model, x, y)
            self.assertEqual(desc.shape, (4, 1920))
            self.assertEqual(logits.shape, (4, 10))
            self.assertTrue(torch.isfinite(desc).all())

        # align_blocks_to_four handles <4 and >4 blocks cleanly
        b2 = [torch.randn(2, 8, 4, 4), torch.randn(2, 16, 2, 2)]
        b6 = [torch.randn(2, 8, 4, 4) for _ in range(6)]
        self.assertEqual(len(align_blocks_to_four(b2)), 4)
        self.assertEqual(len(align_blocks_to_four(b6)), 4)

    def test_connected_gradient_saliency_matches_eq1_and_fails_old_abs_fallback(self):
        """Regression suite A-H: verifies real |d(p_c)/d(F^b)| gradients on all 4 backbones."""
        torch.manual_seed(42)
        x = torch.randn(4, 1, 28, 28)
        y = torch.tensor([1, 4, 7, 9], dtype=torch.long)

        for m_name in ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"):
            prof = create_client_profile(m_name, in_channels=1, num_classes=10)
            model = prof.model
            model.eval()

            # A & B: Single connected pass returns blocks & logits matching model.forward
            wrapper = FeatureExtractorWrapper(model)
            raw_blocks, logits = wrapper.extract_blocks_and_logits(x)
            aligned = align_blocks_to_four(raw_blocks)
            self.assertEqual(len(aligned), 4, f"{m_name} must align to 4 blocks")
            with torch.no_grad():
                _, ref_logits = model.forward_features(x)
            self.assertTrue(torch.allclose(logits, ref_logits, atol=1e-6), f"{m_name} logits diverged")

            # C & D: Non-None, finite, non-zero Eq. (1) gradients on EVERY aligned block
            probs = F.softmax(logits, dim=1)
            target_scores = probs.gather(1, y.view(-1, 1)).sum()
            grads = torch.autograd.grad(target_scores, aligned, retain_graph=True, allow_unused=True)
            expected_parts = []
            naive_abs_parts = []
            for b_idx, (blk, g_map, k) in enumerate(zip(aligned, grads, BLOCK_TOP_K)):
                self.assertIsNotNone(g_map, f"{m_name} block {b_idx} returned None gradient (disconnected graph)")
                self.assertTrue(torch.isfinite(g_map).all(), f"{m_name} block {b_idx} has non-finite gradients")
                self.assertGreater(float(g_map.abs().max().item()), 0.0, f"{m_name} block {b_idx} has all-zero gradients")

                flat = blk.reshape(4, -1)
                k_eff = min(k, flat.shape[1])
                _, g_idx = torch.topk(g_map.reshape(4, -1).abs(), k=k_eff, dim=1)
                picked_g = torch.gather(flat, dim=1, index=g_idx)
                _, a_idx = torch.topk(flat.abs(), k=k_eff, dim=1)
                picked_a = torch.gather(flat, dim=1, index=a_idx)
                if k_eff < k:
                    pad = torch.zeros((4, k - k_eff), dtype=picked_g.dtype)
                    picked_g = torch.cat([picked_g, pad], dim=1)
                    picked_a = torch.cat([picked_a, pad], dim=1)
                expected_parts.append(picked_g)
                naive_abs_parts.append(picked_a)

            # E & Anti-Fallback Proof: descriptor equals Eq. (1) gradient Top-K, NOT naive abs(F)
            desc, ext_logits = extract_grad_topk_descriptor(model, x, y)
            self.assertEqual(desc.shape, (4, 1920))
            self.assertTrue(torch.isfinite(desc).all())
            self.assertTrue(torch.allclose(desc, torch.cat(expected_parts, dim=1), atol=1e-6))
            self.assertTrue(torch.allclose(ext_logits, logits, atol=1e-6))
            self.assertFalse(
                torch.allclose(desc, torch.cat(naive_abs_parts, dim=1), atol=1e-4),
                f"{m_name} matched naive abs(F) instead of gradient saliency |d(p_c)/d(F^b)|",
            )

            # H: Subsequent alignment step updates both backbone and classifier cleanly
            ds = torch.utils.data.TensorDataset(x, y)
            client = FedHARMClient(0, prof, ds, batch_size=4, lr=0.01)
            before = {n: p.detach().clone() for n, p in client.model.named_parameters()}
            loss_val = client.align_on_shared(x, y, desc.detach() + 0.1)
            self.assertTrue(torch.isfinite(torch.tensor(loss_val)))
            cls_changed = any(
                not torch.equal(before[n], p.detach())
                for n, p in client.model.named_parameters()
                if n.startswith("classifier.")
            )
            feat_changed = any(
                not torch.equal(before[n], p.detach())
                for n, p in client.model.named_parameters()
                if not n.startswith("classifier.")
            )
            self.assertTrue(cls_changed, f"{m_name} classifier did not update")
            self.assertTrue(feat_changed, f"{m_name} backbone did not update")

    def test_topk_padding_on_small_feature_maps_and_explicit_disconnect_rejection(self):
        """Regression tests F & G: small-resolution zero-padding and explicit error on broken graph."""
        torch.manual_seed(7)
        # F: MobileNetMini on 16x16 input has stage-4 size 64*2*2 = 256 < 1024 -> trailing 768 dims zero-padded
        prof_mob = create_client_profile("MobileNetMini", in_channels=1, num_classes=10)
        x_small = torch.randn(3, 1, 16, 16)
        y_small = torch.tensor([0, 2, 5])
        desc, _ = extract_grad_topk_descriptor(prof_mob.model, x_small, y_small)
        self.assertEqual(desc.shape, (3, 1920))
        self.assertTrue(torch.isfinite(desc).all())
        self.assertTrue(torch.equal(desc[:, 128 + 256 + 512 + 256 :], torch.zeros(3, 768)))

        # G: Disconnected graph and detached logits must raise RuntimeError explicitly (no silent abs(F) fallback)
        broken = _DisconnectedBlocksModel()
        with self.assertRaisesRegex(RuntimeError, "_DisconnectedBlocksModel.*block 0"):
            extract_grad_topk_descriptor(broken, torch.randn(2, 1, 28, 28), torch.tensor([0, 1]))

        no_grad_logits = _ZeroGradLogitsModel()
        with self.assertRaisesRegex(RuntimeError, "_ZeroGradLogitsModel.*require_grad"):
            extract_grad_topk_descriptor(no_grad_logits, torch.randn(2, 1, 28, 28), torch.tensor([0, 1]))

    def test_mnist_build_model_defaults_param_counts_verified(self):
        """Ensure runtime create_client_profile defaults (feat_dim=None) match build_model exactly."""
        names = ("SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini")
        total = 0
        for name in names:
            p_reg = create_client_profile(name, in_channels=1, num_classes=10)
            m_raw = build_model(name, in_channels=1, num_classes=10)
            self.assertEqual(p_reg.num_params, sum(p.numel() for p in m_raw.parameters()))
            total += p_reg.num_params
        self.assertEqual(total, 1042960)

    def test_representation_aggregation_and_shape_guard(self):
        srv = FedHARMServer()
        d0 = torch.ones(4, 1920)
        d1 = torch.ones(4, 1920) * 3.0
        agg = srv.aggregate_descriptors([d0, d1])
        self.assertTrue(torch.allclose(agg, torch.ones(4, 1920) * 2.0))

        with self.assertRaises(ValueError):
            srv.aggregate_descriptors([d0, torch.ones(4, 512)])

    def test_cosine_similarity_dual_loss_and_iterative_refinement(self):
        train_sub, _, _, = load_synthetic_splits(num_train_pool=180, num_test=40, val_ratio=0.2, seed=42)
        parts = build_federated_partitions(train_sub, num_clients=3, partition="dirichlet", seed=42)

        profiles = [
            create_client_profile("ResNetMini", in_channels=3, num_classes=10),
            create_client_profile("MobileNetMini", in_channels=3, num_classes=10),
            create_client_profile("EfficientNetMini", in_channels=3, num_classes=10),
        ]
        # Incompatible state_dicts -> FedHARM must never average parameters
        param_counts = {p.num_params for p in profiles}
        self.assertEqual(len(param_counts), 3)

        clients = [FedHARMClient(i, profiles[i], parts[i], alpha=0.5, lr=0.005) for i in range(3)]
        srv = FedHARMServer()
        x_shared = torch.randn(8, 3, 32, 32)
        y_shared = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])

        losses_r = []
        for _round in range(2):
            for c in clients:
                c.local_train_private(epochs=1)
            descs = [c.extract_shared_descriptors(x_shared, y_shared) for c in clients]
            g_desc = srv.aggregate_descriptors(descs)
            self.assertEqual(g_desc.shape, (8, 1920))
            round_align_losses = [c.align_on_shared(x_shared, y_shared, g_desc) for c in clients]
            losses_r.append(sum(round_align_losses) / len(round_align_losses))

        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in losses_r))


if __name__ == "__main__":
    unittest.main()
