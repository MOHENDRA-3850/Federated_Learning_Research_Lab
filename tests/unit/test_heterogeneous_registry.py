"""Unit tests for Part 4 heterogeneous model registry, feature extraction, and payloads."""

import tempfile
import unittest
from pathlib import Path

import torch

from src.implementation.common.feature_extractor import FeatureExtractorWrapper
from src.implementation.common.knowledge_transfer import (
    validate_logits_payload,
    validate_qr_payload,
    validate_similarity_payload,
)
from src.implementation.common.model_registry import (
    check_homogeneous_compatibility,
    create_client_profile,
    inspect_model_layers,
)
from src.implementation.common.utils import load_checkpoint, save_checkpoint


class TestHeterogeneousRegistry(unittest.TestCase):
    def test_heterogeneous_profiles_differ_in_params_and_feat_dims(self):
        names = ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
        profiles = [create_client_profile(n, in_channels=3, num_classes=10) for n in names]

        feat_dims = [p.feature_dim for p in profiles]
        param_counts = [p.num_params for p in profiles]
        # Every client must have a distinct feature dimension and parameter count
        self.assertEqual(len(set(feat_dims)), 4)
        self.assertEqual(len(set(param_counts)), 4)
        for p in profiles:
            self.assertGreater(p.macs, 0)
            self.assertGreater(p.memory_mb, 0.0)

        # Ordinary FedAvg compatibility check MUST reject heterogeneous models
        with self.assertRaises(ValueError):
            check_homogeneous_compatibility(profiles)

    def test_forward_backward_checkpoint_and_feature_extraction(self):
        x = torch.randn(4, 3, 32, 32)
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        profiles = [
            create_client_profile(n, in_channels=3, num_classes=10)
            for n in ["SimpleCNN", "ResNetMini", "MobileNetMini", "EfficientNetMini"]
        ]

        logits_list = []
        for prof in profiles:
            wrapper = FeatureExtractorWrapper(prof.model)
            feat, logits = wrapper.extract_features(x)
            blocks = wrapper.extract_blocks(x)
            self.assertEqual(feat.shape, (4, prof.feature_dim))
            self.assertEqual(logits.shape, (4, 10))
            self.assertGreaterEqual(len(blocks), 1)

            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            has_grad = any(p.grad is not None for p in prof.model.parameters())
            self.assertTrue(has_grad)
            logits_list.append(logits.detach())

        # Cross-client logits communication payload is compatible despite heterogeneous models
        validate_logits_payload(logits_list, expected_classes=10)
        validate_similarity_payload([torch.randn(3, 3) for _ in range(4)], batch_size=3)
        validate_qr_payload([torch.triu(torch.randn(16, 16)) for _ in range(4)], proj_dim=16)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "eff.pt"
            save_checkpoint({"model_state_dict": profiles[3].model.state_dict()}, str(ckpt))
            loaded = load_checkpoint(str(ckpt), torch.device("cpu"))
            profiles[3].model.load_state_dict(loaded["model_state_dict"])

    def test_inspect_model_layers_profiles_all_architectures(self):
        expected_dims = {
            "SimpleCNN": 128,
            "ResNetMini": 256,
            "MobileNetMini": 64,
            "EfficientNetMini": 96,
        }
        for name, exp_dim in expected_dims.items():
            info = inspect_model_layers(name, in_channels=3, num_classes=10, image_size=32)
            self.assertEqual(info["feature_dim"], exp_dim)
            self.assertEqual(info["output_shape"], [1, 10])
            self.assertGreater(info["num_leaf_layers"], 0)
            self.assertEqual(info["num_leaf_layers"], len(info["layers"]))
            self.assertEqual(
                sum(layer["params"] for layer in info["layers"]),
                info["total_params"],
            )


if __name__ == "__main__":
    unittest.main()
