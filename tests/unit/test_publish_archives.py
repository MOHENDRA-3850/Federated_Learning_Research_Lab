"""Unit tests for the offline static archive publisher (isolated in temporary directories)."""

import json
import tempfile
import unittest
from pathlib import Path

from src.experiments.publish_archives import publish_archives, sha256_file


def _valid_run(exp_name: str, rounds: int = 2, seed: int = 42, acc: float = 0.45) -> dict:
    return {
        "experiment_name": exp_name,
        "final_accuracy": acc,
        "config": {
            "dataset": "SyntheticDomainDataset",
            "algorithm": "FedAvg",
            "model_name": "SimpleCNN",
            "num_clients": 4,
            "rounds": rounds,
            "partition": "dirichlet",
            "dirichlet_alpha": 0.5,
            "quantity_beta": 0.5,
            "local_epochs": 2,
            "batch_size": 32,
            "lr": 0.01,
            "optimizer": "SGD",
            "seed": seed,
            "use_domain_shift": False,
        },
        "history": [{"round": r, "train_loss": 1.0 - 0.1 * r, "val_accuracy": acc} for r in range(1, rounds + 1)],
    }


class TestPublishArchives(unittest.TestCase):
    def test_dry_run_default_validation_dedup_and_conflict_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "results"
            dst = root / "public" / "research-experiments"
            src.mkdir(parents=True)
            dst.mkdir(parents=True)

            # Pre-existing archive + conflict target
            existing = _valid_run("baseline_run", seed=42)
            (dst / "baseline_run.json").write_text(json.dumps(existing), encoding="utf-8")
            (dst / "conflict_run.json").write_text(json.dumps(_valid_run("conflict_old", seed=7)), encoding="utf-8")
            (dst / "archive_manifest.json").write_text("{}", encoding="utf-8")

            # Candidate 1: exact identical archive already published
            (src / "baseline_run.json").write_text(json.dumps(existing), encoding="utf-8")
            # Candidate 2: same config tuple as baseline_run under a different filename
            (src / "baseline_dup_cfg.json").write_text(
                json.dumps(_valid_run("baseline_run_copy", seed=42, acc=0.46)), encoding="utf-8"
            )
            # Candidate 3: same filename as conflict_run.json with different content
            (src / "conflict_run.json").write_text(json.dumps(_valid_run("conflict_new", seed=99)), encoding="utf-8")
            # Candidate 4: incomplete / failed run
            bad_run = _valid_run("failed_run", seed=11)
            bad_run["status"] = "error"
            (src / "failed_run.json").write_text(json.dumps(bad_run), encoding="utf-8")
            empty_hist = _valid_run("empty_run", seed=12)
            empty_hist["history"] = []
            (src / "empty_run.json").write_text(json.dumps(empty_hist), encoding="utf-8")
            # Candidate 5: non-JSON artifact (checkpoint / DB) must be ignored
            (src / "ignored.pt").write_bytes(b"checkpoint-bytes")
            (src / "experiments.db").write_bytes(b"sqlite-bytes")
            # Candidate 6: genuinely new valid run
            new_run = _valid_run("new_valid_run", rounds=3, seed=123, acc=0.52)
            (src / "new_valid_run.json").write_text(json.dumps(new_run), encoding="utf-8")

            # Dry run must not copy or modify anything in dst
            dry = publish_archives(source_dirs=[src], archive_dir=dst, publish=False)
            self.assertEqual(dry["mode"], "dry_run")
            self.assertEqual(dry["published_files"], [])
            self.assertFalse((dst / "new_valid_run.json").exists())
            by_name = {a["filename"]: a["status"] for a in dry["assessments"]}
            self.assertEqual(by_name["baseline_run.json"], "already_published")
            self.assertEqual(by_name["baseline_dup_cfg.json"], "duplicate_config")
            self.assertEqual(by_name["conflict_run.json"], "conflict")
            self.assertEqual(by_name["failed_run.json"], "rejected")
            self.assertEqual(by_name["empty_run.json"], "rejected")
            self.assertEqual(by_name["new_valid_run.json"], "eligible")

            # Explicit publish copies ONLY eligible new JSON, refuses conflict overwrite
            old_conflict_sha = sha256_file(dst / "conflict_run.json")
            pub = publish_archives(source_dirs=[src], archive_dir=dst, publish=True)
            self.assertEqual(pub["mode"], "publish")
            self.assertEqual(pub["published_files"], ["new_valid_run.json"])
            self.assertTrue((dst / "new_valid_run.json").exists())
            self.assertEqual(sha256_file(dst / "new_valid_run.json"), sha256_file(src / "new_valid_run.json"))
            self.assertEqual(sha256_file(dst / "conflict_run.json"), old_conflict_sha)
            self.assertFalse((dst / "ignored.pt").exists())
            self.assertFalse((dst / "experiments.db").exists())


if __name__ == "__main__":
    unittest.main()
