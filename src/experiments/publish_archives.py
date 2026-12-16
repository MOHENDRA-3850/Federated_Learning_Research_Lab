"""Offline static archive publisher from results/ to web/frontend/public/research-experiments/.

Safely discovers, validates, deduplicates, hashes, and optionally copies verified
research JSON outputs for the static React showcase without requiring any runtime backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_SOURCE_DIRS: Tuple[str, ...] = ("results", "results/benchmarks")
DEFAULT_ARCHIVE_DIR: str = "web/frontend/public/research-experiments"
MANIFEST_SCRIPT_PATH: str = "web/frontend/scripts/generateArchiveManifest.mjs"


@dataclass(frozen=True)
class CandidateAssessment:
    """Validation and deduplication summary for a single source JSON candidate."""

    source_path: str
    filename: str
    kind: str
    status: str  # eligible | already_published | duplicate_content | duplicate_config | conflict | rejected
    sha256: str
    reason: str
    config_keys: Tuple[str, ...] = ()


def sha256_file(path: Path) -> str:
    """Return full lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_partition(part_raw: Any) -> str:
    s = str(part_raw or "dirichlet")
    if "iid" in s and "non_iid" not in s:
        return "iid"
    if "quantity" in s:
        return "quantity_skew"
    return "dirichlet"


def _individual_config_key(raw: Dict[str, Any]) -> str:
    """Build canonical parameter-tuple key matching generateArchiveManifest.mjs."""
    c = raw.get("config", {})
    history = raw.get("history", [])
    rounds = len(history) if isinstance(history, list) and history else int(c.get("rounds", 5))
    part = _normalize_partition(c.get("partition", raw.get("partition_type", "dirichlet")))
    key_tuple = [
        str(c.get("dataset", "SyntheticDomainDataset")),
        str(c.get("algorithm", "FedAvg")),
        str(c.get("model_name", "SimpleCNN")),
        int(c.get("num_clients", 4)),
        int(rounds),
        part,
        float(c.get("dirichlet_alpha", 0.5)),
        float(c.get("quantity_beta", 0.5)),
        int(c.get("local_epochs", 2)),
        int(c.get("batch_size", 32)),
        float(c.get("lr", 0.01)),
        str(c.get("optimizer", "SGD")),
        int(c.get("seed", 42)),
        bool(c.get("use_domain_shift", False)),
    ]
    return json.dumps(key_tuple, separators=(",", ":"))


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_archive_json(raw: Any) -> Tuple[bool, str, str, Tuple[str, ...]]:
    """Validate an archive JSON object and classify its schema kind.

    Returns `(is_valid, kind, reason, config_keys)`.
    """
    if not isinstance(raw, dict):
        return False, "unknown", "Root JSON value must be an object.", ()

    explicit_status = raw.get("status")
    if explicit_status is not None and str(explicit_status).lower() != "completed":
        return False, "individual_run", f"Run status is '{explicit_status}', expected 'completed'.", ()

    # 1. Individual experiment run JSON
    if "history" in raw or "config" in raw:
        history = raw.get("history")
        cfg = raw.get("config")
        if not isinstance(cfg, dict):
            return False, "individual_run", "Missing or invalid 'config' object.", ()
        if not isinstance(history, list) or len(history) == 0:
            return False, "individual_run", "Incomplete experiment: 'history' is empty or missing.", ()
        final_acc = raw.get("final_accuracy")
        if final_acc is None and isinstance(raw.get("final_test_metrics"), dict):
            final_acc = raw["final_test_metrics"].get("accuracy")
        if not _is_finite_number(final_acc):
            return False, "individual_run", "Missing or non-finite 'final_accuracy'.", ()
        for idx, row in enumerate(history):
            if not isinstance(row, dict) or not _is_finite_number(row.get("train_loss")):
                return False, "individual_run", f"Invalid or non-finite history entry at index {idx}.", ()
        return True, "individual_run", "Valid completed individual experiment archive.", (_individual_config_key(raw),)

    # 2. Fair baseline benchmark suite
    suite_name = raw.get("suite")
    if suite_name == "fair_baseline_comparison":
        runs = raw.get("runs")
        if not isinstance(runs, list) or not any(
            isinstance(r, dict) and r.get("status") == "completed" and isinstance(r.get("metrics"), dict)
            for r in runs
        ):
            return False, "benchmark_suite", "Benchmark suite contains zero completed runs.", ()
        return True, "benchmark_suite", "Valid fair_baseline_comparison suite.", ()

    # 3. Controlled Non-IID suite
    if suite_name == "controlled_non_iid":
        regimes = raw.get("regimes")
        if not isinstance(regimes, dict) or not regimes:
            return False, "non_iid_suite", "Controlled Non-IID suite missing regimes.", ()
        has_completed = any(
            isinstance(r, dict) and r.get("status") == "completed" and isinstance(r.get("metrics"), dict)
            for reg in regimes.values()
            if isinstance(reg, dict)
            for r in reg.get("runs", [])
        )
        if not has_completed:
            return False, "non_iid_suite", "Controlled Non-IID suite contains zero completed runs.", ()
        return True, "non_iid_suite", "Valid controlled_non_iid suite.", ()

    # 4. Ablation studies suite
    if suite_name == "ablation_studies":
        groups = [v for k, v in raw.items() if k not in {"suite", "git_commit", "seed"} and isinstance(v, list)]
        if not groups or not any(groups):
            return False, "ablation_studies", "Ablation suite contains zero study records.", ()
        return True, "ablation_studies", "Valid ablation_studies suite.", ()

    # 5. Controlled domain shift investigation
    if isinstance(raw.get("cases"), list):
        cases = raw["cases"]
        if not cases:
            return False, "domain_shift_investigation", "Empty domain-shift cases list.", ()
        if not all(isinstance(c, dict) and _is_finite_number(c.get("final_test_accuracy")) for c in cases):
            return False, "domain_shift_investigation", "Invalid case entry missing final_test_accuracy.", ()
        return True, "domain_shift_investigation", "Valid domain_shift_investigation archive.", ()

    return False, "unknown", "Unrecognized JSON archive schema.", ()


def _load_existing_archives(
    archive_dir: Path,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Index existing published archives by filename, SHA-256, and canonical config key."""
    by_name: Dict[str, str] = {}
    by_hash: Dict[str, str] = {}
    by_config: Dict[str, str] = {}
    if not archive_dir.exists():
        return by_name, by_hash, by_config

    for p in sorted(archive_dir.glob("*.json")):
        if p.name == "archive_manifest.json":
            continue
        digest = sha256_file(p)
        by_name[p.name] = digest
        by_hash.setdefault(digest, p.name)
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        valid, kind, _, ckeys = validate_archive_json(raw)
        if valid and kind == "individual_run":
            for ck in ckeys:
                by_config.setdefault(ck, p.name)
    return by_name, by_hash, by_config


def discover_candidate_jsons(source_dirs: Sequence[Path]) -> List[Path]:
    """Find top-level eligible `.json` files in configured source directories (strictly no subdirs/checkpoints/DB)."""
    found: List[Path] = []
    seen_resolved: set[Path] = set()
    for sdir in source_dirs:
        if not sdir.exists() or not sdir.is_dir():
            continue
        for p in sorted(sdir.glob("*.json")):
            if p.name == "archive_manifest.json" or not p.is_file():
                continue
            resolved = p.resolve()
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                found.append(p)
    return found


def publish_archives(
    source_dirs: Sequence[str | Path] = DEFAULT_SOURCE_DIRS,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
    publish: bool = False,
    regenerate_manifest: bool = False,
) -> Dict[str, Any]:
    """Audit, validate, deduplicate, and optionally publish verified JSON archives.

    Defaults to `publish=False` (dry-run). Never overwrites existing archives with
    conflicting hashes and never copies checkpoints, DB files, or non-JSON artifacts.
    """
    src_paths = [Path(d) for d in source_dirs]
    dst_dir = Path(archive_dir)
    existing_by_name, existing_by_hash, existing_by_cfg = _load_existing_archives(dst_dir)

    candidates = discover_candidate_jsons(src_paths)
    assessments: List[CandidateAssessment] = []
    published_files: List[str] = []

    seen_batch_hashes: Dict[str, str] = {}
    seen_batch_cfgs: Dict[str, str] = {}

    for src in candidates:
        digest = sha256_file(src)
        try:
            raw = json.loads(src.read_text(encoding="utf-8"))
        except Exception as exc:
            assessments.append(
                CandidateAssessment(str(src), src.name, "invalid_json", "rejected", digest, f"JSON parse error: {exc}")
            )
            continue

        is_valid, kind, reason, ckeys = validate_archive_json(raw)
        if not is_valid:
            assessments.append(CandidateAssessment(str(src), src.name, kind, "rejected", digest, reason))
            continue

        # 1. Exact target filename check
        if src.name in existing_by_name:
            if existing_by_name[src.name] == digest:
                assessments.append(
                    CandidateAssessment(
                        str(src), src.name, kind, "already_published", digest,
                        f"Identical SHA-256 already exists at {dst_dir / src.name}.", ckeys
                    )
                )
            else:
                assessments.append(
                    CandidateAssessment(
                        str(src), src.name, kind, "conflict", digest,
                        f"Filename conflict: {src.name} exists in archive with different SHA-256; refusing overwrite.", ckeys
                    )
                )
            continue

        # 2. Content SHA-256 duplicate under a different filename
        dup_target = existing_by_hash.get(digest) or seen_batch_hashes.get(digest)
        if dup_target:
            assessments.append(
                CandidateAssessment(
                    str(src), src.name, kind, "duplicate_content", digest,
                    f"Exact byte-identical content already represented by '{dup_target}'.", ckeys
                )
            )
            continue

        # 3. Canonical config-tuple duplicate for individual runs
        dup_cfg_target: Optional[str] = None
        for ck in ckeys:
            dup_cfg_target = existing_by_cfg.get(ck) or seen_batch_cfgs.get(ck)
            if dup_cfg_target:
                break
        if dup_cfg_target:
            assessments.append(
                CandidateAssessment(
                    str(src), src.name, kind, "duplicate_config", digest,
                    f"Duplicate configuration tuple already archived in '{dup_cfg_target}'.", ckeys
                )
            )
            continue

        # Eligible new archive
        seen_batch_hashes[digest] = src.name
        for ck in ckeys:
            seen_batch_cfgs[ck] = src.name

        if publish:
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / src.name)
            published_files.append(src.name)

        assessments.append(
            CandidateAssessment(
                str(src), src.name, kind, "eligible", digest,
                "Copied to static archive directory." if publish else "Eligible new archive (dry-run; pass --publish to copy).",
                ckeys,
            )
        )

    manifest_updated = False
    if publish and regenerate_manifest and Path(MANIFEST_SCRIPT_PATH).exists():
        subprocess.run(["node", MANIFEST_SCRIPT_PATH], check=True)
        manifest_updated = True

    counts: Dict[str, int] = {}
    for item in assessments:
        counts[item.status] = counts.get(item.status, 0) + 1

    return {
        "mode": "publish" if publish else "dry_run",
        "source_dirs": [str(p) for p in src_paths],
        "archive_dir": str(dst_dir),
        "total_discovered": len(candidates),
        "counts": counts,
        "published_files": published_files,
        "manifest_updated": manifest_updated,
        "assessments": [
            {
                "source_path": a.source_path,
                "filename": a.filename,
                "kind": a.kind,
                "status": a.status,
                "sha256": a.sha256,
                "reason": a.reason,
            }
            for a in assessments
        ],
    }


def main() -> None:
    """CLI entrypoint for auditing or publishing static research JSON archives."""
    parser = argparse.ArgumentParser(description="Validate and publish research experiment JSONs for the static React site.")
    parser.add_argument("--publish", action="store_true", help="Copy eligible new archives (defaults to safe dry-run).")
    parser.add_argument("--regenerate-manifest", action="store_true", help="Run generateArchiveManifest.mjs after publishing.")
    parser.add_argument("--archive-dir", type=str, default=DEFAULT_ARCHIVE_DIR, help="Destination static archive directory.")
    args = parser.parse_args()

    summary = publish_archives(
        archive_dir=args.archive_dir,
        publish=args.publish,
        regenerate_manifest=args.regenerate_manifest,
    )
    print(f"Archive Publisher ({summary['mode']}) -> {summary['archive_dir']}")
    print(f"Discovered JSON candidates: {summary['total_discovered']} | Summary: {summary['counts']}")
    for rec in summary["assessments"]:
        print(f"  [{rec['status'].upper():17s}] {rec['filename']} (sha256={rec['sha256'][:12]}) — {rec['reason']}")
    if not args.publish:
        print("Dry-run complete: no files were copied. Re-run with --publish to copy eligible archives.")


if __name__ == "__main__":
    main()
