"""Versioned read-only reviewer wrapper bound to quality-exclusion protocol v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import review_data_v2_quality_exclusion as reviewer

RUN = Path("reports/avm/data_v2/run_20261012")
reviewer.RUN = RUN
reviewer.COHORT = RUN / "candidate_attempt_004"
reviewer.QUALITY = RUN / "quality_exclusion_attempt_001"
reviewer.ATTEMPT = RUN / "baseline_quality_exclusion_attempt_001"
reviewer.FIT_DIR = reviewer.ATTEMPT / "candidate_attempt_001"


def expected_bindings(root: Path, preflight_path: Path) -> dict[str, str]:
    validation_path = root / RUN / "baseline_source_validation_quality_exclusion_v2.json"
    source_validation = json.loads(validation_path.read_text(encoding="utf-8"))
    return {
        "preflight_evidence_sha256": reviewer.sha256(preflight_path),
        "cohort_manifest_sha256": reviewer.sha256(root / reviewer.COHORT / "cohort_manifest.json"),
        "cohort_rows_sha256": reviewer.sha256(root / reviewer.COHORT / "development_rows.jsonl"),
        "cohort_folds_sha256": reviewer.sha256(root / reviewer.COHORT / "fold_assignments.jsonl"),
        "geo_source_availability_sha256": reviewer.sha256(root / reviewer.COHORT / "geo_source_availability_v1.json"),
        "protocol_sha256": reviewer.sha256(root / RUN / "baseline_protocol_quality_exclusion_v2.json"),
        "source_validation_sha256": reviewer.sha256(validation_path),
        "source_snapshot_manifest_sha256": source_validation["source_snapshot_manifest_sha256"],
    }


reviewer._expected_bindings = expected_bindings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prefit", "postfit"), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = reviewer.review_prefit(args.root) if args.mode == "prefit" else reviewer.review_postfit(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
