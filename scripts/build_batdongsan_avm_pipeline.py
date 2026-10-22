"""One offline command: freeze, quality audit, identity, canonical and EDA."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from avm.national_dataset import build_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT_RECORDS = ROOT / (
    "data/processed/"
    "batdongsan_project_source_records_batdongsan-project-v0.4.0"
    "__20260930_dc9217d1dd96.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-geo", action="store_true")
    parser.add_argument(
        "--quality-snapshot",
        type=Path,
        help="Existing frozen quality directory; skip a new freeze.",
    )
    parser.add_argument(
        "--identity-review",
        type=Path,
        help="Reviewed pair decisions for this frozen cohort.",
    )
    parser.add_argument(
        "--project-candidates",
        type=Path,
        help="Frozen project-link evidence; default discovers from this cohort's HTML.",
    )
    parser.add_argument(
        "--project-records",
        type=Path,
        default=DEFAULT_PROJECT_RECORDS,
        help="Parsed project source records to join into the national dataset.",
    )
    parser.add_argument(
        "--project-coordinates",
        type=Path,
        help="Frozen project HTML map points for project-level GEO fallback.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/national_avm",
        help="Output root for the national AVM dataset.",
    )
    parser.add_argument(
        "--geo-cache",
        type=Path,
        default=ROOT / "data/processed/geo_cache/geo_point_cache.sqlite",
        help="Read-only GEO cache used for this dataset build.",
    )
    parser.add_argument(
        "--timestamp-evidence",
        type=Path,
        help="Optional per-listing timestamp evidence JSON.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Build the dataset only; skip EDA and release-readiness workbench.",
    )
    args = parser.parse_args()
    if not args.project_records.is_file():
        parser.error(
            "project source records artifact not found: "
            f"{args.project_records}. Replay with the v0.4.0 parser and write "
            "the artifact to this path, or pass an existing file with "
            "--project-records."
        )
    snapshot = args.quality_snapshot
    if snapshot is None:
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build_batdongsan_national_quality.py"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(process.stdout)
        snapshot = Path(result["output"])
    candidates = args.project_candidates
    if candidates is None:
        candidates = snapshot / "project_candidates_frozen.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/discover_batdongsan_projects_offline.py"),
                "--snapshot-dir",
                str(ROOT / "data/raw/detail_html"),
                "--raw-records",
                str(snapshot / "raw.json"),
                "--output",
                str(candidates),
            ],
            cwd=ROOT,
            check=True,
        )

    def build() -> dict:
        return build_dataset(
            raw_path=snapshot / "raw.json",
            quality_listing_path=snapshot / "quality_listing.json",
            quality_observation_path=snapshot / "quality_observation.json",
            candidates_path=candidates,
            project_records_path=args.project_records,
            project_coordinates_path=args.project_coordinates,
            output_dir=args.output_dir,
            geo_cache_path=args.geo_cache,
            identity_review_path=args.identity_review,
            timestamp_evidence_path=args.timestamp_evidence,
        )

    result = build()
    model_path = Path(result["output_dir"]) / "modeling_dataset.json"
    print(f"modeling_dataset={model_path}", flush=True)
    if args.with_geo:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/enrich_batdongsan_national_geo.py"),
                "--input",
                str(model_path),
            ],
            cwd=ROOT,
            check=True,
        )
        result = build()
        model_path = Path(result["output_dir"]) / "modeling_dataset.json"
        print(f"final_modeling_dataset={model_path}", flush=True)
    if args.skip_analysis:
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_offline_avm_experiment.py"),
            "--input",
            str(model_path),
            "--eda-only",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/audit_batdongsan_release_readiness.py"),
            "--dataset-dir",
            str(Path(result["output_dir"])),
            "--output-dir",
            str(
                ROOT
                / "data/quality/release_readiness"
                / Path(result["output_dir"]).name
            ),
        ],
        cwd=ROOT,
        check=True,
    )
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
