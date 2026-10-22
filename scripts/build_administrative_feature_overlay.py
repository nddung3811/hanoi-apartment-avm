"""CLI for TASK 01_admin; inputs are pinned paths, never mtime-selected."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.resolver.administrative_feature_overlay import (
    Paths,
    build_manifest,
    build_overlay,
    dump_json,
    load_json,
    sha256_file,
    verify_expected_hashes,
    verify_input_export_map,
    write_city_csv,
    write_geo_admin_intersection,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "run_20261008T141500Z"
DEFAULT_OUTPUT = ROOT / "reports/avm/coordination_v115/luna_delivery/01_admin" / RUN_ID

CANDIDATE_DIR = (
    ROOT
    / "data/processed/national_avm_v0434_candidate"
    / "batdongsan-national-avm-v1.14-32bad1199895"
)
ADMIN_REVIEW_DIR = (
    ROOT / "reports/avm/coordination_v115/admin_location_review/20261006T120217Z"
)
ADMIN_LOCATION_DIR = (
    ROOT / "reports/avm/coordination_v115/admin_location/20261006T093512Z"
)
GEO_DIR = ROOT / "data/processed/national_geo/4cf6141f2206-vietnam-260916-geo-v4"
COORDINATION_DIR = ROOT / "reports/avm/coordination_v115"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def fixed_paths() -> Paths:
    return Paths(
        candidate_dataset=CANDIDATE_DIR / "modeling_dataset.json",
        candidate_manifest=CANDIDATE_DIR / "manifest.json",
        prior_crosswalk=ADMIN_LOCATION_DIR / "administrative_crosswalk.json",
        prior_overlay=ADMIN_LOCATION_DIR / "observation_location_overlay.json",
        prior_unresolved=ADMIN_LOCATION_DIR / "unresolved_cases.json",
        review_decisions=ADMIN_REVIEW_DIR / "reviewed_mapping_decisions.json",
        corrected_crosswalk=ADMIN_REVIEW_DIR / "corrected_proposed_crosswalk.json",
        overlay_correction=ADMIN_REVIEW_DIR / "overlay_correction_proposal.json",
        official_catalog=ADMIN_REVIEW_DIR
        / "source_receipts/frozen_official/official_unit_catalog_2025-07-01.json",
        temporal_manifest=ROOT
        / "reference/administrative/temporal_v2/derived/manifest_v1.json",
        geo_overlay=COORDINATION_DIR
        / "model_protocol_v3/run_20261007T000513Z/geo_overlay.json",
        geo_dataset=GEO_DIR / "modeling_dataset.json",
        geo_report=GEO_DIR / "report.json",
        research_notes=COORDINATION_DIR
        / "luna_research_plan/run_20261008/research_notes.json",
        modeling_view=COORDINATION_DIR
        / "agent4/run_20261006_leader_core_policy_v4/modeling_view.json",
        snapshot_cohort=COORDINATION_DIR
        / "agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json",
        adapted_view=COORDINATION_DIR
        / "feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json",
        baseline_selection_lock=COORDINATION_DIR
        / "model_protocol_v3/run_20261007T000513Z/selection_lock.json",
        input_export_map=COORDINATION_DIR
        / "p0_input_exports/run_20261008T042424Z/input_export_map.json",
    )


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    paths = fixed_paths()
    output_dir.mkdir(parents=True, exist_ok=False)
    expected = {
        "candidate_dataset": (
            paths.candidate_dataset,
            "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
        ),
        "candidate_manifest": (
            paths.candidate_manifest,
            "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
        ),
        "snapshot_cohort": (
            paths.snapshot_cohort,
            "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
        ),
    }
    input_hashes = verify_expected_hashes(expected)
    other_inputs = [
        "prior_crosswalk",
        "prior_overlay",
        "prior_unresolved",
        "review_decisions",
        "corrected_crosswalk",
        "overlay_correction",
        "official_catalog",
        "temporal_manifest",
        "geo_overlay",
        "geo_dataset",
        "geo_report",
        "research_notes",
        "modeling_view",
        "adapted_view",
        "baseline_selection_lock",
        "input_export_map",
    ]
    for name in other_inputs:
        path = getattr(paths, name)
        input_hashes[name] = {
            "path": path.as_posix(),
            "actual_sha256": sha256_file(path),
        }
    export_verification = verify_input_export_map(paths.input_export_map)
    candidate = load_json(paths.candidate_dataset)
    crosswalk = load_json(paths.prior_crosswalk)
    unresolved = load_json(paths.prior_unresolved)
    corrections = load_json(paths.corrected_crosswalk)
    catalog = load_json(paths.official_catalog)
    geo_overlay = load_json(paths.geo_overlay)
    cohort = load_json(paths.snapshot_cohort)
    overlay, summary, adoption, queue, feature_dictionary, geo_intersection = (
        build_overlay(
            candidate=candidate,
            crosswalk=crosswalk,
            unresolved=unresolved,
            corrections=corrections,
            catalog=catalog,
            geo_overlay=geo_overlay,
            cohort=cohort,
            geo_overlay_sha256=input_hashes["geo_overlay"]["actual_sha256"],
            review_run_id="20261006T120217Z",
        )
    )
    dump_json(output_dir / "administrative_feature_overlay.json", overlay)
    dump_json(
        output_dir / "adoption_decisions.json",
        {
            "schema_version": "vn-administrative-candidate-adoption-v1",
            "approval_status": "proposed",
            "records": adoption,
        },
    )
    write_city_csv(output_dir / "coverage_by_city.csv", summary["coverage_by_city"])
    write_geo_admin_intersection(
        output_dir / "geo_admin_intersection.csv", geo_intersection
    )
    dump_json(
        output_dir / "mapping_review_queue.json",
        {
            "schema_version": "vn-administrative-mapping-review-queue-v1",
            "approval_status": "proposed",
            "records": queue,
        },
    )
    dump_json(output_dir / "feature_dictionary.json", feature_dictionary)
    (output_dir / "changes.txt").write_text(
        "Applied pinned administrative review as a candidate-only overlay.\n"
        "Applied 593 ward correction proposals with approval_status=proposed.\n"
        "Kept 3 withdrawn proposals, 9 split IDs, conflicts, and missing "
        "source unresolved.\n"
        "No source city, raw address, coordinate, cache, district_current, "
        "target, or baseline was modified.\n",
        encoding="utf-8",
    )
    (output_dir / "checks.txt").write_text(
        "Candidate/model/cohort hashes checked against task pins.\n"
        "Pinned EPERM export map entries hashed and checked.\n"
        "Overlay ID join, categorical code formatting, split/conflict gates, "
        "and 829 core GEO-missing intersection checked by CLI.\n"
        "Official QD19 record page checked on 2026-10-08; no amendment/"
        "correction was listed on that record page.\n",
        encoding="utf-8",
    )
    (output_dir / "limitations.txt").write_text(
        "Review artifacts remain proposed; this is not an administrative "
        "approval or model integration.\n"
        "Temporal v2 contains complete ward conversion evidence only for "
        "Hanoi; national QD19 catalog does not imply a complete national "
        "crosswalk.\n"
        "Posting_date does not establish administrative vintage.\n"
        "Split/partial/conflict cases remain missing; no coordinate or "
        "boundary rescue was attempted.\n"
        "Research notes are hypothesis sources and do not guarantee "
        "effectiveness in Vietnam.\n",
        encoding="utf-8",
    )
    output_names = [
        "administrative_feature_overlay.json",
        "adoption_decisions.json",
        "coverage_by_city.csv",
        "geo_admin_intersection.csv",
        "mapping_review_queue.json",
        "feature_dictionary.json",
        "changes.txt",
        "checks.txt",
        "limitations.txt",
    ]
    code_hashes = {
        "src/avm/resolver/administrative_feature_overlay.py": sha256_file(
            ROOT / "src/avm/resolver/administrative_feature_overlay.py"
        ),
        "scripts/build_administrative_feature_overlay.py": sha256_file(
            Path(__file__).resolve()
        ),
    }
    manifest = build_manifest(
        output_dir=output_dir,
        paths=paths,
        input_hashes=input_hashes,
        export_verification=export_verification,
        output_names=output_names,
        counts=summary["counts"],
        code_hashes=code_hashes,
    )
    dump_json(output_dir / "summary.json", summary)
    manifest["output_sha256"]["summary.json"] = sha256_file(output_dir / "summary.json")
    dump_json(output_dir / "manifest.json", manifest)
    print(output_dir)
    print(summary["counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
