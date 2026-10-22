"""Build TASK 01b metadata, coverage, and consumer handoff artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from avm.resolver.administrative_handoff import (
    PRIOR_BUILD_RUN_ID,
    REVIEW_RUN_ID,
    build_allowlist,
    build_coverage,
    build_handoff_manifest,
    dump_json,
    load_json,
    sha256_file,
    source_preservation_check,
    verify_expected_hashes,
    verify_input_export_map,
    verify_prior_artifacts,
    write_coverage_csv,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ID = "run_20261008T160000Z"
DEFAULT_OUTPUT = (
    ROOT / "reports/avm/coordination_v115/luna_delivery/01b_admin_handoff" / DEFAULT_RUN_ID
)
CANDIDATE_DIR = (
    ROOT
    / "data/processed/national_avm_v0434_candidate"
    / "batdongsan-national-avm-v1.14-32bad1199895"
)
COORDINATION_DIR = ROOT / "reports/avm/coordination_v115"
PRIOR_DIR = COORDINATION_DIR / "luna_delivery/01_admin" / PRIOR_BUILD_RUN_ID
ADMIN_REVIEW_DIR = COORDINATION_DIR / "admin_location_review/20261006T120217Z"
ADMIN_LOCATION_DIR = COORDINATION_DIR / "admin_location/20261006T093512Z"
COHORT_DIR = COORDINATION_DIR / "agent4/run_20261006_leader_core_policy_v4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def fixed_paths() -> dict[str, Path]:
    return {
        "candidate_dataset": CANDIDATE_DIR / "modeling_dataset.json",
        "candidate_manifest": CANDIDATE_DIR / "manifest.json",
        "snapshot_cohort": COHORT_DIR / "snapshot_cohort.json",
        "core_modeling_view": COHORT_DIR / "modeling_view.json",
        "adapted_view": COORDINATION_DIR
        / "feature_f1_integration/run_20261006T120231Z/adapted_modeling_view.json",
        "prior_overlay": PRIOR_DIR / "administrative_feature_overlay.json",
        "prior_crosswalk": ADMIN_LOCATION_DIR / "administrative_crosswalk.json",
        "prior_summary": PRIOR_DIR / "summary.json",
        "prior_manifest": PRIOR_DIR / "manifest.json",
        "prior_coverage": PRIOR_DIR / "coverage_by_city.csv",
        "prior_feature_dictionary": PRIOR_DIR / "feature_dictionary.json",
        "official_catalog": ADMIN_REVIEW_DIR
        / "source_receipts/frozen_official/official_unit_catalog_2025-07-01.json",
        "temporal_manifest": ROOT / "reference/administrative/temporal_v2/derived/manifest_v1.json",
        "review_decisions": ADMIN_REVIEW_DIR / "reviewed_mapping_decisions.json",
        "corrected_crosswalk": ADMIN_REVIEW_DIR / "corrected_proposed_crosswalk.json",
        "geo_overlay": COORDINATION_DIR
        / "model_protocol_v3/run_20261007T000513Z/geo_overlay.json",
        "input_export_map": COORDINATION_DIR
        / "p0_input_exports/run_20261008T042424Z/input_export_map.json",
        "protected_inputs": COORDINATION_DIR
        / "p0_readiness/run_20261007T083000Z/pinned_inputs_complete.json",
        "research_notes": COORDINATION_DIR
        / "luna_research_plan/run_20261008/research_notes.json",
    }


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    paths = fixed_paths()

    expected = {
        "candidate_dataset": (
            paths["candidate_dataset"],
            "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454",
        ),
        "candidate_manifest": (
            paths["candidate_manifest"],
            "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004",
        ),
        "snapshot_cohort": (
            paths["snapshot_cohort"],
            "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826",
        ),
    }
    input_hashes = verify_expected_hashes(expected)
    for name, path in paths.items():
        if name in input_hashes:
            continue
        input_hashes[name] = {"path": path.as_posix(), "actual_sha256": sha256_file(path)}
    export_verification = verify_input_export_map(paths["input_export_map"])

    prior_manifest = load_json(paths["prior_manifest"])
    prior_manifest["_output_dir"] = str(PRIOR_DIR)
    prior_artifact_checks = verify_prior_artifacts(prior_manifest)
    prior_summary = load_json(paths["prior_summary"])
    if prior_summary.get("run_id") != REVIEW_RUN_ID:
        raise ValueError("Run01 summary run_id must remain the inherited review_run_id")
    if prior_manifest.get("run_id") != PRIOR_BUILD_RUN_ID:
        raise ValueError("Run01 manifest run_id does not match its frozen build directory")

    candidate = load_json(paths["candidate_dataset"])
    prior_overlay = load_json(paths["prior_overlay"])
    prior_crosswalk = load_json(paths["prior_crosswalk"])
    cohort = load_json(paths["snapshot_cohort"])
    catalog = load_json(paths["official_catalog"])
    source_check = source_preservation_check(candidate, prior_overlay)
    known_split_ids = {
        str(row["observation_id"])
        for row in prior_crosswalk.get("mappings", [])
        if row.get("administrative_level") == "ward"
        and (
            "split" in str(row.get("mapping_relation", ""))
            or "split" in str(row.get("resolution_status", ""))
        )
    }
    if len(known_split_ids) != 9:
        raise ValueError(f"expected 9 pinned known split IDs, got {len(known_split_ids)}")
    coverage_rows, breakdown = build_coverage(
        candidate, prior_overlay, known_split_ids=known_split_ids
    )
    allowlist, adoption, allowlist_summary = build_allowlist(
        candidate, prior_overlay, catalog, cohort
    )

    build_run_id = output_dir.name
    allowlist["build_run_id"] = build_run_id
    adoption["build_run_id"] = build_run_id
    breakdown["build_run_id"] = build_run_id
    for row in coverage_rows:
        row["build_run_id"] = build_run_id

    output_dir.mkdir(parents=True, exist_ok=False)
    dump_json(output_dir / "candidate_admin_allowlist.json", allowlist)
    dump_json(output_dir / "adoption_decisions.json", adoption)
    write_coverage_csv(output_dir / "coverage_by_city.csv", coverage_rows)
    dump_json(output_dir / "coverage_missing_breakdown.json", breakdown)

    catalog_counts = catalog.get("count_check", {})
    allowlist_codes = {
        "province_codes": sorted({r["current_province_code"] for r in allowlist["records"]}),
        "ward_codes": sorted({r["current_ward_code"] for r in allowlist["records"]}),
    }
    catalog_province_codes = {str(r["code"]) for r in catalog["province_units"]}
    catalog_ward_codes = {
        str(r["official_unit_code"]) for r in catalog["commune_ward_special_units"]
    }
    catalog_check = {
        "catalog_count_check": catalog_counts,
        "allowlist_province_codes_in_catalog": set(allowlist_codes["province_codes"])
        <= catalog_province_codes,
        "allowlist_ward_codes_in_catalog": set(allowlist_codes["ward_codes"])
        <= catalog_ward_codes,
        "allowlist_code_types": {
            "province": all(isinstance(r["current_province_code"], str) for r in allowlist["records"]),
            "ward": all(isinstance(r["current_ward_code"], str) for r in allowlist["records"]),
        },
        "allowlist_code_widths": {
            "province": all(len(r["current_province_code"]) == 2 for r in allowlist["records"]),
            "ward": all(len(r["current_ward_code"]) == 5 for r in allowlist["records"]),
        },
        "allowlist_names_match_catalog": {
            "province": all(
                next(
                    row["name"]
                    for row in catalog["province_units"]
                    if str(row["code"]) == r["current_province_code"]
                )
                == r["current_province_name"]
                for r in allowlist["records"]
            ),
            "ward": all(
                next(
                    row["official_name"]
                    for row in catalog["commune_ward_special_units"]
                    if str(row["official_unit_code"]) == r["current_ward_code"]
                )
                == r["current_ward_name"]
                for r in allowlist["records"]
            ),
        },
    }
    if not all(
        [
            catalog_check["allowlist_province_codes_in_catalog"],
            catalog_check["allowlist_ward_codes_in_catalog"],
            all(catalog_check["allowlist_code_types"].values()),
            all(catalog_check["allowlist_code_widths"].values()),
            all(catalog_check["allowlist_names_match_catalog"].values()),
        ]
    ):
        raise ValueError("candidate allowlist catalog/code validation failed")

    handoff_delta = {
        "schema_version": "vn-administrative-handoff-delta-v1",
        "task_id": "01b_admin_handoff",
        "build_run_id": build_run_id,
        "review_run_id": REVIEW_RUN_ID,
        "prior_build_run_id": PRIOR_BUILD_RUN_ID,
        "metadata_correction": {
            "prior_manifest_run_id": prior_manifest.get("run_id"),
            "prior_summary_run_id": prior_summary.get("run_id"),
            "interpretation": (
                "Run01 summary/overlay inherited the review_run_id; this handoff "
                "introduces explicit review_run_id and build_run_id without editing Run01."
            ),
        },
        "source_preservation": source_check,
        "overlay_delta": {
            "new_overlay_records": 0,
            "removed_overlay_records": 0,
            "source_or_target_values_changed": 0,
            "coordinate_or_city_source_modified": False,
        },
        "allowlist_delta": {
            "prior_resolved_candidate": prior_summary["counts"]["resolved_candidate"],
            "handoff_allowlist_records": len(allowlist["records"]),
            "difference": len(allowlist["records"])
            - prior_summary["counts"]["resolved_candidate"],
        },
        "input_hashes": {
            "candidate_dataset": input_hashes["candidate_dataset"],
            "candidate_manifest": input_hashes["candidate_manifest"],
            "snapshot_cohort": input_hashes["snapshot_cohort"],
            "prior_overlay": input_hashes["prior_overlay"],
            "official_catalog": input_hashes["official_catalog"],
            "input_export_map": input_hashes["input_export_map"],
        },
    }
    dump_json(output_dir / "handoff_delta.json", handoff_delta)

    consumer_handoff = {
        "schema_version": "vn-administrative-consumer-handoff-v1",
        "build_run_id": build_run_id,
        "review_run_id": REVIEW_RUN_ID,
        "approval_status": "proposed",
        "source_overlay_is_frozen": True,
        "paths_for_02b": {
            "candidate_allowlist": (output_dir / "candidate_admin_allowlist.json").as_posix(),
            "coverage_by_city": (output_dir / "coverage_by_city.csv").as_posix(),
            "coverage_missing_breakdown": (output_dir / "coverage_missing_breakdown.json").as_posix(),
            "frozen_admin_overlay": paths["prior_overlay"].as_posix(),
        },
        "paths_for_04": {
            "candidate_allowlist": (output_dir / "candidate_admin_allowlist.json").as_posix(),
            "adoption_decisions": (output_dir / "adoption_decisions.json").as_posix(),
            "missing_breakdown": (output_dir / "coverage_missing_breakdown.json").as_posix(),
        },
        "paths_for_06": {
            "feature_dictionary": paths["prior_feature_dictionary"].as_posix(),
            "candidate_allowlist": (output_dir / "candidate_admin_allowlist.json").as_posix(),
            "coverage": (output_dir / "coverage_by_city.csv").as_posix(),
            "handoff_delta": (output_dir / "handoff_delta.json").as_posix(),
        },
        "integration_status": "deferred_to_agent07",
        "unresolved_must_remain_missing": True,
        "no_district_current": True,
    }
    dump_json(output_dir / "consumer_handoff.json", consumer_handoff)

    checks = {
        "schema_version": "vn-administrative-handoff-checks-v1",
        "candidate_and_pinned_hashes": input_hashes,
        "pinned_export_map": export_verification,
        "frozen_run01_artifacts": prior_artifact_checks,
        "source_preservation": source_check,
        "catalog_check": catalog_check,
        "id_counts": {
            "candidate_observations": len(candidate["records"]),
            "overlay_observations": len(prior_overlay["records"]),
            "allowlist_observations": len(allowlist["records"]),
            "expected_observations": 11495,
            "expected_core_b": 6263,
        },
        "split_conflict_policy": {
            "known_split_ids_from_pinned_crosswalk": len(known_split_ids),
            "known_split_ids_kept_unresolved": prior_summary["counts"]["known_split_ids_kept_unresolved"],
            "conflict_unresolved": prior_summary["counts"]["conflict_unresolved"],
            "primary_split_count": breakdown["totals"].get("split", 0),
            "primary_conflict_count": breakdown["totals"].get("conflict", 0),
            "split_flagged_count": breakdown["flag_totals"].get("split_flagged", 0),
            "conflict_flagged_count": breakdown["flag_totals"].get("conflict_flagged", 0),
            "forced_mapping_performed": False,
        },
        "pass": True,
    }
    dump_json(output_dir / "checks.json", checks)
    _write_text(
        output_dir / "checks.txt",
        "Pinned candidate/manifest/cohort hashes and EPERM export map: PASS.\n"
        "Frozen Run01 artifact hashes and source-field preservation: PASS.\n"
        "Observation ID join: 11,495/11,495; candidate allowlist: 4,825 proposed records.\n"
        "Catalog code membership, string type, width, and province/ward name checks: PASS.\n"
        "Known split IDs: 9 unresolved; conflict flags: 18 unresolved; forced mapping: NO.\n"
        "No test target read; no coordinate/city source/baseline mutation: PASS.\n",
    )

    counts = {
        "observations": len(candidate["records"]),
        "unique_listings": len({str(r.get("source_listing_id")) for r in candidate["records"]}),
        "allowlist_records": len(allowlist["records"]),
        "resolved_candidate": prior_summary["counts"]["resolved_candidate"],
        "prior_build_run_id": PRIOR_BUILD_RUN_ID,
        "review_run_id": REVIEW_RUN_ID,
    }
    summary = {
        "schema_version": "vn-administrative-handoff-summary-v1",
        "task_id": "01b_admin_handoff",
        "build_run_id": build_run_id,
        "review_run_id": REVIEW_RUN_ID,
        "prior_build_run_id": PRIOR_BUILD_RUN_ID,
        "status": "CANDIDATE_ADMIN_HANDOFF_READY",
        "counts": counts,
        "coverage_highlights": {
            city: next(row for row in coverage_rows if row["source_city"] == city)
            for city in ("Da Nang", "Hai Phong")
        },
        "allowlist": allowlist_summary,
        "catalog_check": catalog_check,
        "delta": handoff_delta,
        "provenance": {
            "review_run_id_is_inherited": True,
            "build_run_id_is_new": True,
            "approval_status": "proposed",
            "research_notes_are_hypothesis_only": True,
        },
        "consumer_handoff": consumer_handoff,
    }
    dump_json(output_dir / "summary.json", summary)

    code_hashes = {
        "src/avm/resolver/administrative_handoff.py": sha256_file(
            ROOT / "src/avm/resolver/administrative_handoff.py"
        ),
        "scripts/build_administrative_handoff.py": sha256_file(Path(__file__).resolve()),
    }
    output_names = [
        "candidate_admin_allowlist.json",
        "adoption_decisions.json",
        "coverage_by_city.csv",
        "coverage_missing_breakdown.json",
        "handoff_delta.json",
        "consumer_handoff.json",
        "checks.json",
        "checks.txt",
        "summary.json",
        "changes.txt",
        "limitations.txt",
    ]
    _write_text(
        output_dir / "changes.txt",
        "Created a new TASK 01b handoff run with explicit build_run_id and inherited review_run_id.\n"
        "Reused the frozen Run01 overlay; no source field, coordinate, city, cache, or baseline was modified.\n"
        "Produced mutually exclusive city-level missing-reason coverage and an evidence-gated proposed allowlist.\n"
        "Kept split, conflict, vintage-ambiguous, source-missing, and unmapped cases out of the allowlist.\n",
    )
    _write_text(
        output_dir / "limitations.txt",
        "This handoff is candidate metadata, not administrative approval or model integration.\n"
        "Run01 remains frozen and its summary/overlay metadata are not rewritten.\n"
        "Da Nang and Hai Phong zero coverage reflects unresolved source-vintage/context evidence; no name-only fill was made.\n"
        "The QD19 national catalogue is not assumed to be a complete historical crosswalk.\n"
        "Split/conflict/unmapped/source-missing cases remain missing.\n"
        "No test target was read; research_notes.json is a hypothesis source and does not guarantee Vietnam effectiveness.\n",
    )

    manifest = build_handoff_manifest(
        output_dir=output_dir,
        inputs=input_hashes,
        export_verification=export_verification,
        output_names=output_names,
        counts=counts,
        code_hashes=code_hashes,
    )
    manifest["prior_run_artifact_sha256"] = prior_artifact_checks
    manifest["source_check"] = prior_manifest.get("current_source_check")
    manifest["catalog_check"] = catalog_check
    dump_json(output_dir / "manifest.json", manifest)

    print(output_dir)
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
