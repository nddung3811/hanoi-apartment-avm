"""Validate pinned F1 inputs and perform validation-only F1/F2 selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from avm.modeling.feature_f1_adapter import (
    ACCEPTED,
    CORE_VALUE_FIELDS,
    EVIDENCE_ADDED_AFTER_ID,
    EXPECTED_SHA256,
    F1_ROOT,
    F1B_FIELDS,
    NULL_STATUSES,
    adapt_modeling_view,
    canonical_sha256,
    file_sha256,
    validate_pinned_inputs,
)
from avm.modeling.feature_f1_modeling import select_f1_models

OUTPUT_ROOT = Path("reports/avm/coordination_v115/feature_f1_integration")


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )


def _write_new(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _json_bytes(value)
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def _preservation_hash(rows: list[dict[str, Any]]) -> str:
    projection = [
        {
            "observation_id": row.get("observation_id"),
            "target": row.get("asking_price_vnd"),
            "partition": row.get("partition"),
            "in_A_subset": row.get("in_A_subset"),
            "in_B_subset": row.get("in_B_subset"),
            "core_values": {key: row.get(key) for key in CORE_VALUE_FIELDS},
        }
        for row in rows
    ]
    return canonical_sha256(projection)


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["observation_id"]: row for row in rows}


def run(*, repo_root: Path, run_id: str | None = None) -> Path:
    if run_id is None:
        run_id = "run_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"run_[0-9]{8}T[0-9]{6}Z", run_id):
        raise ValueError("run_id must use run_YYYYMMDDTHHMMSSZ")
    output_dir = repo_root / OUTPUT_ROOT / run_id
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite integration artifact: {output_dir}"
        )

    accepted = validate_pinned_inputs(repo_root)
    cohort = accepted["cohort"]
    cohort_sha256 = file_sha256(
        repo_root
        / Path(
            "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
        )
    )
    adapted, coverage = adapt_modeling_view(
        accepted["modeling_view"], cohort, accepted["feature_view"]
    )
    model_rows_by_id = _by_id(accepted["modeling_view"]["records"])
    adapted_by_id = _by_id(adapted)
    ordered_b_ids = [row["observation_id"] for row in adapted]
    assignments = {}
    for partition in ("train", "validation", "test"):
        block = cohort["partitions"][partition]
        a_ids = set(block["a_ids"])
        for observation_id in block["b_ids"]:
            assignments[observation_id] = {
                "partition": partition,
                "in_A_subset": observation_id in a_ids,
                "in_B_subset": True,
            }
    original_projection = [
        {
            **model_rows_by_id[row_id],
            **assignments[row_id],
        }
        for row_id in ordered_b_ids
    ]
    accepted_hash = _preservation_hash(original_projection)
    adapted_hash = _preservation_hash(adapted)
    if accepted_hash != adapted_hash:
        raise ValueError(
            "IDs, target, core values, or cohort assignments changed in adapter"
        )

    # Persist a positive acceptance record before invoking any validation
    # selection. This is the gate required by the run protocol.
    output_dir.mkdir(parents=True, exist_ok=False)
    preflight = {
        "schema_version": "avm-feature-f1-input-acceptance-v1",
        "status": "accepted",
        "f1_run_id": "run_20261006T102009Z",
        "cohort_sha256": cohort_sha256,
        "f1_feature_view_sha256": file_sha256(
            repo_root / F1_ROOT / "feature_view.json"
        ),
        "f1_contract_sha256": file_sha256(repo_root / F1_ROOT / "contract.json"),
        "f1_manifest_sha256": accepted["f1_manifest_sha256"],
        "f1_coverage_sha256": EXPECTED_SHA256["coverage"],
        "f1_source_conflicts_sha256": EXPECTED_SHA256["source_conflicts"],
        "candidate_manifest_sha256": EXPECTED_SHA256["candidate_manifest"],
        "candidate_dataset_sha256": EXPECTED_SHA256["candidate_dataset"],
        "project_source_records_sha256": EXPECTED_SHA256["project_source_records"],
        "evidence_file_count_referenced": accepted["evidence_file_count"],
        "evidence_index_sha256": accepted["evidence_index_sha256"],
        "source_snapshot_integrity_source": accepted[
            "source_snapshot_integrity_source"
        ],
        "adapted_rows": coverage["rows"],
        "adapted_ids_sha256": coverage["cohort_b_ids_sha256"],
        "preservation_sha256_input": accepted_hash,
        "preservation_sha256_adapted": adapted_hash,
        "join_cardinality": coverage["join_cardinality"],
        "schema_loss_count": sum(
            item["schema_loss"]
            for item in coverage["after_adapter"]["overall"].values()
        ),
        "selection_started_after_acceptance": True,
    }
    preflight_sha256 = _write_new(output_dir / "input_acceptance.json", preflight)
    print(
        "Inputs and contract accepted before selection; preflight persisted.",
        flush=True,
    )

    input_hashes = {
        "modeling_view_sha256": EXPECTED_SHA256["modeling_view"],
        "snapshot_cohort_sha256": cohort_sha256,
        "candidate_manifest_sha256": EXPECTED_SHA256["candidate_manifest"],
        "candidate_dataset_sha256": EXPECTED_SHA256["candidate_dataset"],
        "project_source_records_sha256": EXPECTED_SHA256["project_source_records"],
        "f1_feature_view_sha256": preflight["f1_feature_view_sha256"],
        "f1_contract_sha256": preflight["f1_contract_sha256"],
        "f1_manifest_sha256": preflight["f1_manifest_sha256"],
        "f1_coverage_sha256": EXPECTED_SHA256["coverage"],
        "f1_source_conflicts_sha256": EXPECTED_SHA256["source_conflicts"],
    }
    selection_lock, report, fit_scoped_features = select_f1_models(
        adapted,
        cohort,
        cohort_sha256=cohort_sha256,
        input_hashes=input_hashes,
    )

    adapted_view = {
        "schema_version": "avm-modeling-view-f1-adapted-v1",
        "f1_run_id": "run_20261006T102009Z",
        "accepted_modeling_view_sha256": input_hashes["modeling_view_sha256"],
        "snapshot_cohort_sha256": cohort_sha256,
        "f1_feature_view_sha256": input_hashes["f1_feature_view_sha256"],
        "target_and_core_values_source": "accepted_modeling_view.json copied verbatim",
        "city_district_policy": (
            "copy accepted modeling-view labels verbatim; no boundary mapping"
        ),
        "records": adapted,
    }
    contract = {
        "schema_version": "avm-feature-f1-adapter-contract-v1",
        "f1_source_contract_sha256": input_hashes["f1_contract_sha256"],
        "join_key": "observation_id",
        "feature_names": list(F1B_FIELDS),
        "feature_sets": {
            "F1a": [
                "listing_floor_claim",
                "listing_furnishing_claim",
                "listing_legal_claim",
                "listing_entrance_orientation",
                "listing_balcony_orientation",
                "area_basis",
            ],
            "F1b": list(F1B_FIELDS),
        },
        "accepted_status_confidence_policy": {
            feature: {
                status: {"confidence": pair[0], "treatment": pair[1]}
                for status, pair in statuses.items()
            }
            for feature, statuses in ACCEPTED.items()
        },
        "null_statuses": sorted(NULL_STATUSES),
        "evidence_id_scope_exclusions_after_source_hash": {
            feature: sorted(fields)
            for feature, fields in EVIDENCE_ADDED_AFTER_ID.items()
        },
        "low_confidence_floor": "retained in f1_provenance, model value withheld",
        "legal_claim_semantics": (
            "ad_claim_only_unverified; verified legal status is false"
        ),
        "project_id_semantics": "high-confidence verified category only; never numeric",
        "tower_semantics": "medium-confidence category scoped to verified project_id",
        "support_semantics": (
            "log1p unique property_cluster_id count per branch fit; "
            "train-only for selection; train+validation for refit scope"
        ),
        "f2_reference_resolution_statuses": [
            "reference_found_project",
            "reference_found_city_district",
            "reference_found_city",
            "reference_found_global",
            "reference_missing",
        ],
        "f2_reference_confidence_by_fallback": {
            "project": "high",
            "city_district": "high",
            "city": "medium",
            "global": "low",
            "missing": "none",
        },
        "f2_reference_provenance": (
            "train cluster IDs hash, fit scope, smoothing strength, fallback, "
            "support, and verified project evidence ID"
        ),
        "f2_refit_scope": (
            "train plus validation cluster OOF reference features; no F2 test "
            "features or metrics produced"
        ),
        "unknown_feature_values": (
            "preserve provenance; leave model value missing or fail closed "
            "for unknown status"
        ),
        "prohibitions": [
            (
                "target, price, URL, raw text, project scale/year, spatial "
                "or boundary mapping"
            ),
            "unverified project IDs in F1b/F2",
            "test target access during selection",
        ],
    }

    output_hashes = {
        "input_acceptance.json": preflight_sha256,
        "adapted_modeling_view.json": _write_new(
            output_dir / "adapted_modeling_view.json", adapted_view
        ),
        "adapter_contract.json": _write_new(
            output_dir / "adapter_contract.json", contract
        ),
        "coverage_before_after.json": _write_new(
            output_dir / "coverage_before_after.json", coverage
        ),
        "project_support_features.json": _write_new(
            output_dir / "project_support_features.json",
            fit_scoped_features["project_support"],
        ),
        "f2_reference_features.json": _write_new(
            output_dir / "f2_reference_features.json",
            fit_scoped_features["f2_reference_features"],
        ),
        "validation_selection_lock.json": _write_new(
            output_dir / "validation_selection_lock.json", selection_lock
        ),
        "validation_report.json": _write_new(
            output_dir / "validation_report.json", report
        ),
    }
    code_paths = (
        Path("src/avm/modeling/feature_f1_adapter.py"),
        Path("src/avm/modeling/feature_f1_modeling.py"),
        Path("scripts/run_avm_feature_f1_integration.py"),
    )
    code_hashes = {
        path.as_posix(): file_sha256(repo_root / path) for path in code_paths
    }
    manifest = {
        "schema_version": "avm-feature-f1-integration-run-v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "input_acceptance_sha256": preflight_sha256,
        "inputs": input_hashes,
        "f1_source_run_id": "run_20261006T102009Z",
        "f1_source_evidence_file_references": accepted["evidence_file_count"],
        "code_sha256": code_hashes,
        "output_sha256": output_hashes,
        "population": {
            "rows": len(adapted),
            "unique_ids": len(adapted_by_id),
            "partition_counts": {
                part: sum(row["partition"] == part for row in adapted)
                for part in ("train", "validation", "test")
            },
            "a_subset_count": sum(row["in_A_subset"] for row in adapted),
            "base_target_id_preservation_sha256": adapted_hash,
            "partitions_preserved_from_cohort": True,
        },
        "selection_scope": (
            "common validation only; full validation B is reported after selection"
        ),
        "f2_validation_baseline": (
            "selected on common validation; reports common A/B and full B validation"
        ),
        "test_evaluated": False,
        "model_refit_performed": False,
    }
    _write_new(output_dir / "manifest.json", manifest)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    args = parser.parse_args()
    output_dir = run(repo_root=args.repo_root.resolve(), run_id=args.run_id)
    print(f"Feature F1 integration artifact: {output_dir}")
    print("Test evaluated: false")


if __name__ == "__main__":
    main()
