"""Apply the reviewed Data v2 row policy and freeze grouped OOF assignments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.model_selection import GroupKFold

from scripts.build_data_v2_safe_index import (
    GROUP_FILES,
    ROOT,
    _load_partition_boundary,
)

RUN_REL = Path("reports/avm/data_v2/run_20261012")
INPUT_REL = RUN_REL / "materialization_v1/eligible_development_records.jsonl"
INPUT_MANIFEST_REL = RUN_REL / "materialization_v1/materialization_manifest.json"
SCAN_MANIFEST_REL = RUN_REL / "source_scan_v1/safe_scan_manifest.json"
REVIEW_POLICY_REL = RUN_REL / "reviewer_policy_check_v3.json"
SPOTCHECK_REL = RUN_REL / "spotcheck_v1"
OUTPUT_REL = RUN_REL / "candidate_attempt_003"
PARTITIONS_REL = Path(
    "mentor_submission/avm_research_v1/data/contracts/partitions.json"
)
ANCHOR_REL = Path("configs/anchors/corrected_t00_20261010.toml")
BUILD_MANIFEST_REL = Path(
    "data/quality/candidate_builds/v0434/20261005T035332Z/candidate_build_manifest.json"
)
HARD_CONTRADICTIONS = {
    "area_binding_to_non_unit_area",
    "combined_apartment_area_is_not_single_unit_area",
    "land_listing_area_is_not_apartment_area",
    "missing_or_non_positive_area",
    "missing_or_non_positive_total_price",
    "range_or_from_price_area_pairing",
}
ALLOWED_QUARANTINE_REASONS = {
    "coordinate_not_valid",
    "extreme_derived_price_per_m2",
    "listing_semantics_quarantined",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ids_sha256(values: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def _workspace_relative(path: Path, root: Path) -> str:
    workspace = root.resolve()
    candidate = path if path.is_absolute() else workspace / path
    return candidate.resolve().relative_to(workspace).as_posix()


def _positive_finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return math.isfinite(float(value)) and float(value) > 0


def decide_row(row: dict[str, Any], source_group: str) -> tuple[str, str, str]:
    """Return accepted/rejected, modeling group, and a stable decision reason."""
    observation_id = str(row.get("observation_id") or "")
    if not observation_id:
        return "rejected", "", "missing_observation_id"
    if not _positive_finite(row.get("asking_price_vnd")):
        return "rejected", "", "missing_or_non_positive_target"
    if not _positive_finite(row.get("area_m2")):
        return "rejected", "", "missing_or_non_positive_area"

    price_reason = str(row.get("price_outlier_reason") or "")
    if price_reason in HARD_CONTRADICTIONS or row.get("price_quality") == "misparsed":
        return (
            "rejected",
            "",
            f"explicit_price_area_contradiction:{price_reason or 'misparsed'}",
        )
    if (
        row.get("quality_reason") == "listing_semantics_quarantined"
        and row.get("observation_type") != "uncertain_form_proxy"
    ):
        return "rejected", "", "listing_semantics_quarantined"

    if row.get("observation_type") == "extracted_unit":
        unit = row.get("unit_tuple")
        if not isinstance(unit, dict):
            return "rejected", "", "extracted_unit_tuple_missing"
        if unit.get("eligibility") != "clean":
            return "rejected", "", "extracted_unit_tuple_not_clean"
        if not _positive_finite(unit.get("price_vnd")) or not _positive_finite(
            unit.get("area_m2")
        ):
            return "rejected", "", "extracted_unit_tuple_pair_invalid"
        if float(unit["price_vnd"]) != float(row["asking_price_vnd"]) or float(
            unit["area_m2"]
        ) != float(row["area_m2"]):
            return "rejected", "", "extracted_unit_tuple_pair_mismatch"
        if unit.get("source_row") is None:
            return "rejected", "", "extracted_unit_source_row_missing"

    eligibility = str(row.get("avm_eligibility") or "").casefold()
    quality_reason = str(row.get("quality_reason") or "")
    if eligibility == "clean" and source_group == "clean":
        return "accepted", "clean", "source_clean_finite_main_pair"
    if source_group == "quarantine":
        if quality_reason not in ALLOWED_QUARANTINE_REASONS:
            return (
                "rejected",
                "",
                f"quarantine_reason_not_rescued:{quality_reason or 'missing'}",
            )
        return "accepted", "proxy", f"quarantine_proxy:{quality_reason}"
    if source_group == "proxy":
        return (
            "accepted",
            "proxy",
            f"source_proxy_finite_main_pair:{quality_reason or 'no_quality_reason'}",
        )
    return "rejected", "", "source_group_or_eligibility_mismatch"


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        parent = self.parent.setdefault(value, value)
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root))
            self.parent[second] = first


def _fold_components(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    union = _UnionFind()
    for row in rows:
        listing = str(row.get("source_listing_id") or "")
        cluster = str(row.get("property_cluster_id") or "")
        if not listing or not cluster:
            raise ValueError("fold_identity_missing")
        union.union(f"listing:{listing}", f"cluster:{cluster}")
    components = {
        str(row["observation_id"]): union.find(f"listing:{row['source_listing_id']}")
        for row in rows
    }
    component_hash = {
        obs: hashlib.sha256(root.encode("utf-8")).hexdigest()
        for obs, root in components.items()
    }
    group_values = [component_hash[str(row["observation_id"])] for row in rows]
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    assignments: dict[str, int] = {}
    for fold_id, (_, query_indices) in enumerate(
        splitter.split([[0]] * len(rows), groups=group_values)
    ):
        for index in query_indices:
            assignments[str(rows[int(index)]["observation_id"])] = fold_id

    fold_rows = []
    for row in rows:
        observation_id = str(row["observation_id"])
        fold_rows.append(
            {
                "observation_id": observation_id,
                "source_listing_id": str(row["source_listing_id"]),
                "property_cluster_id": str(row["property_cluster_id"]),
                "fold_component_sha256": component_hash[observation_id],
                "fold_id": assignments[observation_id],
            }
        )
    audit = []
    for fold_id in range(5):
        query = [
            row for row in rows if assignments[str(row["observation_id"])] == fold_id
        ]
        query_ids = {str(row["observation_id"]) for row in query}
        fit = [row for row in rows if str(row["observation_id"]) not in query_ids]
        if {str(row["source_listing_id"]) for row in fit} & {
            str(row["source_listing_id"]) for row in query
        } or {str(row["property_cluster_id"]) for row in fit} & {
            str(row["property_cluster_id"]) for row in query
        }:
            raise ValueError("fold_component_group_isolation_failed")
        audit.append(
            {
                "fold_id": fold_id,
                "fit_row_count": len(fit),
                "query_row_count": len(query),
                "fit_observation_ids_sha256": _ids_sha256(
                    [str(row["observation_id"]) for row in fit]
                ),
                "query_observation_ids_sha256": _ids_sha256(
                    [str(row["observation_id"]) for row in query]
                ),
                "fit_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in fit}
                ),
                "query_cluster_count": len(
                    {str(row["property_cluster_id"]) for row in query}
                ),
                "fit_listing_count": len(
                    {str(row["source_listing_id"]) for row in fit}
                ),
                "query_listing_count": len(
                    {str(row["source_listing_id"]) for row in query}
                ),
                "fit_query_cluster_overlap_count": 0,
                "fit_query_listing_overlap_count": 0,
            }
        )
    return fold_rows, {
        "strategy": (
            "GroupKFold(5, shuffle=True, random_state=42) over connected "
            "components of exact source_listing_id/property_cluster_id"
        ),
        "canonical_property_cluster_ids_mutated": False,
        "connected_component_count": len(set(component_hash.values())),
        "folds": audit,
    }


def build(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("data_v2_candidate_attempt_exists")
    input_path = root / INPUT_REL
    input_manifest_path = root / INPUT_MANIFEST_REL
    scan_manifest_path = root / SCAN_MANIFEST_REL
    review_policy_path = root / REVIEW_POLICY_REL
    materialization = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    scan_manifest = json.loads(scan_manifest_path.read_text(encoding="utf-8"))
    if _sha256(input_path) != materialization["data_sha256"]:
        raise ValueError("safe_materialization_data_sha256_mismatch")
    if _sha256(scan_manifest_path) != materialization["safe_scan_manifest_sha256"]:
        raise ValueError("safe_scan_manifest_sha256_mismatch")
    if (
        _sha256(root / (RUN_REL / "source_scan_v1/candidate_safe_ids.jsonl"))
        != materialization["safe_ids_sha256"]
    ):
        raise ValueError("safe_id_whitelist_sha256_mismatch")
    boundary, _ = _load_partition_boundary(root / PARTITIONS_REL)

    accepted: list[dict[str, Any]] = []
    accepted_source_group: dict[str, str] = {}
    decisions: list[dict[str, Any]] = []
    decision_counts: Counter[tuple[str, str, str]] = Counter()
    protected_seen: set[str] = set()
    with input_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            observation_id = str(row.get("observation_id") or "")
            listing_id = str(row.get("source_listing_id") or "")
            cluster_id = str(row.get("property_cluster_id") or "")
            if not observation_id or not listing_id or not cluster_id:
                raise ValueError("materialized_row_identity_missing")
            if (
                observation_id in boundary["heldout_observation_ids"]
                or listing_id in boundary["heldout_listing_ids"]
                or cluster_id in boundary["heldout_cluster_ids"]
            ):
                raise ValueError("protected_identity_in_materialized_rows")
            if observation_id in protected_seen:
                raise ValueError("materialized_observation_duplicate")
            protected_seen.add(observation_id)
            source_group = str(row.get("avm_eligibility") or "").casefold()
            decision, modeled_group, reason = decide_row(row, source_group)
            decision_counts[(source_group, decision, reason)] += 1
            decisions.append(
                {
                    "observation_id": observation_id,
                    "source_listing_id": listing_id,
                    "property_cluster_id": cluster_id,
                    "source_group": source_group,
                    "decision": decision,
                    "modeling_group": modeled_group or None,
                    "decision_reason": reason,
                    "quality_reason": row.get("quality_reason"),
                    "price_outlier_reason": row.get("price_outlier_reason"),
                    "observation_type": row.get("observation_type"),
                    "main_pair_positive_finite": _positive_finite(
                        row.get("asking_price_vnd")
                    )
                    and _positive_finite(row.get("area_m2")),
                    "tuple_pair_verified": row.get("observation_type")
                    != "extracted_unit"
                    or reason == "source_clean_finite_main_pair"
                    or reason.startswith("source_proxy_finite_main_pair:")
                    or reason.startswith("quarantine_proxy:"),
                }
            )
            if decision == "accepted":
                accepted.append(row)
                accepted_source_group[observation_id] = modeled_group
    if len(protected_seen) != materialization["record_count"]:
        raise ValueError("materialized_row_count_mismatch")
    accepted.sort(key=lambda row: str(row["observation_id"]))
    decisions.sort(key=lambda row: str(row["observation_id"]))
    fold_rows, fold_audit = _fold_components(accepted)
    output.mkdir(parents=True, exist_ok=False)
    rows_path = output / "development_rows.jsonl"
    ledger_path = output / "cohort_decision_ledger.jsonl"
    folds_path = output / "fold_assignments.jsonl"
    with rows_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in accepted:
            stream.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
    with ledger_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in decisions:
            stream.write(
                json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
    with folds_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in fold_rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    accepted_counts = Counter(accepted_source_group.values())
    rejected_counts = Counter(
        row["decision_reason"] for row in decisions if row["decision"] == "rejected"
    )
    pins = {
        INPUT_REL.as_posix(): _sha256(input_path),
        INPUT_MANIFEST_REL.as_posix(): _sha256(input_manifest_path),
        SCAN_MANIFEST_REL.as_posix(): _sha256(scan_manifest_path),
        (RUN_REL / "source_scan_v1/candidate_safe_ids.jsonl").as_posix(): _sha256(
            root / RUN_REL / "source_scan_v1/candidate_safe_ids.jsonl"
        ),
        REVIEW_POLICY_REL.as_posix(): _sha256(review_policy_path),
        PARTITIONS_REL.as_posix(): _sha256(root / PARTITIONS_REL),
        ANCHOR_REL.as_posix(): _sha256(root / ANCHOR_REL),
        BUILD_MANIFEST_REL.as_posix(): _sha256(root / BUILD_MANIFEST_REL),
    }
    for path in sorted((root / SPOTCHECK_REL).glob("*.json")):
        pins[_workspace_relative(path, root)] = _sha256(path)
    manifest = {
        "schema_version": "avm.data-v2.frozen-development-cohort.v1",
        "status": "COHORT_AND_FOLDS_FROZEN_NO_FIT",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_population": scan_manifest["population_candidate"],
        "source_population_counts": {
            group: scan_manifest["group_summary"][group]["source_record_count"]
            for group in GROUP_FILES
        },
        "safe_development_materialized_count": materialization["record_count"],
        "accepted_count": len(accepted),
        "accepted_modeling_group_counts": dict(sorted(accepted_counts.items())),
        "rejected_count": len(decisions) - len(accepted),
        "rejected_reason_counts": dict(sorted(rejected_counts.items())),
        "ledger_decision_counts": {
            "|".join(key): value for key, value in sorted(decision_counts.items())
        },
        "policy": {
            "clean": "retain all clean rows with finite positive target and area",
            "proxy": (
                "retain finite positive selected target-area pairs as PROXY; "
                "reject missing target/area"
            ),
            "quarantine_rescue": (
                "coordinate_not_valid and extreme_derived_price_per_m2 may be "
                "retained as PROXY when pair is finite/positive and no explicit "
                "contradiction exists"
            ),
            "hard_rejections": sorted(HARD_CONTRADICTIONS),
            "listing_semantics_quarantined": (
                "legacy label alone is nonfatal; retain uncertain_form_proxy "
                "with positive selected pair as PROXY; reject other observations"
            ),
            "uncertain_form_proxy": (
                "retain positive selected main pair as PROXY when no explicit "
                "range/from or mapping contradiction exists"
            ),
            "extracted_units": (
                "require a clean tuple, exact selected-pair equality, and "
                "source_row mapping"
            ),
            "outlier_policy": (
                "no clipping or threshold rejection; require positive pair "
                "and no semantic contradiction"
            ),
            "canonical_clusters_changed": False,
            "heldout_targets_or_raw_text_accessed": False,
        },
        "fold_assignment": fold_audit,
        "fold_assignments_path": _workspace_relative(folds_path, root),
        "fold_assignments_sha256": _sha256(folds_path),
        "development_rows_path": _workspace_relative(rows_path, root),
        "development_rows_sha256": _sha256(rows_path),
        "decision_ledger_path": _workspace_relative(ledger_path, root),
        "decision_ledger_sha256": _sha256(ledger_path),
        "frozen_source_pins": pins,
        "model_fit_count": 0,
        "preprocessor_fit_count": 0,
    }
    manifest_path = output / "cohort_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT_REL)
    args = parser.parse_args()
    print(json.dumps(build(args.root.resolve(), args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
