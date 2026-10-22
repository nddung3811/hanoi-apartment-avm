"""Write a diagnostic fixed A/B cohort from a frozen AVM JSON artifact."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from avm.modeling.core_modeling_view import (
    build_core_modeling_view,
    validate_core_only_policy,
)
from avm.modeling.price_area_audit_gate import (
    MERGE_POLICY_VERSION,
    merge_source_review_decisions,
    review_overlay_from_audit,
)
from avm.modeling.snapshot_cohort import build_snapshot_cohort

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _workspace_path(path: Path, *, field: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT.resolve()):
        raise ValueError(f"{field} path must be inside the workspace")
    return resolved


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path, *, field: str) -> tuple[bytes, Any]:
    raw = path.read_bytes()
    try:
        return raw, json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{field} must be valid UTF-8 JSON") from exc


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _verify_geo_evidence(records: list[dict[str, Any]]) -> int:
    verified = 0
    for record in records:
        evidence = record.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError("GEO review records must contain evidence lists")
        for item in evidence:
            if not isinstance(item, dict):
                raise ValueError("GEO review evidence entries must be objects")
            path_value = item.get("path")
            expected = item.get("sha256")
            if not isinstance(path_value, str) or not isinstance(expected, str):
                raise ValueError("GEO review evidence path/hash is missing")
            evidence_path = _workspace_path(Path(path_value), field="GEO evidence")
            if not evidence_path.is_file() or _sha256(evidence_path) != expected:
                raise ValueError(
                    "GEO review evidence SHA-256 mismatch: "
                    f"{record.get('observation_id')}"
                )
            verified += 1
    return verified


def _partition_overlap_summary(
    cohort: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {str(row["observation_id"]): row for row in rows}
    clusters: dict[str, set[str]] = {}
    listings: dict[tuple[str, str], set[str]] = {}
    for part, data in cohort["partitions"].items():
        for observation_id in data["b_ids"]:
            row = by_id[observation_id]
            clusters.setdefault(str(row["property_cluster_id"]).strip(), set()).add(
                part
            )
            listing = (
                str(row["source"]).strip(),
                str(row["source_listing_id"]).strip(),
            )
            listings.setdefault(listing, set()).add(part)
    cluster_overlaps = sorted(
        cluster_id for cluster_id, parts in clusters.items() if len(parts) > 1
    )
    listing_overlaps = sorted(
        [source, listing_id]
        for (source, listing_id), parts in listings.items()
        if len(parts) > 1
    )
    if cluster_overlaps:
        raise ValueError("Property cluster crosses snapshot partitions")
    if listing_overlaps:
        raise ValueError("Source listing crosses snapshot partitions")
    return {
        "cluster_overlap_ids": cluster_overlaps,
        "listing_identity_overlap_ids": listing_overlaps,
        "cluster_overlap_count": len(cluster_overlaps),
        "listing_identity_overlap_count": len(listing_overlaps),
    }


def _run_core_only_build(
    *,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    input_path: Path,
    input_raw: bytes,
    rows: list[dict[str, Any]],
    review: dict[str, dict[str, Any]],
    review_sha256: str,
    audit_summary: dict[str, Any],
    decision_merge: dict[str, Any],
    source_decisions_sha256: str,
) -> int:
    required = {
        "--core-evidence-review": args.core_evidence_review,
        "--core-analysis": args.core_analysis,
        "--modeling-view-output": args.modeling_view_output,
        "--run-manifest-output": args.run_manifest_output,
        "--id-delta-output": args.id_delta_output,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error("Core-only mode requires " + ", ".join(missing))
    if not args.price_area_audit or not args.source_review_decisions:
        parser.error(
            "Core-only mode requires --price-area-audit and --source-review-decisions"
        )

    manifest_path = input_path.parent / "manifest.json"
    if not manifest_path.is_file():
        parser.error("Frozen candidate manifest.json is missing")
    _manifest_raw, candidate_manifest = _read_json(
        manifest_path, field="Candidate manifest"
    )
    if not isinstance(candidate_manifest, dict):
        parser.error("Candidate manifest must be an object")

    manifest_inputs = candidate_manifest.get("input_paths") or {}
    manifest_input_hashes = candidate_manifest.get("input_sha256") or {}
    quality_relpath = manifest_inputs.get("quality_observation")
    quality_expected_hash = manifest_input_hashes.get("quality_observation")
    if not isinstance(quality_relpath, str) or not isinstance(
        quality_expected_hash, str
    ):
        parser.error("Candidate manifest does not pin quality_observation")
    quality_path = _workspace_path(
        Path(quality_relpath), field="Quality observation"
    )
    if _sha256(quality_path) != quality_expected_hash:
        parser.error("Candidate quality_observation SHA-256 does not match manifest")

    policy_path = _workspace_path(args.core_only_policy, field="Core-only policy")
    geo_path = _workspace_path(
        args.core_evidence_review, field="Core-only GEO review"
    )
    analysis_path = _workspace_path(args.core_analysis, field="Core-only analysis")
    policy_raw, policy = _read_json(policy_path, field="Core-only policy")
    _geo_raw, geo_review = _read_json(geo_path, field="Core-only GEO review")
    _quality_raw, quality_payload = _read_json(
        quality_path, field="Quality observation"
    )
    if not isinstance(policy, dict) or not isinstance(geo_review, dict):
        parser.error("Core-only policy and GEO review must be JSON objects")
    quality_rows = (
        quality_payload.get("records") if isinstance(quality_payload, dict) else None
    )
    geo_rows = geo_review.get("records")
    if not isinstance(quality_rows, list) or not isinstance(geo_rows, list):
        parser.error("Quality observation and GEO review need records lists")
    with analysis_path.open("r", encoding="utf-8-sig", newline="") as stream:
        analysis_rows = list(csv.DictReader(stream))
    if not analysis_rows or "observation_id" not in analysis_rows[0]:
        parser.error("Core analysis CSV must contain observation_id rows")

    try:
        geo_evidence_count = _verify_geo_evidence(geo_rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    adjudicator_path = WORKSPACE_ROOT / "scripts" / "adjudicate_avm_recovery.py"
    if not adjudicator_path.is_file():
        parser.error("Pinned adjudicator code is missing")
    source_review_paths = {
        "B_delta": (
            WORKSPACE_ROOT
            / "reports/avm/coordination_v115/agent2"
            / "run_20261005_v0434_delta_review"
            / "source_review_decisions.json"
        ),
        "C_full": (
            WORKSPACE_ROOT
            / "reports/avm/coordination_v115/agent2"
            / "run_20261006_full_C_source_review"
            / "source_review_decisions_group_C_progress.json"
        ),
    }
    if any(not path.is_file() for path in source_review_paths.values()):
        parser.error("A pinned source-review input is missing")
    source_review_hashes = {
        name: _sha256(path) for name, path in source_review_paths.items()
    }
    verified_hashes = {
        "candidate_dataset": hashlib.sha256(input_raw).hexdigest(),
        "price_area_audit": review_sha256,
        "source_decisions": source_decisions_sha256,
        "geo_review": _sha256(geo_path),
        "source_review_B_delta": source_review_hashes["B_delta"],
        "source_review_C_full": source_review_hashes["C_full"],
        "adjudicator_code": _sha256(adjudicator_path),
        "policy_sha256": hashlib.sha256(policy_raw).hexdigest(),
    }
    merge_hashes = {
        "candidate_dataset": decision_merge.get("modeling_dataset_sha256"),
        "price_area_audit": decision_merge.get("price_area_audit_sha256"),
        "source_decisions": decision_merge.get("source_review_decisions_sha256"),
    }
    for name in ("candidate_dataset", "price_area_audit", "source_decisions"):
        if verified_hashes[name] != merge_hashes[name]:
            parser.error(f"Source decision merge {name} SHA-256 mismatch")

    try:
        core_verification = validate_core_only_policy(
            rows,
            quality_rows,
            analysis_rows,
            geo_rows,
            policy,
            review,
            verified_hashes=verified_hashes,
        )
    except ValueError as exc:
        parser.error(str(exc))

    input_hashes = {
        "candidate_manifest_sha256": _sha256(manifest_path),
        "candidate_dataset_sha256": verified_hashes["candidate_dataset"],
        "quality_observation_sha256": _sha256(quality_path),
        "price_area_audit_sha256": verified_hashes["price_area_audit"],
        "source_decisions_sha256": verified_hashes["source_decisions"],
        "core_only_policy_sha256": verified_hashes["policy_sha256"],
        "geo_review_sha256": verified_hashes["geo_review"],
        "core_analysis_sha256": _sha256(analysis_path),
        "adjudicator_code_sha256": verified_hashes["adjudicator_code"],
        "source_review_B_delta_sha256": source_review_hashes["B_delta"],
        "source_review_C_full_sha256": source_review_hashes["C_full"],
    }
    provenance = {
        "candidate_manifest": str(manifest_path.relative_to(WORKSPACE_ROOT)),
        "candidate_dataset": str(input_path.relative_to(WORKSPACE_ROOT)),
        "quality_observation": str(quality_path.relative_to(WORKSPACE_ROOT)),
        "price_area_audit": str(
            _workspace_path(
                args.price_area_audit, field="Price/area audit"
            ).relative_to(WORKSPACE_ROOT)
        ),
        "source_decisions": str(
            _workspace_path(
                args.source_review_decisions, field="Source review decisions"
            ).relative_to(WORKSPACE_ROOT)
        ),
        "core_only_policy": str(policy_path.relative_to(WORKSPACE_ROOT)),
        "geo_review": str(geo_path.relative_to(WORKSPACE_ROOT)),
        "core_analysis": str(analysis_path.relative_to(WORKSPACE_ROOT)),
        "adjudicator_code": str(adjudicator_path.relative_to(WORKSPACE_ROOT)),
        "source_review_inputs": {
            name: {
                "path": str(path.relative_to(WORKSPACE_ROOT)),
                "sha256": source_review_hashes[name],
            }
            for name, path in source_review_paths.items()
        },
        "input_sha256": input_hashes,
    }
    exception_ids = set(core_verification["exception_ids"])
    modeling_view = build_core_modeling_view(
        rows,
        core_only_exception_ids=exception_ids,
        merged_review=review,
        provenance=provenance,
        policy_sha256=verified_hashes["policy_sha256"],
    )
    modeling_view_raw = _json_bytes(modeling_view)
    modeling_view_sha256 = hashlib.sha256(modeling_view_raw).hexdigest()

    try:
        cohort = build_snapshot_cohort(
            modeling_view["records"],
            seed=args.seed,
            review=review,
            core_only_exception_ids=exception_ids,
            include_distribution_details=False,
        )
    except ValueError as exc:
        parser.error(str(exc))
    overlap_checks = _partition_overlap_summary(cohort, modeling_view["records"])

    expected_ids = policy.get("eligible_ids_after_cluster_checks")
    if not isinstance(expected_ids, list) or any(
        not isinstance(value, str) for value in expected_ids
    ):
        parser.error("Leader adjudication has no eligible ID list")
    if len(expected_ids) != len(set(expected_ids)):
        parser.error("Leader adjudication eligible ID list has duplicates")
    expected_set = set(expected_ids)
    actual_set = {
        observation_id
        for partition in cohort["partitions"].values()
        for observation_id in partition["b_ids"]
    }
    missing_ids = sorted(expected_set - actual_set)
    additional_ids = sorted(actual_set - expected_set)
    delta = {
        "leader_expected_count": len(expected_set),
        "cohort_actual_count": len(actual_set),
        "exact_match": not missing_ids and not additional_ids,
        "missing_from_cohort": [
            {
                "observation_id": observation_id,
                "reasons": cohort["excluded"].get(
                    observation_id, ["not_present_in_cohort_exclusions"]
                ),
            }
            for observation_id in missing_ids
        ],
        "additional_to_leader": additional_ids,
    }
    cohort.update(
        {
            "input": str(args.input),
            "input_sha256": modeling_view_sha256,
            "candidate_dataset_sha256": verified_hashes["candidate_dataset"],
            "modeling_view_sha256": modeling_view_sha256,
            "core_only_policy_sha256": verified_hashes["policy_sha256"],
            "source_review_decisions_sha256": source_decisions_sha256,
            "price_area_audit_sha256": review_sha256,
            "quality_review_status": (
                "source_decisions_validated_pending_leader_review"
                if decision_merge.get("proposed_pending_count", 0)
                else "source_decisions_validated_approved_gate_still_applies"
            ),
            "quality_review_sha256": review_sha256,
            "price_area_audit_summary": audit_summary,
            "decision_merge": decision_merge,
            "core_only_policy_verification": {
                **core_verification,
                "geo_review_evidence_files_verified": geo_evidence_count,
            },
            "leader_reconciliation": delta,
            "partition_overlap_checks": overlap_checks,
            "selection_performed": False,
            "evaluation_performed": False,
        }
    )
    cohort_raw = _json_bytes(cohort)
    cohort_sha256 = hashlib.sha256(cohort_raw).hexdigest()
    delta_raw = _json_bytes(delta)
    delta_sha256 = hashlib.sha256(delta_raw).hexdigest()

    output_paths = {
        "cohort": _workspace_path(args.output, field="Output"),
        "modeling_view": _workspace_path(
            args.modeling_view_output, field="Modeling view output"
        ),
        "run_manifest": _workspace_path(
            args.run_manifest_output, field="Run manifest output"
        ),
        "id_delta": _workspace_path(args.id_delta_output, field="ID delta output"),
    }
    if len(set(output_paths.values())) != len(output_paths):
        parser.error("Core-only output paths must be distinct")
    agent4_root = (WORKSPACE_ROOT / "reports/avm/coordination_v115/agent4").resolve()
    if any(not path.is_relative_to(agent4_root) for path in output_paths.values()):
        parser.error("Core-only artifacts must be written under agent4")
    existing = [path for path in output_paths.values() if path.exists()]
    if existing:
        parser.error(
            "Refusing to overwrite existing cohort artifacts: "
            + ", ".join(str(path) for path in existing)
        )

    run_manifest = {
        "schema_version": "avm-core-cohort-run-manifest-v1",
        "status": "cohort_built_for_leader_review",
        "candidate_version": candidate_manifest.get("frozen_version"),
        "candidate_path": str(input_path.parent.relative_to(WORKSPACE_ROOT)),
        "input_paths_and_hashes": provenance,
        "source_decision_merge": {
            "policy_version": decision_merge.get("policy_version"),
            "decisions_received": decision_merge.get("decisions_received"),
            "decision_counts": decision_merge.get("decision_counts", {}),
            "approval_status_counts": decision_merge.get(
                "approval_status_counts", {}
            ),
            "audit_hold_count": decision_merge.get("audit_hold_count"),
            "merged_hold_count": decision_merge.get("merged_hold_count"),
            "proposed_pending_count": decision_merge.get("proposed_pending_count"),
            "label_counts": decision_merge.get("label_counts", {}),
        },
        "core_only_policy_verification": {
            **core_verification,
            "geo_review_evidence_files_verified": geo_evidence_count,
        },
        "quality_observation_rows": len(quality_rows),
        "view_rows": len(modeling_view["records"]),
        "cohort_counts": {
            "eligible_b": cohort["eligible_rows"],
            "eligible_a": sum(
                len(partition["a_ids"]) for partition in cohort["partitions"].values()
            ),
            "partitions": {
                part: {
                    "b": len(partition["b_ids"]),
                    "a": len(partition["a_ids"]),
                }
                for part, partition in cohort["partitions"].items()
            },
            "excluded": len(cohort["excluded"]),
            "excluded_reasons": cohort["excluded_reason_counts"],
        },
        "leader_reconciliation": delta,
        "partition_overlap_checks": overlap_checks,
        "partition_summaries": "row_and_missing_counts_only",
        "artifacts": {
            "modeling_view": {
                "path": str(args.modeling_view_output),
                "sha256": modeling_view_sha256,
            },
            "cohort": {"path": str(args.output), "sha256": cohort_sha256},
            "id_delta": {"path": str(args.id_delta_output), "sha256": delta_sha256},
        },
        "training_performed": False,
        "selection_performed": False,
        "evaluation_performed": False,
    }
    run_manifest_raw = _json_bytes(run_manifest)
    write_order = (
        (output_paths["modeling_view"], modeling_view_raw),
        (output_paths["cohort"], cohort_raw),
        (output_paths["id_delta"], delta_raw),
        (output_paths["run_manifest"], run_manifest_raw),
    )
    for path, raw in write_order:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    print(
        "modeling_view="
        f"{args.modeling_view_output} sha256={modeling_view_sha256}"
    )
    print(f"cohort={args.output} sha256={cohort_sha256}")
    print(f"id_delta={args.id_delta_output} sha256={delta_sha256}")
    print(
        f"run_manifest={args.run_manifest_output} "
        f"sha256={_sha256(output_paths['run_manifest'])}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    review_group = parser.add_mutually_exclusive_group()
    review_group.add_argument(
        "--review-exclusions",
        type=Path,
        help="Optional JSON object of observation IDs and quality review reasons.",
    )
    review_group.add_argument(
        "--price-area-audit",
        type=Path,
        help="Full observation-level price/area audit for this frozen candidate.",
    )
    parser.add_argument(
        "--source-review-decisions",
        type=Path,
        help=(
            "Hash-bound partial source decisions; requires --price-area-audit. "
            "Proposed decisions remain held for leader review."
        ),
    )
    parser.add_argument(
        "--core-only-policy",
        type=Path,
        help="Leader adjudication summary with the approved core-only allowlist.",
    )
    parser.add_argument(
        "--core-evidence-review",
        type=Path,
        help="Hash-pinned GEO review artifact supporting the core-only allowlist.",
    )
    parser.add_argument(
        "--core-analysis",
        type=Path,
        help="Quality and city-conflict analysis CSV used for core-only adjudication.",
    )
    parser.add_argument("--modeling-view-output", type=Path)
    parser.add_argument("--run-manifest-output", type=Path)
    parser.add_argument("--id-delta-output", type=Path)
    args = parser.parse_args()
    if args.source_review_decisions and not args.price_area_audit:
        parser.error("--source-review-decisions requires --price-area-audit")
    if args.core_only_policy and not args.source_review_decisions:
        parser.error("--core-only-policy requires --source-review-decisions")

    try:
        input_path = _workspace_path(args.input, field="Input")
        _workspace_path(args.output, field="Output")
        raw = input_path.read_bytes()
        payload = json.loads(raw)
    except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        parser.error(str(exc))
    rows = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        parser.error("Input JSON must contain a records list")

    review = None
    review_sha256 = None
    audit_summary = None
    decision_merge = None
    source_decisions_sha256 = None
    if args.review_exclusions:
        try:
            review_path = _workspace_path(args.review_exclusions, field="Review")
            review_raw = review_path.read_bytes()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        review_sha256 = hashlib.sha256(review_raw).hexdigest()
        review = json.loads(review_raw)
        if not isinstance(review, dict):
            parser.error("Review exclusions must be a JSON object")
    if args.price_area_audit:
        try:
            audit_path = _workspace_path(
                args.price_area_audit, field="Price/area audit"
            )
            audit_raw = audit_path.read_bytes()
            audit = json.loads(audit_raw)
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            parser.error(str(exc))
        if not isinstance(audit, dict):
            parser.error("Price/area audit must be an object")
        manifest_path = input_path.parent / "manifest.json"
        if not manifest_path.is_file():
            parser.error("Frozen candidate manifest.json is missing")
        manifest_sha256 = _sha256(manifest_path)
        if manifest_sha256 != audit.get("candidate", {}).get("manifest_sha256"):
            parser.error("Price/area audit manifest SHA-256 does not match candidate")
        review_sha256 = hashlib.sha256(audit_raw).hexdigest()
        try:
            audit_overlay, audit_summary = review_overlay_from_audit(
                audit, rows, workspace_root=WORKSPACE_ROOT
            )
            review = audit_overlay
            if args.source_review_decisions:
                decisions_path = _workspace_path(
                    args.source_review_decisions, field="Source review decisions"
                )
                decisions_raw = decisions_path.read_bytes()
                source_decisions_sha256 = hashlib.sha256(decisions_raw).hexdigest()
                decisions = json.loads(decisions_raw)
                if not isinstance(decisions, dict):
                    parser.error("Source review decisions must be a JSON object")
                review, decision_merge = merge_source_review_decisions(
                    decisions,
                    audit,
                    rows,
                    audit_overlay,
                    workspace_root=WORKSPACE_ROOT,
                    candidate_manifest_sha256=manifest_sha256,
                    modeling_dataset_sha256=hashlib.sha256(raw).hexdigest(),
                    price_area_audit_sha256=review_sha256,
                    source_review_decisions_sha256=source_decisions_sha256,
                )
            else:
                decision_merge = {
                    "policy_version": MERGE_POLICY_VERSION,
                    "candidate_manifest_sha256": manifest_sha256,
                    "modeling_dataset_sha256": hashlib.sha256(raw).hexdigest(),
                    "price_area_audit_sha256": review_sha256,
                    "source_review_decisions_sha256": None,
                    "audit_hold_count": len(audit_overlay),
                    "audit_pending_count": len(audit_overlay),
                    "audit_pending_ids": sorted(audit_overlay),
                    "merged_hold_count": len(audit_overlay),
                    "merged_hold_reasons_by_id": {
                        observation_id: list(item.get("reason") or [])
                        for observation_id, item in sorted(audit_overlay.items())
                    },
                }
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    if args.core_only_policy:
        if decision_merge is None or source_decisions_sha256 is None:
            parser.error("Core-only policy requires a completed source decision merge")
        return _run_core_only_build(
            args=args,
            parser=parser,
            input_path=input_path,
            input_raw=raw,
            rows=rows,
            review=review or {},
            review_sha256=review_sha256 or "",
            audit_summary=audit_summary or {},
            decision_merge=decision_merge,
            source_decisions_sha256=source_decisions_sha256,
        )

    result = build_snapshot_cohort(rows, seed=args.seed, review=review)
    result["input"] = str(args.input)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    result["quality_review_status"] = (
        "source_decisions_validated_pending_leader_review"
        if decision_merge and decision_merge.get("proposed_pending_count", 0)
        else "source_decisions_validated_approved_gate_still_applies"
        if args.source_review_decisions
        else "price_area_audit_holds_pending_source_review"
        if args.price_area_audit
        else "provided"
        if args.review_exclusions
        else "pending_source_price_audit"
    )
    if args.review_exclusions:
        result["quality_review_status"] = (
            "legacy_review_exclusions_unverified_diagnostic"
        )
    result["quality_review_sha256"] = review_sha256
    result["price_area_audit_sha256"] = review_sha256 if args.price_area_audit else None
    result["source_review_decisions_sha256"] = source_decisions_sha256
    result["price_area_audit_summary"] = audit_summary
    result["decision_merge"] = decision_merge
    output_path = _workspace_path(args.output, field="Output")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
