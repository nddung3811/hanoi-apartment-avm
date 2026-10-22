"""Build a provenance-bound F1 feature view for a frozen AVM cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from avm.modeling.feature_f1 import (
    FEATURE_F1A,
    FEATURE_F1B,
    FEATURE_F1B_EXTRA,
    assert_feature_view_safe,
    build_feature_f1_view,
    extract_area_basis_mentions_from_html,
    resolve_area_basis,
    summarize_feature_coverage,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELING_VIEW = Path(
    "reports/avm/coordination_v115/agent4/"
    "run_20261006_leader_core_policy_v4/modeling_view.json"
)
DEFAULT_COHORT = Path(
    "reports/avm/coordination_v115/agent4/"
    "run_20261006_leader_core_policy_v4/snapshot_cohort.json"
)
DEFAULT_CANDIDATE = Path(
    "data/processed/national_avm_v0434_candidate/"
    "batdongsan-national-avm-v1.14-32bad1199895"
)
DEFAULT_OUTPUT_ROOT = Path("reports/avm/coordination_v115/feature_f1")

PINNED_HASHES = {
    "modeling_view_sha256": (
        "d1f4f30221b7297c8d5063f5ba985829f8cc2761656d9dda4d22913823a4a437"
    ),
    "snapshot_cohort_sha256": (
        "435df56ec407815c54590f0c83dc0a01da3a46ee776d4d53dd4624516a4cc826"
    ),
    "candidate_manifest_sha256": (
        "1f2bf9fa0c7e0ad1cd328ae3a09c4ff651475339a52485f3ef165dce68b3c004"
    ),
    "candidate_dataset_sha256": (
        "55703e10566da8b98a572d718aa405a1e1825b457af0bedd4537ad34c14a2454"
    ),
}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_workspace_path(value: str | Path, *, field: str) -> tuple[Path, str]:
    path = Path(str(value).replace("\\", "/"))
    resolved = (path if path.is_absolute() else WORKSPACE_ROOT / path).resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT.resolve()):
        raise ValueError(f"{field} path must be inside the workspace")
    return resolved, resolved.relative_to(WORKSPACE_ROOT.resolve()).as_posix()


def _read_json(path: Path, *, field: str) -> tuple[Any, bytes]:
    raw = path.read_bytes()
    try:
        return json.loads(raw), raw
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{field} must be valid UTF-8 JSON") from exc


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _records(payload: Any, *, field: str) -> list[dict[str, Any]]:
    rows = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{field} must contain a records list of objects")
    return rows


def _candidate_hashes(
    candidate_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    manifest_path = candidate_dir / "manifest.json"
    dataset_path = candidate_dir / "modeling_dataset.json"
    manifest, manifest_raw = _read_json(manifest_path, field="Candidate manifest")
    dataset, dataset_raw = _read_json(dataset_path, field="Candidate modeling dataset")
    manifest_sha256 = _sha256_bytes(manifest_raw)
    dataset_sha256 = _sha256_bytes(dataset_raw)
    if manifest_sha256 != PINNED_HASHES["candidate_manifest_sha256"]:
        raise ValueError("Candidate manifest SHA-256 does not match the pinned input")
    if dataset_sha256 != PINNED_HASHES["candidate_dataset_sha256"]:
        raise ValueError("Candidate dataset SHA-256 does not match the pinned input")
    return (
        manifest,
        dataset,
        {
            "candidate_manifest_sha256": manifest_sha256,
            "candidate_dataset_sha256": dataset_sha256,
        },
    )


def _listing_source_refs(
    candidate_rows_by_id: dict[str, dict[str, Any]], b_ids: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    refs: dict[str, dict[str, Any]] = {}
    path_to_observations: dict[str, list[str]] = {}
    errors = {"missing_path": 0, "missing_file": 0, "hash_mismatch": 0}
    for observation_id in sorted(b_ids):
        row = candidate_rows_by_id[observation_id]
        provenance = row.get("provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        raw_path = provenance.get("raw_snapshot_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            errors["missing_path"] += 1
            refs[observation_id] = {
                "path": None,
                "sha256": None,
                "verified": False,
                "verification_basis": "candidate_row_has_no_raw_snapshot_path",
            }
            continue
        try:
            snapshot_path, relative = _relative_workspace_path(
                raw_path, field="Listing snapshot"
            )
        except ValueError:
            errors["missing_path"] += 1
            refs[observation_id] = {
                "path": None,
                "sha256": None,
                "verified": False,
                "verification_basis": "listing_snapshot_path_outside_workspace",
            }
            continue
        refs[observation_id] = {
            "path": relative,
            "sha256": None,
            "verified": False,
            "verification_basis": "hash_not_checked",
        }
        path_to_observations.setdefault(str(snapshot_path), []).append(observation_id)

    areas: dict[str, dict[str, Any]] = {}
    for path_number, (path_string, observation_ids) in enumerate(
        path_to_observations.items(), start=1
    ):
        snapshot_path = Path(path_string)
        if not snapshot_path.is_file():
            errors["missing_file"] += len(observation_ids)
            for observation_id in observation_ids:
                refs[observation_id]["verification_basis"] = (
                    "listing_snapshot_file_missing"
                )
                areas[observation_id] = {
                    "value": None,
                    "status": "listing_snapshot_unverified",
                    "confidence": "none",
                }
            continue

        raw = snapshot_path.read_bytes()
        actual_sha256 = _sha256_bytes(raw)
        filename_match = re.search(r"-([0-9a-f]{12})\.html$", snapshot_path.name)
        filename_hash_matches = filename_match is None or actual_sha256.startswith(
            filename_match.group(1)
        )
        if not filename_hash_matches:
            errors["hash_mismatch"] += len(observation_ids)
        verified = filename_hash_matches
        for observation_id in observation_ids:
            refs[observation_id].update(
                {
                    "sha256": actual_sha256,
                    "verified": verified,
                    "verification_basis": (
                        "local_snapshot_sha256_calculated_and_filename_prefix_matched"
                        if filename_match
                        else "local_sha256_calculated; no_row_level_expected_hash"
                    )
                    if verified
                    else "local_snapshot_filename_hash_prefix_mismatch",
                }
            )
        if verified:
            mentions = extract_area_basis_mentions_from_html(
                raw.decode("utf-8", errors="replace")
            )
            for observation_id in observation_ids:
                areas[observation_id] = {
                    "value": None,
                    "status": "no_explicit_area_basis_for_observation_area",
                    "confidence": "none",
                }
                area_result = resolve_area_basis(
                    mentions, candidate_rows_by_id[observation_id].get("area_m2")
                )
                areas[observation_id] = {
                    "value": area_result[0],
                    "status": area_result[1],
                    "confidence": area_result[2],
                }
        else:
            for observation_id in observation_ids:
                areas[observation_id] = {
                    "value": None,
                    "status": "listing_snapshot_unverified",
                    "confidence": "none",
                }
        del raw
        if path_number % 500 == 0 or path_number == len(path_to_observations):
            print(
                f"listing_snapshots={path_number}/{len(path_to_observations)}",
                flush=True,
            )
    return refs, areas, errors


def _project_source_refs(
    project_records: Any, required_source_ids: set[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    if not isinstance(project_records, dict):
        raise ValueError("Project source records must be an object")
    detail_rows = project_records.get("detail_records")
    if not isinstance(detail_rows, list):
        raise ValueError("Project source records have no detail_records list")
    refs: dict[str, dict[str, Any]] = {}
    counts = {
        "source_records_total": len(detail_rows),
        "referenced_source_records": 0,
        "unreferenced_source_records_skipped": 0,
        "missing_file": 0,
        "hash_mismatch": 0,
        "duplicate_id": 0,
    }
    for row_number, row in enumerate(detail_rows, start=1):
        if not isinstance(row, dict):
            continue
        source_id = str(row.get("source_project_id") or "")
        provenance = row.get("provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        snapshot_basename = provenance.get("snapshot_path")
        expected_sha256 = provenance.get("snapshot_sha256")
        if (
            not source_id
            or not isinstance(snapshot_basename, str)
            or not snapshot_basename
        ):
            continue
        if source_id not in required_source_ids:
            counts["unreferenced_source_records_skipped"] += 1
            continue
        snapshot_path, relative = _relative_workspace_path(
            Path("data/raw/project_html") / snapshot_basename,
            field="Project snapshot",
        )
        if source_id in refs:
            counts["duplicate_id"] += 1
            continue
        counts["referenced_source_records"] += 1
        actual_sha256 = _sha256_file(snapshot_path) if snapshot_path.is_file() else None
        verified = (
            isinstance(expected_sha256, str)
            and actual_sha256 is not None
            and actual_sha256 == expected_sha256
            and provenance.get("source_project_id") == source_id
        )
        if actual_sha256 is None:
            counts["missing_file"] += 1
        elif not verified:
            counts["hash_mismatch"] += 1
        refs[source_id] = {
            "path": relative,
            "sha256": actual_sha256,
            "verified": verified,
            "snapshot_basename": snapshot_basename,
            "source_record_sha256": expected_sha256,
        }
        if row_number % 250 == 0 or row_number == len(detail_rows):
            print(
                f"project_snapshots={row_number}/{len(detail_rows)}",
                flush=True,
            )
    return refs, counts


def _contract() -> dict[str, Any]:
    categorical = {
        "listing_floor_claim": "integer or categorical floor claim",
        "listing_furnishing_claim": "normalized furnishing claim category",
        "listing_legal_claim": "advertised legal claim categories; always unverified",
        "listing_entrance_orientation": "unambiguous compass direction claim",
        "listing_balcony_orientation": "unambiguous compass direction claim",
        "area_basis": "gross/net/carpet with explicit label matched to area",
        "project_id": "verified source identifier encoded as a category",
        "project_building_tower_key": "explicit tower code scoped by verified project",
    }
    return {
        "schema_version": "avm-feature-f1-contract-v1",
        "feature_sets": {"F1a": list(FEATURE_F1A), "F1b": list(FEATURE_F1B)},
        "features": {
            **{
                name: {
                    "type": "categorical_claim",
                    "value_semantics": categorical[name],
                    "required_provenance": [
                        "source",
                        "confidence",
                        "resolution_status",
                        "evidence.evidence_id",
                    ],
                    "missing_policy": "retain_null_without_dropping_observation",
                }
                for name in FEATURE_F1A + FEATURE_F1B_EXTRA[:2]
            },
            "train_project_cluster_support_log1p": {
                "type": "numeric_train_only_support",
                "value_semantics": (
                    "log1p distinct property_cluster_id count in frozen B train "
                    "for a verified project"
                ),
                "required_provenance": [
                    "source",
                    "confidence",
                    "resolution_status",
                    "evidence.cohort_sha256",
                    "evidence.source_cluster_ids_sha256",
                ],
                "missing_policy": "null when project identity is unverified",
            },
        },
        "prohibitions": [
            "target price, unit price, price-bearing source text, and URLs",
            "project scale and project years",
            "legal verification inferred from listing advertising",
            "numeric use of project identifier",
            "spatial features and administrative boundary mapping",
        ],
        "cohort_policy": "one row per frozen cohort B ID; retain A subset membership",
        "partition_policy": "copy frozen train/validation/test assignments",
        "city_district_policy": "copy modeling_view labels verbatim",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeling-view", type=Path, default=DEFAULT_MODELING_VIEW)
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--run-id",
        help="Artifact directory name; defaults to the current UTC timestamp.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        modeling_view_path, modeling_view_rel = _relative_workspace_path(
            args.modeling_view, field="Modeling view"
        )
        cohort_path, cohort_rel = _relative_workspace_path(args.cohort, field="Cohort")
        candidate_dir, candidate_dir_rel = _relative_workspace_path(
            args.candidate_dir, field="Candidate directory"
        )
        output_root, output_root_rel = _relative_workspace_path(
            args.output_root, field="Output root"
        )
        run_id = args.run_id or datetime.now(UTC).strftime("run_%Y%m%dT%H%M%SZ")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
            raise ValueError(
                "Run ID may contain only letters, digits, dot, underscore, and dash"
            )
        output_dir = output_root / run_id
        if output_dir.exists():
            raise ValueError(f"Output directory already exists: {output_dir}")
        if not modeling_view_path.is_file() or not cohort_path.is_file():
            raise ValueError("Pinned modeling view or cohort file is missing")

        modeling_view, modeling_raw = _read_json(
            modeling_view_path, field="Modeling view"
        )
        cohort, cohort_raw = _read_json(cohort_path, field="Snapshot cohort")
        if not isinstance(modeling_view, dict) or not isinstance(cohort, dict):
            raise ValueError("Modeling view and cohort must be JSON objects")
        input_hashes = {
            "modeling_view_sha256": _sha256_bytes(modeling_raw),
            "snapshot_cohort_sha256": _sha256_bytes(cohort_raw),
        }
        for name, expected in PINNED_HASHES.items():
            if name in input_hashes and input_hashes[name] != expected:
                raise ValueError(f"{name} does not match the pinned input")

        print("loading pinned candidate manifest and dataset", flush=True)
        candidate_manifest, candidate_dataset, candidate_hashes = _candidate_hashes(
            candidate_dir
        )
        print("candidate hashes verified", flush=True)
        input_hashes.update(candidate_hashes)
        candidate_manifest_inputs = candidate_manifest.get("input_paths") or {}
        candidate_manifest_input_hashes = candidate_manifest.get("input_sha256") or {}
        project_records_value = candidate_manifest_inputs.get("project_records")
        project_records_expected_sha = candidate_manifest_input_hashes.get(
            "project_records"
        )
        if not isinstance(project_records_value, str) or not isinstance(
            project_records_expected_sha, str
        ):
            raise ValueError("Candidate manifest does not pin project source records")
        project_records_path, project_records_rel = _relative_workspace_path(
            project_records_value, field="Project source records"
        )
        project_records, project_records_raw = _read_json(
            project_records_path, field="Project source records"
        )
        project_records_sha256 = _sha256_bytes(project_records_raw)
        if project_records_sha256 != project_records_expected_sha:
            raise ValueError(
                "Project source records SHA-256 differs from candidate manifest"
            )
        input_hashes["project_source_records_sha256"] = project_records_sha256
        print("project source-record hash verified", flush=True)

        view_rows = _records(modeling_view, field="Modeling view")
        candidate_rows = _records(candidate_dataset, field="Candidate dataset")
        view_by_id = {str(row.get("observation_id")): row for row in view_rows}
        candidate_by_id = {
            str(row.get("observation_id")): row for row in candidate_rows
        }
        if len(view_by_id) != len(view_rows) or len(candidate_by_id) != len(
            candidate_rows
        ):
            raise ValueError("Modeling view or candidate has duplicate observation IDs")
        if set(view_by_id) != set(candidate_by_id):
            raise ValueError("Modeling view and candidate observation IDs differ")

        partition_payload = cohort.get("partitions")
        if not isinstance(partition_payload, dict):
            raise ValueError("Cohort has no partitions")
        b_ids: set[str] = set()
        a_ids_by_partition: dict[str, set[str]] = {}
        b_ids_by_partition: dict[str, list[str]] = {}
        for partition in ("train", "validation", "test"):
            block = partition_payload.get(partition)
            if not isinstance(block, dict):
                raise ValueError(f"Cohort partition missing: {partition}")
            b_ids_part = block.get("b_ids")
            a_ids_part = block.get("a_ids")
            if not isinstance(b_ids_part, list) or not isinstance(a_ids_part, list):
                raise ValueError(f"Cohort A/B IDs missing: {partition}")
            if len(b_ids_part) != len(set(b_ids_part)) or len(a_ids_part) != len(
                set(a_ids_part)
            ):
                raise ValueError(f"Cohort contains duplicate IDs: {partition}")
            if not set(a_ids_part).issubset(set(b_ids_part)):
                raise ValueError(f"Cohort A is not a subset of B: {partition}")
            if b_ids & set(b_ids_part):
                raise ValueError("Cohort B partitions overlap")
            b_ids.update(b_ids_part)
            b_ids_by_partition[partition] = b_ids_part
            a_ids_by_partition[partition] = set(a_ids_part)
        if len(b_ids) != cohort.get("eligible_rows") or b_ids - set(view_by_id):
            raise ValueError("Cohort B IDs do not match eligible_rows or modeling view")

        print(f"verifying listing snapshots for {len(b_ids)} cohort IDs", flush=True)
        listing_refs, area_resolutions, listing_snapshot_counts = _listing_source_refs(
            candidate_by_id, b_ids
        )
        print("verifying project snapshots", flush=True)
        required_project_ids = {
            str(metadata.get("source_project_id"))
            for observation_id in b_ids
            for metadata in [candidate_by_id[observation_id].get("project_metadata")]
            if isinstance(metadata, dict) and metadata.get("source_project_id")
        }
        project_refs, project_snapshot_counts = _project_source_refs(
            project_records, required_project_ids
        )
        print("building F1 features by observation_id", flush=True)
        input_hashes["candidate_manifest_declared_project_source_records_sha256"] = (
            project_records_expected_sha
        )
        feature_view = build_feature_f1_view(
            modeling_view,
            cohort,
            candidate_dataset,
            input_hashes=input_hashes,
            listing_snapshot_refs=listing_refs,
            project_snapshot_refs=project_refs,
            area_basis_resolutions=area_resolutions,
        )
        assert_feature_view_safe(feature_view)
        print("feature view passed leak-safety checks", flush=True)
        feature_ids = [row["observation_id"] for row in feature_view["records"]]
        expected_order = [
            observation_id
            for partition in ("train", "validation", "test")
            for observation_id in b_ids_by_partition[partition]
        ]
        if feature_ids != expected_order or len(set(feature_ids)) != len(feature_ids):
            raise ValueError(
                "Feature view IDs or order differ from frozen cohort partitions"
            )
        for feature_row in feature_view["records"]:
            for name, feature in feature_row["features"].items():
                if not all(
                    key in feature
                    for key in ("source", "confidence", "resolution_status", "evidence")
                ):
                    raise ValueError(f"Feature provenance fields missing: {name}")
                if not isinstance(feature.get("evidence"), dict) or not feature[
                    "evidence"
                ].get("evidence_id"):
                    raise ValueError(f"Feature evidence ID missing: {name}")

        coverage = summarize_feature_coverage(feature_view)
        contract = _contract()
        if output_dir.exists():
            raise ValueError(f"Output directory already exists: {output_dir}")
        output_dir.mkdir(parents=True)
        feature_view_path = output_dir / "feature_view.json"
        coverage_path = output_dir / "coverage.json"
        contract_path = output_dir / "contract.json"
        conflicts_path = output_dir / "source_conflicts.json"
        _write_json(feature_view_path, feature_view)
        _write_json(coverage_path, coverage)
        _write_json(contract_path, contract)
        _write_json(
            conflicts_path,
            {
                "schema_version": "avm-feature-f1-source-conflicts-v1",
                "count": len(feature_view["source_conflicts"]),
                "records": feature_view["source_conflicts"],
            },
        )

        manifest = {
            "schema_version": "avm-feature-f1-run-manifest-v1",
            "run_id": run_id,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "input_paths": {
                "modeling_view": modeling_view_rel,
                "snapshot_cohort": cohort_rel,
                "candidate_dir": candidate_dir_rel,
                "candidate_manifest": (candidate_dir / "manifest.json")
                .relative_to(WORKSPACE_ROOT)
                .as_posix(),
                "candidate_dataset": (candidate_dir / "modeling_dataset.json")
                .relative_to(WORKSPACE_ROOT)
                .as_posix(),
                "project_source_records": project_records_rel,
            },
            "input_sha256": input_hashes,
            "code_artifacts": {
                "feature_module": {
                    "path": "src/avm/modeling/feature_f1.py",
                    "sha256": _sha256_file(
                        WORKSPACE_ROOT / "src/avm/modeling/feature_f1.py"
                    ),
                },
                "builder_cli": {
                    "path": "scripts/build_avm_feature_f1.py",
                    "sha256": _sha256_file(
                        WORKSPACE_ROOT / "scripts/build_avm_feature_f1.py"
                    ),
                },
                "dedicated_tests": {
                    "path": "tests/test_feature_f1.py",
                    "sha256": _sha256_file(WORKSPACE_ROOT / "tests/test_feature_f1.py"),
                },
            },
            "source_snapshot_integrity": {
                "listing": listing_snapshot_counts,
                "project": project_snapshot_counts,
                "listing_evidence_index_sha256": _sha256_bytes(
                    json.dumps(
                        [
                            [
                                observation_id,
                                ref.get("path"),
                                ref.get("sha256"),
                                ref.get("verified"),
                            ]
                            for observation_id, ref in sorted(listing_refs.items())
                        ],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ),
                "project_evidence_index_sha256": _sha256_bytes(
                    json.dumps(
                        [
                            [
                                source_id,
                                ref.get("path"),
                                ref.get("sha256"),
                                ref.get("verified"),
                            ]
                            for source_id, ref in sorted(project_refs.items())
                        ],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ),
            },
            "population": {
                "modeling_view_rows": len(view_rows),
                "candidate_rows": len(candidate_rows),
                "cohort_b_rows": len(b_ids),
                "cohort_a_rows": sum(len(ids) for ids in a_ids_by_partition.values()),
                "partitions": {
                    name: {
                        "b_rows": len(b_ids_by_partition[name]),
                        "a_rows": len(a_ids_by_partition[name]),
                    }
                    for name in ("train", "validation", "test")
                },
                "observation_ids_unique": True,
                "feature_ids_equal_cohort_b": True,
                "partitions_preserved": True,
                "city_district_preserved_from_modeling_view": True,
            },
            "coverage_summary": coverage["features"],
            "source_conflict_count": len(feature_view["source_conflicts"]),
            "outputs": {},
            "training_performed": False,
            "candidate_modified": False,
            "source_text_or_url_written": False,
        }
        output_items = {
            "feature_view": feature_view_path,
            "coverage": coverage_path,
            "contract": contract_path,
            "source_conflicts": conflicts_path,
        }
        manifest["outputs"] = {
            name: {
                "path": path.relative_to(WORKSPACE_ROOT).as_posix(),
                "sha256": _sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for name, path in output_items.items()
        }
        manifest_path = output_dir / "manifest.json"
        _write_json(manifest_path, manifest)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(f"feature_view={feature_view_path.relative_to(WORKSPACE_ROOT).as_posix()}")
    print(f"feature_view_sha256={_sha256_file(feature_view_path)}")
    print(f"coverage={coverage_path.relative_to(WORKSPACE_ROOT).as_posix()}")
    print(f"coverage_sha256={_sha256_file(coverage_path)}")
    print(f"contract={contract_path.relative_to(WORKSPACE_ROOT).as_posix()}")
    print(f"contract_sha256={_sha256_file(contract_path)}")
    print(f"source_conflicts={len(feature_view['source_conflicts'])}")
    print(f"manifest={manifest_path.relative_to(WORKSPACE_ROOT).as_posix()}")
    print(f"manifest_sha256={_sha256_file(manifest_path)}")
    print(
        f"rows={len(feature_ids)} cohort_b={len(b_ids)} "
        f"unique_ids={len(set(feature_ids))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
