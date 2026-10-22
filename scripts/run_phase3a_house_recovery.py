"""Versioned, no-fit recovery audit and train-only replay for house Phase 3A."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.diagnostics.strict_json import strict_json_load  # noqa: E402
from avm.experiments import phase3a_single_field as runner  # noqa: E402
from avm.experiments.phase3a_field_variant import HOUSE_ORIENTATION  # noqa: E402

RECOVERY_REL = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/recovery/house_recovery_v5"
)
PLAN_REL = RECOVERY_REL / "analysis/frozen_recovery_plan.json"
PROTOCOL_REL = Path("configs/protocols/phase3a_house_recovery_v5.toml")
PREFLIGHT_REL = RECOVERY_REL / "preflight_attempt_001"
CANDIDATE_REL = RECOVERY_REL / "candidate_attempt_001"
SNAPSHOT_REL = RECOVERY_REL / "source_snapshot_v6"
OLD_REL = Path("reports/avm/phase3a_field_recovery/run_20261012/house_orientation")
OLD_CANDIDATE_REL = OLD_REL / "candidate_attempt_001"
OLD_PREFLIGHT_REL = OLD_REL / "preflight_attempt_004"
OLD_PINS = {
    (
        "reports/avm/phase3a_field_recovery/run_20261012/"
        "hard_blocker/hard_blocker_record.json"
    ): "58b70001e54a8afffe9dd02d9cab104a852d20de6a60313004b8244340158b10",
    "docs/research/autonomous_research_hard_blocker_vi.md": (
        "f4ddf6aeb23a901ce3df5806e9f142c3fbc5430a1cdffaf27571517f9e0a049a"
    ),
    (
        "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "source_snapshot_current_v1/snapshot_manifest.json"
    ): "1358c86afdbc65ed4aadeba35e623f0909e9d8dbccb4a85a9993be23308ad7bc",
    (
        "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "house_recovery_v1/attempt_001/recovery_prefit_evidence.json"
    ): "67243230e8779b5807d8060e816e419a920bd1d5d739bf31c8e20f02038f9dd0",
    (
        "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "house_recovery_v2/attempt_001/recovery_prefit_evidence.json"
    ): "3ff676c02165fbb0a92c1f725abbf0ba92b1cb757fa9669731f9f5452a4877c0",
    (
        "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "house_recovery_v3/attempt_001/recovery_prefit_evidence.json"
    ): "e59914bc857d3c0fb3d7b205d14fadf9095c30364ead3e0bffe58a506cc05831",
    (
        "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
        "house_recovery_v4/attempt_001/recovery_prefit_evidence.json"
    ): "2c82c5b952d1c612651b9de917eeac28a01cda7cbdbdeae15ac3fabc35946f54",
    (
        OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    ).as_posix(): "21ae1349afea5bbe0b6cdb70ecbfb8ca3ad216a2a3f665608c2e0fecc39042d2",
    (
        OLD_CANDIDATE_REL / "candidate_fold_audit.json"
    ).as_posix(): "9b8d7cda047ed4214434576b35e04891998b9e8803d46bde0d089826a0b9536a",
    (
        OLD_CANDIDATE_REL / "candidate_fold_states.joblib"
    ).as_posix(): "14c89c75294e3d3d85b028b9cf11f67511b61a7f534adc157c9e55288d75f52c",
    (
        OLD_CANDIDATE_REL / "candidate_run_manifest.json"
    ).as_posix(): "ad50bafdcb5f891a88b03a533df0eb1f22848d9ecadae36be583498f5a1901ee",
    (
        OLD_PREFLIGHT_REL / "prefit_contract.json"
    ).as_posix(): "449100004a754f5c6d09a77b427c3f4773b3b217159305aeb6058ceacd1bf444",
    (
        OLD_PREFLIGHT_REL / "preflight_evidence.json"
    ).as_posix(): "4052d5d65e145c970d86ee131ed54ce6e4ed76d9b2aaf51158cb6ce2653f2079",
}
HISTORICAL_EXECUTED_PINS = {
    "src/avm/experiments/phase3a_single_field.py": (
        "3e778346fe22b3cd267b7562856049e61275e21001e0cb59297fc2deaf5efef5"
    ),
    "src/avm/experiments/phase3a_field_variant.py": (
        "ee7bbdbcd964bf14795c86aebc8b43c54c803b32729be7be43f9c8221aeab2c5"
    ),
    "scripts/run_phase3a_field_recovery.py": (
        "b659cf107588c694952b598630d2a0bede5e55f36f468a173dad4347702ce26a"
    ),
    "tests/test_phase3a_field_variant.py": (
        "caf9f3ea31a9f4fa687cffc5c3c576bff283e94f6bcdb5fcce606e532a861e0e"
    ),
}
SNAPSHOT_CODE_PATHS = tuple(runner.RUNTIME_CODE_PATHS) + (
    "scripts/run_phase3a_house_recovery.py",
)
TEST_PATH = "tests/test_phase3a_house_recovery.py"
EXPERIMENT = runner.SingleFieldExperiment(
    experiment_id="phase3a_house_source_recovery_v5",
    variant=HOUSE_ORIENTATION,
    run_rel=RECOVERY_REL,
    plan_rel=PLAN_REL,
    protocol_rel=PROTOCOL_REL,
    preflight_rel=PREFLIGHT_REL,
    candidate_rel=CANDIDATE_REL,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(data, encoding="utf-8")


def _semantic_plan(payload: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(payload))
    result.pop("experiment", None)
    result.pop("recovery_lineage", None)
    return result


def _semantic_protocol(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    result.pop("experiment_id", None)
    return result


def prepare_plan_protocol(root: Path = ROOT) -> None:
    plan_path = root / PLAN_REL
    protocol_path = root / PROTOCOL_REL
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    original_plan_path = root / runner.HOUSE_EXPERIMENT.plan_rel
    original_protocol_path = root / runner.HOUSE_EXPERIMENT.protocol_rel
    original_plan = strict_json_load(original_plan_path)
    original_protocol = __import__("tomllib").loads(
        original_protocol_path.read_text(encoding="utf-8")
    )
    if not plan_path.exists():
        recovery_plan = json.loads(json.dumps(original_plan))
        recovery_plan["experiment"] = (
            "Protocol recovery replay of listing_house_orientation; source bytes "
            "from the prior execution were not recovered."
        )
        recovery_plan["recovery_lineage"] = {
            "kind": "new_recovery_run_not_historical_source_reconstruction",
            "prior_run_manifest_path": (
                OLD_CANDIDATE_REL / "candidate_run_manifest.json"
            ).as_posix(),
            "prior_run_manifest_sha256": OLD_PINS[
                (OLD_CANDIDATE_REL / "candidate_run_manifest.json").as_posix()
            ],
            "current_source_snapshot_path": (
                SNAPSHOT_REL / "snapshot_manifest.json"
            ).as_posix(),
            "supersedes_recovery_attempt_evidence_path": (
                "reports/avm/phase3a_field_recovery/run_20261012/"
                "recovery/house_recovery_v3/attempt_001/recovery_prefit_evidence.json"
            ),
            "supersedes_recovery_attempt_evidence_sha256": OLD_PINS[
                "reports/avm/phase3a_field_recovery/run_20261012/"
                "recovery/house_recovery_v3/attempt_001/recovery_prefit_evidence.json"
            ],
            "additional_preserved_failed_attempts": [
                {
                    "path": (
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v1/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ),
                    "sha256": OLD_PINS[
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v1/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ],
                },
                {
                    "path": (
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v2/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ),
                    "sha256": OLD_PINS[
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v2/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ],
                },
                {
                    "path": (
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v3/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ),
                    "sha256": OLD_PINS[
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v3/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ],
                },
                {
                    "path": (
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v4/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ),
                    "sha256": OLD_PINS[
                        "reports/avm/phase3a_field_recovery/run_20261012/"
                        "recovery/house_recovery_v4/attempt_001/"
                        "recovery_prefit_evidence.json"
                    ],
                    "classification": "schema_assumption_error_fit_count_zero",
                },
            ],
        }
        _write_json(plan_path, recovery_plan)
    if not protocol_path.exists():
        recovery_protocol = dict(original_protocol)
        recovery_protocol["experiment_id"] = EXPERIMENT.experiment_id
        lines = [
            f'schema_version = "{recovery_protocol["schema_version"]}"',
            f'experiment_id = "{recovery_protocol["experiment_id"]}"',
            f'status = "{recovery_protocol["status"]}"',
            "",
        ]
        for section in ("anchor", "feature", "scope", "analysis"):
            lines.append(f"[{section}]")
            for key, value in recovery_protocol[section].items():
                lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
            lines.append("")
        protocol_path.write_text("\n".join(lines), encoding="utf-8")
    recovery_plan = strict_json_load(plan_path)
    recovery_protocol = __import__("tomllib").loads(
        protocol_path.read_text(encoding="utf-8")
    )
    if _semantic_plan(recovery_plan) != _semantic_plan(original_plan):
        raise ValueError("recovery_plan_semantics_differ_from_sealed_house_plan")
    if _semantic_protocol(recovery_protocol) != _semantic_protocol(original_protocol):
        raise ValueError(
            "recovery_protocol_semantics_differ_from_sealed_house_protocol"
        )
    runner.validate_plan_protocol(recovery_plan, recovery_protocol, EXPERIMENT)


def create_source_snapshot(root: Path = ROOT) -> dict[str, Any]:
    if (root / SNAPSHOT_REL).exists():
        raise FileExistsError(
            f"immutable_recovery_snapshot_already_exists:{SNAPSHOT_REL}"
        )
    paths = tuple(dict.fromkeys((*SNAPSHOT_CODE_PATHS, TEST_PATH)))
    entries: list[dict[str, Any]] = []
    for relative in paths:
        source = root / Path(relative)
        if not source.is_file():
            raise FileNotFoundError(f"recovery_snapshot_source_missing:{relative}")
        digest = sha256_file(source)
        destination = root / SNAPSHOT_REL / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256_file(destination) != digest:
            raise ValueError(f"recovery_snapshot_copy_hash_mismatch:{relative}")
        entries.append(
            {
                "source_path": relative,
                "snapshot_path": (SNAPSHOT_REL / Path(relative)).as_posix(),
                "sha256": digest,
                "snapshot_sha256": sha256_file(destination),
                "size_bytes": source.stat().st_size,
            }
        )
    revision = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    manifest = {
        "schema_version": "avm.phase3a.house-recovery-source-snapshot.v1",
        "status": "CURRENT_SOURCE_SNAPSHOT_NOT_HISTORICAL_SOURCE_RECOVERY",
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "source_revision": revision,
        "working_tree_dirty": True,
        "runtime_code_paths": list(SNAPSHOT_CODE_PATHS),
        "test_paths": [TEST_PATH],
        "file_count": len(entries),
        "files": entries,
        "historical_executed_code_pins": HISTORICAL_EXECUTED_PINS,
        "warning": (
            "This snapshot records the exact source bytes used for this recovery "
            "protocol. It does not claim to reconstruct bytes used by the earlier run."
        ),
    }
    manifest_path = root / SNAPSHOT_REL / "snapshot_manifest.json"
    _write_json(manifest_path, manifest)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest


def _verify_snapshot(root: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    manifest_path = root / SNAPSHOT_REL / "snapshot_manifest.json"
    manifest = strict_json_load(manifest_path)
    actual_manifest_sha = sha256_file(manifest_path)
    if expected_sha256 is not None and actual_manifest_sha != expected_sha256:
        raise ValueError("recovery_source_snapshot_manifest_changed")
    if (
        manifest.get("status")
        != "CURRENT_SOURCE_SNAPSHOT_NOT_HISTORICAL_SOURCE_RECOVERY"
    ):
        raise ValueError("recovery_source_snapshot_status_invalid")
    for item in manifest["files"]:
        source = root / Path(item["source_path"])
        snapshot = root / Path(item["snapshot_path"])
        if sha256_file(source) != item["sha256"]:
            raise ValueError(
                f"recovery_source_changed_after_snapshot:{item['source_path']}"
            )
        if (
            sha256_file(snapshot) != item["snapshot_sha256"]
            or item["sha256"] != item["snapshot_sha256"]
        ):
            raise ValueError(f"recovery_source_snapshot_mismatch:{item['source_path']}")
    return {**manifest, "manifest_sha256": actual_manifest_sha}


def _verify_old_pins(root: Path) -> dict[str, str]:
    actual = {path: sha256_file(root / Path(path)) for path in OLD_PINS}
    if actual != OLD_PINS:
        raise ValueError("historical_house_comparison_artifact_pin_mismatch")
    return actual


def compare_oof_predictions(
    old_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    *,
    expected_rows: int = 4072,
) -> dict[str, Any]:
    old_by_id = {str(row["observation_id"]): row for row in old_rows}
    new_by_id = {str(row["observation_id"]): row for row in new_rows}
    if len(old_by_id) != len(old_rows) or len(new_by_id) != len(new_rows):
        return {"status": "BLOCKED", "reason": "duplicate_observation_id"}
    if set(new_by_id) != set(old_by_id) or len(new_by_id) != expected_rows:
        return {"status": "BLOCKED", "reason": "oof_id_set_mismatch"}
    mismatches = []
    max_abs_delta = 0.0
    for obs_id in sorted(old_by_id):
        old, new = old_by_id[obs_id], new_by_id[obs_id]
        for field in ("property_cluster_id", "fold", "target_vnd"):
            if old.get(field) != new.get(field):
                mismatches.append({"observation_id": obs_id, "field": field})
        delta = abs(float(old["prediction_vnd"]) - float(new["prediction_vnd"]))
        max_abs_delta = max(max_abs_delta, delta)
        if float(old["prediction_vnd"]) != float(new["prediction_vnd"]):
            mismatches.append(
                {
                    "observation_id": obs_id,
                    "field": "prediction_vnd",
                    "abs_delta": delta,
                }
            )
    return {
        "status": "PASS" if not mismatches else "BLOCKED",
        "exact_prediction_equality": not mismatches,
        "mismatch_count": len(mismatches),
        "first_mismatches": mismatches[:20],
        "max_abs_prediction_delta_vnd": max_abs_delta,
    }


def normalized_house_report_value(value: Any) -> str:
    """Mirror the OOF report renderer without changing raw matrix inputs."""
    return "UNKNOWN" if value is None or value == "" else str(value)


def compare_projection_digest_aliases(
    historical_fold: dict[str, Any], current_fold: dict[str, Any]
) -> dict[str, Any]:
    aliases = {
        "fit_non_house_raw_projection_sha256": (
            "fit_non_candidate_raw_projection_sha256"
        ),
        "query_non_house_raw_projection_sha256": (
            "query_non_candidate_raw_projection_sha256"
        ),
    }
    checks: dict[str, Any] = {}
    for historical_key, current_key in aliases.items():
        old_digest = historical_fold.get(historical_key)
        current_digest = current_fold.get(current_key)
        checks[historical_key] = {
            "historical_key": historical_key,
            "current_key": current_key,
            "algorithm": (
                "historical_matrix_hash(np.asarray(matrix, dtype=object)[:, "
                "logical_columns_except_candidate])"
            ),
            "historical_sha256": old_digest,
            "current_sha256": current_digest,
            "exact_digest_match": old_digest == current_digest,
        }
    return checks


def _check_preflight_against_historical(
    root: Path,
    preflight: dict[str, Any],
    *,
    snapshot_manifest_sha256: str,
    current_contract_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _verify_old_pins(root)
    old_manifest = strict_json_load(
        root / OLD_CANDIDATE_REL / "candidate_run_manifest.json"
    )
    old_contract = strict_json_load(root / OLD_PREFLIGHT_REL / "prefit_contract.json")
    old_evidence = strict_json_load(
        root / OLD_PREFLIGHT_REL / "preflight_evidence.json"
    )
    current_contract = current_contract_payload or strict_json_load(
        root / PREFLIGHT_REL / "prefit_contract.json"
    )
    old_audit = strict_json_load(root / OLD_CANDIDATE_REL / "candidate_fold_audit.json")
    old_oof = runner._jsonl(
        root / OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    )
    old_by_id = {str(row["observation_id"]): row for row in old_oof}
    control_rows = runner._jsonl(root / runner.PHASE2B_REL / "oof_predictions.jsonl")
    control_by_id = {str(row["observation_id"]): row for row in control_rows}

    if old_manifest.get("fit_count") != 5 or old_manifest.get("train_rows") != 4072:
        raise ValueError("historical_house_run_scope_invalid")
    if old_manifest.get("test_targets_opened") or old_manifest.get(
        "validation_targets_opened"
    ):
        raise ValueError("historical_house_run_opened_heldout_targets")
    if old_evidence.get("fit_count") != 0 or old_evidence.get("status") != "PASS":
        raise ValueError("historical_house_preflight_not_passed_fit_free")
    if preflight.get("fit_count") != 0 or preflight.get("status") != "PASS":
        raise ValueError("recovery_prefight_not_passed_fit_free")
    if old_contract["feature"] != current_contract["feature"]:
        raise ValueError("recovery_feature_contract_differs_from_historical_house")
    if old_contract["model_scope"] != current_contract["model_scope"]:
        raise ValueError("recovery_model_scope_differs_from_historical_house")
    if (
        len(old_by_id) != 4072
        or runner.canonical_ids_sha256(set(old_by_id)) != runner.TRAIN_IDS_SHA256
    ):
        raise ValueError("historical_house_oof_coverage_invalid")
    if set(old_by_id) != set(control_by_id):
        raise ValueError("historical_house_and_control_oof_id_set_mismatch")

    candidate_cache = runner._jsonl(root / preflight["candidate_train_covariates_path"])
    candidate_cache_by_id = {str(row["observation_id"]): row for row in candidate_cache}
    if set(candidate_cache_by_id) != set(old_by_id):
        raise ValueError("recovery_and_historical_house_candidate_id_set_mismatch")
    row_mismatches: dict[str, int] = {}
    row_mismatch_examples: dict[str, tuple[Any, ...]] = {}
    null_to_unknown_count = 0
    row_fields = (
        "property_cluster_id",
        "city",
        "district",
        "project_id",
        "area_m2",
        "bedrooms",
    )
    for obs_id, old_row in old_by_id.items():
        control = control_by_id[obs_id]
        current = candidate_cache_by_id[obs_id]
        checks = {
            "fold": (old_row.get("fold"), control.get("fold")),
            "property_cluster_id_control": (
                old_row.get("property_cluster_id"),
                control.get("property_cluster_id"),
            ),
            "target_vnd": (
                old_row.get("target_vnd"),
                control.get("target_vnd"),
            ),
            "house_report_value": (
                old_row.get("listing_house_orientation"),
                normalized_house_report_value(current.get("listing_house_orientation")),
            ),
        }
        checks.update(
            {field: (old_row.get(field), current.get(field)) for field in row_fields}
        )
        for field, (historical_value, current_value) in checks.items():
            if historical_value != current_value:
                row_mismatches[field] = row_mismatches.get(field, 0) + 1
                row_mismatch_examples.setdefault(
                    field, (obs_id, historical_value, current_value)
                )
        if (
            current.get("listing_house_orientation") is None
            and old_row.get("listing_house_orientation") == "UNKNOWN"
        ):
            null_to_unknown_count += 1
        for key in (
            "reference_ppsqm",
            "R_vnd",
            "fallback_level",
            "support_cluster_count",
            "allowed_donor_cluster_count",
            "reference_donor_cluster_ids_sha256",
            "query_cluster_excluded",
            "donor_overlap_count",
        ):
            if old_row.get(key) != control.get(key):
                row_mismatches[key] = row_mismatches.get(key, 0) + 1
                row_mismatch_examples.setdefault(
                    key, (obs_id, old_row.get(key), control.get(key))
                )
        if old_row.get("reference_support_cluster_count") != control.get(
            "support_cluster_count"
        ):
            key = "reference_support_cluster_count"
            row_mismatches[key] = row_mismatches.get(key, 0) + 1
            row_mismatch_examples.setdefault(
                key,
                (
                    obs_id,
                    old_row.get("reference_support_cluster_count"),
                    control.get("support_cluster_count"),
                ),
            )
    row_equivalence = {
        "rows_compared": len(old_by_id),
        "ids_equal": True,
        "mismatch_counts": row_mismatches,
        "first_mismatch_by_field": row_mismatch_examples,
        "raw_null_rendered_as_unknown_rows": null_to_unknown_count,
        "normalization": (
            "historical OOF report uses str(value or 'UNKNOWN'); comparison mirrors "
            "that output rendering only. The target-free cache and model matrices "
            "retain their original raw None values."
        ),
    }
    if row_mismatches:
        raise ValueError(
            "historical_house_row_equivalence_failed:"
            + json.dumps(row_equivalence, ensure_ascii=False, sort_keys=True)
        )

    old_folds = {int(row["fold"]): row for row in old_audit["folds"]}
    new_folds = {int(row["fold"]): row for row in preflight["folds"]}
    if set(old_folds) != set(range(5)) or set(new_folds) != set(range(5)):
        raise ValueError("recovery_or_historical_fold_coverage_invalid")
    historical_fold_checks: list[dict[str, Any]] = []
    for fold in range(5):
        old, new = old_folds[fold], new_folds[fold]
        comparable_fields = (
            "fit_observations",
            "query_observations",
            "fit_ids_sha256",
            "query_ids_sha256",
            "fit_cluster_ids_sha256",
            "query_cluster_ids_sha256",
            "fit_query_cluster_overlap_count",
            "logical_field_index",
            "candidate_fit_raw_matrix_sha256",
            "candidate_query_raw_matrix_sha256",
            "encoded_feature_names_sha256",
            "encoded_width",
            "candidate_fit_encoded_matrix_sha256",
            "candidate_query_encoded_matrix_sha256",
            "reference_donor_pool_cluster_ids_sha256",
            "reference_donor_pool_cluster_count",
            "candidate_fit_encoded_matrix_sha256",
            "candidate_query_encoded_matrix_sha256",
        )
        aliases = {
            "candidate_fit_raw_matrix_sha256": "candidate_fit_raw_matrix_sha256",
            "candidate_query_raw_matrix_sha256": "candidate_query_raw_matrix_sha256",
            "encoded_feature_names_sha256": "candidate_encoded_names_sha256",
            "encoded_width": "candidate_encoded_width",
        }
        mismatches = []
        for field in comparable_fields:
            new_key = aliases.get(field, field)
            if old.get(field) != new.get(new_key):
                mismatches.append(field)
        projection_checks = compare_projection_digest_aliases(old, new)
        for key, check in projection_checks.items():
            if not check["exact_digest_match"]:
                mismatches.append(key)
        if old.get("candidate_fit_listing_house_orientation_counts") != new.get(
            "candidate_fit_listing_house_orientation_counts"
        ):
            mismatches.append("candidate_fit_listing_house_orientation_counts")
        if old.get("candidate_query_listing_house_orientation_counts") != new.get(
            "candidate_query_listing_house_orientation_counts"
        ):
            mismatches.append("candidate_query_listing_house_orientation_counts")
        if new.get("control_replay_max_abs_error") != 0.0:
            mismatches.append("control_replay_max_abs_error")
        if mismatches:
            raise ValueError(
                f"historical_house_prefit_semantic_mismatch:fold={fold}:{','.join(mismatches)}"
            )
        historical_fold_checks.append(
            {
                "fold": fold,
                "matched_fields": list(comparable_fields),
                "projection_digest_alias_checks": projection_checks,
                "status": "PASS",
            }
        )

    for row in old_oof:
        obs_id = str(row["observation_id"])
        if str(row.get("target_vnd")) == "None" or not row.get("property_cluster_id"):
            raise ValueError(f"historical_house_oof_identity_invalid:{obs_id}")
        if (
            row.get("query_cluster_excluded") is not True
            or int(row.get("donor_overlap_count", -1)) != 0
        ):
            raise ValueError(f"historical_house_donor_scope_invalid:{obs_id}")

    return {
        "status": "PASS",
        "historical_manifest_sha256": OLD_PINS[
            (OLD_CANDIDATE_REL / "candidate_run_manifest.json").as_posix()
        ],
        "historical_oof_sha256": OLD_PINS[
            (OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl").as_posix()
        ],
        "historical_fold_audit_sha256": OLD_PINS[
            (OLD_CANDIDATE_REL / "candidate_fold_audit.json").as_posix()
        ],
        "historical_prefit_contract_sha256": OLD_PINS[
            (OLD_PREFLIGHT_REL / "prefit_contract.json").as_posix()
        ],
        "historical_prefit_evidence_sha256": OLD_PINS[
            (OLD_PREFLIGHT_REL / "preflight_evidence.json").as_posix()
        ],
        "hard_blocker_report_sha256": OLD_PINS[
            "docs/research/autonomous_research_hard_blocker_vi.md"
        ],
        "hard_blocker_record_sha256": OLD_PINS[
            "reports/avm/phase3a_field_recovery/run_20261012/hard_blocker/hard_blocker_record.json"
        ],
        "pre_recovery_source_snapshot_v1_sha256": OLD_PINS[
            "reports/avm/phase3a_field_recovery/run_20261012/recovery/source_snapshot_current_v1/snapshot_manifest.json"
        ],
        "current_snapshot_manifest_sha256": snapshot_manifest_sha256,
        "historical_fit_count": old_manifest["fit_count"],
        "recovery_fit_count": 0,
        "historical_oof_rows": len(old_by_id),
        "fold_checks": historical_fold_checks,
        "historical_oof_id_set_sha256": old_manifest["train_observation_ids_sha256"],
        "historical_and_control_oof_identity_target_reference_match": True,
        "candidate_row_feature_values_match_by_id": True,
        "row_equivalence": row_equivalence,
        "historical_executed_code_pins": HISTORICAL_EXECUTED_PINS,
        "source_reconstruction_claim": False,
    }


V3_PREFLIGHT_REL = Path(
    "reports/avm/phase3a_field_recovery/run_20261012/recovery/"
    "house_recovery_v3/preflight_attempt_001"
)


def _reuse_verified_v3_prefit(
    root: Path, *, plan_sha256: str, protocol_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Revalidate and version the pinned v3 packet without rescanning sources."""
    v3_evidence_path = root / V3_PREFLIGHT_REL / "preflight_evidence.json"
    v3_contract_path = root / V3_PREFLIGHT_REL / "prefit_contract.json"
    v3_cache_path = root / V3_PREFLIGHT_REL / "candidate_train_covariates.jsonl"
    evidence = strict_json_load(v3_evidence_path)
    contract = strict_json_load(v3_contract_path)
    if evidence.get("status") != "PASS" or evidence.get("fit_count") != 0:
        raise ValueError("v3_prefit_packet_not_passed_fit_free")
    if evidence.get("prefit_contract_sha256") != sha256_file(v3_contract_path):
        raise ValueError("v3_prefit_contract_hash_mismatch")
    if evidence.get("candidate_train_covariates_path") != (
        v3_cache_path.relative_to(root).as_posix()
    ):
        raise ValueError("v3_prefit_cache_path_mismatch")
    if evidence.get("candidate_train_covariates_sha256") != sha256_file(v3_cache_path):
        raise ValueError("v3_prefit_cache_hash_mismatch")
    if evidence.get("candidate_train_covariates_rows") != 4072:
        raise ValueError("v3_prefit_cache_row_count_mismatch")
    if evidence.get("candidate_train_targets_in_cache") is not False:
        raise ValueError("v3_prefit_cache_target_gate_failed")
    if contract.get("complete_input_pins") != evidence.get("complete_input_pins"):
        raise ValueError("v3_complete_input_pin_mismatch")
    runner._verify_input_pins(root, evidence["complete_input_pins"])
    if runner._check_pins(root) != contract.get("pins"):
        raise ValueError("v3_runtime_core_pin_mismatch")
    if evidence.get("runtime_environment") != runner._runtime_environment(root):
        raise ValueError("v3_runtime_environment_changed")
    if set(evidence.get("code_pins", {})) != set(runner.RUNTIME_CODE_PATHS):
        raise ValueError("v3_runtime_code_pin_set_mismatch")
    for relative, expected in evidence["code_pins"].items():
        if sha256_file(root / Path(relative)) != expected:
            raise ValueError(f"v3_runtime_code_changed:{relative}")
    if sha256_file(root / Path(contract["plan_path"])) != contract["plan_sha256"]:
        raise ValueError("v3_plan_pin_mismatch")
    if (
        sha256_file(root / Path(contract["protocol_path"]))
        != contract["protocol_sha256"]
    ):
        raise ValueError("v3_protocol_pin_mismatch")
    cache_rows = runner._jsonl(v3_cache_path)
    cache_ids = {str(row["observation_id"]) for row in cache_rows}
    if len(cache_rows) != 4072 or len(cache_ids) != 4072:
        raise ValueError("v3_prefit_cache_ids_invalid")
    if runner.canonical_ids_sha256(cache_ids) != runner.TRAIN_IDS_SHA256:
        raise ValueError("v3_prefit_cache_train_id_digest_mismatch")
    if any(
        "asking_price_vnd" in row or row.get("partition") != "train"
        for row in cache_rows
    ):
        raise ValueError("v3_prefit_cache_contains_target_or_nontrain_row")

    v4_contract = json.loads(json.dumps(contract))
    v4_contract["experiment_id"] = EXPERIMENT.experiment_id
    v4_contract["plan_path"] = PLAN_REL.as_posix()
    v4_contract["plan_sha256"] = plan_sha256
    v4_contract["protocol_path"] = PROTOCOL_REL.as_posix()
    v4_contract["protocol_sha256"] = protocol_sha256
    v4_contract["complete_input_pins"][PLAN_REL.as_posix()] = plan_sha256
    v4_contract["complete_input_pins"][PROTOCOL_REL.as_posix()] = protocol_sha256

    v4_evidence = json.loads(json.dumps(evidence))
    v4_evidence["experiment_id"] = EXPERIMENT.experiment_id
    v4_evidence["prefit_contract_path"] = (
        PREFLIGHT_REL / "prefit_contract.json"
    ).as_posix()
    v4_evidence["prefit_contract_sha256"] = ""
    v4_evidence["complete_input_pins"] = v4_contract["complete_input_pins"]
    v4_evidence["reused_prefit_packet"] = {
        "evidence_path": v3_evidence_path.relative_to(root).as_posix(),
        "evidence_sha256": sha256_file(v3_evidence_path),
        "contract_path": v3_contract_path.relative_to(root).as_posix(),
        "contract_sha256": sha256_file(v3_contract_path),
        "cache_path": v3_cache_path.relative_to(root).as_posix(),
        "cache_sha256": sha256_file(v3_cache_path),
        "source_rescan_performed": False,
        "all_v3_input_runtime_and_code_pins_reverified": True,
    }
    v4_evidence["plan_path"] = PLAN_REL.as_posix()
    v4_evidence["plan_sha256"] = plan_sha256
    v4_evidence["protocol_path"] = PROTOCOL_REL.as_posix()
    v4_evidence["protocol_sha256"] = protocol_sha256
    return v4_contract, v4_evidence


def validate_v3_packet_without_rescan(root: Path = ROOT) -> dict[str, Any]:
    """Run the complete preflight equivalence validator against v3's frozen packet."""
    prepare_plan_protocol(root)
    contract, evidence = _reuse_verified_v3_prefit(
        root,
        plan_sha256=sha256_file(root / PLAN_REL),
        protocol_sha256=sha256_file(root / PROTOCOL_REL),
    )
    historical = _check_preflight_against_historical(
        root,
        evidence,
        snapshot_manifest_sha256="deferred_until_final_code_snapshot",
        current_contract_payload=contract,
    )
    return {
        "status": "PASS",
        "fit_count": 0,
        "source_rescan_performed": False,
        "input_runtime_and_code_pins_reverified": True,
        "snapshot_validation": "deferred_until_final_code_snapshot",
        "historical_comparison": historical,
    }


def preflight_recovery(root: Path = ROOT) -> dict[str, Any]:
    prepare_plan_protocol(root)
    snapshot = create_source_snapshot(root)
    snapshot_sha = snapshot["manifest_sha256"]
    attempt_dir = root / RECOVERY_REL / "attempt_001"
    if attempt_dir.exists():
        raise FileExistsError(f"recovery_attempt_already_exists:{attempt_dir}")
    try:
        plan_sha256 = sha256_file(root / PLAN_REL)
        protocol_sha256 = sha256_file(root / PROTOCOL_REL)
        v4_contract, prefit = _reuse_verified_v3_prefit(
            root, plan_sha256=plan_sha256, protocol_sha256=protocol_sha256
        )
        PREFLIGHT_REL.mkdir(parents=True, exist_ok=False)
        contract_path = root / PREFLIGHT_REL / "prefit_contract.json"
        evidence_path = root / PREFLIGHT_REL / "preflight_evidence.json"
        _write_json(contract_path, v4_contract)
        prefit["prefit_contract_sha256"] = sha256_file(contract_path)
        _write_json(evidence_path, prefit)
        prefit["evidence_sha256"] = sha256_file(evidence_path)
        # Keep the in-memory payload identical to the persisted, hash-pinned file.
        prefit = strict_json_load(evidence_path)
        recovery_check = _check_preflight_against_historical(
            root, prefit, snapshot_manifest_sha256=snapshot_sha
        )
        result = {
            "schema_version": "avm.phase3a-house-recovery-prefit.v1",
            "status": "PASS",
            "fit_count": 0,
            "experiment_id": EXPERIMENT.experiment_id,
            "source_snapshot_path": (
                SNAPSHOT_REL / "snapshot_manifest.json"
            ).as_posix(),
            "source_snapshot_sha256": snapshot_sha,
            "plan_path": PLAN_REL.as_posix(),
            "plan_sha256": sha256_file(root / PLAN_REL),
            "protocol_path": PROTOCOL_REL.as_posix(),
            "protocol_sha256": sha256_file(root / PROTOCOL_REL),
            "runner_prefit_evidence_path": (
                PREFLIGHT_REL / "preflight_evidence.json"
            ).as_posix(),
            "runner_prefit_evidence_sha256": sha256_file(
                root / PREFLIGHT_REL / "preflight_evidence.json"
            ),
            "runner_prefit_contract_path": (
                PREFLIGHT_REL / "prefit_contract.json"
            ).as_posix(),
            "runner_prefit_contract_sha256": sha256_file(
                root / PREFLIGHT_REL / "prefit_contract.json"
            ),
            "historical_comparison": recovery_check,
            "test_targets_opened": False,
            "validation_targets_opened": False,
            "query_source_opened": False,
            "v3_packet_reused_without_source_rescan": True,
            "projection_digest_alias_resolution": (
                "old/current key names differ; exact five-fold fit/query digest values "
                "and projection algorithms match"
            ),
        }
    except Exception as exc:
        result = {
            "schema_version": "avm.phase3a-house-recovery-prefit.v1",
            "status": "BLOCKED",
            "fit_count": 0,
            "experiment_id": EXPERIMENT.experiment_id,
            "source_snapshot_path": (
                SNAPSHOT_REL / "snapshot_manifest.json"
            ).as_posix(),
            "source_snapshot_sha256": snapshot_sha,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "test_targets_opened": False,
            "validation_targets_opened": False,
            "query_source_opened": False,
        }
        attempt_dir.mkdir(parents=True, exist_ok=True)
        _write_json(attempt_dir / "recovery_prefit_evidence.json", result)
        raise
    attempt_dir.mkdir(parents=True, exist_ok=False)
    _write_json(attempt_dir / "recovery_prefit_evidence.json", result)
    result["evidence_sha256"] = sha256_file(
        attempt_dir / "recovery_prefit_evidence.json"
    )
    return result


def fit_recovery(root: Path, reviewer_gate: Path) -> dict[str, Any]:
    attempt_dir = root / RECOVERY_REL / "attempt_001"
    evidence_path = attempt_dir / "recovery_prefit_evidence.json"
    evidence = strict_json_load(evidence_path)
    if evidence.get("status") != "PASS" or evidence.get("fit_count") != 0:
        raise ValueError("house_recovery_prefit_not_passed_fit_free")
    snapshot = _verify_snapshot(root, evidence["source_snapshot_sha256"])
    if sha256_file(root / PLAN_REL) != evidence["plan_sha256"]:
        raise ValueError("house_recovery_plan_changed_after_prefit")
    if sha256_file(root / PROTOCOL_REL) != evidence["protocol_sha256"]:
        raise ValueError("house_recovery_protocol_changed_after_prefit")
    gate = strict_json_load(reviewer_gate)
    if gate.get("status") != "PASS" or gate.get(
        "recovery_evidence_sha256"
    ) != sha256_file(evidence_path):
        raise ValueError("house_recovery_reviewer_gate_mismatch")
    if gate.get("prefit_contract_sha256") != evidence["runner_prefit_contract_sha256"]:
        raise ValueError("house_recovery_reviewer_contract_mismatch")
    if _verify_old_pins(root) != OLD_PINS:
        raise ValueError("historical_house_artifacts_changed_before_replay")
    run = runner.fit_candidate(
        root, reviewer_gate_path=reviewer_gate, experiment=EXPERIMENT
    )
    new_rows = runner._jsonl(root / CANDIDATE_REL / "candidate_oof_predictions.jsonl")
    old_rows = runner._jsonl(
        root / OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    )
    comparison = compare_oof_predictions(old_rows, new_rows)
    comparison["old_oof_sha256"] = OLD_PINS[
        (OLD_CANDIDATE_REL / "candidate_oof_predictions.jsonl").as_posix()
    ]
    comparison["new_oof_sha256"] = sha256_file(
        root / CANDIDATE_REL / "candidate_oof_predictions.jsonl"
    )
    final = {
        "schema_version": "avm.phase3a-house-recovery-replay.v1",
        "status": comparison["status"],
        "fit_count": run["fit_count"],
        "recovery_prefit_evidence_sha256": sha256_file(evidence_path),
        "source_snapshot_sha256": snapshot["manifest_sha256"],
        "historical_comparison": comparison,
        "test_targets_opened": run["test_targets_opened"],
        "validation_targets_opened": run["validation_targets_opened"],
        "query_source_opened": run["query_source_opened"],
    }
    _write_json(root / CANDIDATE_REL / "recovery_replay_comparison.json", final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3A house source recovery audit")
    parser.add_argument("command", choices=("preflight", "fit"))
    parser.add_argument("--reviewer-gate", type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight_recovery()
        print(
            f"{result['status']}; fit_count={result['fit_count']}; "
            f"evidence={result['evidence_sha256']}"
        )
        return 0
    if args.reviewer_gate is None:
        parser.error("fit requires --reviewer-gate")
    result = fit_recovery(ROOT, args.reviewer_gate)
    print(f"{result['status']}; fit_count={result['fit_count']}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
