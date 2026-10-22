"""Target-gated, read-only covariate loader for Phase 2D data EDA."""

from __future__ import annotations

import hashlib
import json
import mmap
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from avm.data.lineage import load_anchor

TARGET_FIELD = "asking_price_vnd"
TARGET_FIELD_ALIASES = {
    TARGET_FIELD,
    "asking_price",
    "price_vnd",
    "price_m2",
    "price_per_m2",
    "target_vnd",
    "asking_price_log",
}
PHASE2D_SCHEMA = "avm.phase2d-data.v1"
SEVEN_UNUSED_FIELDS = (
    "area_basis",
    "listing_floor",
    "listing_furniture",
    "listing_legal_status_claim",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "listing_building_tower",
)


@dataclass(frozen=True)
class Phase2DData:
    """Covariates and provenance only; labels are returned by a separate API."""

    schema_version: str
    corrected_rows: tuple[dict[str, Any], ...]
    u0_rows: tuple[dict[str, Any], ...]
    field_inventory: tuple[dict[str, Any], ...]
    stage_records: dict[str, tuple[dict[str, Any], ...]]
    stage_manifests: dict[str, dict[str, Any]]
    coverage: dict[str, Any]
    model_contract: dict[str, Any]
    verification: dict[str, Any]


@dataclass(frozen=True)
class TrainLabels:
    anchor_id: str
    target_field: str
    observation_ids_sha256: str
    labels: dict[str, float]
    source_path: str
    source_sha256: str
    fold_manifest_sha256: str
    pointer_path: str
    pointer_sha256: str
    protocol_path: str
    protocol_sha256: str
    decoded_target_count: int
    skipped_target_counts: dict[str, int]
    query_source_opened: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_used_pin(anchor: Any, section: str, path_key: str) -> dict[str, str]:
    """Verify the exact consumed source pin, without opening unrelated artifacts."""
    payload = anchor.payload[section]
    hash_key = (
        "sha256" if path_key == "path" else path_key.removesuffix("_path") + "_sha256"
    )
    expected = payload.get(hash_key)
    path = anchor.path_for(section, path_key)
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"Missing pin [{section}].{hash_key}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Source pin mismatch [{section}].{path_key}")
    return {
        "section": section,
        "path_key": path_key,
        "path": str(path),
        "sha256": actual,
    }


def canonical_ids_sha256(ids: set[str] | list[str]) -> str:
    payload = json.dumps(
        sorted(map(str, ids)), ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ws(data: Any, i: int) -> int:
    while i < len(data) and data[i] in b" \t\r\n":
        i += 1
    return i


def _string_end(data: Any, i: int) -> int:
    if data[i] != ord('"'):
        raise ValueError("Expected JSON string")
    i += 1
    while i < len(data):
        if data[i] == ord("\\"):
            i += 2
        elif data[i] == ord('"'):
            return i + 1
        else:
            i += 1
    raise ValueError("Unterminated JSON string")


def _json_string(data: Any, i: int) -> tuple[str, int]:
    end = _string_end(data, i)
    return json.loads(data[i:end].decode("utf-8")), end


def _value_end(data: Any, i: int) -> int:
    i = _ws(data, i)
    if i >= len(data):
        raise ValueError("Unexpected end of JSON")
    first = data[i]
    if first == ord('"'):
        return _string_end(data, i)
    if first not in (ord("{"), ord("[")):
        while i < len(data) and data[i] not in b",]} \t\r\n":
            i += 1
        return i
    stack = [ord("}") if first == ord("{") else ord("]")]
    i += 1
    in_string = escaped = False
    while i < len(data) and stack:
        char = data[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == ord("\\"):
                escaped = True
            elif char == ord('"'):
                in_string = False
        elif char == ord('"'):
            in_string = True
        elif char == ord("{"):
            stack.append(ord("}"))
        elif char == ord("["):
            stack.append(ord("]"))
        elif char in (ord("}"), ord("]")):
            if char != stack[-1]:
                raise ValueError("Mismatched JSON container")
            stack.pop()
        i += 1
    if stack or in_string:
        raise ValueError("Unterminated JSON value")
    return i


def _decode(data: Any, start: int, end: int) -> Any:
    return json.loads(data[start:end].decode("utf-8"))


def _records_start(data: Any) -> int:
    i = _ws(data, 0)
    if data[i] != ord("{"):
        raise ValueError("Expected object with records array")
    i = _ws(data, i + 1)
    while data[i] != ord("}"):
        key, i = _json_string(data, i)
        i = _ws(data, i)
        if data[i] != ord(":"):
            raise ValueError("Expected colon after root key")
        start = _ws(data, i + 1)
        if key == "records":
            if data[start] != ord("["):
                raise ValueError("records must be an array")
            return start + 1
        i = _ws(data, _value_end(data, start))
        if data[i] == ord(","):
            i = _ws(data, i + 1)
        elif data[i] != ord("}"):
            raise ValueError("Expected comma or end of root object")
    raise ValueError("Missing records array")


def _iter_records(
    path: Path,
    *,
    decode_targets_for_train: bool = False,
    allowed_train_ids: set[str] | None = None,
    partition_map: dict[str, str] | None = None,
):
    """Stream selected records, skipping target bytes unless exact train IDs."""
    counters = {
        "target_fields_seen": 0,
        "target_decoded_train": 0,
        "target_skipped": {},
    }
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        i = _ws(data, _records_start(data))
        while data[i] != ord("]"):
            if data[i] != ord("{"):
                raise ValueError("Record must be an object")
            i = _ws(data, i + 1)
            row: dict[str, Any] = {}
            target_spans: dict[str, tuple[int, int]] = {}
            while data[i] != ord("}"):
                key, i = _json_string(data, i)
                i = _ws(data, i)
                if data[i] != ord(":"):
                    raise ValueError("Expected colon after record key")
                start = _ws(data, i + 1)
                end = _value_end(data, start)
                if key in TARGET_FIELD_ALIASES:
                    counters["target_fields_seen"] += 1
                    target_spans[key] = (start, end)
                else:
                    row[key] = _decode(data, start, end)
                i = _ws(data, end)
                if data[i] == ord(","):
                    i = _ws(data, i + 1)
                elif data[i] != ord("}"):
                    raise ValueError("Expected comma or end of record")
            if target_spans:
                obs_id = str(row.get("observation_id", ""))
                partition = (partition_map or {}).get(obs_id) or row.get("partition")
                may_read = (
                    decode_targets_for_train
                    and partition == "train"
                    and allowed_train_ids is not None
                    and obs_id in allowed_train_ids
                    and TARGET_FIELD in target_spans
                )
                if may_read:
                    row[TARGET_FIELD] = _decode(data, *target_spans[TARGET_FIELD])
                    counters["target_decoded_train"] += 1
                else:
                    label = str(partition or "partition_unknown")
                    counters["target_skipped"][label] = (
                        counters["target_skipped"].get(label, 0) + 1
                    )
            yield row
            i = _ws(data, i + 1)
            if data[i] == ord(","):
                i = _ws(data, i + 1)
            elif data[i] != ord("]"):
                raise ValueError("Expected comma or end of records array")
    _iter_records.last_counters = counters


def _fold_train_ids(path: Path) -> tuple[set[str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = payload.get("folds")
    if not isinstance(folds, list):
        raise ValueError("Fold manifest lacks folds")
    ids = {str(value) for fold in folds for value in fold.get("oof_ids", [])}
    expected_n = int(payload.get("train_rows", len(ids)))
    if len(ids) != expected_n:
        raise ValueError("Frozen folds do not cover the exact train ID count")
    digest = canonical_ids_sha256(ids)
    expected_digest = payload.get("train_ids_sha256")
    if digest != expected_digest:
        raise ValueError("Frozen train ID hash mismatch")
    return ids, payload


def _geo_records(path: Path) -> list[dict[str, Any]]:
    return list(_iter_records(path))


def _u0_partition_map(path: Path) -> dict[str, str]:
    rows = list(_iter_records(path))
    result = {str(row["observation_id"]): str(row["partition"]) for row in rows}
    if len(result) != len(rows):
        raise ValueError("U0 partition contract contains duplicate IDs")
    return result


def _without_target(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_target(item)
            for key, item in value.items()
            if key not in TARGET_FIELD_ALIASES
        }
    if isinstance(value, list):
        return [_without_target(item) for item in value]
    return value


def _field_inventory(
    rows: list[dict[str, Any]], logical: list[str], stage_contract: dict[str, Any]
) -> list[dict[str, Any]]:
    observed: dict[str, set[str]] = {}
    for row in rows:
        for stage, nested in (
            ("corrected_TASK24_top_level", row),
            ("raw_covariates", row.get("raw_covariates") or {}),
            ("f1_values", row.get("f1_values") or {}),
            ("strict_GEO_values", (row.get("geo") or {}).get("geo_values") or {}),
        ):
            if isinstance(nested, dict):
                for field, _value in nested.items():
                    if field != TARGET_FIELD:
                        observed.setdefault(str(field), set()).add(stage)
    contract_by_field = {
        field.get("field"): field for field in stage_contract.get("fields", [])
    }
    names = sorted(set(observed) | set(logical))
    result = []
    for name in names:
        evidence = contract_by_field.get(name)
        stage_status = {
            stage: (
                "PRESENT_IN_PINNED_ARTIFACT"
                if stage in observed.get(name, set())
                else "UNKNOWN_UNRESOLVED"
            )
            for stage in (
                "structured_source_candidate",
                "parsed_F1_candidate",
                "approved_F1",
                "corrected_TASK24",
                "TASK25_input",
                "encoded_matrix",
                "booster_split_use",
            )
        }
        if evidence:
            structured = evidence.get("structured_source", {})
            structured_n = structured.get("n_nonmissing")
            if isinstance(structured_n, int) and structured_n > 0:
                structured_status = "PRESENT"
            elif "absent" in str(structured.get("definition", "")).casefold():
                structured_status = "STRUCTURALLY_ABSENT"
            else:
                structured_status = "UNKNOWN_UNRESOLVED"
            stage_status = {
                "structured_source_candidate": structured_status,
                "parsed_F1_candidate": "PRESENT"
                if evidence.get("parsed_F1_candidate", {}).get("n_nonmissing", 0)
                else "UNKNOWN_UNRESOLVED",
                "approved_F1": "PRESENT"
                if evidence.get("approved_F1", {}).get("n_nonmissing", 0)
                else "UNKNOWN_UNRESOLVED",
                "corrected_TASK24": "PRESENT"
                if evidence.get("corrected_TASK24", {}).get("n_nonmissing", 0)
                else "UNKNOWN_UNRESOLVED",
                "TASK25_input": "CONSTANT_UNKNOWN"
                if name in SEVEN_UNUSED_FIELDS
                else "CONSUMED_OR_UNRESOLVED",
                "encoded_matrix": "CONSTANT_UNKNOWN_COLUMN"
                if name in SEVEN_UNUSED_FIELDS
                else "CONSUMED_OR_UNRESOLVED",
                "booster_split_use": "ZERO_SPLITS"
                if name in SEVEN_UNUSED_FIELDS
                else "UNKNOWN_UNRESOLVED",
            }
        result.append(
            {
                "field": name,
                "observed_values_in_corrected_artifact_stages": sorted(
                    observed.get(name, set())
                ),
                "stage_status": stage_status,
                "source_or_missing_reason": evidence.get(
                    "missing_reason", "UNKNOWN_UNRESOLVED"
                )
                if evidence
                else "UNKNOWN_UNRESOLVED",
                "consumption_status": "CONSUMED" if name in logical else "NOT_CONSUMED",
                "logical_model_field": name in logical,
                "stage_evidence": evidence,
                "reason_provenance": "pinned_phase0_contract"
                if evidence
                else "not_evidenced",
            }
        )
    return result


def load_phase2d_covariates(
    repo_root: Path,
    *,
    corrected_anchor_path: Path | str = Path(
        "configs/anchors/corrected_t00_20261010.toml"
    ),
    u0_anchor_path: Path | str = Path("configs/anchors/u0_historical.toml"),
) -> Phase2DData:
    """Load covariates with targets never decoded; verify all used content pins."""
    root = repo_root.resolve()
    corrected = load_anchor(Path(corrected_anchor_path), repo_root=root)
    u0 = load_anchor(Path(u0_anchor_path), repo_root=root)
    corrected_pins = [
        _verify_used_pin(corrected, "dataset", "path"),
        _verify_used_pin(corrected, "dataset", "strict_geo_path"),
        _verify_used_pin(corrected, "splits", "fold_path"),
    ]
    u0_pins = [
        _verify_used_pin(u0, "dataset", "path"),
        _verify_used_pin(u0, "dataset", "strict_geo_path"),
        _verify_used_pin(u0, "splits", "partition_path"),
        _verify_used_pin(u0, "splits", "fold_path"),
    ]
    consumption_path = root / Path(
        "reports/avm/coordination_v115/phase0_research_foundation/"
        "run_20261011_phase0_seal/feature_consumption_contract.json"
    )
    consumption = json.loads(consumption_path.read_text(encoding="utf-8"))
    if consumption.get("anchor") != corrected.anchor_id:
        raise ValueError("Seven-field contract belongs to another anchor")

    corrected_ids, _ = _fold_train_ids(corrected.path_for("splits", "fold_path"))
    corrected_raw = list(_iter_records(corrected.path_for("dataset", "path")))
    corrected_rows = []
    seen: set[str] = set()
    counts = {"train": 0, "validation": 0, "test": 0}
    for row in corrected_raw:
        if TARGET_FIELD in row:
            raise ValueError("Covariate loader decoded a target field")
        obs_id = str(row.get("observation_id"))
        part = str(row.get("partition"))
        if part not in counts or obs_id in seen:
            raise ValueError("Invalid or duplicate corrected-T00 observation")
        seen.add(obs_id)
        counts[part] += 1
        if (part == "train") != (obs_id in corrected_ids):
            raise ValueError("Corrected partition and frozen train IDs disagree")
        corrected_rows.append(
            {**_without_target(row), "anchor_id": corrected.anchor_id}
        )
    if counts != {"train": 4072, "validation": 949, "test": 1242}:
        raise ValueError(f"Corrected partition counts mismatch: {counts}")

    geo_rows = _geo_records(corrected.path_for("dataset", "strict_geo_path"))
    geo_by_id = {str(row.get("observation_id")): row for row in geo_rows}
    for row in corrected_rows:
        row["geo"] = _without_target(geo_by_id.get(str(row["observation_id"]), {}))
        row["row_role"] = "covariate_only"

    u0_train_ids, _ = _fold_train_ids(u0.path_for("splits", "fold_path"))
    u0_parts = _u0_partition_map(u0.path_for("splits", "partition_path"))
    u0_raw = list(_iter_records(u0.path_for("dataset", "path")))
    u0_rows = []
    u0_counts: dict[str, int] = {}
    for row in u0_raw:
        if TARGET_FIELD in row:
            raise ValueError("Covariate loader decoded a U0 target")
        obs_id = str(row.get("observation_id"))
        partition = u0_parts.get(obs_id)
        if partition not in {"train", "validation"}:
            raise ValueError("U0 row lacks pinned train/validation partition")
        if (partition == "train") != (obs_id in u0_train_ids):
            raise ValueError("U0 partition and frozen train IDs disagree")
        row = {
            **_without_target(row),
            "partition": partition,
            "anchor_id": u0.anchor_id,
            "row_role": "covariate_only",
        }
        u0_rows.append(row)
        u0_counts[partition] = u0_counts.get(partition, 0) + 1
    u0_geo = {
        str(row.get("observation_id")): _without_target(row)
        for row in _geo_records(u0.path_for("dataset", "strict_geo_path"))
    }
    for row in u0_rows:
        row["geo"] = u0_geo.get(str(row["observation_id"]), {})

    logical = list(corrected.payload["features"]["logical_order"])
    inventory = _field_inventory(corrected_rows, logical, consumption)
    return Phase2DData(
        schema_version=PHASE2D_SCHEMA,
        corrected_rows=tuple(corrected_rows),
        u0_rows=tuple(u0_rows),
        field_inventory=tuple(inventory),
        # Stage-source row extraction is owned by phase2d_stages.py; keep
        # the shared covariate loader explicit that it did not load those files.
        stage_records={},
        stage_manifests={},
        coverage={
            "corrected_t00": {
                "dataset_path": corrected.payload["dataset"]["path"],
                "dataset_sha256": sha256_file(corrected.path_for("dataset", "path")),
                "geo_path": corrected.payload["dataset"]["strict_geo_path"],
                "geo_sha256": sha256_file(
                    corrected.path_for("dataset", "strict_geo_path")
                ),
                "fold_path": corrected.payload["splits"]["fold_path"],
                "fold_sha256": sha256_file(corrected.path_for("splits", "fold_path")),
                "partition_counts": counts,
                "unique_observation_ids": len(seen),
                "train_ids_sha256": canonical_ids_sha256(corrected_ids),
            },
            "u0": {
                "dataset_path": u0.payload["dataset"]["path"],
                "dataset_sha256": sha256_file(u0.path_for("dataset", "path")),
                "geo_path": u0.payload["dataset"]["strict_geo_path"],
                "geo_sha256": sha256_file(u0.path_for("dataset", "strict_geo_path")),
                "partition_counts": u0_counts,
                "unique_observation_ids": len(u0_rows),
                "train_ids_sha256": canonical_ids_sha256(u0_train_ids),
                "test_partition_available": False,
            },
            "feature_consumption_contract_sha256": sha256_file(consumption_path),
        },
        model_contract={
            "logical_features": logical,
            "seven_unused_fields": list(SEVEN_UNUSED_FIELDS),
        },
        verification={
            "corrected": {
                "status": "selected_source_pins_verified",
                "pins": corrected_pins,
            },
            "u0": {"status": "selected_source_pins_verified", "pins": u0_pins},
            "target_access": "no target values decoded by this function",
        },
    )


def load_training_labels(
    repo_root: Path,
    *,
    anchor_path: Path | str = Path("configs/anchors/corrected_t00_20261010.toml"),
) -> TrainLabels:
    """Decode asking-price values for the exact pinned training IDs only."""
    root = repo_root.resolve()
    anchor = load_anchor(Path(anchor_path), repo_root=root)
    if anchor.payload["anchor"].get("target_semantics", "").find("asking-price") < 0:
        raise ValueError("Unexpected target semantics")
    fold_pin = _verify_used_pin(anchor, "splits", "fold_path")
    train_ids, _ = _fold_train_ids(anchor.path_for("splits", "fold_path"))
    expected_n = int(anchor.payload["dataset"]["train_rows"])
    if len(train_ids) != expected_n or expected_n != 4072:
        raise ValueError("Train-label gate requires exactly 4,072 frozen IDs")
    protocol_path = root / "configs/protocols/corrected_t00_reproduction.toml"
    protocol = tomllib.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("anchor_id") != anchor.anchor_id:
        raise ValueError("Label protocol belongs to another anchor")
    labels_cfg = protocol.get("labels")
    if not isinstance(labels_cfg, dict) or protocol.get("fit_partitions") != [
        "train",
        "validation",
    ]:
        raise ValueError("Label protocol fit scope mismatch")
    if labels_cfg.get("target_field") not in (None, TARGET_FIELD):
        raise ValueError("Label protocol target field mismatch")
    fit_source_rel = str(labels_cfg["fit_source_path"])
    pointer_rel = str(labels_cfg["pointer_path"])
    fit_source_path = (root / fit_source_rel).resolve()
    pointer_path = (root / pointer_rel).resolve()
    if not fit_source_path.is_relative_to(root) or not pointer_path.is_relative_to(
        root
    ):
        raise ValueError("Pinned label path escapes repository root")
    fit_source_sha = str(labels_cfg["fit_source_sha256"])
    pointer_sha = str(labels_cfg["pointer_sha256"])
    if sha256_file(fit_source_path) != fit_source_sha:
        raise ValueError("Pinned fit label source hash mismatch")
    if sha256_file(pointer_path) != pointer_sha:
        raise ValueError("Pinned label pointer hash mismatch")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if (
        pointer.get("target_field") != TARGET_FIELD
        or pointer.get("target_semantics") != "asking price, not transaction price"
    ):
        raise ValueError("Label pointer contract mismatch")
    pointer_rows = pointer.get("records")
    if not isinstance(pointer_rows, list):
        raise ValueError("Label pointer lacks records")
    train_pointer_rows = [
        row for row in pointer_rows if row.get("partition") == "train"
    ]
    pointer_partitions = {
        str(row.get("observation_id")): str(row.get("partition"))
        for row in pointer_rows
        if row.get("partition") in {"train", "validation"}
    }
    if len(pointer_partitions) != sum(
        row.get("partition") in {"train", "validation"} for row in pointer_rows
    ):
        raise ValueError("Duplicate fit-scope IDs in label pointer")
    pointer_ids = [str(row.get("observation_id")) for row in train_pointer_rows]
    if len(pointer_ids) != len(set(pointer_ids)) or set(pointer_ids) != train_ids:
        raise ValueError("Train pointer IDs differ from frozen train cohort")
    for item in train_pointer_rows:
        if (
            item.get("label_source_path") != fit_source_rel
            or item.get("label_source_sha256") != fit_source_sha
            or item.get("target_field") != TARGET_FIELD
        ):
            raise ValueError("Train label pointer provenance mismatch")
    rows = list(
        _iter_records(
            fit_source_path,
            decode_targets_for_train=True,
            allowed_train_ids=train_ids,
            partition_map=pointer_partitions,
        )
    )
    labels: dict[str, float] = {}
    for row in rows:
        obs_id = str(row.get("observation_id"))
        partition = "train" if obs_id in train_ids else str(row.get("partition"))
        if obs_id not in train_ids:
            if TARGET_FIELD in row:
                raise ValueError("Nontrain target decoded")
            continue
        if partition != "train":
            raise ValueError("Frozen train ID has nontrain partition")
        if TARGET_FIELD not in row:
            raise ValueError(
                f"Pinned train target field was not decoded for observation {obs_id}"
            )
        labels[obs_id] = float(row[TARGET_FIELD])
    if set(labels) != train_ids:
        raise ValueError("Target rows do not exactly match frozen train IDs")
    counters = _iter_records.last_counters
    if counters["target_decoded_train"] != expected_n:
        raise ValueError("Decoded target count differs from exact train scope")
    return TrainLabels(
        anchor_id=anchor.anchor_id,
        target_field=TARGET_FIELD,
        observation_ids_sha256=canonical_ids_sha256(set(labels)),
        labels=labels,
        source_path=fit_source_rel,
        source_sha256=fit_source_sha,
        fold_manifest_sha256=fold_pin["sha256"],
        pointer_path=pointer_rel,
        pointer_sha256=pointer_sha,
        protocol_path=str(protocol_path.relative_to(root)),
        protocol_sha256=sha256_file(protocol_path),
        decoded_target_count=len(labels),
        skipped_target_counts=dict(counters["target_skipped"]),
        query_source_opened=False,
    )
