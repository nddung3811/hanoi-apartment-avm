"""Strict helpers for a single recovered Phase 3A input slot.

This module prepares and audits one-field variants.  It does not choose a
field, open labels, fit a model, or alter any frozen Phase 2 artifact.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldVariant:
    logical_field: str
    corrected_path: str
    structured_path: str
    parsed_path: str
    approved_path: str
    allowed_values: frozenset[str]
    expected_rows_by_partition: dict[str, int]
    expected_known_by_partition: dict[str, int]


HOUSE_ORIENTATION = FieldVariant(
    logical_field="listing_house_orientation",
    corrected_path="f1_values.listing_entrance_orientation",
    structured_path="listing_house_orientation",
    parsed_path="features.listing_entrance_orientation",
    approved_path="f1_values.listing_entrance_orientation",
    allowed_values=frozenset({"N", "NE", "E", "SE", "S", "SW", "W", "NW"}),
    expected_rows_by_partition={"train": 4072, "validation": 949, "test": 1242},
    expected_known_by_partition={"train": 2095, "validation": 455, "test": 633},
)

BALCONY_ORIENTATION = FieldVariant(
    logical_field="listing_balcony_orientation",
    corrected_path="f1_values.listing_balcony_orientation",
    structured_path="listing_balcony_orientation",
    parsed_path="features.listing_balcony_orientation",
    approved_path="f1_values.listing_balcony_orientation",
    allowed_values=frozenset({"N", "NE", "E", "SE", "S", "SW", "W", "NW"}),
    expected_rows_by_partition={"train": 4072, "validation": 949, "test": 1242},
    expected_known_by_partition={"train": 2185, "validation": 488, "test": 684},
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_exact(value: Any, dotted_path: str) -> Any:
    current = value
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"phase2e_expected_source_path_missing:{dotted_path}")
        current = current[part]
    return current


def read_phase2e_field_values(
    ledger_path: Path,
    variant: FieldVariant,
    *,
    expected_sha256: str,
) -> tuple[dict[str, str | None], dict[str, Any]]:
    """Read only the pinned, target-free canonical values for a single field."""
    actual_sha256 = sha256_file(ledger_path)
    if actual_sha256 != expected_sha256:
        raise ValueError("phase2e_field_ledger_hash_mismatch")

    values: dict[str, str | None] = {}
    rows_by_partition: Counter[str] = Counter()
    known_by_partition: Counter[str] = Counter()
    categories_by_partition: dict[str, Counter[str]] = {
        partition: Counter() for partition in variant.expected_rows_by_partition
    }
    source_path_counts: Counter[str] = Counter()
    with ledger_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record.get("target_values_included") is not False:
                raise ValueError(f"phase2e_target_gate_failed:{line_number}")
            observation_id = str(record.get("observation_id") or "")
            partition = str(record.get("partition") or "")
            if not observation_id or observation_id in values:
                raise ValueError(f"phase2e_duplicate_or_missing_id:{line_number}")
            if partition not in categories_by_partition:
                raise ValueError(f"phase2e_invalid_partition:{line_number}")

            field_record = record.get("fields", {}).get(variant.logical_field, {})
            source = field_record.get("source_to_adapter", {})
            corrected = source.get("corrected_TASK24", {})
            actual_paths = corrected.get("key_or_alias_paths", [])
            if variant.corrected_path in actual_paths:
                source_path_counts[variant.corrected_path] += 1

            value = field_record.get("corrected_f1_value")
            if value is not None:
                value = str(value)
                if value not in variant.allowed_values:
                    raise ValueError(
                        f"phase2e_value_outside_variant_contract:{line_number}"
                    )
                if variant.corrected_path not in actual_paths:
                    raise ValueError(
                        f"phase2e_value_without_exact_corrected_path:{line_number}"
                    )
                for stage_name, expected_path in (
                    ("structured_source_candidate", variant.structured_path),
                    ("parsed_F1_candidate", variant.parsed_path),
                    ("approved_F1", variant.approved_path),
                    ("corrected_TASK24", variant.corrected_path),
                ):
                    stage = source.get(stage_name, {})
                    if expected_path not in stage.get("key_or_alias_paths", []):
                        raise ValueError(
                            f"phase2e_value_missing_stage_path:{stage_name}:{line_number}"
                        )
                known_by_partition[partition] += 1
                categories_by_partition[partition][value] += 1
            else:
                categories_by_partition[partition]["UNKNOWN"] += 1
            values[observation_id] = value
            rows_by_partition[partition] += 1

    if dict(rows_by_partition) != variant.expected_rows_by_partition:
        raise ValueError("phase2e_variant_partition_rows_mismatch")
    if dict(known_by_partition) != variant.expected_known_by_partition:
        raise ValueError("phase2e_variant_partition_coverage_mismatch")
    if len(values) != sum(variant.expected_rows_by_partition.values()):
        raise ValueError("phase2e_variant_total_row_count_mismatch")
    known_total = sum(known_by_partition.values())
    if known_total != sum(
        count
        for counts in categories_by_partition.values()
        for category, count in counts.items()
        if category != "UNKNOWN"
    ):
        raise ValueError("phase2e_variant_canonical_count_mismatch")

    audit = {
        "schema_version": "avm.phase3a-field-ledger-audit.v1",
        "ledger_sha256": actual_sha256,
        "logical_field": variant.logical_field,
        "corrected_path": variant.corrected_path,
        "structured_path": variant.structured_path,
        "parsed_path": variant.parsed_path,
        "approved_path": variant.approved_path,
        "total_rows": len(values),
        "rows_by_partition": dict(rows_by_partition),
        "known_by_partition": dict(known_by_partition),
        "unknown_by_partition": {
            partition: rows_by_partition[partition] - known_by_partition[partition]
            for partition in variant.expected_rows_by_partition
        },
        "category_counts_by_partition": {
            partition: dict(counts)
            for partition, counts in categories_by_partition.items()
        },
        "corrected_path_key_presence_rows": source_path_counts[variant.corrected_path],
        "corrected_path_nonmissing_value_rows": known_total,
        "target_values_included": False,
    }
    return values, audit


def apply_field_values(
    rows_by_id: dict[str, dict[str, Any]],
    values_by_id: dict[str, str | None],
    *,
    variant: FieldVariant,
    logical_order: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    if logical_order.count(variant.logical_field) != 1:
        raise ValueError("variant_logical_slot_not_unique")
    if set(rows_by_id) != set(values_by_id):
        raise ValueError("variant_source_id_set_mismatch")
    prepared: dict[str, dict[str, Any]] = {}
    for observation_id, row in rows_by_id.items():
        if "asking_price_vnd" in row:
            raise ValueError("variant_covariate_row_contains_target")
        copy = dict(row)
        copy[variant.logical_field] = values_by_id[observation_id]
        prepared[observation_id] = copy
    return prepared


def projection_hash(
    matrix: Any, logical_order: tuple[str, ...], changed_field: str
) -> str:
    if logical_order.count(changed_field) != 1:
        raise ValueError("variant_logical_slot_not_unique")
    indexes = [i for i, name in enumerate(logical_order) if name != changed_field]
    array = np.asarray(matrix, dtype=object)[:, indexes]
    payload = json.dumps(
        [[None if item is None else str(item) for item in row] for row in array],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_only_field_changed(
    control: Any,
    candidate: Any,
    logical_order: tuple[str, ...],
    changed_field: str,
) -> dict[str, int]:
    left = np.asarray(control, dtype=object)
    right = np.asarray(candidate, dtype=object)
    if left.shape != right.shape or left.shape[1] != len(logical_order):
        raise ValueError("variant_raw_matrix_shape_mismatch")
    if logical_order.count(changed_field) != 1:
        raise ValueError("variant_logical_slot_not_unique")
    changed_index = logical_order.index(changed_field)
    changed_cells = 0
    for row_index in range(left.shape[0]):
        for column_index in range(left.shape[1]):
            a, b = left[row_index, column_index], right[row_index, column_index]
            if a is None or b is None:
                equal = a is None and b is None
            else:
                try:
                    a_nan = bool(np.isnan(a))
                    b_nan = bool(np.isnan(b))
                except (TypeError, ValueError):
                    a_nan = b_nan = False
                if a_nan or b_nan:
                    equal = a_nan and b_nan
                else:
                    equal = a == b
                    if isinstance(equal, np.ndarray):
                        equal = bool(equal.all())
            if bool(equal):
                continue
            if column_index != changed_index:
                raise ValueError(
                    f"variant_other_logical_input_changed:{row_index}:{logical_order[column_index]}"
                )
            changed_cells += 1
    return {
        "logical_slots": len(logical_order),
        "changed_slot_index": changed_index,
        "unchanged_slot_count": len(logical_order) - 1,
        "changed_cell_count": changed_cells,
    }
