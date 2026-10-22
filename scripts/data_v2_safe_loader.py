"""Selective JSON reader that indexes identity fields before decoding rows."""

from __future__ import annotations

import json
import mmap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IDENTITY_FIELDS = {
    "observation_id",
    "source_listing_id",
    "property_cluster_id",
}


@dataclass(frozen=True)
class RecordIndex:
    """Byte span and target-free identity fields for one source record."""

    start: int
    end: int
    identity: dict[str, str | None]


def _space(data: mmap.mmap, pos: int) -> int:
    while pos < len(data) and data[pos] in b" \t\r\n":
        pos += 1
    return pos


def _string_end(data: mmap.mmap, pos: int) -> int:
    if data[pos] != ord('"'):
        raise ValueError("expected_json_string")
    pos += 1
    while pos < len(data):
        marker = data.find(b'"', pos)
        if marker < 0:
            raise ValueError("unterminated_json_string")
        slash_count = 0
        cursor = marker - 1
        while cursor >= pos and data[cursor] == ord("\\"):
            slash_count += 1
            cursor -= 1
        if slash_count % 2 == 0:
            return marker + 1
        pos = marker + 1
    raise ValueError("unterminated_json_string")


def _decoded_string(data: mmap.mmap, pos: int) -> tuple[str, int]:
    end = _string_end(data, pos)
    value = json.loads(data[pos:end])
    if not isinstance(value, str):
        raise ValueError("expected_string_key")
    return value, end


def _skip_value(data: mmap.mmap, pos: int) -> int:
    pos = _space(data, pos)
    if pos >= len(data):
        raise ValueError("unexpected_end_of_json")
    marker = data[pos]
    if marker == ord('"'):
        return _string_end(data, pos)
    if marker == ord("{"):
        pos = _space(data, pos + 1)
        if data[pos] == ord("}"):
            return pos + 1
        while True:
            _, pos = _decoded_string(data, pos)
            pos = _space(data, pos)
            if data[pos] != ord(":"):
                raise ValueError("expected_object_colon")
            pos = _space(data, pos + 1)
            pos = _skip_value(data, pos)
            pos = _space(data, pos)
            if data[pos] == ord("}"):
                return pos + 1
            if data[pos] != ord(","):
                raise ValueError("expected_object_separator")
            pos = _space(data, pos + 1)
    if marker == ord("["):
        pos = _space(data, pos + 1)
        if data[pos] == ord("]"):
            return pos + 1
        while True:
            pos = _skip_value(data, pos)
            pos = _space(data, pos)
            if data[pos] == ord("]"):
                return pos + 1
            if data[pos] != ord(","):
                raise ValueError("expected_array_separator")
            pos = _space(data, pos + 1)
    while pos < len(data) and data[pos] not in b",]} \t\r\n":
        pos += 1
    return pos


def _identity_value(data: mmap.mmap, pos: int) -> tuple[str | None, int]:
    pos = _space(data, pos)
    if data[pos] == ord('"'):
        end = _string_end(data, pos)
        value = json.loads(data[pos:end])
        if not isinstance(value, str):
            raise ValueError("identity_value_not_string")
        return value, end
    end = _skip_value(data, pos)
    value = json.loads(data[pos:end])
    if value is not None:
        raise ValueError("identity_value_not_string_or_null")
    return None, end


def _record_index(data: mmap.mmap, pos: int) -> tuple[RecordIndex, int]:
    start = _space(data, pos)
    if data[start] != ord("{"):
        raise ValueError("expected_record_object")
    pos = _space(data, start + 1)
    identity: dict[str, str | None] = {}
    if data[pos] == ord("}"):
        return RecordIndex(start, pos + 1, identity), pos + 1
    while True:
        key, pos = _decoded_string(data, pos)
        pos = _space(data, pos)
        if data[pos] != ord(":"):
            raise ValueError("expected_record_colon")
        pos = _space(data, pos + 1)
        if key in IDENTITY_FIELDS:
            if key in identity:
                raise ValueError(f"duplicate_identity_field:{key}")
            identity[key], pos = _identity_value(data, pos)
        else:
            pos = _skip_value(data, pos)
        pos = _space(data, pos)
        if data[pos] == ord("}"):
            return RecordIndex(start, pos + 1, identity), pos + 1
        if data[pos] != ord(","):
            raise ValueError("expected_record_separator")
        pos = _space(data, pos + 1)


def index_records(path: Path) -> list[RecordIndex]:
    """Read only identity-field values; all other record values are skipped."""
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            pos = _space(data, 0)
            if data[pos] != ord("{"):
                raise ValueError("expected_root_object")
            pos = _space(data, pos + 1)
            records: list[RecordIndex] | None = None
            while data[pos] != ord("}"):
                key, pos = _decoded_string(data, pos)
                pos = _space(data, pos)
                if data[pos] != ord(":"):
                    raise ValueError("expected_root_colon")
                pos = _space(data, pos + 1)
                if key != "records":
                    pos = _skip_value(data, pos)
                else:
                    if records is not None or data[pos] != ord("["):
                        raise ValueError("records_array_missing_or_duplicated")
                    records = []
                    pos = _space(data, pos + 1)
                    if data[pos] != ord("]"):
                        while True:
                            indexed, pos = _record_index(data, pos)
                            records.append(indexed)
                            pos = _space(data, pos)
                            if data[pos] == ord("]"):
                                break
                            if data[pos] != ord(","):
                                raise ValueError("expected_records_separator")
                            pos = _space(data, pos + 1)
                    pos += 1
                pos = _space(data, pos)
                if data[pos] == ord("}"):
                    break
                if data[pos] != ord(","):
                    raise ValueError("expected_root_separator")
                pos = _space(data, pos + 1)
            if records is None:
                raise ValueError("records_array_missing")
            return records


def is_protected(
    identity: dict[str, str | None],
    *,
    observation_ids: set[str],
    listing_ids: set[str],
    cluster_ids: set[str],
) -> bool:
    """Protect exact observation, listing, and property-cluster identities."""
    observation_id = identity.get("observation_id")
    listing_id = identity.get("source_listing_id")
    cluster_id = identity.get("property_cluster_id")
    return (
        (observation_id is not None and observation_id in observation_ids)
        or (listing_id is not None and listing_id in listing_ids)
        or (cluster_id is not None and cluster_id in cluster_ids)
    )


def materialize_allowed(
    path: Path,
    records: list[RecordIndex],
    *,
    observation_ids: set[str],
    listing_ids: set[str],
    cluster_ids: set[str],
    on_materialize: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Decode complete records only after the identity blacklist is applied."""
    result = []
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for item in records:
                if is_protected(
                    item.identity,
                    observation_ids=observation_ids,
                    listing_ids=listing_ids,
                    cluster_ids=cluster_ids,
                ):
                    continue
                row = json.loads(data[item.start : item.end])
                if on_materialize is not None:
                    on_materialize(row)
                result.append(row)
    return result
