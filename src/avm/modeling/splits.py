"""Group-safe split manifest loading and isolation checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SplitManifest:
    payload: dict[str, Any]
    sha256: str

    @property
    def group_key(self) -> str:
        return str(self.payload.get("group_key", "property_cluster_id"))


def load_split_manifest(
    path: Path, *, expected_sha256: str | None = None
) -> SplitManifest:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Split manifest hash mismatch: {digest} != {expected_sha256}")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Split manifest root must be an object")
    return SplitManifest(payload, digest)


def assert_group_isolation(
    fit_rows: Iterable[dict[str, Any]],
    query_rows: Iterable[dict[str, Any]],
    *,
    group_keys: tuple[str, ...] = ("property_cluster_id", "source_listing_id"),
) -> dict[str, Any]:
    fit = list(fit_rows)
    query = list(query_rows)
    overlaps: dict[str, list[str]] = {}
    for key in group_keys:
        left = {str(row[key]) for row in fit if row.get(key) not in (None, "")}
        right = {str(row[key]) for row in query if row.get(key) not in (None, "")}
        overlaps[key] = sorted(left & right)
    return {
        "fit_rows": len(fit),
        "query_rows": len(query),
        "overlap_counts": {key: len(value) for key, value in overlaps.items()},
        "overlaps": overlaps,
        "passed": not any(overlaps.values()),
    }


def require_group_isolation(*args: Any, **kwargs: Any) -> dict[str, Any]:
    audit = assert_group_isolation(*args, **kwargs)
    if not audit["passed"]:
        raise ValueError(f"Group leakage across fit/query: {audit['overlap_counts']}")
    return audit
