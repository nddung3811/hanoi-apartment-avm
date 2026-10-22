"""Fail-closed JSON loading that rejects duplicate object keys at every depth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DuplicateJSONKeyError(ValueError):
    """Raised when any JSON object contains a repeated key."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKeyError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def strict_json_loads(text: str, *, source: str = "<string>") -> Any:
    """Parse JSON and reject duplicate keys in root or nested objects."""
    try:
        return json.loads(text, object_pairs_hook=_unique_object)
    except DuplicateJSONKeyError as exc:
        raise DuplicateJSONKeyError(f"{source}:{exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid_json:{source}:{exc.msg}:{exc.lineno}:{exc.colno}"
        ) from exc


def strict_json_load(path: str | Path) -> Any:
    """Read UTF-8 JSON through the duplicate-key rejecting parser."""
    source = Path(path)
    return strict_json_loads(source.read_text(encoding="utf-8"), source=str(source))
