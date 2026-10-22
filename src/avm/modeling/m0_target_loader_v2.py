"""ID-first lexical loader for fit-scope target values."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

TARGET_KEY = "asking_price_vnd"


def _skip_space(text: str, position: int) -> int:
    while position < len(text) and text[position] in " \t\r\n":
        position += 1
    return position


def _skip_string(text: str, position: int) -> int:
    if position >= len(text) or text[position] != '"':
        raise ValueError("m0_v2_json_string_expected")
    position += 1
    while position < len(text):
        char = text[position]
        if char == '"':
            return position + 1
        if ord(char) < 0x20:
            raise ValueError("m0_v2_json_string_control_character")
        if char == "\\":
            position += 1
            if position >= len(text) or text[position] not in '"\\/bfnrtu':
                raise ValueError("m0_v2_json_string_escape_invalid")
            if text[position] == "u":
                digits = text[position + 1 : position + 5]
                if len(digits) != 4 or any(
                    c not in "0123456789abcdefABCDEF" for c in digits
                ):
                    raise ValueError("m0_v2_json_unicode_escape_invalid")
                position += 4
        position += 1
    raise ValueError("m0_v2_unterminated_json_string")


def _skip_json_value(text: str, position: int) -> int:
    """Validate and skip one JSON value without decoding string/number values."""
    position = _skip_space(text, position)
    if position >= len(text):
        raise ValueError("m0_v2_json_value_missing")
    char = text[position]
    if char == '"':
        return _skip_string(text, position)
    if char == "{":
        position = _skip_space(text, position + 1)
        if position < len(text) and text[position] == "}":
            return position + 1
        while True:
            position = _skip_string(text, position)
            position = _skip_space(text, position)
            if position >= len(text) or text[position] != ":":
                raise ValueError("m0_v2_json_object_colon_missing")
            position = _skip_json_value(text, position + 1)
            position = _skip_space(text, position)
            if position < len(text) and text[position] == "}":
                return position + 1
            if position >= len(text) or text[position] != ",":
                raise ValueError("m0_v2_json_object_separator_invalid")
            position = _skip_space(text, position + 1)
            if position < len(text) and text[position] == "}":
                raise ValueError("m0_v2_json_object_trailing_comma")
    if char == "[":
        position = _skip_space(text, position + 1)
        if position < len(text) and text[position] == "]":
            return position + 1
        while True:
            position = _skip_json_value(text, position)
            position = _skip_space(text, position)
            if position < len(text) and text[position] == "]":
                return position + 1
            if position >= len(text) or text[position] != ",":
                raise ValueError("m0_v2_json_array_separator_invalid")
            position = _skip_space(text, position + 1)
            if position < len(text) and text[position] == "]":
                raise ValueError("m0_v2_json_array_trailing_comma")
    for literal in ("true", "false", "null"):
        if text.startswith(literal, position):
            return position + len(literal)
    number = re.match(
        r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?",
        text[position:],
    )
    if number:
        return position + number.end()
    raise ValueError("m0_v2_json_value_invalid")


def _decode_target_value(text: str, start: int, end: int) -> float:
    """Decode a target span only after the row ID has been whitelisted."""
    value, consumed = json.JSONDecoder().raw_decode(text, start)
    if consumed != end:
        raise ValueError("m0_v2_target_value_span_mismatch")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("m0_v2_fit_target_not_numeric")
    target = float(value)
    if not math.isfinite(target) or target <= 0:
        raise ValueError("m0_v2_fit_target_not_positive_finite")
    return target


def _top_level_identity_and_target_span(
    text: str,
) -> tuple[str, tuple[int, int]]:
    """Find identity and target token span while decoding identity only."""
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text) or text[position] != "{":
        raise ValueError("m0_v2_development_row_not_object")
    position += 1
    identifier: str | None = None
    target_span: tuple[int, int] | None = None
    seen_keys: set[str] = set()
    first_key = True
    while True:
        position = _skip_space(text, position)
        if position < len(text) and text[position] == "}":
            if not first_key:
                raise ValueError("m0_v2_development_row_trailing_comma")
            position += 1
            break
        key, end = decoder.raw_decode(text, position)
        if not isinstance(key, str):
            raise ValueError("m0_v2_development_row_key_not_string")
        if key in {"observation_id", TARGET_KEY} and key in seen_keys:
            raise ValueError(f"m0_v2_duplicate_top_level_key:{key}")
        seen_keys.add(key)
        position = end
        position = _skip_space(text, position)
        if position >= len(text) or text[position] != ":":
            raise ValueError("m0_v2_development_row_missing_colon")
        position += 1
        position = _skip_space(text, position)
        value_start = position
        value_end = _skip_json_value(text, position)
        if key == "observation_id":
            value, consumed = decoder.raw_decode(text, value_start)
            if consumed != value_end or not isinstance(value, str) or not value:
                raise ValueError("m0_v2_observation_id_not_nonempty_string")
            identifier = value
        elif key == TARGET_KEY:
            target_span = (value_start, value_end)
        position = value_end
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] == ",":
            position += 1
            first_key = False
            continue
        if position < len(text) and text[position] == "}":
            position += 1
            break
        raise ValueError("m0_v2_development_row_separator_invalid")
    if text[position:].strip():
        raise ValueError("m0_v2_development_row_trailing_content")
    if identifier is None:
        raise ValueError("m0_v2_development_row_identity_missing")
    if target_span is None:
        raise ValueError("m0_v2_development_row_target_missing")
    return identifier, target_span


def fit_target_from_json_line(
    text: str, fit_ids: set[str], *, stats: dict[str, int] | None = None
) -> tuple[str, float] | None:
    """Decode the target only after lexical identity proves this is a fit row."""
    if stats is not None:
        stats["rows_scanned"] = stats.get("rows_scanned", 0) + 1
    identifier, target_span = _top_level_identity_and_target_span(text)
    if stats is not None:
        stats["identity_values_decoded"] = stats.get("identity_values_decoded", 0) + 1
    if identifier not in fit_ids:
        if stats is not None:
            stats["nonfit_target_values_decoded"] = stats.get(
                "nonfit_target_values_decoded", 0
            )
        return None
    target = _decode_target_value(text, *target_span)
    if stats is not None:
        stats["fit_target_values_decoded"] = (
            stats.get("fit_target_values_decoded", 0) + 1
        )
    return identifier, target


def read_fit_targets(
    path: Path, fit_ids: set[str]
) -> tuple[dict[str, float], dict[str, int]]:
    """Read exactly one positive target for each whitelisted fit observation."""
    targets: dict[str, float] = {}
    stats = {
        "rows_scanned": 0,
        "identity_values_decoded": 0,
        "fit_target_values_decoded": 0,
        "nonfit_target_values_decoded": 0,
    }
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            selected = fit_target_from_json_line(line, fit_ids, stats=stats)
            if selected is None:
                continue
            identifier, target = selected
            if identifier in targets:
                raise ValueError("m0_v2_duplicate_fit_target_id")
            targets[identifier] = target
    if set(targets) != fit_ids:
        raise ValueError("m0_v2_fit_target_id_set_mismatch")
    return targets, stats
