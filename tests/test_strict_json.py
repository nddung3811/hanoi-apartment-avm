from __future__ import annotations

import pytest

from avm.diagnostics.strict_json import (
    DuplicateJSONKeyError,
    strict_json_loads,
)


@pytest.mark.parametrize("document_kind", ["protocol", "config", "run", "artifact"])
def test_duplicate_keys_at_nested_depth_fail_closed(document_kind: str) -> None:
    text = (
        '{"kind":"' + document_kind + '","nested":{"config":{"feature":"furniture",'
        '"feature":"other"}}}'
    )
    with pytest.raises(DuplicateJSONKeyError, match="duplicate_json_key:feature"):
        strict_json_loads(text, source=document_kind)


def test_duplicate_root_status_key_fails_closed() -> None:
    with pytest.raises(DuplicateJSONKeyError, match="duplicate_json_key:status"):
        strict_json_loads('{"status":"frozen","status":{"decision":"aborted"}}')


def test_valid_nested_json_is_preserved() -> None:
    document = strict_json_loads(
        '{"protocol":{"freeze_status":"FROZEN","decision_status":{"allowed":[]}}}'
    )
    assert document["protocol"]["freeze_status"] == "FROZEN"
