from __future__ import annotations

import pytest

from scripts.qa_ruleset_freeze_v4 import validate_adapter_review_binding


def _valid_receipt() -> dict[str, str]:
    return {
        "status": "PASS_CODE_AND_SYNTHETIC_TEST_REVIEW_TARGET_FREE",
        "adapter_path": "scripts/evaluate_avm_scope10216_stage1_adapter_v3.py",
        "adapter_sha256": "a" * 64,
        "target_or_source_values_read": "false",
        "production_adapter_run": "false",
        "data_materialized": "false",
    }


def _pin() -> dict[str, str]:
    return {
        "path": "scripts/evaluate_avm_scope10216_stage1_adapter_v3.py",
        "sha256": "a" * 64,
    }


def test_adapter_review_must_pin_exact_code_and_be_target_free() -> None:
    validate_adapter_review_binding(_valid_receipt(), _pin())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("adapter_sha256", "b" * 64),
        ("adapter_path", "scripts/other.py"),
        ("target_or_source_values_read", "true"),
        ("production_adapter_run", "true"),
        ("data_materialized", "true"),
        ("status", "FAIL"),
    ],
)
def test_adapter_review_binding_rejects_mismatch(field: str, value: str) -> None:
    receipt = _valid_receipt()
    receipt[field] = value
    with pytest.raises(
        ValueError, match="ruleset_stage1_adapter_review_binding_mismatch"
    ):
        validate_adapter_review_binding(receipt, _pin())


def test_base_ruleset_manifest_pin_is_an_explicit_immutable_input() -> None:
    from scripts.qa_ruleset_freeze_v4 import (
        BASE_RULESET_FILE_SHA256,
        BASE_RULESET_PATH,
    )

    assert BASE_RULESET_PATH.endswith("qa_ruleset_manifest_v1.json")
    assert len(BASE_RULESET_FILE_SHA256) == 64
