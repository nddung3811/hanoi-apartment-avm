from __future__ import annotations

import pytest

from scripts.qa_ruleset_freeze_v10 import (
    CODE_PINS,
    REVIEW_PINS,
    validate_adapter_review_binding,
    validate_producer_review_binding,
)


def _valid_receipt() -> dict[str, str]:
    return {
        "status": "PASS_CODE_AND_SYNTHETIC_TEST_REVIEW_TARGET_FREE",
        "adapter_path": "scripts/evaluate_avm_scope10216_stage1_adapter_v3.py",
        "adapter_sha256": "a" * 64,
        "target_values_read": "false",
        "production_inputs_read": "false",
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
        ("target_values_read", "true"),
        ("production_inputs_read", "true"),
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


@pytest.mark.parametrize(
    "field",
    [
        "target_values_read",
        "production_inputs_read",
        "production_adapter_run",
        "data_materialized",
    ],
)
def test_adapter_review_binding_rejects_missing_safety_field(field: str) -> None:
    receipt = _valid_receipt()
    receipt.pop(field)
    with pytest.raises(
        ValueError, match="ruleset_stage1_adapter_review_binding_mismatch"
    ):
        validate_adapter_review_binding(receipt, _pin())


def test_base_ruleset_manifest_pin_is_an_explicit_immutable_input() -> None:
    from scripts.qa_ruleset_freeze_v10 import (
        BASE_RULESET_FILE_SHA256,
        BASE_RULESET_PATH,
    )

    assert BASE_RULESET_PATH.endswith("qa_ruleset_manifest_v1.json")
    assert len(BASE_RULESET_FILE_SHA256) == 64


def test_freeze_v10_binds_stage1_adapter_v11_and_its_review_receipt() -> None:
    assert CODE_PINS["scope10216_stage1_adapter"] == (
        "scripts/evaluate_avm_scope10216_stage1_adapter_v11.py"
    )
    assert REVIEW_PINS["scope10216_stage1_adapter_review"] == (
        "reports/avm/data_qa/run_20261013/"
        "full_population_integrity_attempt_001/stage1_adapter_review_luna_v11.json",
        "PASS_CODE_AND_SYNTHETIC_TEST_REVIEW_TARGET_FREE",
    )


def test_producer_review_uses_producer_sha256_field() -> None:
    digest = "c" * 64
    validate_producer_review_binding({"producer_sha256": digest}, {"sha256": digest})


def test_producer_review_rejects_adapter_only_hash_field() -> None:
    with pytest.raises(ValueError, match="ruleset_review_does_not_pin_producer"):
        validate_producer_review_binding(
            {"adapter_sha256": "c" * 64}, {"sha256": "c" * 64}
        )
