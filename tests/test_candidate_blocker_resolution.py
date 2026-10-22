from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest


def module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / filename
    )
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


RESOLVE = module("resolve_blockers", "resolve_avm_candidate_blockers.py")
UNIFIED = module("unified_audit", "audit_batdongsan_unified.py")


def mapping_data() -> tuple:
    old = {
        "source_listing_id": "46014304",
        "observation_id": "old",
        "observation_type": "extracted_unit",
        "area_m2": 1,
        "asking_price_vnd": 130_000_000,
        "unit_tuple_evidence": "Chỉ với 130tr/1 m² bạn có thể sở hữu căn",
    }
    new = {
        "source_listing_id": "46014304",
        "observation_id": "new",
        "observation_type": "listing_form_proxy",
        "area_m2": 77.9,
        "asking_price_vnd": 10_130_000_000,
        "avm_eligibility": "proxy",
    }
    source = {
        "description": "Chỉ với 130tr/1 m² bạn có thể sở hữu căn",
        "area_m2": 77.9,
        "asking_price_vnd": 10_130_000_000,
        "price_text": "10,13 tỷ ~130 triệu/m²",
    }
    return old, new, source


def test_accept_mapping_does_not_release_hold_or_promote_quality() -> None:
    decision = RESOLVE.reconcile(*mapping_data())
    assert decision["status"] == "ACCEPTED_ID_RECONCILIATION_ONLY"
    assert not decision["source_hold_released"]
    assert not decision["release_approved"]
    assert not decision["eligibility_promoted"]


@pytest.mark.parametrize("field,value", [("asking_price_vnd", 1), ("area_m2", 1)])
def test_mapping_requires_exact_primary_values(field: str, value: int) -> None:
    old, new, source = mapping_data()
    new[field] = value
    with pytest.raises(ValueError, match="primary source values"):
        RESOLVE.reconcile(old, new, source)


def test_rate_must_be_in_html_source() -> None:
    old, new, source = mapping_data()
    source["description"] = "Giá tổng 130 triệu"
    with pytest.raises(ValueError, match="per-area rate"):
        RESOLVE.reconcile(old, new, source)


def test_proxy_cannot_be_promoted_by_mapping() -> None:
    old, new, source = mapping_data()
    new["avm_eligibility"] = "clean"
    with pytest.raises(ValueError, match="promote eligibility"):
        RESOLVE.reconcile(old, new, source)


@pytest.mark.parametrize("field", RESOLVE.UNAPPROVED_FIELDS)
def test_unapproved_field_rejected_from_model(field: str) -> None:
    with pytest.raises(ValueError, match="enter model"):
        RESOLVE.isolate_fields(["area_log", field], [])


def test_model_isolation_is_not_precision_signoff() -> None:
    policy = RESOLVE.isolate_fields(["area_log", "project_id"], [])
    assert policy["status"] == "MODEL_FEATURE_ISOLATION_VERIFIED"
    assert not policy["precision_pass_claim_allowed"]
    assert policy["precision_gate"] == "PENDING_INDEPENDENT_REVIEW"


def test_conflicting_claim_is_held_without_replacement() -> None:
    review = {
        "adjudication_class": "source_conflict",
        "project_id": "4134",
        "field": "num_towers",
        "emitted_value_v0_4_34": 2,
        "source_review_reason": "2 blocks divided into 4 tower clusters",
        "source_snapshot_fs_path": "x.html",
        "source_snapshot_sha256": "a",
        "evidence_excerpts": ["2 block"],
    }
    original = copy.deepcopy(review)
    policy = RESOLVE.isolate_fields(["area_log"], [review])
    assert policy["claim_holds"][0]["replacement_value"] is None
    assert review == original


def test_full_integration_still_requires_source_hashes(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.json"
    source.write_text("{}")
    manifest = {"input_paths": {"raw": str(source)}, "input_sha256": {"raw": "wrong"}}
    monkeypatch.setattr(UNIFIED, "_load", lambda _: manifest)
    monkeypatch.setattr(UNIFIED, "audit_structure", lambda _: {})
    with pytest.raises(ValueError, match="Frozen input changed"):
        UNIFIED.audit(tmp_path)
    manifest["input_sha256"]["raw"] = hashlib.sha256(b"{}").hexdigest()
    result = UNIFIED.audit(tmp_path)
    assert result["source_input_hashes_verified"] is True
    assert result["audit_scope"] == "source_inputs_and_artifact_structure"


def test_full_integration_does_not_hide_source_read_failure(tmp_path, monkeypatch):
    manifest = {
        "input_paths": {"raw": str(tmp_path / "missing.json")},
        "input_sha256": {"raw": "a"},
    }
    monkeypatch.setattr(UNIFIED, "_load", lambda _: manifest)
    monkeypatch.setattr(UNIFIED, "audit_structure", lambda _: {})
    with pytest.raises(FileNotFoundError):
        UNIFIED.audit(tmp_path)
