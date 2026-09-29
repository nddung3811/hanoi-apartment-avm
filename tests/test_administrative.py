import pytest

from avm.administrative import (
    AdministrativeMappingError,
    build_mapping_registry,
    validate_mapping_record,
)


def _record(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "raw_name": "Phường Đông Hòa",
        "normalized_name": "Đông Hòa",
        "administrative_version": "vn-2024",
        "effective_from": "2024-01-01",
        "effective_to": None,
        "mapping_method": "authoritative_register",
        "confidence": 0.95,
        "source": "offline-authoritative-source-v1",
        "review_status": "ACCEPTED",
    }
    result.update(overrides)
    return result


def test_mapping_contract_preserves_raw_and_versioned_fields() -> None:
    mapping = validate_mapping_record(_record())
    assert mapping.raw_name == "Phường Đông Hòa"
    assert mapping.normalized_name == "Đông Hòa"
    assert mapping.administrative_version == "vn-2024"
    assert mapping.to_dict()["source"] == "offline-authoritative-source-v1"


@pytest.mark.parametrize(
    ("field", "value"),
    [("source", ""), ("confidence", 1.1), ("review_status", "AUTO")],
)
def test_mapping_contract_rejects_invalid_claims(
    field: str, value: object
) -> None:
    with pytest.raises(AdministrativeMappingError):
        validate_mapping_record(_record(**{field: value}))


def test_same_version_ambiguity_is_review_required_not_silently_mapped() -> None:
    records = [
        _record(normalized_name="Đông Hòa A"),
        _record(normalized_name="Đông Hòa B"),
    ]
    resolved = build_mapping_registry(records)
    assert [record.review_status for record in resolved] == ["REVIEW", "REVIEW"]
    assert [record.normalized_name for record in resolved] == [None, None]


def test_high_support_project_mapping_stays_review_gated() -> None:
    candidate = _record(
        raw_name="Binh Duong | Phường Đông Hòa",
        normalized_name=None,
        administrative_version="unknown",
        mapping_method="administrative_vintage_candidate",
        confidence=None,
        source="project_location_review_20260923",
        review_status="MAPPING_REVIEW_REQUIRED",
    )
    candidate.update({"project_id": "batdongsan:pj6163", "listing_support": 80})
    mapping = validate_mapping_record(candidate)
    assert mapping.review_status == "MAPPING_REVIEW_REQUIRED"
    assert mapping.normalized_name is None
