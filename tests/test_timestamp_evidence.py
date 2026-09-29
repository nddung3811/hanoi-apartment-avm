"""Offline timestamp evidence contract tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import avm.national_dataset as national_dataset
import scripts.audit_batdongsan_timestamp_evidence as timestamp_audit
from avm.national_dataset import build_dataset
from avm.timestamp_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    evaluate_timestamp_evidence,
    parse_timestamp_evidence,
)
from scripts.audit_batdongsan_release_readiness import build_audit


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"records": records}), encoding="utf-8")


def _fixture_inputs(tmp_path: Path) -> dict[str, Path | dict]:
    snapshot_path = "data/raw/detail_html/1.html"
    snapshot = tmp_path / snapshot_path
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot_bytes = b"<html>captured listing 1</html>"
    snapshot.write_bytes(snapshot_bytes)

    source_path_rel = "data/metadata/acquisition_records.json"
    source_path = tmp_path / source_path_rel
    source_record = {
        "record_id": "capture-1",
        "listing_id": "1",
        "snapshot_path": snapshot_path,
        "snapshot_sha256": _sha(snapshot_bytes),
        "acquired_at": "2026-09-22T12:00:00+07:00",
        "evidence_source": "crawler_acquisition_log",
    }
    source_bytes = json.dumps({"records": [source_record]}).encode("utf-8")
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(source_bytes)

    raw_path = tmp_path / "raw.json"
    listing_path = tmp_path / "listing.json"
    observation_path = tmp_path / "observation.json"
    candidates_path = tmp_path / "candidates.json"
    projects_path = tmp_path / "projects.json"
    _write_records(
        raw_path,
        [
            {
                "listing_id": "1",
                "_snapshot_path": snapshot_path,
                "crawl_time": None,
                "title": "Fixture apartment",
            }
        ],
    )
    _write_records(listing_path, [{"listing_id": "1"}])
    _write_records(
        observation_path,
        [
            {
                "observation_id": "1:unit",
                "listing_id": "1",
                "city": "Hanoi",
                "eligibility": "clean",
                "target_status": "usable_clean",
                "price_vnd": 4_000_000_000,
                "area_m2": 80,
                "coordinate_quality": "city_mismatch",
            }
        ],
    )
    candidates_path.write_text(json.dumps({"candidates": []}), encoding="utf-8")
    projects_path.write_text(json.dumps({"detail_records": []}), encoding="utf-8")

    evidence_path = tmp_path / "timestamp_evidence.json"
    evidence_record = {
        **source_record,
        "source_record_path": source_path_rel,
        "source_record_id": source_record["record_id"],
        "source_record_sha256": _sha(source_bytes),
    }
    evidence_path.write_text(
        json.dumps(
            {
                "schema_version": EVIDENCE_SCHEMA_VERSION,
                "records": [evidence_record],
            }
        ),
        encoding="utf-8",
    )
    return {
        "raw": raw_path,
        "listing": listing_path,
        "observation": observation_path,
        "candidates": candidates_path,
        "projects": projects_path,
        "evidence": evidence_path,
        "snapshot": snapshot,
        "snapshot_path": snapshot_path,
        "evidence_record": evidence_record,
    }


def _build(
    tmp_path: Path,
    inputs: dict[str, Path | dict],
    *,
    evidence: bool = True,
    observed_at: str | None = None,
) -> dict:
    return build_dataset(
        raw_path=inputs["raw"],
        quality_listing_path=inputs["listing"],
        quality_observation_path=inputs["observation"],
        candidates_path=inputs["candidates"],
        project_records_path=inputs["projects"],
        output_dir=tmp_path / "out",
        observed_at=observed_at,
        timestamp_evidence_path=inputs["evidence"] if evidence else None,
    )


def test_exact_timestamp_evidence_is_hashed_and_readiness_trusts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)
    monkeypatch.setattr(timestamp_audit, "ROOT", tmp_path)

    result = _build(tmp_path, inputs)
    version_dir = Path(result["output_dir"])
    row = json.loads((version_dir / "modeling_dataset.json").read_text())["records"][0]
    manifest = json.loads((version_dir / "manifest.json").read_text())

    assert row["observed_at"] == "2026-09-22T05:00:00+00:00"
    assert row["observed_at_provenance"] == "verified_listing_acquisition_evidence"
    assert row["timestamp_evidence_status"] == "verified"
    assert row["timestamp_evidence_source"] == "crawler_acquisition_log"
    assert row["provenance"]["timestamp_evidence"]["source_record_id"] == "capture-1"
    assert manifest["input_sha256"]["timestamp_evidence"] == _sha(
        inputs["evidence"].read_bytes()
    )
    assert result["timestamp_evidence"]["resolved_observation_rows"] == 1
    assert result["timestamp_evidence"]["unresolved_observation_rows"] == 0
    assert result["timestamp_evidence"]["evidence_sources"] == [
        "crawler_acquisition_log"
    ]
    assert result["timestamp_evidence"]["source_record_inputs"][0][
        "source_record_ids"
    ] == ["capture-1"]

    readiness = build_audit(version_dir, tmp_path / "readiness")
    assert readiness["timestamp_evidence_resolved_observation_rows"] == 1
    assert readiness["timestamp_evidence_unresolved_observation_rows"] == 0
    assert readiness["timestamp_evidence_sources"] == ["crawler_acquisition_log"]
    assert readiness["trusted_clean_uncontested_rows"] == 1


@pytest.mark.parametrize(
    ("crawl_time", "expected_status"),
    [
        ("2026-09-22T05:00:00+00:00", "crawler_time_agrees"),
        ("2026-09-22T05:01:00+00:00", "crawler_time_conflict"),
    ],
)
def test_evidence_cannot_override_or_conflict_with_crawler_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crawl_time: str,
    expected_status: str,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)
    raw_rows = json.loads(inputs["raw"].read_text(encoding="utf-8"))["records"]
    raw_rows[0]["crawl_time"] = crawl_time
    _write_records(inputs["raw"], raw_rows)

    parsed = parse_timestamp_evidence(inputs["evidence"].read_bytes())
    evaluated = evaluate_timestamp_evidence(
        {"1": raw_rows[0]}, parsed, workspace_root=tmp_path
    )
    assert evaluated["1"]["status"] == expected_status
    if expected_status == "crawler_time_conflict":
        with pytest.raises(ValueError, match="failed closed"):
            _build(tmp_path, inputs)
        return

    result = _build(tmp_path, inputs)
    row = json.loads(
        (Path(result["output_dir"]) / "modeling_dataset.json").read_text()
    )["records"][0]
    assert row["observed_at"] == crawl_time
    assert row["observed_at_provenance"] == "crawler_acquisition_time"


@pytest.mark.parametrize(
    ("field", "value", "expected_status"),
    [
        ("snapshot_path", "data/raw/detail_html/other.html", "snapshot_path_mismatch"),
        ("snapshot_sha256", "0" * 64, "snapshot_hash_mismatch"),
    ],
)
def test_build_rejects_snapshot_path_or_hash_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
    expected_status: str,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)
    monkeypatch.setattr(timestamp_audit, "ROOT", tmp_path)
    evidence_record = dict(inputs["evidence_record"])
    evidence_record[field] = value
    inputs["evidence"].write_text(
        json.dumps(
            {
                "schema_version": EVIDENCE_SCHEMA_VERSION,
                "records": [evidence_record],
            }
        ),
        encoding="utf-8",
    )
    # Evidence index bytes are independently hashed by the builder; the source
    # record remains unchanged so a target path/hash mismatch is the first gate.
    with pytest.raises(ValueError, match="failed closed"):
        _build(tmp_path, inputs)

    raw = {"1": {"listing_id": "1", "_snapshot_path": inputs["snapshot_path"]}}
    parsed = parse_timestamp_evidence(inputs["evidence"].read_bytes())
    result = evaluate_timestamp_evidence(raw, parsed, workspace_root=tmp_path)
    assert result["1"]["status"] == expected_status

    dataset = _build(tmp_path, inputs, evidence=False)
    audit = timestamp_audit.build_timestamp_audit(
        Path(dataset["output_dir"]),
        tmp_path / "timestamp_audit",
        timestamp_evidence_path=inputs["evidence"],
    )
    audit_rows = json.loads(
        (Path(audit["output_dir"]) / "timestamp_review.json").read_text()
    )["records"]
    assert audit["resolved_observation_rows"] == 0
    assert audit["unresolved_observation_rows"] == 1
    assert audit_rows[0]["timestamp_evidence_status"] == expected_status


def test_duplicate_evidence_and_naive_timezone_are_rejected(tmp_path: Path) -> None:
    inputs = _fixture_inputs(tmp_path)
    evidence = json.loads(inputs["evidence"].read_text(encoding="utf-8"))
    evidence["records"].append(dict(evidence["records"][0]))
    with pytest.raises(ValueError, match="Duplicate timestamp evidence"):
        parse_timestamp_evidence(json.dumps(evidence).encode("utf-8"))

    evidence["records"] = [dict(evidence["records"][0])]
    evidence["records"][0]["acquired_at"] = "2026-09-22T12:00:00"
    with pytest.raises(ValueError, match="must include timezone"):
        parse_timestamp_evidence(json.dumps(evidence).encode("utf-8"))


@pytest.mark.parametrize("duplicate_artifact", ["raw", "listing"])
def test_duplicate_input_listing_ids_fail_closed_with_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duplicate_artifact: str,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)
    artifact = inputs[duplicate_artifact]
    original = json.loads(artifact.read_text(encoding="utf-8"))["records"]
    _write_records(artifact, original + [dict(original[0])])

    with pytest.raises(ValueError, match="Duplicate listing IDs"):
        _build(tmp_path, inputs)


@pytest.mark.parametrize(
    ("source_mutation", "expected_status"),
    [
        ("hash", "source_record_hash_mismatch"),
        ("content", "source_record_mismatch"),
    ],
)
def test_independent_source_record_hash_and_fields_are_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_mutation: str,
    expected_status: str,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)
    evidence_record = dict(inputs["evidence_record"])
    if source_mutation == "hash":
        evidence_record["source_record_sha256"] = "0" * 64
    else:
        source_path = tmp_path / evidence_record["source_record_path"]
        source_payload = json.loads(source_path.read_text(encoding="utf-8"))
        source_payload["records"][0]["acquired_at"] = "2026-09-22T11:00:00+07:00"
        source_bytes = json.dumps(source_payload).encode("utf-8")
        source_path.write_bytes(source_bytes)
        evidence_record["source_record_sha256"] = _sha(source_bytes)
    evidence_doc = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "records": [evidence_record],
    }
    inputs["evidence"].write_text(json.dumps(evidence_doc), encoding="utf-8")

    evaluated = evaluate_timestamp_evidence(
        {"1": {"listing_id": "1", "_snapshot_path": inputs["snapshot_path"]}},
        parse_timestamp_evidence(inputs["evidence"].read_bytes()),
        workspace_root=tmp_path,
    )
    assert evaluated["1"]["status"] == expected_status
    with pytest.raises(ValueError, match="failed closed"):
        _build(tmp_path, inputs)


def test_no_evidence_keeps_row_unresolved_and_provisional(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = _fixture_inputs(tmp_path)
    monkeypatch.setattr(national_dataset, "ROOT", tmp_path)

    result = _build(tmp_path, inputs, evidence=False)
    version_dir = Path(result["output_dir"])
    row = json.loads((version_dir / "modeling_dataset.json").read_text())["records"][0]
    assert row["observed_at_provenance"] == "snapshot_file_mtime_provisional"
    assert row["timestamp_evidence_status"] == "not_provided"
    assert result["timestamp_evidence"]["evidence_provided"] is False
    assert result["timestamp_evidence"]["resolved_observation_rows"] == 0
    assert result["timestamp_evidence"]["unresolved_observation_rows"] == 1


def test_global_observed_at_is_rejected(tmp_path: Path) -> None:
    inputs = _fixture_inputs(tmp_path)
    with pytest.raises(ValueError, match="disabled for national datasets"):
        _build(
            tmp_path,
            inputs,
            evidence=False,
            observed_at="2026-09-22T12:00:00+00:00",
        )


def test_readiness_does_not_trust_operator_supplied_timestamp(
    tmp_path: Path,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    result = _build(tmp_path, inputs, evidence=False)
    dataset_dir = Path(result["output_dir"])
    model_path = dataset_dir / "modeling_dataset.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    model["records"][0]["observed_at_provenance"] = "operator_supplied"
    model_path.write_text(json.dumps(model), encoding="utf-8")

    readiness = build_audit(dataset_dir, tmp_path / "readiness_operator")
    assert readiness["provisional_timestamp_rows"] == 1
    assert readiness["timestamp_evidence_unresolved_observation_rows"] == 1
    assert readiness["trusted_clean_uncontested_rows"] == 0
    assert readiness["temporal_training_gate"] == "BLOCKED"


def test_unsafe_snapshot_path_and_unsupported_source_fail_closed(
    tmp_path: Path,
) -> None:
    inputs = _fixture_inputs(tmp_path)
    escape_path = "data/raw/../../.env"
    escape_record = dict(inputs["evidence_record"])
    escape_record["snapshot_path"] = escape_path
    escape_evidence = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "records": [escape_record],
    }
    parsed = parse_timestamp_evidence(json.dumps(escape_evidence).encode("utf-8"))
    raw_escape = {"1": {"listing_id": "1", "_snapshot_path": escape_path}}
    escape_result = evaluate_timestamp_evidence(
        raw_escape, parsed, workspace_root=tmp_path
    )
    assert escape_result["1"]["status"] == "snapshot_path_unsafe"

    unsupported = dict(inputs["evidence_record"])
    unsupported["evidence_source"] = "posting_date"
    unsupported_doc = {
        "records": [
            {
                "record_id": "capture-1",
                "listing_id": "1",
                "snapshot_path": inputs["snapshot_path"],
                "snapshot_sha256": unsupported["snapshot_sha256"],
                "acquired_at": unsupported["acquired_at"],
                "evidence_source": "posting_date",
            }
        ]
    }
    source_path = tmp_path / unsupported["source_record_path"]
    source_bytes = json.dumps(unsupported_doc).encode("utf-8")
    source_path.write_bytes(source_bytes)
    unsupported["source_record_sha256"] = _sha(source_bytes)
    unsupported_path = tmp_path / "unsupported_evidence.json"
    unsupported_path.write_text(
        json.dumps(
            {"schema_version": EVIDENCE_SCHEMA_VERSION, "records": [unsupported]}
        ),
        encoding="utf-8",
    )
    unsupported_result = evaluate_timestamp_evidence(
        {"1": {"listing_id": "1", "_snapshot_path": inputs["snapshot_path"]}},
        parse_timestamp_evidence(unsupported_path.read_bytes()),
        workspace_root=tmp_path,
    )
    assert unsupported_result["1"]["status"] == "source_not_independent"
