import hashlib
import json

import pytest

import scripts.build_avm_snapshot_cohort as cohort_cli
from avm.modeling.price_area_audit_gate import canonical_audit_record_sha256


def _rows():
    return [
        {
            "observation_id": f"obs-{index}",
            "source": "batdongsan",
            "source_listing_id": f"listing-{index}",
            "property_cluster_id": f"cluster-{index}",
            "city": "Hanoi" if index < 30 else "Da Nang",
            "avm_eligibility": "clean",
            "target_quality": "clean",
            "identity_status": "singleton_unverified",
            "observation_type": "confirmed_unit",
            "price_quality": "valid",
            "price_outlier_reason": None,
            "quality_reason": None,
            "asking_price_vnd": 2_000_000_000,
            "area_m2": 50,
            "district": "A",
            "bedrooms": 2,
            "bathrooms": 1,
            "provenance": {"raw_snapshot_path": f"data/raw/{index}.html"},
        }
        for index in range(60)
    ]


def _approved_decision(audit_record):
    source = audit_record["source"]
    return {
        "observation_id": audit_record["observation_id"],
        "audit_record_sha256": canonical_audit_record_sha256(audit_record),
        "decision": "keep",
        "approval_status": "approved",
        "labels": [],
        "review_method": "leader_source_review",
        "confidence": "high",
        "reason": "Approved after checking the archived listing.",
        "evidence": [
            {
                "source_type": "listing_html",
                "snapshot_path": source["snapshot_path"],
                "snapshot_sha256": source["snapshot_sha256"],
                "excerpt": "Listing states a single apartment sale.",
                "selector_or_context": "main article",
            }
        ],
        "approved_by": "leader-reviewer",
        "approved_at": "2026-10-02T12:00:00+07:00",
    }


def _proposed_decision(audit_record):
    result = _approved_decision(audit_record)
    result.update(
        {
            "decision": "keep",
            "approval_status": "proposed",
            "review_method": "agent_source_review",
        }
    )
    result.pop("approved_by")
    result.pop("approved_at")
    return result


def test_cli_merges_partial_source_decisions_over_full_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(cohort_cli, "WORKSPACE_ROOT", tmp_path)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    rows = _rows()
    dataset_path = candidate / "modeling_dataset.json"
    dataset_path.write_text(
        json.dumps({"records": rows}, ensure_ascii=False), encoding="utf-8"
    )
    manifest_path = candidate / "manifest.json"
    manifest_path.write_text('{"schema_version":"fixture-v1"}', encoding="utf-8")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    audit_records = []
    for index, row in enumerate(rows):
        action = (
            "manual_review" if index == 0 else "quarantine" if index == 1 else "keep"
        )
        snapshot_path = row["provenance"]["raw_snapshot_path"]
        source = {"snapshot_path": snapshot_path}
        if index < 2:
            html_path = tmp_path / snapshot_path
            html_path.parent.mkdir(parents=True, exist_ok=True)
            html_path.write_text(f"listing {index}", encoding="utf-8")
            digest = hashlib.sha256(html_path.read_bytes()).hexdigest()
            source.update(
                {
                    "snapshot_sha256": digest,
                    "html_sha256_verified": digest,
                    "html_trace_status": "html_sha256_verified",
                }
            )
        audit_records.append(
            {
                "observation_id": row["observation_id"],
                "listing_id": row["source_listing_id"],
                "observation_type": row["observation_type"],
                "quality_class": row["avm_eligibility"],
                "price_quality": row["price_quality"],
                "price_outlier_reason": None,
                "quality_reason": None,
                "current": {
                    "total_price_vnd": row["asking_price_vnd"],
                    "area_m2": row["area_m2"],
                },
                "review": {
                    "suggested_action": action,
                    "suspected_causes": ["source_signal"] if index < 2 else [],
                    "confidence": "medium",
                },
                "source": source,
            }
        )
    audit = {
        "schema_version": "avm-candidate-price-area-semantics-audit-v1",
        "scope": {"observations_scanned": len(rows)},
        "candidate": {
            "rows": len(rows),
            "manifest_sha256": manifest_sha256,
        },
        "records": audit_records,
    }
    audit_path = tmp_path / "price_area_audit.json"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    decisions = {
        "schema_version": "avm-source-review-decisions-v1",
        "candidate_manifest_sha256": manifest_sha256,
        "modeling_dataset_sha256": hashlib.sha256(
            dataset_path.read_bytes()
        ).hexdigest(),
        "price_area_audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "records": [
            _approved_decision(audit_records[0]),
            _proposed_decision(audit_records[1]),
        ],
    }
    decisions_path = tmp_path / "source_review_decisions.json"
    decisions_path.write_text(json.dumps(decisions), encoding="utf-8")
    output_path = tmp_path / "output" / "cohort.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_avm_snapshot_cohort.py",
            "--input",
            str(dataset_path),
            "--price-area-audit",
            str(audit_path),
            "--source-review-decisions",
            str(decisions_path),
            "--output",
            str(output_path),
        ],
    )

    assert cohort_cli.main() == 0

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["eligible_rows"] == 59
    assert result["excluded"]["obs-1"] == ["external_quality_review"]
    assert "obs-0" not in result["excluded"]
    assert (
        result["quality_review_status"]
        == "source_decisions_validated_pending_leader_review"
    )
    assert result["decision_merge"]["policy_version"] == "avm-source-review-merge-v1"
    assert result["decision_merge"]["audit_hold_count"] == 2
    assert result["decision_merge"]["merged_hold_count"] == 1
    assert (
        result["source_review_decisions_sha256"]
        == hashlib.sha256(decisions_path.read_bytes()).hexdigest()
    )


def test_legacy_exclusion_cli_mode_is_not_source_review_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(cohort_cli, "WORKSPACE_ROOT", tmp_path)
    input_path = tmp_path / "modeling_dataset.json"
    input_path.write_text(json.dumps({"records": _rows()}), encoding="utf-8")
    review_path = tmp_path / "review.json"
    review_path.write_text('{"obs-0":"legacy note"}', encoding="utf-8")
    output_path = tmp_path / "cohort.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_avm_snapshot_cohort.py",
            "--input",
            str(input_path),
            "--review-exclusions",
            str(review_path),
            "--output",
            str(output_path),
        ],
    )

    assert cohort_cli.main() == 0

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert (
        result["quality_review_status"]
        == "legacy_review_exclusions_unverified_diagnostic"
    )
    assert result["source_review_decisions_sha256"] is None


def test_partition_overlap_audit_rejects_cluster_and_listing_identity_leakage():
    partitions = {
        "train": {"b_ids": ["obs-a"]},
        "validation": {"b_ids": []},
        "test": {"b_ids": ["obs-b"]},
    }
    rows = [
        {
            "observation_id": "obs-a",
            "source": "batdongsan",
            "source_listing_id": "listing-a",
            "property_cluster_id": "cluster-shared",
        },
        {
            "observation_id": "obs-b",
            "source": "batdongsan",
            "source_listing_id": "listing-b",
            "property_cluster_id": "cluster-shared",
        },
    ]

    with pytest.raises(ValueError, match="Property cluster crosses"):
        cohort_cli._partition_overlap_summary({"partitions": partitions}, rows)

    rows[1]["property_cluster_id"] = "cluster-b"
    rows[1]["source_listing_id"] = "listing-a"
    with pytest.raises(ValueError, match="Source listing crosses"):
        cohort_cli._partition_overlap_summary({"partitions": partitions}, rows)
