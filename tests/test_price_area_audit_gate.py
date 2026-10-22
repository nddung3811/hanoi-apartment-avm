import hashlib
from copy import deepcopy

import pytest

from avm.modeling.price_area_audit_gate import (
    canonical_audit_record_sha256,
    merge_source_review_decisions,
    review_overlay_from_audit,
)
from avm.modeling.snapshot_cohort import exclusion_reasons

MANIFEST_SHA256 = "a" * 64
DATASET_SHA256 = "b" * 64
AUDIT_SHA256 = "c" * 64
DECISIONS_SHA256 = "d" * 64


def _fixture(tmp_path, actions=None):
    actions = actions or ("manual_review", "quarantine", "manual_review")
    rows = []
    records = []
    for index, action in enumerate(actions):
        observation_id = f"{index}:confirmed_unit"
        snapshot_path = f"data/raw/{index}.html"
        html_path = tmp_path / snapshot_path
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html = f"<html><body>listing {index}</body></html>".encode()
        html_path.write_bytes(html)
        digest = hashlib.sha256(html).hexdigest()
        row = {
            "observation_id": observation_id,
            "source_listing_id": str(index),
            "property_cluster_id": f"cluster-{index}",
            "observation_type": "confirmed_unit",
            "avm_eligibility": "clean",
            "target_quality": "clean",
            "identity_status": "singleton_unverified",
            "price_quality": "valid",
            "price_outlier_reason": None,
            "quality_reason": None,
            "asking_price_vnd": 2_000_000_000 + index,
            "area_m2": 50.0,
            "provenance": {"raw_snapshot_path": snapshot_path},
        }
        rows.append(row)
        source = {"snapshot_path": snapshot_path}
        if action != "keep":
            source.update(
                {
                    "html_trace_status": "html_sha256_verified",
                    "html_sha256_verified": digest,
                    "snapshot_sha256": digest,
                }
            )
        records.append(
            {
                "observation_id": observation_id,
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
                    "suspected_causes": ["source_signal"] if action != "keep" else [],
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
            "manifest_sha256": MANIFEST_SHA256,
        },
        "records": records,
    }
    return rows, audit


def _decision(audit_record, *, action="keep", status="proposed", labels=None):
    source = audit_record["source"]
    record = {
        "observation_id": audit_record["observation_id"],
        "audit_record_sha256": canonical_audit_record_sha256(audit_record),
        "decision": action,
        "approval_status": status,
        "labels": labels or [],
        "review_method": "agent_source_review",
        "confidence": "medium",
        "reason": "Archived listing HTML supports this source decision.",
        "evidence": [
            {
                "source_type": "listing_html",
                "snapshot_path": source["snapshot_path"],
                "snapshot_sha256": source["snapshot_sha256"],
                "excerpt": "Đã đối chiếu nội dung tin.",
                "selector_or_context": "main article",
            }
        ],
    }
    if status == "approved":
        record["approved_by"] = "leader-reviewer"
        record["approved_at"] = "2026-10-02T12:00:00+07:00"
    return record


def _decision_file(records):
    return {
        "schema_version": "avm-source-review-decisions-v1",
        "candidate_manifest_sha256": MANIFEST_SHA256,
        "modeling_dataset_sha256": DATASET_SHA256,
        "price_area_audit_sha256": AUDIT_SHA256,
        "records": records,
    }


def _merge(tmp_path, rows, audit, decisions):
    audit_overlay, audit_summary = review_overlay_from_audit(
        audit, rows, workspace_root=tmp_path
    )
    assert audit_summary["audit_rows"] == len(rows)
    return merge_source_review_decisions(
        decisions,
        audit,
        rows,
        audit_overlay,
        workspace_root=tmp_path,
        candidate_manifest_sha256=MANIFEST_SHA256,
        modeling_dataset_sha256=DATASET_SHA256,
        price_area_audit_sha256=AUDIT_SHA256,
        source_review_decisions_sha256=DECISIONS_SHA256,
    )


def test_partial_approved_keep_does_not_drop_other_audit_holds(tmp_path):
    rows, audit = _fixture(tmp_path)
    decisions = _decision_file([_decision(audit["records"][0], status="approved")])

    overlay, summary = _merge(tmp_path, rows, audit, decisions)

    assert set(overlay) == {"1:confirmed_unit", "2:confirmed_unit"}
    assert summary["audit_hold_count"] == 3
    assert summary["merged_hold_count"] == 2
    assert summary["unresolved_audit_hold_ids"] == [
        "1:confirmed_unit",
        "2:confirmed_unit",
    ]


def test_proposed_keep_remains_held_for_leader_review(tmp_path):
    rows, audit = _fixture(tmp_path)
    decisions = _decision_file([_decision(audit["records"][0], action="keep")])

    overlay, summary = _merge(tmp_path, rows, audit, decisions)

    assert overlay["0:confirmed_unit"]["decision"] == "manual_review"
    assert "external_quality_review" in exclusion_reasons(rows[0], overlay)
    assert summary["proposed_pending_count"] == 1
    assert summary["source_decision_pending_ids"] == ["0:confirmed_unit"]
    assert summary["audit_pending_count"] == 3
    assert "0:confirmed_unit" in summary["audit_pending_ids"]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("avm_eligibility", "proxy", "avm_not_clean"),
        ("target_quality", "review", "target_not_clean"),
        ("identity_status", "review_pending", "identity_unresolved"),
    ],
)
def test_approved_keep_does_not_bypass_other_cohort_gates(
    tmp_path, field, value, reason
):
    rows, audit = _fixture(tmp_path)
    rows[0][field] = value
    if field == "avm_eligibility":
        audit["records"][0]["quality_class"] = value
    decisions = _decision_file([_decision(audit["records"][0], status="approved")])

    overlay, _summary = _merge(tmp_path, rows, audit, decisions)

    assert "0:confirmed_unit" not in overlay
    assert reason in exclusion_reasons(rows[0], overlay)


@pytest.mark.parametrize("label", ["source_confirmed_high_end", "secondary_inventory"])
def test_extreme_source_labels_stay_outside_cohort_even_after_approved_keep(
    tmp_path, label
):
    rows, audit = _fixture(tmp_path)
    decisions = _decision_file(
        [_decision(audit["records"][0], status="approved", labels=[label])]
    )

    overlay, summary = _merge(tmp_path, rows, audit, decisions)

    assert overlay["0:confirmed_unit"]["decision"] == "quarantine"
    assert "external_quality_review" in exclusion_reasons(rows[0], overlay)
    assert summary["train_exclusion_label_ids"] == ["0:confirmed_unit"]


def test_approved_keep_can_add_an_extreme_label_without_releasing_audit_hold(
    tmp_path,
):
    rows, audit = _fixture(tmp_path)
    audit["records"][0]["review"]["suggested_action"] = "keep"
    audit["records"][0]["review"]["suspected_causes"] = []
    decisions = _decision_file(
        [
            _decision(
                audit["records"][0],
                status="approved",
                labels=["source_confirmed_high_end"],
            )
        ]
    )

    overlay, _summary = _merge(tmp_path, rows, audit, decisions)

    assert overlay["0:confirmed_unit"]["decision"] == "quarantine"
    assert "external_quality_review" in exclusion_reasons(rows[0], overlay)


def test_source_html_bytes_are_rechecked_when_decision_is_merged(tmp_path):
    rows, audit = _fixture(tmp_path)
    audit_overlay, _summary = review_overlay_from_audit(
        audit, rows, workspace_root=tmp_path
    )
    (tmp_path / audit["records"][0]["source"]["snapshot_path"]).write_text(
        "changed", encoding="utf-8"
    )
    decisions = _decision_file([_decision(audit["records"][0])])

    with pytest.raises(ValueError, match="HTML SHA-256 mismatch"):
        merge_source_review_decisions(
            decisions,
            audit,
            rows,
            audit_overlay,
            workspace_root=tmp_path,
            candidate_manifest_sha256=MANIFEST_SHA256,
            modeling_dataset_sha256=DATASET_SHA256,
            price_area_audit_sha256=AUDIT_SHA256,
            source_review_decisions_sha256=DECISIONS_SHA256,
        )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (
            lambda records: records.append(deepcopy(records[0])),
            "Duplicate source review",
        ),
        (
            lambda records: records[0].update(observation_id="unknown"),
            "Unknown source review observation",
        ),
        (
            lambda records: records[0].update(decision="approve"),
            "Unknown source review action",
        ),
        (
            lambda records: records[0].update(approval_status="accepted"),
            "Unknown source review approval",
        ),
        (
            lambda records: records[0].update(audit_record_sha256="0" * 64),
            "audit-record SHA-256 mismatch",
        ),
        (
            lambda records: records[0].update(labels=["other"]),
            "Unknown or duplicate source review labels",
        ),
        (
            lambda records: records[0].update(evidence=[]),
            "Missing source decision evidence",
        ),
        (
            lambda records: records[0]["evidence"][0].update(
                snapshot_path="wrong.html"
            ),
            "Source decision evidence does not match audit",
        ),
    ],
)
def test_invalid_source_decisions_fail_closed(tmp_path, mutate, message):
    rows, audit = _fixture(tmp_path)
    decisions = _decision_file([_decision(audit["records"][0])])
    mutate(decisions["records"])

    with pytest.raises(ValueError, match=message):
        _merge(tmp_path, rows, audit, decisions)


@pytest.mark.parametrize("field", ["approved_by", "approved_at"])
def test_approved_decision_requires_reviewer_and_timezone(tmp_path, field):
    rows, audit = _fixture(tmp_path)
    record = _decision(audit["records"][0], status="approved")
    if field == "approved_at":
        record[field] = "2026-10-02T12:00:00"
    else:
        record.pop(field)
    decisions = _decision_file([record])

    with pytest.raises(
        ValueError, match=field if field == "approved_by" else "timezone"
    ):
        _merge(tmp_path, rows, audit, decisions)


@pytest.mark.parametrize(
    "hash_key, expected, message",
    [
        ("candidate_manifest_sha256", "e" * 64, "candidate_manifest_sha256 mismatch"),
        ("modeling_dataset_sha256", "e" * 64, "modeling_dataset_sha256 mismatch"),
        ("price_area_audit_sha256", "e" * 64, "price_area_audit_sha256 mismatch"),
    ],
)
def test_old_input_hashes_are_rejected(tmp_path, hash_key, expected, message):
    rows, audit = _fixture(tmp_path)
    decisions = _decision_file([_decision(audit["records"][0])])
    decisions[hash_key] = expected

    with pytest.raises(ValueError, match=message):
        _merge(tmp_path, rows, audit, decisions)


def test_decision_manifest_must_match_manifest_named_by_audit(tmp_path):
    rows, audit = _fixture(tmp_path)
    new_manifest_sha256 = "e" * 64
    decisions = _decision_file([_decision(audit["records"][0])])
    decisions["candidate_manifest_sha256"] = new_manifest_sha256
    audit_overlay, _summary = review_overlay_from_audit(
        audit, rows, workspace_root=tmp_path
    )

    with pytest.raises(ValueError, match="audit manifest SHA-256"):
        merge_source_review_decisions(
            decisions,
            audit,
            rows,
            audit_overlay,
            workspace_root=tmp_path,
            candidate_manifest_sha256=new_manifest_sha256,
            modeling_dataset_sha256=DATASET_SHA256,
            price_area_audit_sha256=AUDIT_SHA256,
            source_review_decisions_sha256=DECISIONS_SHA256,
        )


def test_snapshot_path_outside_workspace_is_rejected(tmp_path):
    rows, audit = _fixture(tmp_path)
    audit["records"][0]["source"]["snapshot_path"] = "../outside.html"
    rows[0]["provenance"]["raw_snapshot_path"] = "../outside.html"
    (tmp_path.parent / "outside.html").write_text("outside", encoding="utf-8")

    with pytest.raises(ValueError, match="escapes workspace"):
        review_overlay_from_audit(audit, rows, workspace_root=tmp_path)


def test_audit_data_mismatch_is_rejected(tmp_path):
    rows, audit = _fixture(tmp_path)
    audit["records"][0]["current"]["total_price_vnd"] += 1

    with pytest.raises(ValueError, match="value mismatch"):
        review_overlay_from_audit(audit, rows, workspace_root=tmp_path)
