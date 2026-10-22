"""Safety guards for the review's DEV-only quality-flag lookup."""

import json

import pytest

from scripts.review_data_v2_current_checkpoint import FLAG, dev_flags


def test_flag_lookup_never_decodes_outside_dev_record(tmp_path, monkeypatch):
    path = tmp_path / "audit.json"
    path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "observation_id": "heldout",
                        "target_vnd": "DO_NOT_DECODE",
                        "review": {"suspected_causes": [FLAG]},
                    },
                    {
                        "observation_id": "dev_flag",
                        "review": {"suspected_causes": [FLAG]},
                    },
                    {
                        "observation_id": "dev_other",
                        "review": {"suspected_causes": ["another_flag"]},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loads = json.loads

    def guarded_loads(payload, *args, **kwargs):
        if isinstance(payload, bytes) and b"DO_NOT_DECODE" in payload:
            pytest.fail("protected target record was JSON-decoded")
        return loads(payload, *args, **kwargs)

    monkeypatch.setattr(json, "loads", guarded_loads)
    flags, access = dev_flags(path, {"dev_flag", "dev_other"})
    assert flags == {"dev_flag"}
    assert access["dev_records_decoded"] == 2
    assert access["outside_dev_records_decoded"] == 0


def test_flag_lookup_fails_closed_on_duplicate_or_missing_dev_id(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(
        json.dumps({"records": [{"observation_id": "a"}, {"observation_id": "a"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate_dev_audit_id"):
        dev_flags(path, {"a"})
    path.write_text(
        json.dumps({"records": [{"observation_id": "a"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="dev_audit_coverage_mismatch"):
        dev_flags(path, {"a", "b"})
