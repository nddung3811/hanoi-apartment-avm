import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CODE_ARTIFACT = ROOT / "reports/avm/data_qa/run_20261013/full_population_integrity_attempt_001/qa_final_freeze_attempt_008/evaluate_avm_scope10216_source_qa_v1_compat_7c32a794.py"
consumer = types.ModuleType("scope10216_compat_evaluator_test")
consumer.__file__ = str(ROOT / "scripts/evaluate_avm_scope10216_source_qa_v1.py")
exec(compile(CODE_ARTIFACT.read_bytes(), consumer.__file__, "exec"), consumer.__dict__)
rules = consumer.rules


def _row(i: int) -> dict:
    return {
        "record_index": i,
        "byte_start": i * 10,
        "byte_end": i * 10 + 9,
        "observation_id": f"obs-{i:05d}",
        "property_cluster_id": None,
        "source_listing_id": None,
        "heldout_masked": False,
        "source_sha256": consumer.SOURCE_SHA256,
    }


def test_optional_omission_normalizes_to_canonical_96_keys():
    row = _row(0)
    obs, index, normalized = consumer.normalize_covariate_line(
        json.dumps(row).encode(), {"obs-00000"}
    )
    assert (obs, index) == ("obs-00000", 0)
    assert set(normalized) == rules.COVARIATE_ROW_KEYS
    assert normalized["area_m2"] is None


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda row: row.update(unexpected_key=1), "covariate_unknown_keys"),
        (lambda row: row.pop("record_index"), "covariate_identity_invalid"),
        (lambda row: row.pop("source_listing_id"), "covariate_required_keys_missing"),
    ],
)
def test_invalid_keys_and_missing_required_fields_fail(mutate, error):
    row = _row(0)
    mutate(row)
    with pytest.raises(ValueError, match=error):
        consumer.normalize_covariate_line(json.dumps(row).encode(), {"obs-00000"})


def test_exact_scope_ids_pass_and_extra_or_missing_id_fails(tmp_path):
    ids = {f"obs-{i:05d}" for i in range(10216)}
    packet = tmp_path / "covariates.jsonl"
    packet.write_text(
        "".join(json.dumps(_row(i)) + "\n" for i in range(10216)),
        encoding="utf-8",
    )
    by_obs = consumer.read_scope_covariates(packet, ids)
    assert len(by_obs) == 10216
    assert consumer.id_hash(set(by_obs)) == consumer.id_hash(ids)

    with packet.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(_row(10216)) + "\n")
    projected = consumer.read_scope_covariates(packet, ids)
    assert set(projected) == ids  # Out-of-scope source IDs are skipped.

    packet.write_text(
        "".join(json.dumps(_row(i)) + "\n" for i in range(10215)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="covariate_scope_identity_set_mismatch"):
        consumer.read_scope_covariates(packet, ids)


def test_target_field_coverage_branch_uses_reviewed_heldout_allowlist():
    allowed = consumer.heldout_base.FIELD_ALLOWLIST
    synthetic_row = {"field_coverage": {key: "PRESENT" for key in allowed}}
    assert consumer.target_field_coverage_matches(synthetic_row)
    synthetic_row["field_coverage"]["unexpected"] = "PRESENT"
    assert not consumer.target_field_coverage_matches(synthetic_row)


def test_overlay_missing_history_matches_only_empty_target_history():
    target = {
        "current_population_group": "new_proxy",
        "selected_for_development": True,
        "current_status": "CURRENT_MEMBERSHIP",
        "applied_correction_history": [],
    }
    overlay = {
        "current_population_group": "new_proxy",
        "selected_for_development": True,
        "current_status": "CURRENT_MEMBERSHIP",
    }
    assert consumer.current_overlay_matches_target(target, overlay)

    target["applied_correction_history"] = [{"status": "APPLIED"}]
    assert not consumer.current_overlay_matches_target(target, overlay)
