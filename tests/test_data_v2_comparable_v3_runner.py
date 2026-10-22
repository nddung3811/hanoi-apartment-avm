import json

import pytest

from scripts.run_data_v2_comparable_v3 import _validate_fit_gates


def test_fit_runner_stops_on_unfrozen_protocol_before_other_gates(tmp_path):
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"status": "DRAFT"}), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol_not_frozen"):
        _validate_fit_gates(
            protocol_path=protocol,
            preflight_path=tmp_path / "not-created-preflight.json",
            reviewer_gate_path=tmp_path / "not-created-reviewer.json",
            root_gate_path=tmp_path / "not-created-root.json",
        )
