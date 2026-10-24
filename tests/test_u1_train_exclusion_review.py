from copy import deepcopy
import hashlib
from types import SimpleNamespace

import pytest

from scripts.run_u1_train_exclusion_review import (
    ARMS,
    exclusion_ids,
    filtered_train,
    run,
    select_arm,
    verify_fit_rows,
    same_code,
)


def fixture():
    partitions = {
        "train": [
            dict(observation_id=f"t{i}", asking_price_vnd=25e9, area_m2=100)
            for i in range(28)
        ],
        "validation": [dict(observation_id="v", asking_price_vnd=25e9, area_m2=100)],
        "test": [dict(observation_id="q", asking_price_vnd=25e9, area_m2=100)],
    }
    audit, review = {"records": []}, {"corrections": [], "decisions": []}
    for partition, rows in partitions.items():
        for row in rows:
            oid = row["observation_id"]
            audit["records"].append(
                dict(
                    observation_id=oid,
                    partition=partition,
                    snapshot_sha256="snapshot",
                    price_vnd=row["asking_price_vnd"],
                    area_m2=row["area_m2"],
                    flags=["proxy"],
                )
            )
            review["decisions"].append(
                dict(
                    observation_id=oid,
                    partition=partition,
                    snapshot_sha256="snapshot",
                    reason="Source pair remains ambiguous",
                    decision="retain_supported_pair"
                    if oid in {"v", "t27"}
                    else "retain_unresolved",
                )
            )
    return partitions, audit, review


def test_code_comparison_allows_only_checkout_newlines(tmp_path):
    path = tmp_path / "model.py"
    path.write_bytes(b"x = 1\r\ny = 2\r\n")
    assert same_code(path, hashlib.sha256(b"x = 1\ny = 2\n").hexdigest())
    assert not same_code(path, hashlib.sha256(b"x = 3\ny = 2\n").hexdigest())


def test_overlay_excludes_exactly_27_train_ids_and_mutates_nothing():
    partitions, audit, review = fixture()
    original = deepcopy(partitions)
    excluded = exclusion_ids(partitions, audit, review)
    assert len(excluded) == 27
    assert "q" not in excluded
    assert [r["observation_id"] for r in filtered_train(partitions, excluded)] == [
        "t27"
    ]
    assert partitions == original


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda a, r: r["decisions"].append(r["decisions"][0]), "Duplicate or unknown"),
        (
            lambda a, r: r["decisions"][0].update(partition="validation"),
            "partition differs",
        ),
        (lambda a, r: a["records"][0].update(price_vnd=26e9), "evidence or partition"),
        (lambda a, r: r["corrections"].append({"price_vnd": 24e9}), "values unchanged"),
        (
            lambda a, r: r["decisions"][0].update(decision="retain_supported_pair"),
            "exactly 27",
        ),
        (lambda a, r: r["decisions"].pop(), "cover exactly"),
    ],
)
def test_overlay_rejects_changed_scope_or_evidence(change, message):
    partitions, audit, review = fixture()
    change(audit, review)
    with pytest.raises(ValueError, match=message):
        exclusion_ids(partitions, audit, review)


@pytest.mark.parametrize("excluded", [["v"], ["t0", "t0"]])
def test_filter_cannot_remove_holdout_or_duplicate_ids(excluded):
    partitions, _, _ = fixture()
    with pytest.raises(ValueError, match="original train IDs"):
        filtered_train(partitions, excluded)


def test_fitter_membership_check_catches_reintroduced_excluded_donor():
    with pytest.raises(ValueError, match="Fit membership"):
        verify_fit_rows([{"observation_id": "t0"}], ["t0"], ["t0"])


def test_selection_uses_all_four_validation_maes_with_conservative_ties():
    scores = {name: {"MAE_VND": 100, "MdAPE_percent": 1} for name in ARMS}
    assert select_arm(scores).startswith("original_")
    scores["excluded27_u1"]["MAE_VND"] = 99
    scores["excluded27_u1"]["MdAPE_percent"] = 10
    assert select_arm(scores) == "excluded27_u1"
    scores["excluded27_u1"]["MAE_VND"] = float("nan")
    with pytest.raises(ValueError, match="finite validation"):
        select_arm(scores)


def test_evaluation_cannot_restart_or_retrain_after_test_marker(tmp_path, monkeypatch):
    from scripts import run_u1_train_exclusion_review as runner

    (tmp_path / "evaluation_started.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner, "load_historical_cohort", lambda _: pytest.fail("Must not fit again")
    )
    with pytest.raises(FileExistsError, match="already started"):
        run(SimpleNamespace(stage="evaluate", output=tmp_path))
