from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from avm.data import luna_20_dataset_version as task20


def _evidence(path: str = "evidence/listing.html") -> list[dict[str, str]]:
    return [{"path": path, "sha256": "a" * 64}]


def _row(
    oid: str,
    cluster: str,
    listing: str,
    *,
    partition: str = "train",
    project_id: str | None = None,
    asking_price_vnd: int = 100,
) -> dict:
    return {
        "observation_id": oid,
        "source_listing_id": listing,
        "property_cluster_id": cluster,
        "partition": partition,
        "project_id": project_id,
        "area_m2": 10.0,
        "asking_price_vnd": asking_price_vnd,
        "district": "Quan A",
    }


def test_strict_json_is_nfc_and_rejects_nonfinite_and_duplicate_keys(
    tmp_path: Path,
) -> None:
    serialized = task20.strict_json_bytes({"name": "Cafe\u0301", "n": 2})
    assert "Café".encode() in serialized
    with pytest.raises(ValueError):
        task20.strict_json_bytes({"not_finite": math.nan})

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"x": 1, "x": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        task20.strict_json_load(duplicate)


def test_source_linked_unprofiled_identity_is_applied_and_provenanced() -> None:
    base = [_row("obs-1", "cluster-1", "listing-1")]
    patch = {
        "source_task": "18",
        "observation_id": "obs-1",
        "field": "project_id",
        "before": None,
        "after": "batdongsan:pj20",
        "decision_status": "source_linked",
        "profile_verified": False,
        "evidence": _evidence(),
    }
    rows, changes, conflicts = task20.apply_patches(base, [patch])
    assert not conflicts
    assert rows[0]["project_id"] == "batdongsan:pj20"
    assert rows[0]["identity_linkage_quality"] == "source_linked"
    assert rows[0]["profile_verification_status"] == "unverified"
    assert changes[0]["historical_approval_changed"] is False
    assert changes[0]["evidence"][0]["sha256"] == "a" * 64
    assert rows[0]["asking_price_vnd"] == base[0]["asking_price_vnd"]


def test_patch_before_mismatch_and_overlap_are_conflicts_without_last_write_wins() -> (
    None
):
    base = [_row("obs-1", "cluster-1", "listing-1", project_id="old")]
    mismatch = {
        "observation_id": "obs-1",
        "field": "project_id",
        "before": None,
        "after": "new",
        "decision_status": "source_linked",
        "profile_verified": False,
        "evidence": _evidence(),
    }
    rows, changes, conflicts = task20.apply_patches(base, [mismatch])
    assert rows[0]["project_id"] == "old"
    assert not changes
    assert conflicts[0]["type"] == "patch_before_mismatch"

    base[0]["project_id"] = None
    first = {**mismatch, "before": None, "after": "new-a"}
    second = {**mismatch, "before": None, "after": "new-b", "source_task": "19"}
    rows, changes, conflicts = task20.apply_patches(base, [first, second])
    assert rows[0]["project_id"] is None
    assert not changes
    assert conflicts[0]["type"] == "overlapping_patches_disagree"

    accepted = {
        **first,
        "after": "source-linked",
        "decision_status": "source_linked",
        "source_task": "18",
    }
    unresolved = {
        **first,
        "after": "candidate-unresolved",
        "decision_status": "review_required",
        "source_task": "19",
    }
    rows, changes, conflicts = task20.apply_patches(
        [_row("obs-1", "cluster-1", "listing-1")],
        [accepted, unresolved],
    )
    assert rows[0]["project_id"] is None
    assert not changes
    assert conflicts[0]["type"] == "accepted_identity_overlaps_unresolved_candidate"


def test_project_identity_conflicts_within_cluster_are_not_applied() -> None:
    base = [
        _row("obs-1", "cluster-shared", "listing-1"),
        _row("obs-2", "cluster-shared", "listing-2"),
    ]
    patches = [
        {
            "observation_id": oid,
            "field": "project_id",
            "before": None,
            "after": project,
            "decision_status": "source_linked",
            "profile_verified": False,
            "evidence": _evidence(),
        }
        for oid, project in (("obs-1", "pj-a"), ("obs-2", "pj-b"))
    ]
    rows, changes, conflicts = task20.apply_patches(base, patches)
    assert all(row["project_id"] is None for row in rows)
    assert not changes
    assert (
        len(
            [
                row
                for row in conflicts
                if row["type"] == "project_identity_conflict_within_cluster"
            ]
        )
        == 2
    )


def test_patch_cannot_rewrite_cluster_or_partition() -> None:
    base = [_row("obs-1", "cluster-1", "listing-1")]
    patch = {
        "observation_id": "obs-1",
        "field": "property_cluster_id",
        "before": "cluster-1",
        "after": "cluster-2",
        "decision_status": "accept_for_candidate_review",
        "evidence": _evidence(),
    }
    with pytest.raises(task20.Task20Error, match="locked field"):
        task20.apply_patches(base, [patch])


def test_oof_adapter_includes_source_linked_project_without_own_target() -> None:
    fit_rows = [
        {
            **_row(
                f"fit-{index}",
                f"cluster-{index}",
                f"listing-{index}",
                project_id="pj-source",
                asking_price_vnd=100 * index,
            ),
            "identity_linkage_quality": "source_linked",
            "profile_verification_status": "unverified",
        }
        for index in range(1, 6)
    ]
    query = {
        **_row(
            "query",
            "cluster-query",
            "listing-query",
            project_id="pj-source",
            asking_price_vnd=9_999_999,
        ),
        "identity_linkage_quality": "source_linked",
        "profile_verification_status": "unverified",
    }
    result = task20.build_feature_block(fit_rows, [query], fit_scope="train_oof")[0]
    features = result["features"]
    assert features["project_id_category"] == "pj-source"
    assert features["project_support_clusters_log1p"] == pytest.approx(math.log1p(5))
    assert features["project_reference_ppsqm"] == pytest.approx(30.0)
    assert features["district_category"] == "Quan A"
    assert set(features) == {
        "district_category",
        "project_id_category",
        "project_support_clusters_log1p",
        "project_reference_ppsqm",
    }
    assert "asking_price_vnd" not in features
    assert "source_listing_id" not in features
    assert "property_cluster_id" not in features


def test_validation_features_apply_train_fit_and_reject_test_or_cluster_overlap() -> (
    None
):
    fit_rows = [
        _row(
            f"train-{i}",
            f"cluster-{i}",
            f"listing-{i}",
            project_id="pj1",
            asking_price_vnd=1000 + i,
        )
        for i in range(5)
    ]
    for row in fit_rows:
        row["profile_verification_status"] = "verified"
        row["identity_linkage_quality"] = "verified_explicit"
    validation = _row(
        "val-1",
        "cluster-val",
        "listing-val",
        partition="validation",
        project_id="pj1",
        asking_price_vnd=10,
    )
    validation["profile_verification_status"] = "verified"
    validation["identity_linkage_quality"] = "verified_explicit"
    first = task20.build_feature_block(
        fit_rows, [validation], fit_scope="train_to_validation"
    )[0]
    validation["asking_price_vnd"] = 9_999_999
    second = task20.build_feature_block(
        fit_rows, [validation], fit_scope="train_to_validation"
    )[0]
    assert first == second
    assert first["fit_scope"] == "train_to_validation"

    test_row = {**validation, "partition": "test"}
    with pytest.raises(task20.Task20Error, match="forbidden partition"):
        task20.build_feature_block(
            fit_rows, [test_row], fit_scope="train_to_validation"
        )
    leaked = {**validation, "property_cluster_id": fit_rows[0]["property_cluster_id"]}
    with pytest.raises(task20.Task20Error, match="cluster leakage"):
        task20.build_feature_block(fit_rows, [leaked], fit_scope="train_to_validation")


def test_verified_profile_without_identity_linkage_does_not_enter_project_support() -> (
    None
):
    fit_rows = [
        {
            **_row(
                f"fit-{index}",
                f"cluster-{index}",
                f"listing-{index}",
                project_id="pj-unlinked",
            ),
            "profile_verification_status": "verified",
        }
        for index in range(1, 6)
    ]
    query = {
        **_row("query", "cluster-query", "listing-query", project_id="pj-unlinked"),
        "profile_verification_status": "verified",
    }
    result = task20.build_feature_block(fit_rows, [query], fit_scope="train_oof")[0][
        "features"
    ]
    assert result["project_id_category"] == "__MISSING__"
    assert result["project_support_clusters_log1p"] == 0.0


def test_text_correlated_supported_identity_is_distinct_and_enters_feature_block() -> (
    None
):
    fit_rows = [
        {
            **_row(
                f"fit-{index}",
                f"cluster-{index}",
                f"listing-{index}",
                project_id="pj-text-reviewed",
                asking_price_vnd=100 * index,
            ),
            "identity_linkage_quality": "text_correlated_supported",
            "profile_verification_status": "verified",
        }
        for index in range(1, 6)
    ]
    query = {
        **_row(
            "query",
            "cluster-query",
            "listing-query",
            project_id="pj-text-reviewed",
        ),
        "identity_linkage_quality": "text_correlated_supported",
        "profile_verification_status": "verified",
    }
    result = task20.build_feature_block(fit_rows, [query], fit_scope="train_oof")[0][
        "features"
    ]
    assert result["project_id_category"] == "pj-text-reviewed"
    assert result["project_support_clusters_log1p"] == pytest.approx(math.log1p(5))


def test_parent_project_identity_is_read_from_nested_f1_values() -> None:
    parent = {
        **_row("obs-nested", "cluster-nested", "listing-nested"),
        "f1_values": {"project_id": "batdongsan:pj-nested"},
        "f1_provenance": {
            "project_id": {
                "value": "batdongsan:pj-nested",
                "resolution_status": task20.VERIFIED_EXPLICIT_PROJECT_STATUS,
            }
        },
        "f1_adaptation": {"project_id": {"treatment": "verified_project"}},
    }
    parent.pop("project_id")
    assert "project_id" not in parent
    working = task20._parent_working_rows([parent])[0]
    assert working["project_id"] == "batdongsan:pj-nested"
    assert working["identity_linkage_quality"] == "verified_explicit"
    assert parent["f1_values"]["project_id"] == "batdongsan:pj-nested"


def test_handoff_manifest_and_output_are_hash_verified(tmp_path: Path) -> None:
    run_dir = tmp_path / "explicit_run"
    run_dir.mkdir()
    output = run_dir / "candidate.json"
    task20.write_json(output, {"records": []})
    output_sha = task20.sha256_file(output)
    manifest = {
        "schema_version": "sample.manifest.v1",
        "task_id": "18_source_linked_project_identity",
        "outputs": [{"path": "explicit_run/candidate.json", "sha256": output_sha}],
    }
    manifest_path = run_dir / "manifest.json"
    task20.write_json(manifest_path, manifest)
    handoff = {
        "schema_version": "sample.handoff.v1",
        "task_id": "18_source_linked_project_identity",
        "manifest_path": "explicit_run/manifest.json",
        "manifest_sha256": task20.sha256_file(manifest_path),
    }
    handoff_path = run_dir / "handoff.json"
    task20.write_json(handoff_path, handoff)

    bundle = task20.verify_handoff_bundle(
        "18", handoff_path, task20.sha256_file(handoff_path), tmp_path
    )
    path, value = task20.verified_output(bundle, "candidate.json")
    assert path == output
    assert value == {"records": []}
    assert bundle["used_outputs"]["candidate.json"]["sha256"] == output_sha


def test_task18_and_task16b_patch_lanes_allow_distinct_fields_on_same_observation() -> (
    None
):
    result = task20._patch_lane_compatibility(
        [
            {
                "observation_id": "obs-1",
                "field": "project_id",
                "decision_status": "source_linked",
            }
        ],
        [
            {
                "observation_id": "obs-1",
                "field": "district_legacy_candidate",
                "decision_status": "accept_for_candidate_review",
            }
        ],
    )
    assert result["observations_touched_by_both_lanes"] == 1
    assert result["same_observation_same_field_conflicts"] == 0
    assert result["field_namespaces_disjoint"] is True


def test_task16b_cannot_patch_canonical_district_field() -> None:
    with pytest.raises(task20.Task20Error, match="separate legacy-district"):
        task20._patch_lane_compatibility(
            [
                {
                    "observation_id": "obs-1",
                    "field": "project_id",
                }
            ],
            [
                {
                    "observation_id": "obs-1",
                    "field": "district",
                }
            ],
        )


def test_target_free_handoff_output_refuses_price_payload_before_json_parse(
    tmp_path: Path,
) -> None:
    output = tmp_path / "overlay.json"
    output.write_text('{"asking_price_vnd": 123}', encoding="utf-8")
    bundle = {
        "role": "18",
        "root": tmp_path,
        "outputs": {"overlay.json": (output, task20.sha256_file(output))},
    }
    with pytest.raises(task20.Task20Error, match="target/price-bearing"):
        task20._verified_target_free_output(bundle, "overlay.json")


def test_task_owned_output_hashes_include_snapshots_not_bytecode(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(b"{}\n")
    snapshot = tmp_path / "code_snapshot" / "task.py"
    snapshot.parent.mkdir()
    snapshot.write_text("# frozen task code\n", encoding="utf-8")
    pyc = tmp_path / "ignored.pyc"
    pyc.write_bytes(b"not-python-bytecode")
    hashes = task20._output_hashes(tmp_path)
    assert hashes == {
        "artifact.json": hashlib.sha256(b"{}\n").hexdigest(),
        "code_snapshot/task.py": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    }
