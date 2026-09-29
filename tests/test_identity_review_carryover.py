"""Offline identity review carryover proposals remain fail-closed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from avm.identity_review_carryover import (
    IdentityCarryoverInputError,
    build_carryover_audit,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _frozen_digest(rows: list[dict]) -> str:
    ordered = sorted(rows, key=lambda row: str(row["listing_id"]))
    payload = json.dumps(ordered, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _row(
    listing_id: str,
    *,
    project: str = "Demo Tower",
    title: str = "Căn hộ Demo Tower 2PN",
    description: str = "Bán căn hộ Demo Tower, tầng 12.",
    latitude: float | None = 21.0,
    longitude: float | None = 105.0,
    asking_price_vnd: int | None = 4_000_000_000,
    building_tower: str | None = "A",
    floor: str | None = "12",
    snapshot_path: str | None = None,
) -> dict:
    return {
        "listing_id": listing_id,
        "project": project,
        "area_m2": 80.0,
        "bedrooms": 2,
        "bathrooms": 2,
        "title": title,
        "description": description,
        "latitude": latitude,
        "longitude": longitude,
        "asking_price_vnd": asking_price_vnd,
        "price_text": "4 tỷ",
        "building_tower": building_tower,
        "floor": floor,
        "posting_date": "20/09/2026",
        "_snapshot_path": snapshot_path or f"snapshots/{listing_id}.html",
    }


def _edge(pair: tuple[dict, dict], verdict: str = "PENDING") -> dict:
    left, right = pair
    same_title = left["title"] == right["title"]
    return {
        "listing_ids": [left["listing_id"], right["listing_id"]],
        "project_id": "batdongsan:pj-demo",
        "area_m2": left["area_m2"],
        "bedrooms": left["bedrooms"],
        "title_jaccard": 1.0 if same_title else 0.7,
        "same_tower_floor": (
            left["building_tower"] is not None
            and left["floor"] is not None
            and left["building_tower"] == right["building_tower"]
            and left["floor"] == right["floor"]
        ),
        "decision": "POSSIBLE",
        "human_review": verdict,
    }


def _legacy_review(edge: dict, rows: tuple[dict, dict], verdict: str) -> dict:
    left, right = rows
    same_coordinate = (
        left["latitude"] is not None
        and left["longitude"] is not None
        and left["latitude"] == right["latitude"]
        and left["longitude"] == right["longitude"]
    )
    same_price = (
        left["asking_price_vnd"] is not None
        and left["asking_price_vnd"] == right["asking_price_vnd"]
    )
    return {
        "listing_ids": edge["listing_ids"],
        "verdict": verdict,
        "reason": f"Previously reviewed as {verdict}.",
        "evidence": {
            "project_id": edge["project_id"],
            "area_m2": edge["area_m2"],
            "bedrooms": edge["bedrooms"],
            "title_jaccard": edge["title_jaccard"],
            "same_title": left["title"] == right["title"],
            "same_description": left["description"] == right["description"],
            "same_coordinate": same_coordinate,
            "same_price": same_price,
            "same_tower_floor": edge["same_tower_floor"],
            "posting_dates": [left["posting_date"], right["posting_date"]],
            "raw_snapshot_paths": [left["_snapshot_path"], right["_snapshot_path"]],
        },
    }


def _fixture(
    tmp_path: Path,
    *,
    verdicts: tuple[str, ...] = ("MATCH",),
    new_raw_transform=None,
    new_queue_transform=None,
    stale_new_queue: bool = False,
) -> dict[str, Path]:
    old_rows: list[dict] = []
    old_queue: list[dict] = []
    old_review: list[dict] = []
    pairs: list[tuple[dict, dict]] = []
    for index, verdict in enumerate(verdicts):
        first_number = index * 2 + 1
        first = _row(str(first_number))
        second = _row(str(first_number + 1))
        if verdict == "POSSIBLE":
            second["building_tower"] = None
            second["floor"] = None
        elif verdict == "DISTINCT":
            second["title"] = "Căn hộ Demo Tower 3PN"
            second["description"] = "Bán căn hộ Demo Tower, tầng 8."
            second["latitude"] = 21.2
            second["longitude"] = 105.2
            second["asking_price_vnd"] = 5_000_000_000
            second["building_tower"] = "B"
            second["floor"] = "8"
        pair = (first, second)
        pairs.append(pair)
        old_rows.extend(pair)
        edge = _edge(pair)
        old_queue.append(edge)
        old_review.append(_legacy_review(edge, pair, verdict))

    new_rows = json.loads(json.dumps(old_rows))
    if new_raw_transform is not None:
        new_raw_transform(new_rows)
    new_pairs = [
        (new_rows[index], new_rows[index + 1]) for index in range(0, len(new_rows), 2)
    ]
    new_queue = [_edge(pair) for pair in new_pairs]
    if new_queue_transform is not None:
        new_queue_transform(new_queue)
    if stale_new_queue:
        new_queue = []

    root = tmp_path
    for row in old_rows + new_rows:
        snapshot = root / Path(row["_snapshot_path"])
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes(f"snapshot:{row['listing_id']}".encode())

    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    paths = {
        "old_review": old_dir / "review.json",
        "old_queue": old_dir / "identity_review_queue.json",
        "old_raw": old_dir / "frozen_raw.json",
        "old_manifest": old_dir / "manifest.json",
        "new_queue": new_dir / "identity_review_queue.json",
        "new_raw": new_dir / "frozen_raw.json",
        "new_manifest": new_dir / "manifest.json",
        "snapshot_root": root,
    }
    _write_json(
        paths["old_review"],
        {"schema_version": "batdongsan-identity-review-v4", "records": old_review},
    )
    _write_json(paths["old_queue"], {"records": old_queue})
    _write_json(paths["old_raw"], {"records": old_rows})
    _write_json(paths["new_queue"], {"records": new_queue})
    _write_json(paths["new_raw"], {"records": new_rows})
    _write_json(
        paths["old_manifest"],
        {
            "schema_version": "batdongsan-national-avm-v1.6",
            "frozen_version": "old-v1",
            "frozen_raw_sha256": _frozen_digest(old_rows),
            "unique_listings": len(old_rows),
        },
    )
    _write_json(
        paths["new_manifest"],
        {
            "schema_version": "batdongsan-national-avm-v1.6",
            "frozen_version": "new-v2",
            "frozen_raw_sha256": _frozen_digest(new_rows),
            "unique_listings": len(new_rows),
        },
    )
    return paths


def _run(paths: dict[str, Path]) -> tuple[dict, dict]:
    return build_carryover_audit(
        old_review_path=paths["old_review"],
        old_queue_path=paths["old_queue"],
        old_frozen_raw_path=paths["old_raw"],
        old_manifest_path=paths["old_manifest"],
        new_queue_path=paths["new_queue"],
        new_frozen_raw_path=paths["new_raw"],
        new_manifest_path=paths["new_manifest"],
        snapshot_root=paths["snapshot_root"],
    )


def test_exact_pairs_create_builder_shaped_limited_proposals(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, verdicts=("MATCH", "POSSIBLE", "DISTINCT"))

    proposal, audit = _run(paths)

    assert proposal["status"] == "proposal_unverified_hash"
    assert [row["verdict"] for row in proposal["records"]] == [
        "MATCH",
        "POSSIBLE",
        "DISTINCT",
    ]
    assert all(
        set(row) == {"listing_ids", "verdict", "reason"} for row in proposal["records"]
    )
    assert all(
        "proposal_unverified_hash" in row["reason"] for row in proposal["records"]
    )
    assert audit["counts"]["carried_proposals"] == 3
    assert all(
        not row["historical_snapshot_sha256_available"] for row in audit["carried"]
    )
    assert (
        "The v4 review has no historical per-snapshot SHA-256 values."
        in audit["limitations"]
    )
    assert all(
        value is not None
        for row in audit["carried"]
        for value in row["snapshot_sha256_current"].values()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("project", "Other Tower"),
        ("area_m2", 81.0),
        ("bedrooms", 3),
        ("title", "Updated title"),
        ("description", "Updated description"),
        ("latitude", 21.1),
        ("longitude", 105.1),
        ("asking_price_vnd", 4_100_000_000),
        ("price_text", "4.1 tỷ"),
        ("building_tower", "B"),
        ("floor", "13"),
        ("_snapshot_path", "snapshots/1-new.html"),
    ],
)
def test_changed_evidence_is_not_proposed(
    tmp_path: Path, field: str, value: object
) -> None:
    def change_first_row(rows: list[dict]) -> None:
        rows[0][field] = value

    paths = _fixture(tmp_path, new_raw_transform=change_first_row)

    proposal, audit = _run(paths)

    assert proposal["records"] == []
    assert audit["counts"]["changed"] == 1
    assert audit["changed"][0]["listing_ids"] == ["1", "2"]
    assert audit["counts"]["pending_new_queue_edges"] == 1


def test_stale_pair_is_unmatched_and_new_edge_remains_pending(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, stale_new_queue=True)

    proposal, audit = _run(paths)

    assert proposal["records"] == []
    assert audit["unmatched"] == [{"listing_ids": ["1", "2"], "verdict": "MATCH"}]
    assert audit["pending"] == []


def test_conflicting_current_decision_is_not_overwritten(tmp_path: Path) -> None:
    paths = _fixture(
        tmp_path,
        new_queue_transform=lambda edges: edges[0].update({"human_review": "DISTINCT"}),
    )

    proposal, audit = _run(paths)

    assert proposal["records"] == []
    assert audit["counts"]["conflicts"] == 1
    assert audit["conflicts"][0]["reasons"] == [
        "new_queue_has_conflicting_review_verdict"
    ]


def test_legacy_unit_code_allows_spacing_present_in_source_title(
    tmp_path: Path,
) -> None:
    paths = _fixture(tmp_path)
    old_raw = json.loads(paths["old_raw"].read_text(encoding="utf-8"))
    new_raw = json.loads(paths["new_raw"].read_text(encoding="utf-8"))
    title = "Demo Tower căn L12A - 2803"
    for artifact in (old_raw, new_raw):
        for row in artifact["records"]:
            row["title"] = title
    _write_json(paths["old_raw"], old_raw)
    _write_json(paths["new_raw"], new_raw)
    review = json.loads(paths["old_review"].read_text(encoding="utf-8"))
    review["records"][0]["evidence"]["explicit_unit_code"] = "L12A-2803"
    review["records"][0]["evidence"]["unit_code_source"] = "title"
    _write_json(paths["old_review"], review)
    for key, raw_payload in (("old_manifest", old_raw), ("new_manifest", new_raw)):
        manifest = json.loads(paths[key].read_text(encoding="utf-8"))
        manifest["frozen_raw_sha256"] = _frozen_digest(raw_payload["records"])
        _write_json(paths[key], manifest)

    proposal, audit = _run(paths)

    assert proposal["records"][0]["verdict"] == "MATCH"
    assert audit["counts"]["conflicts"] == 0


def test_duplicate_queue_pair_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    queue = json.loads(paths["new_queue"].read_text(encoding="utf-8"))
    queue["records"].append(queue["records"][0])
    _write_json(paths["new_queue"], queue)

    with pytest.raises(
        IdentityCarryoverInputError, match="Duplicate pair in new queue"
    ):
        _run(paths)


def test_duplicate_raw_listing_id_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    raw = json.loads(paths["new_raw"].read_text(encoding="utf-8"))
    raw["records"].append(raw["records"][0])
    _write_json(paths["new_raw"], raw)

    with pytest.raises(IdentityCarryoverInputError, match="Duplicate listing_id"):
        _run(paths)


def test_manifest_mismatch_fails_closed(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    raw = json.loads(paths["new_raw"].read_text(encoding="utf-8"))
    raw["records"][0]["description"] = "Changed outside frozen manifest"
    _write_json(paths["new_raw"], raw)

    with pytest.raises(IdentityCarryoverInputError, match="does not match manifest"):
        _run(paths)


def test_audit_is_deterministic_for_same_inputs(tmp_path: Path) -> None:
    paths = _fixture(tmp_path, verdicts=("MATCH", "POSSIBLE", "DISTINCT"))

    first = _run(paths)
    second = _run(paths)

    assert first == second
