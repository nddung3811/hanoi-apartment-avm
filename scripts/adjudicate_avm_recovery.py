"""Conservative, source-bound leader adjudication; never alters candidate data."""
# ruff: noqa: E501

import copy
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from avm.modeling.price_area_audit_gate import (
    merge_source_review_decisions,
    review_overlay_from_audit,
)
from avm.modeling.snapshot_cohort import exclusion_reasons


def main():
    root = Path.cwd()

    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    def digest(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    run = (
        root
        / "reports/avm/coordination_v115/leader_adjudication/20261006_full_screen_v2"
    )
    run.mkdir(parents=True, exist_ok=False)
    candidate = (
        root
        / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895"
    )
    audit_path = (
        root
        / "data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json"
    )
    audit = load(audit_path)
    rows = load(candidate / "modeling_dataset.json")["records"]
    by_id = {r["observation_id"]: r for r in rows}
    old = load(
        root
        / "reports/avm/coordination_v115/agent2/run_20261005_v0434_delta_review/source_review_decisions.json"
    )
    c = load(
        root
        / "reports/avm/coordination_v115/agent2/run_20261006_full_C_source_review/source_review_decisions_group_C_progress.json"
    )
    records = {r["observation_id"]: copy.deepcopy(r) for r in old["records"]}
    assert not set(records) & {r["observation_id"] for r in c["records"]}
    records.update({r["observation_id"]: copy.deepcopy(r) for r in c["records"]})
    cache = {}

    def verify(path, expected):
        if path not in cache:
            cache[path] = digest(root / path)
        assert cache[path] == expected, path

    blockers = {}
    # Only release claims corroborated by explicit description price AND area.
    # Contextual finance, inventory, ranges and multiple area bases remain pending.
    cue = re.compile(
        r"tim tường|thông thủy|diện tích sàn|trả góp|trả trước|thanh toán|vốn\b|giỏ hàng|rổ hàng|quỹ căn|nhiều căn|loại căn|diện tích linh hoạt|duplex|penthouse|\d\s*[-–]\s*\d|\d[.,]\d*[xX]",
        re.I,
    )
    for oid, rec in records.items():
        for ev in rec["evidence"]:
            verify(ev["snapshot_path"], ev["snapshot_sha256"])
        if rec["decision"] != "keep" or rec.get("labels"):
            continue
        row = by_id[oid]
        reason = None
        if row["observation_type"] != "confirmed_unit":
            reason = "extracted_unit_requires_individual_adjudication"
        else:
            soup = BeautifulSoup(
                (root / rec["evidence"][0]["snapshot_path"]).read_text(
                    encoding="utf-8"
                ),
                "html.parser",
            )
            node = soup.select_one(".re__detail-content")
            text = node.get_text(" ", strip=True) if node else ""
            prices = [
                float(v.replace(",", ".")) * (1e9 if unit.lower() == "tỷ" else 1e6)
                for v, unit in re.findall(
                    r"(\d+(?:[.,]\d+)?)\s*(tỷ|triệu)\b", text, re.I
                )
            ]
            areas = [
                float(v.replace(",", "."))
                for v in re.findall(r"(\d+(?:[.,]\d+)?)\s*m[²2]", text)
            ]
            if cue.search(text):
                reason = "description_context_requires_manual_review"
            elif not any(abs(v - row["asking_price_vnd"]) < 1 for v in prices):
                reason = "description_does_not_explicitly_confirm_total_price"
            elif not any(abs(v - row["area_m2"]) < 0.001 for v in areas):
                reason = "description_does_not_explicitly_confirm_area"
        if reason:
            blockers[oid] = reason
        else:
            rec.update(
                approval_status="approved",
                approved_by="leader_root_conservative_source_policy_v1",
                approved_at=datetime.now(UTC).isoformat(),
            )
    payload = {
        k: old[k]
        for k in [
            "schema_version",
            "candidate_manifest_sha256",
            "modeling_dataset_sha256",
            "price_area_audit_sha256",
        ]
    }
    payload["records"] = list(records.values())
    overlay, _ = review_overlay_from_audit(audit, rows, workspace_root=root)
    decisions_path = run / "source_decisions.json"
    decisions_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    merged, report = merge_source_review_decisions(
        payload,
        audit,
        rows,
        overlay,
        workspace_root=root,
        candidate_manifest_sha256=digest(candidate / "manifest.json"),
        modeling_dataset_sha256=digest(candidate / "modeling_dataset.json"),
        price_area_audit_sha256=digest(audit_path),
        source_review_decisions_sha256=digest(decisions_path),
    )
    f = list(
        csv.DictReader(
            (
                root
                / "reports/avm/coordination_v115/full_data_audit/20261005T080300Z/group_f_geo_core_analysis.csv"
            ).open(encoding="utf-8-sig")
        )
    )
    fi = {r["observation_id"]: r for r in f}
    geo = load(
        root
        / "reports/avm/coordination_v115/f_review_geo/20261006T035552Z/review_proposals.json"
    )
    core_ids = []
    for rec in geo["records"]:
        for ev in rec["evidence"]:
            verify(ev["path"], ev["sha256"])
        oid = rec["observation_id"]
        if rec["proposed_class"] != "core_candidate_no_spatial":
            continue
        row = by_id[oid]
        src = fi[oid]
        reasons = exclusion_reasons(row)
        if (
            reasons == ["avm_not_clean"]
            and oid not in merged
            and src["quality_observation_eligibility_reason"] == "coordinate_not_valid"
            and src["eligible_for_price_model_source"].lower() == "true"
            and src["city_address_conflict"].lower() == "false"
        ):
            core_ids.append(oid)
    eligible = [r["observation_id"] for r in rows if not exclusion_reasons(r, merged)]
    selected = set(eligible) | set(core_ids)
    cluster_cities = {}
    for oid in selected:
        row = by_id[oid]
        cluster_cities.setdefault(row["property_cluster_id"], set()).add(row["city"])
    conflicts = {
        oid
        for oid in selected
        if len(cluster_cities[by_id[oid]["property_cluster_id"]]) > 1
    }
    selected -= conflicts
    summary = {
        "status": "conservative_policy_adjudication_complete_not_cohort_frozen",
        "source_decision_counts": report["approval_status_counts"],
        "continued_hold_reasons": dict(Counter(blockers.values())),
        "continued_hold_ids": blockers,
        "core_only_approved_exception_ids": core_ids,
        "core_policy": "Only coordinate_not_valid bypasses avm_not_clean; preserve every other gate, source-city labels; no coordinates or GEO features. City vintage remains source-labelled, not current-boundary normalized.",
        "base_eligible_after_source_decisions": len(eligible),
        "core_only_exception_count": len(core_ids),
        "candidate_eligible_before_cluster_and_city_final_checks": len(
            set(eligible) | set(core_ids)
        ),
        "multicity_cluster_hold_ids": sorted(conflicts),
        "eligible_ids_after_cluster_checks": sorted(selected),
        "eligible_after_cluster_checks": len(selected),
        "not_done": [
            "repair values not applied",
            "boundary crosswalk not applied",
            "modeling-view integration and partition checks required",
        ],
        "input_hashes": {
            "candidate": digest(candidate / "modeling_dataset.json"),
            "audit": digest(audit_path),
        },
        "source_decisions_sha256": digest(decisions_path),
        "adjudicator_code_sha256": digest(Path(__file__)),
        "review_sources_sha256": {
            "B_delta": digest(
                root
                / "reports/avm/coordination_v115/agent2/run_20261005_v0434_delta_review/source_review_decisions.json"
            ),
            "C_full": digest(
                root
                / "reports/avm/coordination_v115/agent2/run_20261006_full_C_source_review/source_review_decisions_group_C_progress.json"
            ),
            "geo_review": digest(
                root
                / "reports/avm/coordination_v115/f_review_geo/20261006T035552Z/review_proposals.json"
            ),
        },
    }
    (run / "adjudication_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "status",
                    "source_decision_counts",
                    "base_eligible_after_source_decisions",
                    "core_only_exception_count",
                    "candidate_eligible_before_cluster_and_city_final_checks",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()
