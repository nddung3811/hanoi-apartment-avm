"""Check cross-side listing/cluster identity overlap in frozen DEV matches."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "reports/avm/data_v2/run_20261012"
ROWS = RUN / "candidate_attempt_004/development_rows.jsonl"
MATCHES = (
    ROOT
    / "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/same_project_area_bed_bath_matches.csv"
)
R_F = (
    ROOT
    / "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/matched_price_area_and_R_F_rows.csv"
)
OUT = (
    ROOT
    / "reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/match_identity_sensitivity_attempt_001.json"
)
EXPECTED = {
    ROWS: "14a7de02fb5432a4fb4ebd257cbf42bd51216cee66730773980912273465aaff",
    MATCHES: "2ffbb7bfcd034064ed08493bafbb96541ca8e4da09b9b95edfedc0485d7a468b",
    R_F: "9307f6ace0818ed23878fad27e93efb8610e681a48f3d74140459dea0fb5273b",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics(rows: list[dict]) -> dict:
    def mean(key: str) -> float | None:
        return statistics.mean(float(row[key]) for row in rows) if rows else None

    return {
        "pair_count": len(rows),
        "mape_gap_pp": mean("mape_gap_pp"),
        "bias_gap_pp": mean("bias_gap_pp"),
        "log_asking_price_per_recorded_sqm_gap": mean("ppsqm_log_gap"),
        "reference_R_log_residual_gap": mean("R_gap"),
        "final_F_log_residual_gap": mean("F_gap"),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError("match_identity_attempt_exists_preserve_and_increment")
    for path, expected in EXPECTED.items():
        if sha(path) != expected:
            raise ValueError(f"input_pin_mismatch:{path.relative_to(ROOT)}")
    dev = read_jsonl(ROWS)
    by_id = {row["observation_id"]: row for row in dev}
    if len(by_id) != 8035 or len(dev) != 8035:
        raise ValueError("dev_row_identity_coverage")
    with MATCHES.open(encoding="utf-8-sig", newline="") as stream:
        matches = list(csv.DictReader(stream))
    with R_F.open(encoding="utf-8-sig", newline="") as stream:
        residuals = list(csv.DictReader(stream))
    residual_by_pair = {(row["query_id"], row["control_id"]): row for row in residuals}
    if len(residual_by_pair) != len(residuals):
        raise ValueError("duplicate_residual_pair")

    summary = {}
    for group in ("old_overlap", "new_proxy"):
        all_pairs = [row for row in matches if row["control_group"] == group]
        enriched = []
        for match in all_pairs:
            qid, cid = match["query_id"], match["control_id"]
            if qid not in by_id or cid not in by_id:
                raise ValueError("match_outside_exact_dev_ids")
            query, control = by_id[qid], by_id[cid]
            qr = residual_by_pair.get((qid, cid))
            if qr is None:
                raise ValueError("matched_residual_pair_missing")
            same_cluster = (
                query["property_cluster_id"] == control["property_cluster_id"]
            )
            same_listing = query["source_listing_id"] == control["source_listing_id"]
            enriched.append(
                {
                    "query_id": qid,
                    "control_id": cid,
                    "query_cluster": query["property_cluster_id"],
                    "control_cluster": control["property_cluster_id"],
                    "query_listing": query["source_listing_id"],
                    "control_listing": control["source_listing_id"],
                    "same_cluster": same_cluster,
                    "same_listing": same_listing,
                    "drop": same_cluster or same_listing,
                    "mape_gap_pp": float(match["query_ape_pct"])
                    - float(match["control_ape_pct"]),
                    "bias_gap_pp": float(match["query_signed_error_pct"])
                    - float(match["control_signed_error_pct"]),
                    "ppsqm_log_gap": float(qr["query_minus_control_log_price_per_sqm"]),
                    "R_gap": float(qr["reference_log_residual_R_gap"]),
                    "F_gap": float(qr["final_log_residual_F_gap"]),
                }
            )
        q_clusters = {row["query_cluster"] for row in enriched}
        c_clusters = {row["control_cluster"] for row in enriched}
        q_listings = {row["query_listing"] for row in enriched}
        c_listings = {row["control_listing"] for row in enriched}
        cluster_pairs = [row for row in enriched if row["same_cluster"]]
        listing_pairs = [row for row in enriched if row["same_listing"]]
        dropped = [row for row in enriched if row["drop"]]
        kept = [row for row in enriched if not row["drop"]]
        summary[group] = {
            "pair_count": len(enriched),
            "distinct_query_clusters": len(q_clusters),
            "distinct_control_clusters": len(c_clusters),
            "cross_side_shared_cluster_ids": len(q_clusters & c_clusters),
            "query_control_same_cluster_pairs": len(cluster_pairs),
            "distinct_query_listings": len(q_listings),
            "distinct_control_listings": len(c_listings),
            "cross_side_shared_listing_ids": len(q_listings & c_listings),
            "query_control_same_listing_pairs": len(listing_pairs),
            "pairs_sharing_cluster_or_listing": len(dropped),
            "pairs_sharing_both": sum(
                row["same_cluster"] and row["same_listing"] for row in enriched
            ),
            "all_pairs": metrics(enriched),
            "identity_disjoint_sensitivity": metrics(kept),
            "dropped_pair_identity_hashes": [
                hashlib.sha256(
                    f"{row['query_id']}\n{row['control_id']}".encode()
                ).hexdigest()
                for row in dropped
            ],
        }
    output = {
        "schema_version": "avm.round2-extension.match-identity-sensitivity.v1",
        "status": "PASS_DEV_MATCH_IDENTITY_SENSITIVITY_ONLY",
        "scope": "exact match IDs from saved current DEV diagnostic; no new match or cohort rows",
        "input_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
            for path in EXPECTED
        },
        "method": "rejoin exact saved match IDs to 8,035 pinned DEV rows; count cross-side cluster and listing intersections; for sensitivity drop only matched pairs sharing either property_cluster_id or source_listing_id; all match distances remain covariate-only and fixed",
        "by_control_group": summary,
        "test_receipt": {
            "dev_rows_exact": 8035,
            "matched_pair_residual_alignment": len(residual_by_pair) == len(matches),
            "all_match_ids_within_dev": True,
            "output_metric_count_equals_input_pairs": all(
                item["all_pairs"]["pair_count"] == item["pair_count"]
                and item["identity_disjoint_sensitivity"]["pair_count"]
                + item["pairs_sharing_cluster_or_listing"]
                == item["pair_count"]
                for item in summary.values()
            ),
            "cohort_folds_model_fits_changed": False,
            "heldout_accessed": False,
        },
    }
    OUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(output["by_control_group"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
