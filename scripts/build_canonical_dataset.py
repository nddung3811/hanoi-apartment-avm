"""Build canonical_v0_1 from the latest local Mogi artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from avm.canonical import (
    build_canonical_rows,
    build_quality_report,
    latest_input,
    load_card_rows,
    load_detail_rows,
    write_canonical_parquet,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cards",
        type=Path,
        help="Card Parquet; defaults to the newest Mogi MVP card artifact.",
    )
    parser.add_argument(
        "--quality",
        type=Path,
        help="Quality Parquet; defaults to the newest paired quality artifact.",
    )
    parser.add_argument(
        "--detail",
        type=Path,
        help="Semantic detail Parquet; defaults to the newest local semantic artifact.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    card_candidates = sorted(
        path
        for path in Path("data/interim").glob("mogi_cards_mvp_*.parquet")
        if "_quality_" not in path.name
    )
    cards = args.cards or (
        card_candidates[-1]
        if card_candidates
        else latest_input("data/interim", "mogi_cards_mvp_*.parquet")
    )
    quality = args.quality or latest_input(
        "data/interim", "mogi_cards_mvp_quality_*.parquet"
    )
    detail = args.detail
    if detail is None:
        semantic = sorted(Path("data/interim").glob("mogi_semantic_*.parquet"))
        detail = semantic[-1] if semantic else None

    card_rows = load_card_rows(cards, quality)
    detail_rows = load_detail_rows(detail) if detail else {}
    rows = build_canonical_rows(card_rows, detail_rows)
    generated_at = datetime.now(UTC)
    stamp = generated_at.strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir
    reports_dir = args.reports_dir
    dataset_path = output_dir / "canonical_v0_1.parquet"
    audit_path = output_dir / "canonical_v0_1_audit.parquet"
    metadata_path = output_dir / "canonical_v0_1_metadata.json"
    report_path = reports_dir / f"canonical_v0_1_quality_{stamp}.json"

    write_canonical_parquet(rows, dataset_path, included_only=True)
    write_canonical_parquet(rows, audit_path, included_only=False)
    report = build_quality_report(
        rows,
        source_cards=cards,
        source_quality=quality,
        source_detail=detail,
        generated_at=generated_at,
    )
    metadata = {
        "generated_at": generated_at.isoformat(),
        "source_dataset": str(cards),
        "quality_artifact": str(quality),
        "detail_semantic_artifact": str(detail) if detail else None,
        "row_count": len([row for row in rows if row.included]),
        "target_definition": (
            "Hanoi apartment asking price; not transaction price or fair market value"
        ),
        "inclusion_rules": [
            "Positive, broadly plausible normalized card price and area.",
            (
                "No malformed listing or clear multi-unit/project-ad/out-of-scope "
                "evidence."
            ),
            (
                "Bedroom and bathroom counts must be usable; suspicious counts "
                "remain in the audit view and are excluded conservatively."
            ),
            (
                "Rows without detail remain card-only; detail labels are never "
                "inferred from the validation sample."
            ),
            (
                "UNCERTAIN detail rows are retained only when target and scope "
                "remain usable."
            ),
        ],
        "exclusion_rules": [
            "Exclude parser-invalid/missing target or area values.",
            (
                "Exclude clear MULTI_UNIT, PROJECT_AD, OUT_OF_SCOPE, or unresolved "
                "target semantics."
            ),
            "Exclude malformed and unusable bedroom/bathroom observations.",
        ],
        "parser_versions": report["parser_versions"],
        "feature_list": [
            "area_m2",
            "bedrooms",
            "bathrooms",
            "district",
        ],
        "limitations": report["limitations"],
        "dataset_version": "0.1",
        "outputs": {
            "canonical": str(dataset_path),
            "audit": str(audit_path),
            "quality_report": str(report_path),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    report["outputs"] = {
        "canonical": str(dataset_path),
        "audit": str(audit_path),
        "metadata": str(metadata_path),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"canonical_rows={metadata['row_count']}")
    print(f"audit_rows={len(rows)}")
    print(f"canonical={dataset_path}")
    print(f"audit={audit_path}")
    print(f"metadata={metadata_path}")
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
