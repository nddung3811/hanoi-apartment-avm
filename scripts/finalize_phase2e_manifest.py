"""Hash the final Phase 2E reports and reusable diagnostic evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("reports/avm/phase2e_data_adjudication/run_20261011")
FILES = (
    "docs/research/phase2e_data_eda_summary_vi.md",
    "docs/research/phase2e_seven_field_adjudication_vi.md",
    "docs/research/phase2e_quality_geo_history_vi.md",
    "scripts/run_phase2e_shared_cache.py",
    "scripts/run_phase2e_seven_field_audit.py",
    "scripts/compose_phase2e_outputs.py",
    "scripts/finalize_phase2e_manifest.py",
    "src/avm/diagnostics/phase2e_shared_cache.py",
    "src/avm/diagnostics/phase2e_adjudication.py",
    "tests/test_phase2e_shared_cache.py",
    "tests/test_phase2e_adjudication.py",
    str(RUN / "shared/manifest.json"),
    str(RUN / "shared/phase2e_cohort.jsonl"),
    str(RUN / "shared/phase2e_corrected_geo_base.jsonl"),
    str(RUN / "provenance/seven_field_row_ledger.jsonl"),
    str(RUN / "categories/seven_field_category_support.json"),
    str(RUN / "categories/rare_category_adjudication.json"),
    str(RUN / "seven_fields/seven_field_semantic_adjudication.json"),
    str(RUN / "quality/quality_dispositions.json"),
    str(RUN / "quality/quality_summary.json"),
    str(RUN / "geo/geo_reason_ledger.json"),
    str(RUN / "geo/geo_summary.json"),
    str(RUN / "history/repeated_listing_history.json"),
    str(RUN / "history/history_summary.json"),
    str(RUN / "decisions/integrated_data_fix_register.json"),
    str(RUN / "decisions/preprocessing_preparation.json"),
    str(RUN / "feature_gap/feature_gap_phase2e.json"),
    str(RUN / "decisions/experiment_backlog.json"),
    str(RUN / "decisions/focused_decision_matrix.json"),
    str(RUN / "data_fix_register_contribution.json"),
    str(RUN / "manifest_contributions.json"),
    str(RUN / "quality/quality_summary.json"),
    str(RUN / "geo/geo_summary.json"),
    str(RUN / "history/history_summary.json"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    outputs = []
    for relative in dict.fromkeys(FILES):
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        outputs.append(
            {
                "path": relative.replace("\\", "/"),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    payload = {
        "schema_version": "phase2e-final-manifest.v1",
        "scope": {
            "cohort_rows": 6263,
            "partition_counts": {"train": 4072, "validation": 949, "test": 1242},
            "target_values_read": False,
            "html_content_read_or_replayed": False,
            "model_fits_or_experiments_run": 0,
            "sealed_phase2d_artifacts_modified": False,
        },
        "outputs": outputs,
    }
    destination = ROOT / RUN / "manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{destination.relative_to(ROOT)} ({sha256(destination)})")


if __name__ == "__main__":
    main()
