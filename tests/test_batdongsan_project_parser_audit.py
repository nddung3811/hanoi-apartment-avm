import hashlib
import json
from pathlib import Path

from avm.parsing.batdongsan_project import PARSER_VERSION, parse_project_detail
from scripts.audit_batdongsan_project_parser_offline import (
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT,
    DEFAULT_RECORDS,
    SCHEMA_VERSION,
    audit,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def test_audit_defaults_use_latest_frozen_project_cohort() -> None:
    assert DEFAULT_MANIFEST.name == (
        "batdongsan_project_snapshot_manifest_frozen_20260930_dc9217d1dd96.json"
    )
    assert DEFAULT_RECORDS.name == (
        "batdongsan_project_source_records_batdongsan-project-v0.4.0"
        "__20260930_dc9217d1dd96.json"
    )
    assert DEFAULT_OUTPUT.name == "batdongsan_project_parser_audit_v0.4.0_1162.json"


def _audit_project_field_cases(
    tmp_path: Path,
    cases: list[tuple[str, str, dict[str, object]]],
    *,
    parser_version: str = PARSER_VERSION,
) -> dict[str, object]:
    snapshot_root = tmp_path / "raw"
    snapshot_root.mkdir(parents=True)
    snapshots = []
    details = []
    for project_id, html, overrides in cases:
        source_url = f"https://batdongsan.com.vn/du-an/sample-pj{project_id}"
        relative_path = f"pj{project_id}-fixture.html"
        snapshot_path = snapshot_root / relative_path
        snapshot_path.write_text(html, encoding="utf-8")
        snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        fetched_at_utc = "2026-09-25T00:00:00+00:00"
        snapshots.append(
            {
                "kind": "detail",
                "snapshot_path": relative_path,
                "source_url": source_url,
                "fetched_at_utc": fetched_at_utc,
            }
        )
        row = {
            "source_project_id": project_id,
            "source_url": source_url,
            "provenance": {
                "source_project_id": project_id,
                "source_url": source_url,
                "snapshot_path": relative_path,
                "snapshot_sha256": snapshot_sha256,
                "fetched_at_utc": fetched_at_utc,
                "parser_version": parser_version,
            },
        }
        row.update(overrides)
        details.append(row)

    manifest_path = tmp_path / "manifest.json"
    _write_json(manifest_path, {"schema_version": "test-v1", "snapshots": snapshots})
    records_path = tmp_path / "records.json"
    _write_json(
        records_path,
        {
            "schema_version": "test-v1",
            "parser_version": parser_version,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "detail_records": details,
        },
    )
    return audit(manifest_path, records_path, snapshot_root)


def test_audit_reports_ambiguous_status_as_review_and_scans_features(
    tmp_path: Path,
) -> None:
    html = """
    <main>
      <h1>Sample Residences 3 tỷ</h1>
      <div class="re__project-address">
        Phường A, Thành phố Hà Nội
        <a class="re__project-map-link">Xem bản đồ</a>
      </div>
      <dl><div><dt>Địa chỉ</dt><dd>Phường B, Thành phố Hà Nội</dd></div></dl>
      <div class="js__prj-detail-content">
        <p>Khu căn hộ có công viên xanh.</p>
      </div>
      <div class="re__prj-tag-info">Đang mở bán</div>
      <div class="re__prj-tag-info">Đã bàn giao</div>
      <div class="re__prj-tag-info">Đang cập nhật</div>
      <div class="re__prj-facilities">
        <ul><li>Hồ bơi</li><li>Phòng gym</li></ul>
      </div>
    </main>
    """
    source_url = "https://batdongsan.com.vn/du-an-can-ho/sample-residences-pj6277"
    snapshot_root = tmp_path / "raw"
    snapshot_root.mkdir()
    snapshot_path = snapshot_root / "pj6277-fixture.html"
    snapshot_path.write_text(html, encoding="utf-8")
    relative_path = snapshot_path.name
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    _write_json(
        manifest_path,
        {
            "schema_version": "test-manifest-v1",
            "snapshots": [
                {
                    "kind": "detail",
                    "snapshot_path": relative_path,
                    "source_url": source_url,
                    "fetched_at_utc": "2026-09-25T00:00:00+00:00",
                }
            ],
        },
    )
    row = parse_project_detail(html, source_url)
    row["provenance"].update(
        {
            "snapshot_path": relative_path,
            "snapshot_sha256": snapshot_sha256,
            "fetched_at_utc": "2026-09-25T00:00:00+00:00",
        }
    )
    records_path = tmp_path / "records.json"
    _write_json(
        records_path,
        {
            "schema_version": "test-records-v1",
            "parser_version": PARSER_VERSION,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "snapshots": [row],
        },
    )

    report = audit(manifest_path, records_path, snapshot_root)

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["snapshot_count"] == report["detail_record_count"] == 1
    assert report["parsed_coverage"]["title"] == 1
    assert report["parsed_coverage"]["location"] == 1
    assert report["parsed_coverage"]["description"] == 1
    assert report["parsed_coverage"]["amenities"] == 1
    assert report["source_signals"]["status"]["selector_nodes"] == 3
    assert report["field_conflicts"]["records_by_field"]["location"] == 1
    assert report["field_conflicts"]["records_by_field"]["status"] == 1
    assert report["status_review_counts"]["status_ambiguous"] == 1
    assert report["status_review_counts"]["status_placeholder"] == 0
    issue_codes = report["issues"][0]["issue_codes"]
    assert "STATUS_AMBIGUOUS_REVIEW" in issue_codes
    assert "STATUS_CLAIM_CONFLICT_REVIEW" in issue_codes
    assert "STATUS_SELECTOR_GAP" not in issue_codes

    sensitive = report["sensitive_residuals"]
    assert sensitive["by_field_category"]["title"] == {"money": 1}
    assert sensitive["feature_text_matches"] == 0
    serialized = json.dumps(report, ensure_ascii=False)
    assert "3 tỷ" not in serialized
    assert "Khu căn hộ có công viên xanh" not in serialized


def test_audit_distinguishes_amenities_label_without_value_from_selector_gap(
    tmp_path: Path,
) -> None:
    html = """
    <main>
      <h1>Sample Project</h1>
      <dl><div><dt>Tiện ích</dt><dd></dd></div></dl>
    </main>
    """
    source_url = "https://batdongsan.com.vn/du-an/sample-project-pj7001"
    snapshot_root = tmp_path / "raw"
    snapshot_root.mkdir()
    snapshot_path = snapshot_root / "pj7001-fixture.html"
    snapshot_path.write_text(html, encoding="utf-8")
    relative_path = snapshot_path.name
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    fetched_at_utc = "2026-09-25T00:00:00+00:00"

    manifest_path = tmp_path / "manifest.json"
    _write_json(
        manifest_path,
        {
            "schema_version": "test-manifest-v1",
            "snapshots": [
                {
                    "kind": "detail",
                    "snapshot_path": relative_path,
                    "source_url": source_url,
                    "fetched_at_utc": fetched_at_utc,
                }
            ],
        },
    )
    row = parse_project_detail(html, source_url)
    row["provenance"].update(
        {
            "snapshot_path": relative_path,
            "snapshot_sha256": snapshot_sha256,
            "fetched_at_utc": fetched_at_utc,
        }
    )
    records_path = tmp_path / "records.json"
    _write_json(
        records_path,
        {
            "schema_version": "test-records-v1",
            "parser_version": PARSER_VERSION,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "snapshots": [row],
        },
    )

    report = audit(manifest_path, records_path, snapshot_root)

    assert report["source_signals"]["amenities"]["records_with_label_signal"] == 1
    assert report["parsed_coverage"]["amenities"] == 0
    issue_codes = report["issues"][0]["issue_codes"]
    assert "AMENITIES_LABEL_UNPARSED" in issue_codes
    assert "AMENITIES_SELECTOR_GAP" not in issue_codes


def test_audit_classifies_new_project_fields_with_html_evidence_and_legacy_aliases(
    tmp_path: Path,
) -> None:
    project_html = """
    <main>
      <h1>Sample Residence</h1>
      <section id="tab-info">
        <table>
          <tr><th>Số tháp</th><td>3 tháp</td></tr>
          <tr><th>Số tầng</th><td>24 tầng</td></tr>
          <tr><th>Năm bàn giao</th><td>Đang cập nhật</td></tr>
        </table>
      </section>
      <div class="js__prj-detail-content">
        <p>Dự kiến khởi công năm 2020.</p>
        <p>Hoàn thành năm 2024.</p>
        <p>Hoàn thành năm 2025.</p>
      </div>
      <section class="related-project-card">
        <p>Khởi công năm 2018; bàn giao năm 2019.</p>
      </section>
    </main>
    """
    empty_html = (
        "<main><h1>Empty Residence</h1><section id='tab-info'></section></main>"
    )
    report = _audit_project_field_cases(
        tmp_path,
        [
            (
                "7001",
                project_html,
                {
                    "location": "Old schema address",
                    "scale": {"number_of_units": "1.200 căn"},
                    "field_extraction_status": {
                        "construction_start_year": "no_candidate_in_parsed_sections",
                        "land_area": "filtered",
                    },
                    "field_review_reasons": {
                        "land_area": ["land_area_filtered_by_source_rule"]
                    },
                },
            ),
            ("7002", empty_html, {}),
        ],
    )

    assert report["schema_version"] == SCHEMA_VERSION
    field_summary = report["project_field_audit"]
    assert field_summary["status_counts"]["address"]["parsed"] == 1
    assert (
        field_summary["status_counts"]["num_towers"]["present_structured_not_parsed"]
        == 1
    )
    assert (
        field_summary["status_counts"]["num_floors"]["present_structured_not_parsed"]
        == 1
    )
    assert field_summary["status_counts"]["total_units"]["parsed"] == 1
    assert (
        field_summary["status_counts"]["construction_start_year"][
            "present_text_candidate"
        ]
        == 1
    )
    assert field_summary["status_counts"]["completion_year"]["present_ambiguous"] == 1
    assert field_summary["status_counts"]["handover_year"]["source_placeholder"] == 1
    assert field_summary["status_counts"]["land_area"]["filtered"] == 1
    assert field_summary["status_counts"]["land_area"]["source_missing_after_scan"] == 1

    first = report["issues"][0]
    assert first["snapshot_sha256"]
    audit_row = first["project_field_audit"]
    assert audit_row["construction_start_year"]["parser_extraction_status"] == (
        "no_candidate_in_parsed_sections"
    )
    candidate_text = " ".join(
        candidate["raw"]
        for candidate in audit_row["construction_start_year"]["candidates"]
    )
    assert "2020" in candidate_text
    assert "2018" not in candidate_text


def test_audit_accepts_old_records_and_uses_legacy_parsed_fields(
    tmp_path: Path,
) -> None:
    report = _audit_project_field_cases(
        tmp_path,
        [
            (
                "7010",
                "<main><h1>Legacy Residence</h1>"
                "<section id='tab-info'></section></main>",
                {
                    "location": "Legacy address",
                    "scale": {
                        "number_of_towers": "3 tòa",
                        "number_of_floors": "24 tầng",
                        "number_of_units": "1.200 căn",
                        "land_area_raw": "4.000 m²",
                    },
                },
            )
        ],
        parser_version="batdongsan-project-v0.2.2",
    )

    statuses = report["issues"][0]["project_field_audit"]
    assert statuses["address"]["status"] == "parsed"
    assert statuses["num_towers"]["status"] == "parsed"
    assert statuses["num_floors"]["status"] == "parsed"
    assert statuses["total_units"]["status"] == "parsed"
    assert statuses["land_area"]["status"] == "parsed"
    assert statuses["construction_start_year"]["status"] == (
        "source_missing_after_scan"
    )
    assert report["parser_version"] == "batdongsan-project-v0.2.2"


def test_audit_reads_project_box_scale_without_guessing_land_area(
    tmp_path: Path,
) -> None:
    html = """
    <main>
      <h1>Sample Residence</h1>
      <section id="tab-info">
        <div class="re__project-box-item">
          <label>Quy mô</label>
          <span>3 tòa tháp, 24 tầng, diện tích sàn 4.000 m²</span>
        </div>
      </section>
    </main>
    """
    report = _audit_project_field_cases(
        tmp_path,
        [
            (
                "7011",
                html,
                {"scale": {"raw": "3 tòa tháp, 24 tầng, diện tích sàn 4.000 m²"}},
            )
        ],
        parser_version="batdongsan-project-v0.2.2",
    )

    statuses = report["issues"][0]["project_field_audit"]
    assert statuses["num_towers"]["status"] == "present_structured_not_parsed"
    assert statuses["num_floors"]["status"] == "present_structured_not_parsed"
    assert statuses["land_area"]["status"] == "source_missing_after_scan"
    assert statuses["num_towers"]["candidates"][0]["scope"] == (
        "project_main_structured"
    )


def test_new_null_fields_do_not_fall_back_to_legacy_scale_values(
    tmp_path: Path,
) -> None:
    html = "<main><h1>New Residence</h1><section id='tab-info'></section></main>"
    report = _audit_project_field_cases(
        tmp_path,
        [
            (
                "7012",
                html,
                {
                    "num_towers": None,
                    "total_units": None,
                    "land_area": None,
                    "scale": {
                        "number_of_towers": "3 towers",
                        "number_of_units": "1,200 units",
                        "land_area_raw": "4,000 m2",
                    },
                },
            )
        ],
    )

    fields = report["issues"][0]["project_field_audit"]
    for field in ("num_towers", "total_units", "land_area"):
        assert fields[field]["parsed_value"] is None
        assert fields[field]["status"] == "source_missing_after_scan"


def test_description_selector_claims_stay_text_candidates_and_redact_contacts(
    tmp_path: Path,
) -> None:
    sentence = (
        "Dự kiến bàn giao năm 2025, gọi 0912345678 hoặc email homes@example.com."
    )
    html = f"""
    <main>
      <h1>Contact Safe Residence</h1>
      <div class="js__prj-detail-content">{sentence}</div>
      <div class="re__detail-content">{sentence}</div>
      <div class="project-description">{sentence}</div>
    </main>
    """
    sources = (
        "selector:.js__prj-detail-content",
        "selector:.re__detail-content",
        "selector:.project-description",
    )
    claims = [
        {
            "value": 2025,
            "raw": sentence,
            "source": source,
            "rule_id": "handover_year_text_v1",
            "scope": "project_unknown",
            "temporal_status": "planned",
        }
        for source in sources
    ]
    report = _audit_project_field_cases(
        tmp_path,
        [
            (
                "7013",
                html,
                {
                    "handover_year": None,
                    "field_claims": {"handover_year": claims},
                },
            )
        ],
    )

    field = report["issues"][0]["project_field_audit"]["handover_year"]
    assert field["status"] == "present_text_candidate"
    assert "0912345678" not in json.dumps(report, ensure_ascii=False)
    assert "homes@example.com" not in json.dumps(report, ensure_ascii=False)
    assert "[PHONE REDACTED]" in json.dumps(report, ensure_ascii=False)
    assert "[EMAIL REDACTED]" in json.dumps(report, ensure_ascii=False)


def test_other_project_comparison_table_does_not_count_as_target_source(
    tmp_path: Path,
) -> None:
    html = """
    <main><h1>Target project</h1>
      <div class="js__prj-detail-content">
        <p>Target project is under development.</p>
        <p>Other project da ban giao nam 2021. Gia 43 trieu dong/m2.</p>
        <table><tr><th>Du an</th><th>Tien do</th></tr>
          <tr><td>Other project</td><td>Da ban giao nam 2021</td></tr>
        </table>
      </div>
    </main>
    """
    report = _audit_project_field_cases(tmp_path, [("7014", html, {})])

    field = report["issues"][0]["project_field_audit"]["handover_year"]
    assert field["status"] == "source_missing_after_scan"
    assert field["candidates"] == []
