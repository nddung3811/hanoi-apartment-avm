from avm.acquisition.project_page_health import (
    classify_project_response,
    inspect_project_response,
)

PROJECT_ID = "6277"
PROJECT_URL = "https://batdongsan.com.vn/du-an-can-ho-chung-cu-ha-noi/green-home-pj6277"


def _valid_project_html() -> str:
    return """
    <html>
      <head><title>Green Home Residence</title></head>
      <body>
        <main>
          <h1>Green Home Residence</h1>
          <p>Khu căn hộ tại Phường An Phú, Thành phố Thủ Đức.</p>
          <dl>
            <div><dt>Địa chỉ</dt><dd>Phường An Phú, Thành phố Thủ Đức</dd></div>
            <div><dt>Chủ đầu tư pháp lý</dt><dd>Green Home Việt Nam</dd></div>
          </dl>
        </main>
      </body>
    </html>
    """


def test_200_valid_project_page() -> None:
    result = classify_project_response(
        _valid_project_html(),
        status=200,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result == {
        "classification": "VALID",
        "reason": "valid_project_page",
    }


def test_real_project_editor_section_is_a_content_signal() -> None:
    html = (
        "<html><title>Demo Tower</title><body><h1>Demo Tower</h1>"
        "<div class='re__project-main-content'>"
        "<p>Project overview and location content.</p></div></body></html>"
    )
    assert classify_project_response(
        html, status=200, expected_project_id=PROJECT_ID, final_url=PROJECT_URL
    ) == {"classification": "VALID", "reason": "valid_project_page"}


def test_403_valid_project_dom_is_blocked() -> None:
    result = classify_project_response(
        _valid_project_html(),
        status=403,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result == {
        "classification": "BLOCKED",
        "reason": "http_403_access_denied",
    }


def test_403_generic_title_and_body_is_blocked() -> None:
    html = """
    <html>
      <head><title>Generic response</title></head>
      <body><h1>Generic response</h1><p>Some unrelated response body.</p></body>
    </html>
    """

    result = classify_project_response(
        html,
        status=403,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result == {
        "classification": "BLOCKED",
        "reason": "http_403_access_denied",
    }


def test_403_visible_challenge_is_blocked() -> None:
    html = """
    <html>
      <head><title>Just a moment...</title></head>
      <body><div>Performing security verification</div></body>
    </html>
    """

    result = classify_project_response(
        html,
        status=403,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result == {
        "classification": "BLOCKED",
        "reason": "visible_challenge_or_interstitial",
    }


def test_200_soft_404_is_invalid() -> None:
    html = """
    <html>
      <head><title>Project not found</title></head>
      <body><main><h1>Project not found</h1><p>Không tìm thấy dự án.</p></main></body>
    </html>
    """

    result = classify_project_response(
        html,
        status=200,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result == {"classification": "INVALID", "reason": "soft_404_page"}


def test_wrong_project_id_is_invalid() -> None:
    result = classify_project_response(
        _valid_project_html(),
        status=200,
        expected_project_id="9999",
        final_url=PROJECT_URL,
    )

    assert result == {
        "classification": "INVALID",
        "reason": "unexpected_project_id",
    }


def test_off_domain_final_url_is_invalid() -> None:
    result = classify_project_response(
        _valid_project_html(),
        status=200,
        expected_project_id=PROJECT_ID,
        final_url="https://example.com/project-pj6277",
    )

    assert result == {
        "classification": "INVALID",
        "reason": "off_domain_final_url",
    }


def test_hidden_challenge_text_does_not_block_genuine_project_dom() -> None:
    html = _valid_project_html().replace(
        "</body>", "<div hidden>Performing security verification</div></body>"
    )

    result = classify_project_response(
        html,
        status=200,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )

    assert result["classification"] == "VALID"


def test_nested_hidden_nodes_do_not_crash_classifier() -> None:
    html = _valid_project_html().replace(
        "</body>",
        "<div hidden><span>Performing security verification</span></div></body>",
    )
    result = classify_project_response(
        html,
        status=200,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )
    assert result["classification"] == "VALID"


def test_diagnostic_reports_bounded_visible_evidence_without_raw_html() -> None:
    diagnostic = inspect_project_response(
        _valid_project_html(),
        status=403,
        expected_project_id=PROJECT_ID,
        final_url=PROJECT_URL,
    )
    assert diagnostic["http_status"] == 403
    assert diagnostic["html_size_bytes"] > 0
    assert len(diagnostic["html_sha256"]) == 64
    assert diagnostic["title"] == "Green Home Residence"
    assert diagnostic["h1"] == "Green Home Residence"
    assert diagnostic["parser_fields"]["location"] is True
    assert diagnostic["marker_groups"]["challenge"] == []
    assert "html" not in diagnostic["visible_text_preview"].casefold()
