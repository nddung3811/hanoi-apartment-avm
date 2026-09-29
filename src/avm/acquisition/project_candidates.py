"""Offline discovery of Batdongsan project links from saved listing HTML.

This module deliberately does not fetch URLs.  It replays the immutable listing
snapshots already present on disk and records the project-link evidence needed by
a later, separately gated project-detail acquisition step.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from avm.quality import redact_text

SCHEMA_VERSION = "batdongsan-project-candidates-offline-v1"
ARTIFACT_TYPE = "batdongsan_project_candidates"
_ALLOWED_HOSTS = {"batdongsan.com.vn", "www.batdongsan.com.vn"}
_PROJECT_PATH_RE = re.compile(
    r"^/du-an(?:-|/)[^/]*(?:/[^/]+)*/[^/]+-pj(?P<id>[0-9]+)/?$",
    re.IGNORECASE,
)


class _Anchor:
    """One raw anchor collected from a saved HTML document."""

    def __init__(self, *, href: str, ordinal: int) -> None:
        self.href = href
        self.ordinal = ordinal
        self.text_parts: list[str] = []

    @property
    def text(self) -> str:
        return redact_text(" ".join(self.text_parts), limit=160) or ""


class _AnchorParser(HTMLParser):
    """Collect anchor hrefs and small text evidence without executing HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.anchors: list[_Anchor] = []
        self._active: list[_Anchor] = []
        self._next_ordinal = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() != "a":
            return
        href = dict(attrs).get("href")
        if href is None:
            return
        anchor = _Anchor(href=href, ordinal=self._next_ordinal)
        self._next_ordinal += 1
        self._active.append(anchor)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.casefold() == "a" and self._active:
            self._finish_anchor()

    def handle_data(self, data: str) -> None:
        for anchor in self._active:
            anchor.text_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "a" and self._active:
            self._finish_anchor()

    def _finish_anchor(self) -> None:
        self.anchors.append(self._active.pop())


def discover_project_candidates(
    snapshot_dir: Path,
    output_path: Path,
    *,
    limit: int | None = None,
    snapshot_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Replay saved HTML and atomically write a project-candidate report.

    ``limit`` bounds the number of sorted ``*.html`` snapshot files inspected;
    it is intended for a quick offline smoke run.  Only absolute HTTPS anchors
    on the two Batdongsan hostnames whose path has the form ``/du-an.../<slug>-pj<ID>``
    are accepted.  No network access is performed.
    """

    snapshot_dir = Path(snapshot_dir).resolve()
    output_path = Path(output_path)
    _validate_limit(limit)
    _refuse_unrelated_output(output_path)
    if not snapshot_dir.is_dir():
        raise ValueError(f"snapshot directory does not exist: {snapshot_dir}")

    if snapshot_paths is None:
        paths = [path for path in snapshot_dir.rglob("*.html") if path.is_file()]
    else:
        root = snapshot_dir.resolve()
        paths = []
        for path in snapshot_paths:
            resolved = Path(path).resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError(f"Snapshot outside directory or missing: {path}")
            paths.append(resolved)
    paths = sorted(
        set(paths),
        key=lambda path: path.relative_to(snapshot_dir).as_posix().casefold(),
    )
    selected_paths = paths if limit is None else paths[:limit]

    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "source_project_id": "",
            "source_project_key": "",
            "preferred_source_url": "",
            "canonical_urls": set(),
            "url_aliases": set(),
            "anchor_texts": set(),
            "evidence": [],
        }
    )
    read_failures: list[dict[str, str]] = []
    valid_anchor_count = 0
    snapshots_with_project_anchor = 0

    for snapshot_path in selected_paths:
        try:
            body = snapshot_path.read_bytes()
        except OSError as error:
            read_failures.append(
                {
                    "snapshot_path": _relative_snapshot_path(
                        snapshot_path, snapshot_dir
                    ),
                    "error_type": type(error).__name__,
                }
            )
            continue

        parser = _AnchorParser()
        parser.feed(body.decode("utf-8", errors="replace"))
        parser.close()
        snapshot_hash = hashlib.sha256(body).hexdigest()
        snapshot_relpath = _relative_snapshot_path(snapshot_path, snapshot_dir)
        accepted_in_snapshot = 0

        for anchor in parser.anchors:
            candidate = _project_url(anchor.href)
            if candidate is None:
                continue
            source_project_id, canonical_url = candidate
            source_project_key = f"pj{source_project_id}"
            group = grouped[source_project_id]
            group["source_project_id"] = source_project_id
            group["source_project_key"] = source_project_key
            group["canonical_urls"].add(canonical_url)
            group["url_aliases"].add(anchor.href.strip())
            if anchor.text:
                group["anchor_texts"].add(anchor.text)
            group["evidence"].append(
                {
                    "snapshot_path": snapshot_relpath,
                    "snapshot_sha256": snapshot_hash,
                    "anchor_ordinal": anchor.ordinal,
                    "href": anchor.href.strip(),
                    "anchor_text": anchor.text,
                }
            )
            valid_anchor_count += 1
            accepted_in_snapshot += 1

        snapshots_with_project_anchor += int(accepted_in_snapshot > 0)

    candidates = []
    for source_project_id in sorted(grouped, key=_project_sort_key):
        group = grouped[source_project_id]
        canonical_urls = sorted(group["canonical_urls"])
        evidence = sorted(
            group["evidence"],
            key=lambda item: (
                str(item["snapshot_path"]).casefold(),
                int(item["anchor_ordinal"]),
                str(item["href"]),
            ),
        )
        candidates.append(
            {
                "source_project_id": group["source_project_id"],
                "source_project_key": group["source_project_key"],
                "preferred_source_url": canonical_urls[0],
                "canonical_urls": canonical_urls,
                "url_aliases": sorted(group["url_aliases"]),
                "anchor_texts": sorted(group["anchor_texts"]),
                "status": "candidate",
                "evidence": evidence,
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": ARTIFACT_TYPE,
        "mode": "offline_replay",
        "snapshot_dir": str(snapshot_dir),
        "limit": limit,
        "counts": {
            "snapshot_files_found": len(paths),
            "snapshots_scanned": len(selected_paths),
            "snapshots_with_project_anchor": snapshots_with_project_anchor,
            "snapshot_read_failures": len(read_failures),
            "valid_project_anchor_occurrences": valid_anchor_count,
            "unique_project_ids": len(candidates),
            "unique_canonical_urls": len(
                {url for candidate in candidates for url in candidate["canonical_urls"]}
            ),
            "unique_url_aliases": len(
                {url for candidate in candidates for url in candidate["url_aliases"]}
            ),
        },
        "read_failures": sorted(
            read_failures, key=lambda item: item["snapshot_path"].casefold()
        ),
        "candidates": candidates,
    }
    _write_json_atomic(output_path, report)
    return report


def _project_url(href: str) -> tuple[str, str] | None:
    """Return normalized source ID and canonical URL for one accepted href."""

    value = href.strip()
    if not value:
        return None
    try:
        parsed = urlparse(value)
        hostname = parsed.hostname
        netloc = parsed.netloc.casefold()
    except ValueError:
        return None
    if (
        parsed.scheme.casefold() != "https"
        or hostname is None
        or hostname.casefold() not in _ALLOWED_HOSTS
        or netloc not in _ALLOWED_HOSTS
        or not parsed.path
    ):
        return None
    match = _PROJECT_PATH_RE.fullmatch(parsed.path)
    if match is None:
        return None
    source_project_id = str(int(match.group("id")))
    canonical_path = parsed.path.rstrip("/")
    canonical_url = f"https://batdongsan.com.vn{canonical_path}"
    return source_project_id, canonical_url


def _project_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return (2**63 - 1, value)


def _relative_snapshot_path(path: Path, snapshot_dir: Path) -> str:
    return path.relative_to(snapshot_dir).as_posix()


def _validate_limit(limit: int | None) -> None:
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer or None")


def _refuse_unrelated_output(output_path: Path) -> None:
    if not output_path.exists():
        return
    if output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")
    try:
        existing = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"refusing to overwrite unrelated output: {output_path}"
        ) from error
    if (
        not isinstance(existing, dict)
        or existing.get("schema_version") != SCHEMA_VERSION
        or existing.get("artifact_type") != ARTIFACT_TYPE
    ):
        raise ValueError(f"refusing to overwrite unrelated output: {output_path}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    if path.exists() and path.read_bytes() == encoded:
        return
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
