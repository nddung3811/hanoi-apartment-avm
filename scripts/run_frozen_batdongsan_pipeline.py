"""Build one offline listing/project/GEO dataset from an immutable input freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _write_state(path: Path, state: dict) -> None:
    path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _last_json(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        pass
    else:
        if isinstance(value, dict):
            return value
    lines = content.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if not lines[index].lstrip().startswith("{"):
            continue
        try:
            value = json.loads("\n".join(lines[index:]))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError(f"No JSON result in {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(value: str | Path) -> Path:
    path = Path(str(value).replace("\\", "/"))
    return (path if path.is_absolute() else ROOT / path).resolve()


def _pipeline_command(
    *,
    quality_snapshot: Path,
    project_candidates: Path,
    project_records: Path,
    project_coordinates: Path,
    output_dir: Path,
    geo_cache: Path,
    identity_review: Path | None = None,
    timestamp_evidence: Path | None = None,
) -> list[str]:
    command = [
        "scripts/build_batdongsan_avm_pipeline.py",
        "--quality-snapshot",
        str(quality_snapshot),
        "--project-candidates",
        str(project_candidates),
        "--project-records",
        str(project_records),
        "--project-coordinates",
        str(project_coordinates),
        "--output-dir",
        str(output_dir),
        "--geo-cache",
        str(geo_cache),
        "--skip-analysis",
    ]
    if identity_review is not None:
        command.extend(["--identity-review", str(identity_review)])
    if timestamp_evidence is not None:
        command.extend(["--timestamp-evidence", str(timestamp_evidence)])
    return command


def _run(name: str, command: list[str], folder: Path, state: dict) -> dict:
    log = folder / f"{name}.log"
    state["stage"] = name
    state["stages"][name] = {"status": "running", "log": str(log)}
    _write_state(folder / "run_state.json", state)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            [sys.executable, *command],
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        state["stages"][name]["status"] = "failed"
        state["stages"][name]["exit_code"] = result.returncode
        _write_state(folder / "run_state.json", state)
        raise RuntimeError(f"{name} failed ({result.returncode}); see {log}")
    value = _last_json(log) if name != "listing_replay" else {}
    state["stages"][name] = {"status": "complete", "log": str(log), "result": value}
    _write_state(folder / "run_state.json", state)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-dir", required=True, type=Path)
    parser.add_argument(
        "--work-dir",
        required=True,
        type=Path,
        help="Separate writable directory for this run's outputs and state.",
    )
    parser.add_argument(
        "--reuse-listing-revision",
        action="store_true",
        help="Rebuild downstream quality and joins from an existing frozen replay.",
    )
    parser.add_argument("--project-records", type=Path)
    parser.add_argument("--identity-review", type=Path)
    parser.add_argument("--project-coordinates", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/national_avm",
    )
    parser.add_argument(
        "--geo-cache",
        type=Path,
        default=ROOT / "data/processed/geo_cache/geo_point_cache.sqlite",
    )
    parser.add_argument("--timestamp-evidence", type=Path)
    parser.add_argument(
        "--quality-output-dir",
        type=Path,
        help="Writable root for rebuilt quality artifacts (defaults under --work-dir).",
    )
    parser.add_argument(
        "--semantic-classification",
        type=Path,
        help="Reviewed listing semantics to apply when building final quality.",
    )
    args = parser.parse_args()
    freeze_folder = args.freeze_dir.resolve()
    folder = args.work_dir.resolve()
    if (
        folder == freeze_folder
        or folder.is_relative_to(freeze_folder)
        or freeze_folder.is_relative_to(folder)
    ):
        parser.error("--work-dir must be separate from --freeze-dir")
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = freeze_folder / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, key in (
        ("checkpoint.json", "checkpoint_sha256"),
        ("raw_aggregate.json", "raw_aggregate_sha256"),
    ):
        digest = _sha256(freeze_folder / filename)
        if digest != manifest[key]:
            raise ValueError(f"Frozen {filename} changed")
    project_manifest = _repo_path(manifest["project_manifest"])
    project_manifest_sha = _sha256(project_manifest)
    if project_manifest_sha != manifest["project_manifest_sha256"]:
        raise ValueError("Frozen project manifest changed")
    project_records = (
        args.project_records.resolve()
        if args.project_records is not None
        else _repo_path(manifest["project_records"])
    )
    project_records_payload = json.loads(project_records.read_text(encoding="utf-8"))
    if project_records_payload.get("manifest_sha256") != project_manifest_sha:
        raise ValueError("Project records do not match the frozen project manifest")
    if len(project_records_payload.get("detail_records", [])) != manifest[
        "project_details"
    ]:
        raise ValueError("Project record count disagrees with the frozen manifest")
    if args.project_records is None and _sha256(project_records) != manifest[
        "project_records_sha256"
    ]:
        raise ValueError("Frozen project records changed")

    quality_output_dir = (
        args.quality_output_dir.resolve()
        if args.quality_output_dir is not None
        else (folder / "quality_final").resolve()
    )
    if not quality_output_dir.is_relative_to(folder):
        parser.error("--quality-output-dir must be inside --work-dir")
    if args.project_coordinates is not None and not args.project_coordinates.is_file():
        parser.error(
            f"Project coordinates artifact not found: {args.project_coordinates}"
        )
    if not args.geo_cache.is_file():
        parser.error(f"GEO cache not found: {args.geo_cache}")
    if args.identity_review is not None and not args.identity_review.is_file():
        parser.error(f"Identity review artifact not found: {args.identity_review}")
    if args.timestamp_evidence is not None and not args.timestamp_evidence.is_file():
        parser.error(
            f"Timestamp evidence artifact not found: {args.timestamp_evidence}"
        )

    revision_input = freeze_folder / "listing_revision.json"
    if args.reuse_listing_revision and not revision_input.is_file():
        parser.error(
            "--reuse-listing-revision requires freeze-dir/listing_revision.json"
        )
    state = {
        "schema_version": "batdongsan-offline-build-run-v1",
        "input_manifest": str(folder / "pre_build_manifest.json"),
        "started_at_utc": datetime.now(UTC).isoformat(),
        "stage": "started",
        "stages": {},
        "network_used": False,
        "input_sha256": {
            "freeze_manifest": _sha256(manifest_path),
            "raw_aggregate": manifest["raw_aggregate_sha256"],
            "checkpoint": manifest["checkpoint_sha256"],
            "listing_revision": (
                _sha256(revision_input) if revision_input.is_file() else None
            ),
            "project_manifest": project_manifest_sha,
            "project_records": _sha256(project_records),
            "identity_review": (
                _sha256(args.identity_review) if args.identity_review else None
            ),
            "geo_cache": _sha256(args.geo_cache),
            "timestamp_evidence": (
                _sha256(args.timestamp_evidence)
                if args.timestamp_evidence
                else None
            ),
            "project_coordinates": (
                _sha256(args.project_coordinates)
                if args.project_coordinates
                else None
            ),
            "semantic_classification": (
                _sha256(args.semantic_classification)
                if args.semantic_classification
                else None
            ),
        },
    }
    _write_state(folder / "run_state.json", state)
    revision = (
        freeze_folder / "listing_revision.json"
        if args.reuse_listing_revision
        else folder / "listing_revision.json"
    )
    if args.reuse_listing_revision:
        replay = json.loads(revision.read_text(encoding="utf-8"))
        initial_dir = (
            ROOT / "data/quality/national_quality" / replay["snapshot_id"]
        ).resolve()
        if not initial_dir.is_dir():
            raise ValueError("Frozen listing replay source snapshot is missing")
        state["reused_listing_revision_sha256"] = hashlib.sha256(
            revision.read_bytes()
        ).hexdigest()
        _write_state(folder / "run_state.json", state)
    else:
        initial = _run(
            "initial_quality",
            [
                "scripts/build_batdongsan_national_quality.py",
                "--raw",
                str(freeze_folder / "raw_aggregate.json"),
                "--checkpoint",
                str(freeze_folder / "checkpoint.json"),
                "--output-dir",
                str(folder / "quality_initial"),
            ],
            folder,
            state,
        )
        initial_dir = Path(initial["output"]).resolve()
        _run(
            "listing_replay",
            [
                "scripts/replay_batdongsan_listings.py",
                "--snapshot-dir",
                str(initial_dir),
                "--output",
                str(revision),
            ],
            folder,
            state,
        )
    final_command = [
        "scripts/build_batdongsan_national_quality.py",
        "--raw",
        str(initial_dir / "raw.json"),
        "--checkpoint",
        str(initial_dir / "checkpoint.json"),
        "--listing-revision",
        str(revision),
        "--output-dir",
        str(quality_output_dir),
    ]
    if args.semantic_classification is not None:
        final_command.extend(
            ["--semantic-classification", str(args.semantic_classification.resolve())]
        )
    final = _run(
        "final_quality",
        final_command,
        folder,
        state,
    )
    final_dir = Path(final["output"]).resolve()
    candidates = final_dir / "project_candidates_frozen.json"
    _run(
        "project_candidates",
        [
            "scripts/discover_batdongsan_projects_offline.py",
            "--snapshot-dir",
            str(ROOT / "data/raw/detail_html"),
            "--raw-records",
            str(final_dir / "raw.json"),
            "--output",
            str(candidates),
        ],
        folder,
        state,
    )
    project_coordinates = args.project_coordinates
    if project_coordinates is None:
        project_coordinates = folder / "project_map_points.json"
        _run(
            "project_coordinates",
            [
                "scripts/extract_batdongsan_project_coordinates.py",
                "--project-records",
                str(project_records),
                "--output",
                str(project_coordinates),
            ],
            folder,
            state,
        )
    else:
        state["project_coordinates_reused_sha256"] = _sha256(project_coordinates)
        _write_state(folder / "run_state.json", state)
    dataset = _run(
        "unified_dataset",
        _pipeline_command(
            quality_snapshot=final_dir,
            project_candidates=candidates,
            project_records=project_records,
            project_coordinates=project_coordinates,
            output_dir=args.output_dir,
            geo_cache=args.geo_cache,
            identity_review=args.identity_review,
            timestamp_evidence=args.timestamp_evidence,
        ),
        folder,
        state,
    )
    dataset_dir = Path(dataset["output_dir"]).resolve()
    _run(
        "integration_audit",
        [
            "scripts/audit_batdongsan_unified.py",
            "--dataset-dir",
            str(dataset_dir),
            "--output",
            str(folder / "integration_audit.json"),
        ],
        folder,
        state,
    )
    state["stage"] = "complete"
    state["completed_at_utc"] = datetime.now(UTC).isoformat()
    state["dataset_dir"] = str(dataset_dir)
    _write_state(folder / "run_state.json", state)
    print(json.dumps({"dataset_dir": str(dataset_dir)}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
