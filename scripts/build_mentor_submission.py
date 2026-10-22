"""Export the sealed clean mentor submission; never overwrites a destination."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mentor_submission/avm_research_v1"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    target = a.output.resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError("Output must be within this workspace")
    if target.exists():
        raise FileExistsError("Submission output already exists")
    m = json.loads((SOURCE / "submission_manifest.json").read_text(encoding="utf-8"))
    for rel, item in m["files"].items():
        source = SOURCE / rel
        if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Pinned source drift: " + rel)
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    shutil.copyfile(
        SOURCE / "submission_manifest.json", target / "submission_manifest.json"
    )
    verification_manifest = SOURCE / "verification/verification_manifest.json"
    if verification_manifest.is_file():
        verification = json.loads(verification_manifest.read_text(encoding="utf-8"))
        for rel, item in verification["files"].items():
            source = SOURCE / rel
            if hashlib.sha256(source.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("Verification drift: " + rel)
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        shutil.copyfile(
            verification_manifest, target / "verification/verification_manifest.json"
        )
    print(
        json.dumps(
            {
                "output": str(target),
                "files": len(m["files"]),
                "source_manifest_sha256": hashlib.sha256(
                    (SOURCE / "submission_manifest.json").read_bytes()
                ).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
