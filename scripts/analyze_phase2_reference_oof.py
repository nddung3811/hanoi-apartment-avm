"""Analyze saved corrected-T00 fold fits; this command performs no estimator fit."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.diagnostics.phase2_reference import run_full_reference_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        default=Path("configs/anchors/corrected_t00_20261010.toml"),
    )
    parser.add_argument(
        "--oof-dir",
        type=Path,
        default=Path("reports/avm/phase2_research_basis/run_20261011/oof"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/avm/phase2_research_basis/run_20261011/2b_reference"),
    )
    args = parser.parse_args()
    root = args.repo_root.resolve()
    anchor = args.anchor if args.anchor.is_absolute() else root / args.anchor
    oof_dir = args.oof_dir if args.oof_dir.is_absolute() else root / args.oof_dir
    output = (
        args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    )
    result = run_full_reference_audit(
        repo_root=root,
        anchor_path=anchor,
        oof_dir=oof_dir,
        output_dir=output,
    )
    print(
        "PASS diagnostics-only: "
        "rows="
        f"{result['reference_vs_final_and_correction']['overall']['reference']['n']} "
        f"outputs={output}"
    )


if __name__ == "__main__":
    main()
