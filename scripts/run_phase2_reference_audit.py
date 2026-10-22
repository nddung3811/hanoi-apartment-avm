"""Run the frozen corrected-T00 Phase 2B OOF reference audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from avm.diagnostics.phase2_reference import run_corrected_t00_oof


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
        "--output-dir",
        type=Path,
        default=Path("reports/avm/phase2_research_basis/run_20261011/oof"),
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    anchor = args.anchor if args.anchor.is_absolute() else repo_root / args.anchor
    output = (
        args.output_dir
        if args.output_dir.is_absolute()
        else repo_root / args.output_dir
    )
    result = run_corrected_t00_oof(
        repo_root=repo_root, anchor_path=anchor, output_dir=output
    )
    print(
        f"PASS {result['anchor_id']}: rows={result['train_observation_count']} "
        f"folds={result['fold_count']} fits={result['fit_count']} "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
