from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.experiments.phase3a_single_field import (  # noqa: E402
    EXPERIMENTS,
    fit_candidate,
    preflight,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Single-field Phase 3A train-only Group-OOF recovery"
    )
    parser.add_argument("command", choices=("preflight", "fit"))
    parser.add_argument(
        "--reviewer-gate",
        type=Path,
        help="Independent JSON reviewer gate required by the fit command",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(EXPERIMENTS),
        default="house_orientation",
        help="Frozen one-field recovery variant",
    )
    args = parser.parse_args()
    experiment = EXPERIMENTS[args.variant]
    if args.command == "preflight":
        evidence = preflight(ROOT, experiment)
        print(
            f"preflight {evidence['status']}: "
            f"{evidence['candidate_train_covariates_rows']} train covariates; "
            f"fit_count={evidence['fit_count']}"
        )
        return 0
    if args.reviewer_gate is None:
        parser.error("fit requires --reviewer-gate")
    result = fit_candidate(
        ROOT, reviewer_gate_path=args.reviewer_gate, experiment=experiment
    )
    print(
        f"candidate fits={result['fit_count']}; OOF rows={result['oof_rows']}; "
        f"runtime={result['total_elapsed_seconds']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
