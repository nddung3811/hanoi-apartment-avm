"""Versioned path wrapper for the unchanged T00 runner on the frozen revised cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_data_v2_t00_baseline as t00

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
ATTEMPT = RUN / "baseline_quality_exclusion_attempt_002"
t00.COHORT = COHORT
t00.GEO_AUDIT = COHORT / "geo_source_availability_v1.json"
t00.RECEIPT = RUN / "quality_exclusion_attempt_003/cohort_reproduction_receipt.json"
t00.PROTOCOL = RUN / "baseline_protocol_quality_exclusion_v3.json"
t00.SOURCE_VALIDATION = RUN / "baseline_source_validation_quality_exclusion_v3.json"
t00.BASELINE = ATTEMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--mode", choices=("preflight", "fit"), required=True)
    parser.add_argument("--attempt", type=Path, default=ATTEMPT)
    args = parser.parse_args()
    result = t00.preflight(args.root, args.attempt) if args.mode == "preflight" else t00.fit(args.root, args.attempt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
