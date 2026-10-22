"""Run the unchanged Data v2 T00 baseline code on the frozen 8,035-row cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_data_v2_t00_baseline as t00

RUN = Path("reports/avm/data_v2/run_20261012")
COHORT = RUN / "candidate_attempt_004"
QUALITY = RUN / "quality_exclusion_attempt_001"
ATTEMPT = RUN / "baseline_quality_exclusion_attempt_001"

# Rebind only input/output paths. All matrix, reference, preprocessing, estimator,
# metric, fit, and saved-pipeline replay logic remains in the pinned T00 runner.
t00.COHORT = COHORT
t00.GEO_AUDIT = COHORT / "geo_source_availability_v1.json"
t00.RECEIPT = QUALITY / "cohort_reproduction_receipt.json"
t00.PROTOCOL = RUN / "baseline_protocol_quality_exclusion_v1.json"
t00.SOURCE_VALIDATION = RUN / "baseline_source_validation_quality_exclusion_v1.json"
t00.BASELINE = ATTEMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--mode", choices=("preflight", "fit"), required=True)
    parser.add_argument("--attempt", type=Path, default=ATTEMPT)
    args = parser.parse_args()
    if args.mode == "preflight":
        result = t00.preflight(args.root, args.attempt)
    else:
        result = t00.fit(args.root, args.attempt)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
