from pathlib import Path

from avm.diagnostics.phase2e_adjudication import build_seven_field_outputs

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cache = root / Path(
        "reports/avm/phase2e_data_adjudication/run_20261011/shared/phase2e_cohort.jsonl"
    )
    output = root / Path("reports/avm/phase2e_data_adjudication/run_20261011")
    print(build_seven_field_outputs(cache, output))
