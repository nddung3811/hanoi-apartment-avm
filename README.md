# Hanoi Apartment AVM

Research foundation for an asking-price Automated Valuation Model (AVM) for Hanoi apartments, built from self-collected web data.

## Scope and current phase

Version 1 is intended to predict a listing's asking price. It is not a transaction-price model and does not claim to estimate fair market value.

The project is currently in the bounded acquisition, semantic data-quality,
and first-baseline phase. A versioned Mogi parser and a small canonical dataset
builder exist for diagnostics; production crawling, entity resolution, and NLP
remain intentionally deferred.

The planned high-level pipeline is:

```text
acquisition → raw snapshots → parsing → data quality → entity resolution → canonical dataset → features → ML
```

Collected raw data and other generated files must never be committed to Git. The `data/` tree contains only tracked directory placeholders at this stage.

## Development setup

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the package and minimal development tools in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"

# Add the optional lightweight baseline-model dependency when needed:
python -m pip install -e ".[dev,ml]"
```

Run the offline acquisition smoke pipeline:

```bash
python scripts/smoke_crawl.py --source fixture
```

Run the Batdongsan adapter against its sanitized offline fixtures with the
same bounded frame used for a future manual smoke:

```bash
python scripts/smoke_crawl.py --source batdongsan --max-pages 1 --max-details 5
```

The fixture pipeline records discovery and snapshot metadata in
`data/metadata/acquisition.duckdb`, stores gzip-compressed raw bytes under
`data/raw/`, and reads the payload back to verify replay. These generated files
are local-only and ignored by Git. Batdongsan live mode is currently disabled
pending the source-access review in
`docs/research/source_access_batdongsan.md`.

Run the selected Mogi adapter entirely offline:

```bash
python scripts/smoke_crawl.py --source mogi --max-pages 1 --max-details 5
```

After reviewing `docs/research/source_access_mogi.md`, a deliberately bounded
live smoke must be invoked explicitly. It is sequential, disables retries, and
enforces a minimum three-second delay:

```bash
python scripts/smoke_crawl.py --source mogi --live --max-pages 1 --max-details 5 --delay-seconds 5
```

Mogi access is used only for the owner-approved, non-commercial research
scope documented in `docs/research/source_access_mogi.md`. Do not bypass
robots, CAPTCHA, rate limits, or access controls.

Run the bounded card-first MVP collection (20 category pages, at most 300
unique IDs, no detail requests during category collection):

```bash
python scripts/collect_mogi_cards_mvp.py --source mogi --max-pages 20 --max-unique-listings 300 --delay-seconds 5
```

The command then validates a stratified 30-card sample, reusing existing detail
snapshots first and making no more than 10 new detail requests. It writes
ignored local artifacts under `data/interim/` and `reports/`. It must remain a
manual invocation; it does not authorize 500–1,000-listing collection.

Run one bounded acquisition audit manually with the conservative defaults
(one discovery page, at most 20 details, five-second delay):

```bash
python scripts/run_acquisition_audit.py --source mogi
```

The absolute audit caps are explicit and never increased silently:

```bash
python scripts/run_acquisition_audit.py --source mogi --max-pages 2 --max-details 30 --delay-seconds 5
```

Inspect linked run history and observation-only metrics:

```bash
python scripts/report_acquisition_audit.py --source mogi
```

For an offline demonstration, add `--offline-fixture` to the audit command.
Read `docs/architecture/acquisition_audit.md` before scheduling repeated live
runs. A disappearance is not a transaction signal, and a changed payload hash
does not identify which content changed.

Replay the latest valid, non-fixture Mogi snapshot for each listing into a
versioned interim Parquet, JSON quality report, and manual-review CSV:

```bash
python scripts/build_mogi_semantic_audit.py --source mogi --max-listings 200 --audit-sample-size 75
```

Compare a parser replay with a prior report without making network requests:

```bash
python scripts/build_mogi_semantic_audit.py --source mogi --baseline-report reports/<prior-report>.json
```

The frozen MVP parser is `mogi-v1.2.0`. It preserves raw fields and distinguishes
exact total, unit, from, range, negotiable, missing, and ambiguous price
semantics. Manual labels in the
CSV are intentionally blank. Generated data under `data/` and `reports/` stays
local and ignored by Git. Read `docs/architecture/semantic_parsing.md` and the
current Mogi access gate before any live run; parser readiness does not permit
collection beyond the documented bounded MVP frame.

Listing-card parsing is separate from detail parsing. Read
`docs/research/mogi_listing_card_analysis.md` and the latest
`docs/research/mogi_category_smoke_20260914.md` before planning further
collection.

Build the conservative canonical v0.1 dataset from the latest local card,
quality, and semantic-detail artifacts. This does not access the network:

```bash
python scripts/build_canonical_dataset.py
```

The command writes `data/processed/canonical_v0_1.parquet`, a full audit view,
metadata, and an EDA/quality report. Run the first diagnostic baselines with a
fixed district-stratified MVP split:

```bash
python scripts/run_baselines.py
```

The target is total Hanoi apartment asking price. B0/B1 medians are computed
from training rows only. The split is not temporal validation, and the current
dataset is not yet a production or fair-market-value dataset. See
`docs/architecture/canonical_baseline.md` for the inclusion rules and model
limitations.

Build the v0.2 project/spatial enrichment from local detail snapshots first.
The command is offline unless `--live` is supplied; live mode is bounded to at
most 80 new sequential detail requests and must remain within the documented
non-commercial Mogi access gate:

```bash
python scripts/enrich_mogi_details.py --max-details 80
python scripts/enrich_mogi_details.py --live --max-details 80 --delay-seconds 5
```

This preserves `canonical_v0_1.parquet` and writes
`canonical_v0_2.parquet`, metadata, and an enrichment report. Project mapping
is conservative, does not use asking price, and coordinates are read only from
embedded Mogi HTML; no geocoding or external maps API is used.

Run the comparable feature ablation on the same persisted v0.1 split:

```bash
python scripts/run_feature_ablation.py
```

The ablation compares the district-median baseline with core, project, spatial,
and combined models. It is a diagnostic holdout, not temporal validation, and
does not establish transaction-price or fair-market-value accuracy. See
`docs/architecture/project_spatial_enrichment.md` for the decisions and
limitations.

Replay the existing detail snapshots to audit non-target attributes and build
canonical v0.3. This command is offline and does not crawl:

```bash
python scripts/build_mogi_detail_features.py --manual-sample-size 40
python scripts/run_feature_ablation.py
```

The detail audit writes a separate feature Parquet, a sanitized manual-review
CSV, `canonical_v0_3.parquet`, metadata, and a coverage report. Only audit-
gated detail groups are added to the v0.3 ablation; low-coverage fields remain
available for review but are not forced into the model. See
`docs/architecture/detail_features.md`.

Run the test suite and lint checks:

```bash
pytest
ruff check .
```
