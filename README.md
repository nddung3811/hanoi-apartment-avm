# Hanoi Apartment AVM

Research foundation for an asking-price Automated Valuation Model (AVM) for Hanoi apartments, built from self-collected web data.

## Scope and current phase

Version 1 is intended to predict a listing's asking price. It is not a transaction-price model and does not claim to estimate fair market value.

The project is currently in the data acquisition and data-quality research phase. Crawler, parser, modeling, feature engineering, entity-resolution, NLP, and portal-specific implementations are intentionally deferred.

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

Run the test suite and lint checks:

```bash
pytest
ruff check .
```
