# Public release scope and privacy review

Reviewed on 30 November 2026 before publication. This repository publishes code, configuration templates, tests, aggregate research documentation, public administrative reference tables and the reviewed presentation. The source apartment dataset, bulk row-level prediction exports and fitted model binaries are not distributed.

## What was removed from the public history

The complete Overleaf ZIP contained individual training/test observations with source identifiers, targets and predictions. It was excluded from every public branch and historical revision, rather than only deleted from the latest tree. The full original repository and bundle remain in a private archive.

Nonpublic commit email addresses were replaced with noreply addresses while preserving author names. Public code history was prepared separately from the original private repository so the public repository never received the excluded ZIP object. Original research files remain available privately to the owner.

## Review performed

- Inventoried all six source branches and 58 historical commits before cleanup, including deleted paths and binary objects.
- Ran Gitleaks 8.30.1 locally against Git history with redacted output and default provider rules. One generic-key alert was verified as an OOF baseline model identifier. The checked-in exception matches only that exact assignment in its specific source file.
- Inspected archive members, including the slide's embedded workbook. The removed bundle contained the row-level tables; the retained presentation uses research summaries and charts.
- Scanned extracted archive text for credentials and contact information. Ran local OCR on 34 distinct report/slide images; no email or mobile-number alerts were produced.
- Checked contact-like values in test fixtures: they are synthetic sequence/dummy numbers and reserved example email domains, not seller contact exports.
- Checked repository publication surfaces: no releases/assets, issues/PRs, Actions runs, wiki or Pages content existed to expose additional research data.

The raw scan reports, extracted content, email mappings and original Git backup stay local/private. They are not part of this checkout. No paid scanning service or external ML API was used.

## Keep future changes within this scope

Raw snapshots, model files and data directories remain ignored. Compressed ZIP exports are ignored because they can conceal datasets even when `data/` itself is excluded. Keep any new binary deliverable under review, including embedded workbooks and image text.

To scan locally with Gitleaks installed:

```bash
gitleaks git . --log-opts="--all --full-history" --config .gitleaks.toml --ignore-gitleaks-allow --redact=100
gitleaks dir . --config .gitleaks.toml --ignore-gitleaks-allow --redact=100 --max-archive-depth 3
```

Run directory scans on a clean public checkout; local research workspaces intentionally contain private ignored artifacts. This is a point-in-time review, not a guarantee about future commits or every possible detector blind spot. Synthetic examples and aggregate case studies are separate from a redistributable source dataset.
