# Mogi semantic parsing and day-one audit

## Layer boundary

The semantic pipeline is deliberately separate from acquisition:

```text
immutable raw snapshot
→ Mogi-specific extraction
→ conservative semantic normalization
→ rule-based quality/audit flags
→ versioned interim Parquet
```

Raw gzip payloads and acquisition metadata are never modified. The batch
builder replays stored bodies and writes new derived artifacts. Every row keeps
the source snapshot ID, payload SHA-256, crawl timestamp, URL, source listing
ID, and `parser_version`, so a later parser can be compared or rerun.

Offline smoke fixtures are excluded from live semantic batches. New audit run
manifests record `acquisition_mode`; a legacy fixture marker is retained only
to prevent known pre-manifest fixtures from contaminating existing local data.

## Extraction and normalization

Mogi extraction reads only listing content selectors and raw attribute pairs.
It does not inspect or extract agent/contact regions. Project remains missing
when no explicit structured project field exists; the parser does not infer a
canonical project from title or description.

Prices retain one of `EXACT_TOTAL`, `UNIT_PRICE`, `FROM_PRICE`, `PRICE_RANGE`,
`NEGOTIABLE`, `MISSING`, or `AMBIGUOUS`. Ranges retain lower and upper bounds
rather than a fabricated midpoint. Areas retain `EXACT`, `RANGE`, `MISSING`,
or `AMBIGUOUS`; gross/net/carpet basis remains `UNKNOWN` unless explicit.

Simple title/description mention extraction supports quality comparison, not
offer extraction or full NLP. `MATCH`, `MULTIPLE_VALUES`, `CONFLICT`, and
`NOT_MENTIONED` describe agreement with structured fields. They do not decide
which mention belongs to a focal apartment.

## Listing semantic classifier

The v1 classifier emits `SINGLE_UNIT`, `MULTI_UNIT`, `PROJECT_AD`, or
`UNCERTAIN`, a confidence value, and inspectable reason flags. Multiple fields
or a multi-unit keyword combined with multiple values are strong evidence.
A keyword alone is weak evidence and does not auto-label a listing as
`MULTI_UNIT`.

This classifier is an audit aid, not ground truth. Manual-label columns are
blank in the generated review CSV and must be completed by a reviewer.

## Quality gate and limits

The report records parser success, exact price/area rates, bedroom/bathroom/
project coverage, semantic classes, structured/text outcomes, preliminary
usable rows, and the ten most frequent failure flags. A preliminary usable row
must be `SINGLE_UNIT`, have exact total price and exact area, and have no
price/area conflict or multiple-value signal.

Collection remains governed by `source_access_mogi.md`: at most two discovery
pages and 30 detail attempts in one manual bounded audit, sequentially, with a
minimum three-second delay and immediate stop on a block/interstitial, 403, or
429. The requested 100–200 same-day batch is not authorized by the current
gate. Parser quality does not itself expand collection permission.
