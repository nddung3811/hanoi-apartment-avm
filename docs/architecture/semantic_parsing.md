# Mogi semantic parsing and day-one audit

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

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

Parser `mogi-v1.2.0` explicitly partitions the page. Target semantics use only
the primary title, `.info-attrs`, and the `Giới thiệu` body in
`.info-content-body`. Similar-property cards, `Có thể bạn muốn xem`, project
metadata, map content, broker sidebar, advertising, discovery content, and
footer text are not part of `main_listing_text_raw`. Project links and map
embeds are parsed separately and never contribute price/area/room evidence.

The v1.0 implementation already selected the introduction node rather than
calling whole-page `get_text()`. Replay of the 30-row batch therefore did not
confirm similar cards as the direct cause of its conflicts. Confirmed causes
included a gross/net pair being treated as two apartments, `tr` matching the
beginning of an unrelated word, and compatible obfuscated prices such as
`8.x tỷ` being compared as exact literals. Explicit region boundaries remain
necessary to prevent future regressions.

Prices retain one of `EXACT_TOTAL`, `UNIT_PRICE`, `FROM_PRICE`, `PRICE_RANGE`,
`NEGOTIABLE`, `MISSING`, or `AMBIGUOUS`. Ranges retain lower and upper bounds
rather than a fabricated midpoint. Areas retain `EXACT`, `RANGE`, `MISSING`,
or `AMBIGUOUS`; gross/net/carpet basis remains `UNKNOWN` unless explicit.

Simple title/description mention extraction supports quality comparison, not
offer extraction or full NLP. `MATCH`, `MULTIPLE_VALUES`, `CONFLICT`, and
`NOT_MENTIONED` describe agreement with structured fields. They do not decide
which mention belongs to a focal apartment.

A labeled pair such as `115/107m2 (tim tường/thông thủy)` is one area context,
with separate gross/net values. The structured area remains the primary value;
its basis is set only when it matches an explicitly labeled side. Unlabeled
pairs stay unresolved. Loan, down-payment, and payment mentions are retained as
raw mentions but excluded from target-price agreement. Obfuscated or rounded
mentions may be compatible with a structured exact price, but are never used to
replace that exact target.

Version 1.2 adds conservative contextual rules. `nhỉnh`, `hơn`, `khoảng`, and
`tầm` are compatibility evidence only; they never create an exact target.
Obfuscated values such as `8.x tỷ` are compared within their billion-dong band,
not against every nearby integer value. Areas are merged only when both the
absolute difference is at most `0.75 m²` and the relative difference is at most
`1%`; this preserves materially different values such as `110` and `115 m²`.
Bedroom phrases describing conversion or alternative layout are stored as
`potential_bedrooms` and excluded from current-bedroom comparison.

An explicit Mogi `-prj...` link can supply raw project name, URL, and source
project ID. Developer, location, and year are populated only from a dedicated
project metadata region when present. No fuzzy matching or canonical project
resolution occurs. `project_source` distinguishes a dedicated project section,
primary listing attribute, and an internal `-prj` taxonomy link; downstream
work must not treat these as equally authoritative.

Coordinates are read only from an existing Google Maps embed `q=lat,lon` value;
the parser does not call Google Maps or geocode. Range validity and a broad
Hanoi plausibility flag are stored separately. A coordinate may identify a
project, building, or representative point and is not guaranteed to be the
precise location of an individual apartment.

## Listing semantic classifier

The v1 classifier emits `SINGLE_UNIT`, `MULTI_UNIT`, `PROJECT_AD`, or
`UNCERTAIN`, a confidence value, and inspectable reason flags. Multiple fields
or a multi-unit keyword combined with multiple values are strong evidence.
A keyword alone is weak evidence and does not auto-label a listing as
`MULTI_UNIT`.

`PROJECT_AD` takes precedence when the page broadly launches or advertises a
project and lists configurations without a clear focal unit. `MULTI_UNIT` is
reserved for a concrete inventory listing with multiple unit/price/area
combinations; a project keyword alone does not turn every inventory page into
`PROJECT_AD`. Large-area or commercial-use candidates receive an
`out_of_scope_candidate` quality flag and remain conservatively reviewable as
`UNCERTAIN`.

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

For a reproducible parser comparison, pass the prior report explicitly:

```bash
python scripts/build_mogi_semantic_audit.py --source mogi \
  --baseline-report reports/<prior-report>.json
```

The new report embeds before/after counts and every listing whose predicted
class changed. Both Parquet files remain immutable derived artifacts.
