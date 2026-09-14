# Mogi listing-card analysis

> Historical baseline before the first live category snapshot. The zero-category
> evidence and N/A coverage below are superseded for current status by
> `docs/research/mogi_category_smoke_20260914.md`, which records two replayable
> live category pages and real card coverage.

## Scope and evidence

This analysis is offline-only. It uses the current DuckDB metadata, the 35
stored Mogi raw payload files, the 39 discovery rows, and the 39 detail
snapshot rows. No Mogi request was made for this task.

The current metadata contains 39 discovery observations for 30 unique listing
IDs and 39 detail snapshots for the same 30 unique IDs. However, all 35 raw
Mogi payload files are detail HTML. There are **zero stored discovery/category
page bodies** (`response_classification = valid_discovery_page`), so real card
field coverage and card-vs-detail value accuracy cannot yet be estimated.
The existing `mogi_category.html` is a small link-only test fixture, not a
captured category response.

## Card parser

`src/avm/parsing/mogi_cards.py` provides `MogiListingCardParser`, independent
of the frozen detail parser. It extracts only explicit card-level markup and
keeps the following provenance on every parsed card:

- source;
- discovery snapshot ID when one exists;
- discovery URL;
- page/cursor;
- rank on page;
- crawl timestamp;
- source listing ID and listing URL;
- card parser version.

Supported optional card fields are title, raw/normalized asking price,
raw/normalized area, bedrooms, bathrooms, location, explicit project
candidate, published text, thumbnail URL, and promoted flag. Missing or
malformed fields remain null; the parser does not call the detail parser or
infer project identity.

## Observed coverage

| Field | Coverage in stored real category HTML | Source HTML | Reliability conclusion |
|---|---:|---|---|
| `source_listing_id` | N/A | No category body stored; ID exists in discovery URL metadata | ID extraction is supported, card coverage unmeasured |
| `listing_url` | N/A | No category body stored; URL exists in discovery metadata | URL discovery is observed, card markup unmeasured |
| `title` | N/A | No category body stored | Cannot conclude |
| `asking_price_raw` | N/A | No category body stored | Cannot conclude |
| normalized asking price | N/A | Requires card price text | Parser capability only |
| `area_raw` | N/A | No category body stored | Cannot conclude |
| normalized area | N/A | Requires card area text | Parser capability only |
| `bedrooms` / `bathrooms` | N/A | No category body stored | Cannot conclude |
| district / ward / location | N/A | No category body stored | URL path is not treated as card location |
| project candidate | N/A | No category body stored | Only explicit card project markup is accepted |
| published time/date | N/A | No category body stored | Cannot conclude |
| thumbnail URL | N/A | No category body stored | Cannot conclude |
| rank / position | N/A | No category body stored; discovery metadata has rank | Rank is preserved when a category body is parsed |
| promoted flag | N/A | No category body stored | Cannot conclude |

The sanitized card fixture demonstrates all supported fields, but fixture
coverage is not evidence about live Mogi HTML.

## Card versus detail

The discovery metadata and detail metadata overlap on 30 unique source listing
IDs, but no discovery payload is available for extracting card values. Thus:

- identity overlap: 30 IDs;
- price comparison: N/A;
- area comparison: N/A;
- bedroom/bathroom comparison: N/A;
- title comparison: N/A;
- card-vs-detail accuracy: N/A.

The next acquisition implementation should persist the category response as a
discovery snapshot before this comparison is attempted. Discovery/card
observations and detail snapshots must remain separate rows linked by
`source_listing_id`; a repeated observation is not a new source listing and a
detail snapshot is not a replacement for its discovery history.

## What a card-only baseline could contain

At present there is no evidence that any business field is present on real
Mogi cards, so a card-only training table is **not yet justified**. If a future
captured category body confirms the fixture-style markup, a card-only baseline
could use asking price as target and area, bedrooms, bathrooms, explicit
location, title text, and explicit project text as inputs. These fields must be
reported with their observed coverage and missingness first.

Detail pages are required for richer or more reliable fields such as exact
project ID/metadata, coordinates, legal status, floor, direction, furniture,
description-derived attributes, and focal-unit semantic classification. Card
asking price/area should still be validated against detail or a manual sample
before becoming the sole source of a modeling target.

## Pagination evidence

The current Mogi adapter constructs page 2 as:

```text
https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2
```

The current metadata records two discovery URLs, page `1` and page `2`. The
stored discovery rows have ranks up to 15, but this is metadata from discovery
observations, not a reliable measurement of category card page size. No total
page count or total listing count was captured from real category HTML. The
link-only test fixture contains a `next` link, and the card parser can read an
explicit `rel="next"` link, `data-total-pages`, `data-count`, and simple page
labels, but it never follows them.

Deep pagination remains untested and outside the current Mogi access gate.

## One-week collection designs (planning only)

These are request-count models, not authorization to run them. For an
illustrative calculation only, let `S` be the confirmed number of usable cards
per category page. Then `P = ceil(N / S)` category requests are needed for `N`
new observations, plus any selected detail requests. `S` is currently
unknown; using 15 only as a rough planning proxy gives:

| Target observations | Approx. category pages at S=15 | Detail-first requests | Card-first + 10% detail | Card-first + 20% detail |
|---:|---:|---:|---:|---:|
| 300 | 20 | 320 | 50 | 80 |
| 500 | 34 | 534 | 84 | 134 |
| 1,000 | 67 | 1,067 | 167 | 267 |

Detail-first is richer per listing but multiplies requests and access exposure.
Card-first is much cheaper if cards contain a stable target and core fields,
but that premise has not been verified from a stored real category body. A
reasonable next design is card-first discovery, ID deduplication, and a
stratified detail subset for validation/enrichment. The subset should include
rank strata, districts, project-known/unknown cards, price/area missingness,
and promoted/non-promoted cases if those flags are observable.

Under the current gate, one manual run remains capped at two discovery pages
and 30 detail attempts with sequential multi-second delay. Therefore none of
the 300/500/1,000 estimates is currently approved for live execution. Multiple
days of evidence or an explicit access decision would be needed before any
larger plan.

## Project candidate assessment

No real card text was stored, so the rate of title-level project candidates is
N/A. The card parser accepts only an explicit project field in the card and
does not fuzzy-match project names from titles. This is appropriate for a
baseline feature only after observed coverage and false-positive rate are
measured against the detail audit.

## Decision

The current evidence supports using Mogi discovery pages for finding listing
URLs and preserving rank/history. It does **not** yet support replacing detail
acquisition with cards for a 300–1,000-row baseline. The immediate next step is
to persist one or two permitted category-page bodies, run this card parser on
them offline, and then perform the card-vs-detail comparison on overlapping IDs.
