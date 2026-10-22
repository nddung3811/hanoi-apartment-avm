# Acquisition architecture

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

The acquisition layer records observations and raw responses without deciding
what a listing means. Its job is to preserve evidence early and postpone
interpretation to later parsing and data-quality stages.

## Discovery versus snapshot

`DiscoveryObservation` records that a source listing reference was seen during
discovery: when and where it appeared, the discovery URL, search/filter
parameters, sort order, page or cursor, page rank, and the raw promoted flag.

`Snapshot` records one acquisition attempt for a source response: request and
final URLs, fetch time, response status and content type, outcome/error, crawler
version, and an optional reference to the stored raw body. `snapshot_kind`
distinguishes `CATEGORY`/discovery responses from `DETAIL` responses, and
`page_or_cursor` preserves category pagination context. Category snapshots do
not require a listing ID.

These are separate because one listing can be discovered repeatedly and can
have many fetched states over time.

## Metadata versus payload

DuckDB stores only compact provenance rows in `discoveries` and `snapshots`.
Raw response bytes are stored outside DuckDB in gzip-compressed files:

```text
data/raw/<source>/<sha-prefix>/<sha256>.html.gz
```

The SHA-256 is calculated from the uncompressed response bytes and determines
the payload path; observation dates remain in snapshot metadata. This provides
cross-date physical deduplication while separate snapshots preserve each
observation time. The store continues to read and reuse legacy date-partitioned
paths created before this layout change, so historical metadata remains valid.
The `body_storage_path` column stores the file path used for replay.

## Immutable raw storage

Raw files are written with exclusive creation and are never overwritten. The
content hash makes a payload address stable; observation chronology lives in
snapshot metadata rather than the payload path. If the same body is seen on
another observation date, the existing canonical file is reused.

This makes parser reruns and historical replay possible without recollecting
the original web state. It does not recover states that were never observed;
therefore discovery provenance and acquisition timestamps are retained for
every observation.

## Why parser logic is absent

This foundation intentionally does not normalize prices or areas, classify
single-unit versus multi-unit listings, identify projects, extract offers,
resolve entities, or create ML features. The source adapter only validates
whether a response resembles expected source content. Interpretation belongs
to later, independently rerunnable stages.

## Why one payload can have multiple observation timestamps

Two observations at different times can produce byte-identical responses. A
snapshot is still retained for each timestamp because the observation process
and temporal availability are meaningful even when the body is unchanged.
Deduplicating bytes therefore does not deduplicate snapshot metadata.
