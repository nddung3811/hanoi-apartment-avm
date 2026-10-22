# Bounded acquisition audit

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

## Purpose

This phase measures whether the approved Mogi acquisition surface is stable
enough to support a later semantic and data-quality audit. It remains a small,
manually invoked research process. It is not a production crawler and does not
authorize broader access than the current Mogi gate.

Each invocation creates an `acquisition_runs` manifest, links its discovery and
snapshot rows with a `run_id`, stores immutable raw detail payloads, and stops
on a detected block, interstitial, HTTP 403, or HTTP 429. Runs are sequential,
have no retries, wait at least three seconds between requests, and enforce hard
caps of two discovery pages and 30 detail attempts.

## Run and temporal provenance

The manifest records start/end timestamps, status, serialized configuration,
requested discovery URLs, page/detail limits, delay, unique listings found,
details attempted, and response-classification counts. Existing pre-audit rows
retain a null `run_id`; audit reports intentionally use only linked rows.
Manifest classification counts cover discovery and detail requests; report
response rates use detail snapshots only.

Repeated discoveries and snapshots are not collapsed. Two timestamps pointing
to the same payload preserve two observations while content-addressed storage
keeps only one physical body.

## Metrics and their meaning

- Repeated IDs and URL changes measure source-identifier and URL stability.
- New, disappeared, and reappeared ID sets compare adjacent discovery frames.
- Matching hashes mean byte-identical observations; differing hashes mean only
  that response bytes changed. Payload change rate uses only listing IDs with
  at least two payload-bearing snapshots as its denominator.
- Snapshot response rates measure valid listing, soft-404, block/interstitial,
  unexpected-content, and HTTP/network outcomes.
- Snapshot persistence rate compares linked snapshot rows with manifest detail
  attempts so interrupted or incomplete metadata capture remains visible.
- Content dedup ratio is
  `1 - unique payload hashes / payload-bearing snapshots`; physical dedup uses
  distinct referenced storage paths in the same formula so layout anomalies
  remain visible.
- Structural checks return booleans for a recognizable detail container, title,
  attribute region, description region, and listing-ID consistency.

The aggregate `structure_sufficient` flag requires the core container, title,
description, and ID-consistency signals. Attribute presence is reported
separately because a source page may represent attributes through different
optional markup regions.

The report does not infer that a disappeared listing was sold, withdrawn, or
expired. Discovery rank and source behavior can also make a listing disappear
from the bounded frame and later reappear. Likewise, a changed payload is not a
price change: markup, advertisements, timestamps, or unrelated page content can
change the raw bytes. Interpreting what changed belongs to a later parser/diff
phase.

## Sampling discipline

One run cannot establish stability. Evidence should come from multiple manual
runs at different times and on different days, always within the documented
access gate. The normal starting command uses one discovery page and 20 details;
two pages and 30 details are absolute caps, not targets that the software may
silently raise.

Turnover comparisons are meaningful only between like-for-like acquisition
frames. A page-limit, category URL, or sorting change can itself create apparent
new/disappeared IDs and must be separated rather than interpreted as inventory
turnover.

No seller/contact extraction, business-field parsing, entity resolution, NLP,
ML, proxying, CAPTCHA handling, or anti-bot circumvention is part of this phase.
