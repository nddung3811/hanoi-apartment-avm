# Mogi category snapshot smoke

**Loại:** bằng chứng lịch sử; phạm vi đo cố định ngày 14/09/2026. Quyền truy cập hiện hành xem [source-access gate](source_access_mogi.md), không suy ra từ kết luận tại thời điểm smoke.

## Scope and access result

This is a two-request, offline-replayable analysis of category HTML captured on
`2026-09-14`. It is not a scale collection. The access check covered
`https://mogi.vn/robots.txt` and
`https://trogiup.mogi.vn/dieu-khoan-su-dung/` at
`2026-09-14T14:28:37+07:00`. Robots allowed the selected public paths. The
Terms page restricts commercial or third-party use without written permission,
so the result is conditional on small, non-commercial, manual research only.

## Run manifest

- `run_id`: `3c01ecad0d4f4dfdbf18b995fcc03cb8`
- mode: `live_manual`
- source: `mogi`
- scope: Hanoi apartment sale category
- requests: 2 category requests, 0 detail requests
- delay: 5 seconds; sequential; retries disabled; concurrency 1
- status: `completed`
- classification: 2 `valid_discovery_page`
- pages requested: 1 and 2 only

Raw bodies are persisted as immutable content-addressed payloads and linked by
`CATEGORY` snapshot rows. The two payloads are replayable byte-for-byte. They
were stored separately because their SHA-256 hashes differ:

| Page | URL | HTTP | Bytes | SHA-256 prefix | Cards |
|---:|---|---:|---:|---|---:|
| 1 | `https://mogi.vn/ha-noi/mua-can-ho-chung-cu` | 200 | 97,806 | `0e84237a6bfe` | 15 |
| 2 | `https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2` | 200 | 68,281 | `c3540c7de4f0` | 15 |

## Card parser evidence

The live card markup is `div.property-listing > ul.props > li`. The parser
version used for this smoke is `mogi-card-v1.1.0`. It reads the card's title,
price, attribute list, address, created time, link, and image, without calling
the detail parser. No project candidate is inferred from title text.

| Field | Coverage | Source HTML | Reliability conclusion |
|---|---:|---|---|
| `source_listing_id` | 30/30 (100%) | listing URL `-id...` suffix | usable identity signal |
| `listing_url` | 30/30 (100%) | listing link | usable for bounded discovery |
| `title` | 30/30 (100%) | `h2.prop-title` | usable, validate against detail sample |
| `asking_price_raw` | 30/30 (100%) | `.price` | strong card signal in this smoke |
| normalized asking price | 30/30 (100%) | `.price` + existing normalization | target candidate, detail validation required |
| `area_raw` | 30/30 (100%) | first `.prop-attr` item | strong card signal in this smoke |
| normalized area | 30/30 (100%) | first `.prop-attr` item + normalization | usable, validate rounding/basis |
| bedrooms | 30/30 (100%) | `.prop-attr` text (`PN`) | usable, detail validation recommended |
| bathrooms | 30/30 (100%) | `.prop-attr` text (`WC`) | usable, detail validation recommended |
| location | 30/30 (100%) | `.prop-addr` | usable as coarse location |
| project candidate | 0/30 (0%) | no explicit card project field | detail required for project identity |
| published time/date | 30/30 (100%) | `.prop-created` | raw observation only; semantics not interpreted |
| thumbnail URL | 26/30 (86.7%) | `img[src]`/`img[data-src]` | optional only |
| promoted flag | 0/30 (0%) | no non-empty explicit marker | not observable from this smoke |

The two pages had 15 cards each, rank 1–15, no duplicate IDs within or across
the pages, and 30 unique IDs overall.

## Pagination

Page 1 explicitly linked to:

`https://mogi.vn/ha-noi/mua-can-ho-chung-cu?cp=2`

Page 2 exposed the analogous `?cp=3` link, but it was not followed. No total
page count or total listing count was exposed in the parsed pagination signals.
The observed page size is therefore 15, but stability beyond two pages remains
unverified.

## Card versus detail

Twenty-eight of the 30 live card IDs intersect the existing 30 valid detail
snapshots. No new detail request was needed. Comparisons use normalized values
from the card parser and the frozen detail parser:

| Field | Exact | Compatible | Mismatch | Missing |
|---|---:|---:|---:|---:|
| asking price | 27 | 0 | 1 | 0 |
| area | 27 | 0 | 1 | 0 |
| bedrooms | 27 | 0 | 1 | 0 |
| bathrooms | 28 | 0 | 0 | 0 |
| title | 28 | 0 | 0 | 0 |

Mismatch IDs were `22751513` for price, `22752244` for area, and `22743000`
for bedrooms. These are validation signals, not parser permission to infer
detail semantics from cards.

## Card-first decision

The technical card-first hypothesis **passes for bounded observation**: the
live category HTML contains all core target candidates and coarse listing
attributes at high coverage, while preserving IDs, URLs, rank, and timestamps.
It does **not** pass as a validated replacement for detail pages. Asking price
is the model target candidate and should receive stratified detail/manual
validation because one mismatch appeared in 28 overlaps; area and bedrooms
also each produced one mismatch. Detail pages remain necessary for exact
project identity, coordinates, description-derived attributes, and semantic
quality checks.

The current access/compliance gate does not authorize the request volume below;
these are technical estimates only. They assume 15 unique cards per page and
no cross-page duplicates:

| Target observations | Card-only category requests | +10% detail | +20% detail | Detail-first |
|---:|---:|---:|---:|---:|
| 300 | 20 | 50 | 80 | 320 |
| 500 | 34 | 84 | 134 | 534 |
| 1,000 | 67 | 167 | 267 | 1,067 |

The 10% and 20% columns include the category requests plus `ceil(target ×
rate)` detail requests. They are not approval to run. Under the current gate,
larger collection is NO-GO until access permission and repeated multi-day
stability evidence are reviewed.

## Architecture conclusion

`source_listing_id` is the join key between discovery/card observations and
detail snapshots, but a listing is not a snapshot. Each category fetch is a
`CATEGORY` snapshot; each detail fetch remains a `DETAIL` snapshot. Raw bodies
are outside DuckDB and are immutable/content-addressed, so parsers can replay
the exact category state later without recollection.

<a id="card-parser-contract"></a>

## Hợp đồng card parser được giữ lại

Phần này hợp nhất hợp đồng còn hữu ích của phân tích trước smoke. Kết luận cũ “chưa lưu category HTML” đã được thay thế bởi hai snapshot thật trong báo cáo này; bảng N/A và kế hoạch lấy mẫu ban đầu không còn là trạng thái hiện hành.

`src/avm/parsing/mogi_cards.py` có `MogiListingCardParser` độc lập với detail parser. Mỗi card giữ source, discovery snapshot ID nếu có, discovery URL, page/cursor, rank, crawl timestamp, listing ID/URL và parser version. Optional fields gồm title, giá/diện tích raw và chuẩn hóa, bedrooms/bathrooms, location, project field tường minh, published text, thumbnail và promoted flag; thiếu hoặc malformed giữ null. Parser không fuzzy-match project từ title, không suy identity và không tự theo pagination link.

Discovery/card và detail là hai loại observation riêng nối bằng `source_listing_id`; một detail snapshot không thay lịch sử discovery, một lần thấy lại listing không phải một căn mới. Detail vẫn cần cho tọa độ, project identity, pháp lý, tầng, hướng, nội thất và ngữ nghĩa căn cụ thể. Coverage fixture không phải coverage nguồn; request-count estimates không phải quyền chạy acquisition.
