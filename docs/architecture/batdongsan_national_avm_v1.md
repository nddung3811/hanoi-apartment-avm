# Batdongsan national AVM preparation v1.6

> **Hợp đồng kỹ thuật và ví dụ lịch sử.** Các số cohort trong tài liệu này phản
> ánh các lần chạy trước. Trạng thái hiện tại, dataset hash và cổng còn chặn
> nằm tại [CURRENT_STATUS.md](../CURRENT_STATUS.md).

The live listing and project crawlers own their checkpoints. This offline build
can use either the earlier audited 2,967-listing cohort or a newly frozen
national quality snapshot while acquisition continues.
Its raw listing subset, input hashes and decisions are frozen under a versioned
directory, so another crawl does not alter a completed build.

For the latest downloaded data, the single command is:

```powershell
.\.venv\Scripts\python.exe scripts/build_batdongsan_avm_pipeline.py
```

It freezes the current listing revisions, audits them by city, builds canonical
observations, joins available project and GEO cache facts, and writes EDA. Add
`--with-geo` to compute remaining GEO points from local OSM. Since project
identity review is cohort-specific, pass `--identity-review <review.json>`
only after reviewing the new queue. Without it, all potential duplicate edges
stay pending. `--quality-snapshot <directory>` replays a previously frozen
quality cohort without reading the live crawler outputs again.
Pass `--project-candidates <frozen-candidates.json>` when rebuilding a later
cohort, so new listings receive only project IDs evidenced by that cohort's
saved HTML. The offline discovery command supports `--raw-records <raw.json>`
to restrict scanning to the frozen listing snapshots.
While the crawler is running, its checkpoint may contain more parsed records
than the aggregate raw JSON (which is written at a later phase). The quality
freezer uses checkpoint records when they are newer, verifies their listing IDs
against parser-success IDs, and records this provenance in its report. It does
not mistake a newer checkpoint plus stale aggregate raw file for a new cohort.

```powershell
.\.venv\Scripts\python.exe scripts/build_batdongsan_national_avm_dataset.py
```

The command produces `data/processed/national_avm/batdongsan-national-avm-v1.6-*/`
with `frozen_raw.json`, `manifest.json`, `report.json`,
`modeling_dataset.json`, `clean.json`, `proxy.json`, `quarantine.json`,
`project_alias_registry.json`, and `identity_review_queue.json`. It uses no
network access. Repeating the command with identical frozen inputs returns the
same version; a changed quality, project, or review input creates a new version.

The earlier 2,967-listing build has 3,011 observations. Its
eligibility is 1,934 Clean, 373 Proxy, and 704 Quarantine. The city breakdown
is in `report.json`. Explicit listing project hrefs link 2,873 observations to
618 source project IDs. Project metadata is joined where a project detail
snapshot exists; those facts are source claims and current-only. An alias is
attached to a source ID only through an explicit href. Same-name projects are
never silently merged. Registry rows retain city, district and ward candidates
and flag location conflicts.

A later frozen quality snapshot (`snapshot-0fc71672f48d`) contains 6,895
listings and 6,940 observations. Its canonical dataset
(`batdongsan-national-avm-v1.3-dfd427e61942`) has 4,270 Clean, 699 Proxy,
and 1,971 Quarantine observations. It has 200 identity candidate edges
covering 277 listing IDs, all awaiting cohort-specific review. The quality
builder replayed 50 sampled raw pages deterministically. These figures are
snapshot-specific, not a final nationwide census; the listing crawl continues.

The newer `snapshot-a114561ad0b6` uses 7,711 listing revisions from the
crawler checkpoint (the aggregate raw JSON was still at 6,899 rows). Parser
replay was deterministic for 50/50 sampled pages. Its final reviewed build
(`batdongsan-national-avm-v1.6-604117b75f25`) has 7,761 observations:
4,819 Clean, 733 Proxy and 2,209 Quarantine. Project links were extracted
from exactly these 7,711 frozen HTML snapshots: 7,534 observations have an
explicit source project ID, 850 source project IDs occur, and 3,641
observations join available project detail records. GEO v4 cache covers all
7,320 observations with a quality-approved coordinate. The remaining 441
coordinates are not silently enriched. Of 229 identity candidate edges, 43
were reviewed (including eight earlier decisions whose raw records were
identical in this cohort); 186 edges remain pending and 299 listing IDs are
excluded for `PENDING` or `POSSIBLE` identity. Acquisition
timestamps are trusted on 7,233 observations and provisional mtime on 528.
It can be reproduced without touching the live crawler:

```powershell
.\.venv\Scripts\python.exe scripts/build_batdongsan_avm_pipeline.py `
  --quality-snapshot data/quality/national_quality/snapshot-a114561ad0b6 `
  --identity-review data/quality/batdongsan_identity_manual_review_7711.json `
  --with-geo
```

This command discovers links only from frozen listing HTML, computes any
missing GEO points, then rebuilds canonical rows with a fingerprint of the
relevant GEO cache entries. It also writes EDA and review gates under
`data/quality/release_readiness/<version>/`: `readiness.json`,
`identity_review_packet.json`, `project_conflict_review.json` and
`timestamp_review.json`. Final temporal training remains blocked by 528
provisional timestamps and unresolved identity. All 47 project-location flags
are the Bình Dương / TP.HCM administrative-vintage pair, left for review rather
than auto-resolved. The administrative change is documented by the
[government portal](https://tphcm.chinhphu.vn/dien-luc-tphcm-thong-tin-ve-dich-vu-cung-cap-dien-sau-khi-sap-nhap-101250626114549495.htm).

Identity blocking uses explicit project ID, area rounded to 0.1 m², and
bedrooms. A title-token Jaccard score at least 0.45 creates a review edge.
Score at least 0.85 with matching non-null tower and floor creates a stronger
`MATCH_CANDIDATE`, still requiring review. Price is not a merge key. The
earlier 2,967-listing cohort produced 43 edges. Eight were manually inspected in
`data/quality/batdongsan_identity_manual_review_v1.json`: six exact-advert
reposts were grouped for leakage control, two remain `POSSIBLE`. All other
edges remain pending and their Clean observations are moved to Proxy for model
eligibility. `property_cluster_id` for a singleton is provisional; a reviewed
group has confidence 0.9. A reviewed repost group is not legal proof of a
unique apartment.

GEO joins require a valid coordinate and a cached point keyed to `geo-v4`.
In that earlier build the cache covered 226 observations; other valid points carried
`cache_or_enrichment_pending`. Run the offline GEO job to fill missing points
from the local OSM extract and write a separately versioned enriched dataset:

```powershell
.\.venv\Scripts\python.exe scripts/enrich_batdongsan_national_geo.py `
  --input data/processed/national_avm/<version>/modeling_dataset.json
```

GEO features and project facts are current-map/source observations. They are
not included in historical model features until availability timing is
established. The GEO job can be smoke-tested with `--max-points 2`; its report
records the number actually computed and covered by cache. Full runs commit
cache results every 50 points by default (`--chunk-size`), so an interrupted
run can resume without recomputing committed points. A bounded smoke run is
partial coverage, not a completed GEO enrichment.

The modeling dataset has the workbench schema. Its `observed_at` comes from
the crawler's `crawl_time` when present, otherwise snapshot file mtime unless
an operator supplies a timestamp. mtime is provisional, so the model runner
rejects temporal training if provisional rows remain. For a diagnostic-only
smoke test, select one city and explicitly exclude provisional timestamps:

```powershell
.\.venv\Scripts\python.exe scripts/run_offline_avm_experiment.py `
  --input data/processed/national_avm/<version>/modeling_dataset.json --eda-only
.\.venv\Scripts\python.exe scripts/run_offline_avm_experiment.py `
  --input data/processed/national_avm/<version>/modeling_dataset.json `
  --city Hanoi --trusted-time-only `
  --models B0_global_median_unit_price B1_district_median_unit_price B2_ridge_log_price
.\.venv\Scripts\python.exe scripts/validate_avm_fixture.py
```

The fixture report tests baseline comparison, chronological cluster-disjoint
split, district ablation and unseen-project/city fallback. It is synthetic and
does not measure real AVM accuracy. Real temporal validation requires trusted
fetch timestamps, reviewed identity edges, and sufficient crawl history.

Project collection can resume separately:

```powershell
.\.venv\Scripts\python.exe scripts/run_batdongsan_project_batches.py --live
```

The controller caps each batch at 20 details with 8-second delay. It checks
checkpoint progress, quarantines an `INVALID` URL from later batches, and
stops on challenge, fetch error, classifier error or no progress. An invalid
project remains in the review count; it is not silently considered collected.
Do not resume after a `BLOCKED` stop without examining the checkpoint and
source-access policy. As of 2026-09-22, 109 project details were successful,
21 attempts were classified `INVALID`, and two attempts were `BLOCKED`; collection
stopped at that gate.
