# Project and spatial enrichment v0.2

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

This phase enriches the frozen `canonical_v0_1` dataset using evidence already
present in local detail snapshots, plus one explicitly bounded Mogi detail
enrichment run. It does not change the asking-price target or rewrite any raw
payload.

## Join and provenance

The enrichment join key is `source + source_listing_id`. A listing is an
observation of a source record; it is not asserted to be a unique physical
apartment. The v0.1 rows, detail snapshots, parser versions, project evidence
source, coordinate source, and enrichment run remain distinguishable.

The offline pass is always performed first. When coverage is insufficient for
the planned ablation, the manual script may make at most 80 new sequential
detail requests, with a configurable delay of at least three seconds, no
concurrency, no retries, and no anti-bot behavior. It stops on a block or
access-control signal.

## Project identity

Project evidence is selected conservatively in this order:

1. explicit Mogi project link/ID or project section from a detail parser;
2. an explicit known project name in the title;
3. an explicit known project name in the listing URL;
4. an explicit known project name in the description.

A versioned alias dictionary (`mogi-project-v0.1`) is used only for observed,
high-confidence aliases. It is not fuzzy entity resolution. It never reads
asking price, price-per-square-metre, or any other target-derived aggregate.
Unknown or weak names remain missing instead of being merged speculatively.

The v0.2 artifact records the raw/candidate value, canonical value, source,
confidence, and project ID where available. A project with one or two rows is
not strong support for a generalizable categorical model feature; support is
reported explicitly and test projects are classified as seen, unseen, or
unknown relative to the training split.

## Coordinates and spatial features

Only coordinates embedded in the saved Mogi HTML are reused. No Google Maps
API, geocoding, scraping of map services, or external lookup is performed.
Coordinates are range-validated and retained with their source. A fixed
engineering reference point, `(21.028511, 105.804817)`, is used only for a
Haversine distance feature. It is documented as a reference point, not an
official Hanoi CBD.

The coordinate may represent a project, building, or representative location;
it is not guaranteed to be the exact apartment location. Invalid or missing
coordinates are not replaced by district centroids. The spatial model pipeline
uses train-fitted median imputation only for the numeric model input, while the
canonical artifact preserves the original missingness flags.

## Comparable ablation

`run_feature_ablation.py` reuses the persisted v0.1 train/test listing IDs and
the same target transform, `log(asking_price_vnd)`. It compares:

- B1: train-only district median asking price per square metre times area;
- A1: core area, bedrooms, bathrooms, and district boosting model;
- A2: core plus explicit UNKNOWN/canonical project category;
- A3: core plus latitude, longitude, and reference-point distance;
- A4: core plus project and spatial features.

The split is an MVP diagnostic holdout from a short collection window. It is
not temporal validation, physical-property-disjoint validation, or evidence of
transaction-price/fair-market-value performance. Project and spatial results
are interpreted with their observed coverage and support, not as causal claims.

## Current limitations

The enrichment run is intentionally small and source-specific. Project support
is sparse, missing coordinates are substantial, and the project category may
memorize only a few seen projects. Further work should add permitted detail
features such as floor, legal status, furniture, direction/view, and more
observations only after the access gate and semantic quality controls remain
valid. No large-scale collection is authorized by this document.
