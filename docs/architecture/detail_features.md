# Mogi detail features v0.1 and canonical v0.3

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

This phase replays the existing Mogi detail snapshots and extracts a small set
of non-target attributes: floor, tower, legal status, furniture, condition,
door/balcony direction, view, corner, and multiple exposure.

No network request is made by `scripts/build_mogi_detail_features.py`. The
source of truth remains the immutable raw detail payload; the feature Parquet,
manual-review CSV, and `canonical_v0_3` are derived artifacts.

## Evidence and provenance

For each field the extractor prefers, in order:

1. a structured detail attribute;
2. an explicit phrase in the title;
3. an explicit phrase in the scoped `Giới thiệu` text.

Every extracted value stores its source, confidence, reason, and a sanitized
evidence snippet. Target fields such as asking price, area, price per square
metre, and payment amounts are not used. Tower candidates are not merged
between projects and are not treated as project identity.

The parser is deliberately conservative. `UNKNOWN` means that the available
snapshot did not provide sufficiently explicit evidence. Missing text does not
become `FALSE` for `corner_unit` or `multiple_exposure`. Conflicting explicit
values become `UNKNOWN` with an ambiguity flag.

## Coverage gate

The audit report distinguishes detail-snapshot coverage from canonical-dataset
coverage. The former uses all replayable detail parses; the latter is the
overlap used by the v0.3 join. A feature group enters the diagnostic model
ablation only when its canonical overlap has at least 20% observed coverage and
at most 20% ambiguity/conflict rows. This is a bounded experiment gate, not a
claim that the feature is sufficient or causal.

In the current replay, legal status is structured and broadly observed. The
furniture/condition group is experimental. Floor, tower, direction/view/corner
features are retained in v0.3 for audit but are not forced into the model when
their coverage is too low.

## Modeling and validation

The v0.3 ablation reuses the persisted v0.1 split (219 train / 55 test, seed
42) and the v0.2 A4 project/spatial baseline. Categorical missingness uses an
explicit `UNKNOWN` category. Floor numeric values are not district/project
imputed; if the floor group is ever admitted to an experiment, its pipeline
also includes a missing indicator.

The evaluation remains a short-window diagnostic holdout, not temporal,
physical-property-disjoint, or transaction-price validation. A small detail
feature improvement must therefore be replicated with more observations and
better support before it is treated as a stable result.
