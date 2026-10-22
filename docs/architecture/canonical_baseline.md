# Canonical dataset and first baseline

> **Phạm vi:** hợp đồng nhánh Mogi hoặc nền tảng chung xây từ nhánh đó. Ví dụ cohort/canonical v0.x và các kế hoạch trong tài liệu không thay thế luồng Batdongsan hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md), [PLAN.md](../PLAN.md) và [mục lục kiến trúc](README.md) để chọn đúng luồng.

This phase converts the bounded Mogi card-first sample into
`canonical_v0_1`. The target is total Hanoi apartment asking price, not
transaction price and not fair market value.

## Input and provenance

The builder reads the latest local card and quality Parquet artifacts and, when
provided, one semantic detail Parquet artifact. It joins detail evidence by
`source + source_listing_id`. It never rewrites raw snapshots or infers detail
labels for the other card rows.

The canonical Parquet contains included rows. A separate ignored audit Parquet
retains all input IDs, quality status, flags, and exclusion reasons.

## Inclusion policy

Rows are retained when their card price and area are positive and broadly
plausible, their core room fields are usable, and there is no clear evidence of
`MULTI_UNIT`, `PROJECT_AD`, out-of-scope inventory, malformed structure, or
unresolved target semantics. Suspicious values are audited before exclusion;
high price alone is not an exclusion rule.

Rows without detail remain `INCLUDED_CARD_ONLY`; the 30 detail validations are
used to define conservative rules, not to assign semantic labels to the other
rows. A detail row classified `UNCERTAIN` can remain
`UNCERTAIN_BUT_CORE_USABLE` when price, area, unit-of-observation, and scope
remain usable. Uncertainty affecting the target or focal unit is excluded.

District normalization is alias-based for names observed in the Mogi sample.
It is not geocoding, fuzzy project resolution, or ward inference.

## Baselines and validation

`scripts/run_baselines.py` compares:

- B0: train-only global median asking price per square metre times area;
- B1: train-only district median asking price per square metre times area,
  with global fallback;
- B2: small Ridge model on log asking price;
- B3: small `HistGradientBoostingRegressor` model on log asking price.

All models use only area, bedrooms, bathrooms, and canonical district. No
price-derived feature is supplied to the ML models. The split is a deterministic
district-stratified 80/20 diagnostic holdout with a fixed seed. Because the
sample is short-window and source-listing IDs are not physical-property
entities, it is not a temporal or entity-disjoint headline evaluation.

Metrics include MAE in VND and tỷ đồng, RMSE, RMSLE, MdAPE, and R². Error
examples are retained for inspection, but no causal feature interpretation is
claimed. Before modeling is expanded, the project should address parser/data
quality flags, project coverage, and property-level entity resolution.
