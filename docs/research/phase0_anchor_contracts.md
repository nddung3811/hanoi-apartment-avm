# Phase 0 — anchor contracts

This seal freezes two separate, content-addressed anchors. It does not change model, feature, reference, or missing-value behavior. Paths in both TOML files are repository-relative and must be resolved from the repository root, never from the process current directory.

## Anchors

- `configs/anchors/u0_historical.toml` records the curated U0 reproduction. Its existing run completed six fits on 2026-10-09, with zero maximum prediction difference. Phase 0 did not rerun it.
- `configs/anchors/corrected_t00_20261010.toml` records the locked corrected T00 run. TASK25 completed its train-plus-validation fit with 5,021 rows and queried 1,242 rows. TASK28 replay matched the locked matrix hashes and validation prediction parity. Phase 0 did not run a fresh end-to-end reproduction.

The anchors have separate datasets, cohorts, folds, reference and preprocessing evidence, environments, and predictions. Pins must not be transferred between them. The working tree contained user changes before Phase 0; this task added files only at the listed Phase 0 paths.

## Feature consumption

`feature_consumption_contract.json` distinguishes structured source candidates, F1 candidate values, approved F1 values, corrected TASK24 values, TASK25 model inputs, encoded evidence, and booster split use. Counts use the same 5,021 train/validation IDs. Structured candidate counts are not a raw HTML census. Snapshot paths and hashes in F1 provenance were not freshly replayed.

The F1 adapter policy filtered 1,119 low-confidence qualitative floor-band claims. TASK20, TASK21, and TASK24 preserve the approved F1 values. TASK25 explicitly sets the seven listed fields to `None` to preserve selected TASK21 validation parity. TASK21 `build_matrix` then converts those values to literal `UNKNOWN`. TASK28's persisted encoded sample has 512 rows, with a value of 1 in each of the seven corresponding one-hot columns. The full 5,021-row encoded matrix is absent, so the full-cohort encoded-value statement follows from the fixed adapter, matrix hashes, and fitted column mapping rather than a direct recount.

## Reference contract

The selected T00 route is TASK25 `_run_historical_locked_scope` → TASK21 `build_matrix`: training uses `build_oof_features` with five grouped folds; query rows use `ReferenceIndex(fit_rows).transform(query_rows)`. `ReferenceIndex` selects the lexicographically first `(source_listing_id, observation_id)` representative per property cluster, computes median ppsqm per hierarchy cell, and falls back project → city+district → city → global. There is no minimum reference-support gate. The threshold of five clusters for a rare project category is a separate rule. The query cluster is excluded and target-derived state is fit on the allowed pool. TASK24 reference statistics are not this T00 call path.

TASK21 reference parity v4 labels U0 as `verified_historical_cache`, project+district as `verified_prediction_parity`, and project-only as `reconstructed_not_verified`. Keep these statuses distinct.

## Reproduction and fitted-object limits

U0 has a completed reproduction manifest, predictions, metrics, per-scope reference states, and a content-manifested bundle. It does not serialize estimators, preprocessors, or encoded matrices; the existing reproduction refit them in the bundle environment.

Corrected T00 has the locked TASK25 execution, predictions, metrics, and fit/query matrix hashes. TASK28 stores a replayed LightGBM booster as text, an encoded-name mapping, and a 512-row encoded sample. It does not store the original TASK25 sklearn pipeline/preprocessor or full 5,021-row encoded matrix. This is existing replay evidence, not a fresh Phase 0 end-to-end reproduction.

Current selected T00 code files were copied byte-for-byte after checking their SHA-256 pins. The anchor did not record a Git revision, so this seal makes no commit claim. One indirect GEO helper is recorded as current/U0-bundle evidence but is not named directly in the TASK25 code pins.

## Seal files

- `anchor_inventory.json`: normalized anchor config records.
- `feature_consumption_contract.json`: seven-field lineage and use evidence.
- `reference_contract.json`: selected reference semantics and distinct parity-branch statuses.
- `reproduction_environment_inventory.json`: run status and fitted-object availability.
- `code_snapshot_manifest.json`: source and copied SHA-256 values.
- `seal_inputs.json`, `verification.json`, and `checks.txt`: pinned-file/hash and schema checks.
- `verify_phase0_seal.py`: standard-library metadata/hash verifier; it does not import model code, load targets, or fit.

Passing the seal checks means the listed pins and config schemas currently match. It does not assert a new end-to-end run or independent validation/test confirmation.
