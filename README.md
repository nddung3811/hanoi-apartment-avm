# Apartment AVM

**An offline machine learning pipeline for Vietnamese apartment asking prices.**

Personal project by Nguyễn Duy Dũng, covering listing ingestion, price–area parsing, source audits, property identity, geospatial enrichment and reproducible model evaluation.

[Evaluation](docs/CURRENT_STATUS.md) · [Architecture](docs/architecture/repo_architecture.md) · [Research](docs/research/README.md) · [Quick checks](#quick-checks)

## What the project demonstrates

- **Data engineering:** turn listing snapshots into apartment-level observations, including explicit price–area pairs from advertisements containing multiple units.
- **Data quality:** retain source evidence and hashes, distinguish asking prices from deposits/ranges, and review ambiguous observations before changing labels.
- **Geospatial features:** connect canonical projects and locations with OpenStreetMap context.
- **ML evaluation:** freeze identity-disjoint splits, build reference prices from fit-only donors, and select candidates on validation before evaluation.

```mermaid
flowchart LR
    A[Listing snapshots] --> B[Parse and normalize]
    B --> C[Quality, identity and GEO]
    C --> D[Freeze split]
    D --> E[Fit-only features]
    E --> F[Train, validate and evaluate]
```

## Evaluation

The reference model is **ExtraTrees / U1**, using 39 logical features to predict log price per square meter. Total asking price is the predicted unit price multiplied by the observed area.

| Evaluation protocol | Train / validation / test | Test MAPE | Test MdAPE | Test MAE |
| --- | --- | ---: | ---: | ---: |
| Frozen grouped split | 6,350 / 1,361 / 1,360 | 9.63% | 6.25% | VND 723.64 million |
| Historical study used in slides | 7,842 / internal folds / 1,229 | 8.74% | 5.94% | VND 504.35 million |

These protocols use the same 9,071-observation cohort with different partitions. The grouped split keeps listing and property identities disjoint across train, validation and test. These are internal asking-price evaluations on previously used data; an independent out-of-time evaluation has not been completed.

[Protocol and evidence](docs/CURRENT_STATUS.md) · [Model and data ablations](docs/research/README.md#fixed-split-model-studies)

Follow-up experiments are documented with their validation and test outcomes. They have not replaced the reference pipeline.

## Quick checks

Requires **Python 3.12** and **uv**. From the repository root, run the self-contained demo:

```bash
uv run --locked --extra ml python -m scripts.demo_synthetic_avm
```

The demo generates 60 synthetic observations, freezes a temporal split with property-cluster purging, selects a model on validation and reports test metrics. It needs no source dataset, credentials or external API; its metrics are separate from the research results above.

Run the offline workflow and leakage checks:

```bash
uv run --locked --extra dev --extra ml python -m pytest tests/test_offline_experiment.py tests/test_baselines.py tests/test_avm_eda_leakage.py -q
```

For supplied datasets, see the [input contract and frozen-manifest CLI](docs/architecture/offline_modeling_workbench.md#cli-và-manifest-cố-định). Historical research runners require their pinned local artifacts; they are not part of the synthetic quick start.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/avm/` | Parsing, quality, identity, GEO, features and model implementations |
| `scripts/` | Offline commands and research orchestration |
| `configs/` | Feature contracts and experiment configuration |
| `tests/` | Parser, split, provenance and modeling checks |
| `docs/` | Architecture, evaluation evidence and research index |
| `report/`, `output/` | Selected LaTeX, slide and presentation deliverables |
| `data/`, `reports/` | Local datasets, models and run artifacts; excluded from Git |

## Results and documentation

- [Current evaluation and limitations](docs/CURRENT_STATUS.md).
- [Architecture and module contracts](docs/architecture/README.md).
- [Research index](docs/research/README.md), including source audits and unsuccessful alternatives.
- [Presentation](output/slides/NguyenDuyDung_AVM_mentor_review_v13.pptx) and [speaker notes](output/slides/NguyenDuyDung_AVM_kich_ban_thuyet_trinh_v13.md).
- [LaTeX report source](report/README.md). The full Overleaf export stays private because it contains row-level research tables.

The slides describe the historical unit-price study. The LaTeX report covers an earlier total-price study; their metrics belong to separate experiments. Technical research notes are mainly in Vietnamese.

## Documentation conventions

Keep current results in [CURRENT_STATUS](docs/CURRENT_STATUS.md), maintenance status in [PLAN](docs/PLAN.md), contracts under `docs/architecture/` and study evidence under `docs/research/`. Preserve input manifests and hashes with local run artifacts. Raw listings, contact information, credentials and fitted model binaries are not published with the checkout.

The research round is closed; existing runners remain available for reproduction. See the [documentation index](docs/README.md) and [cleanup inventory](repo_cleanup_inventory.md).

See the [public release scope and privacy review](docs/PUBLICATION.md) for what is included in this checkout. Raw research tables and the full Overleaf export are excluded from the public Git history.

## License

Code is released under the [MIT License](LICENSE). Source access conditions are recorded in the [research documentation](docs/research/README.md#điều-kiện-truy-cập-nguồn).


## Lightweight CI

[Offline checks](.github/workflows/offline-ci.yml) run on the standard Ubuntu runner
only while the repository is public. No deployments, API calls, model/data downloads,
research training or artifact uploads are part of this job. Dependencies are installed
before the tests. The workflow has read-only permissions, pinned actions and a timeout.

The scope is synthetic offline experiments, small baseline fixtures and leakage
checks. Historical data bundles and full research runs are not required. Network
sockets are disabled during pytest.
