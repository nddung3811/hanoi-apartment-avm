"""Bounded apartment attribute/missing experiment on the existing DEV_A folds.

Run ``python -m scripts.run_apartment_pipeline_update prepare`` from repo root.
Then run ``evaluate``. Existing artifacts are read only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from avm.modeling.apartment_preprocessing import (
    GroupRoomImputer,
    floor_from_unit_text,
    normalize_attribute,
    plain,
    recover_rooms,
)
from avm.modeling.features.contracts import feature_contract
from avm.modeling.historical_t00 import historical_matrix_hash
from avm.modeling.preprocessing import build_historical_preprocessor
from avm.parsing.batdongsan import BatdongsanDetailParser
from scripts.run_data_v2_t00_closeout_7023_v1 import SEVEN_LOCKED_FIELDS
from scripts.run_final_4model_round import (
    _assert_no_identity_overlap,
    _build_estimator,
    _build_outer_query_matrices,
    _build_training_matrices,
    _historical_replay_geo_row,
    _verify_fold_isolation,
)

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001"
OUT = ROOT / "reports/avm/apartment_pipeline_update/run_20261019_002"
FIELDS = tuple(SEVEN_LOCKED_FIELDS)
USED = {
    "listing_floor",
    "listing_furniture",
    "listing_house_orientation",
    "listing_balcony_orientation",
    "area_basis",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def contract():
    import tomllib

    return feature_contract(
        tomllib.loads(
            (ROOT / "configs/anchors/corrected_t00_20261010.toml").read_text(
                encoding="utf-8"
            )
        )
    )


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "prepared.joblib").exists():
        raise FileExistsError("prepared output exists; use a new run directory")
    train = sorted(
        lines(OLD / "DEV_A/development_rows.jsonl"), key=lambda r: r["observation_id"]
    )
    test = lines(OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    assert (len(train), len(test)) == (7842, 1229)
    folds = {
        r["observation_id"]: r["fold_id"]
        for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
    }
    audit = _verify_fold_isolation(train, folds)
    _assert_no_identity_overlap(train, test, "full_train_test")
    corpus_path = (
        ROOT
        / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"  # noqa: E501
    )
    corpus = {r["observation_id"]: r for r in read(corpus_path)["records"]}
    plan = """# Kế hoạch trước chạy

Đã xác minh: DEV_A 7.842, test lịch sử 1.229; ID/fold và listing/cluster isolation được kiểm tra bằng code. Adapter runner cũ khóa bảy trường về None. Cache CV giữ reference crossfit lồng bên trong và GEO của DEV_A; test cần flatten `_geo_values` theo bản sửa GEO đã có.

Thay đổi: chỉ khôi phục thuộc tính từ tin confirmed_unit đã có snapshot và parser xác nhận không multi-unit; extracted_unit chỉ dùng evidence của chính unit_tuple. Proxy/không rõ giữ thiếu. Pháp lý chỉ audit, chưa dùng vì chuẩn hóa chưa đồng nhất. Tower chỉ inventory theo project, chưa làm predictor. Không suy đoán area_basis hoặc đổi diện tích. Không thay reference hay scope.

Các nhánh: baseline khóa thuộc tính M0 tái sử dụng OOF có hash; ExtraTrees thuộc tính hợp lệ M0; sau quyết định thuộc tính, so M1 native NaN và M2 mode nhóm. M2: city/district/diện tích chia khoảng 20m² >=20 cluster; city/band >=30; band >=50; global mode. Một cluster một phiếu, tie chọn số nhỏ, chỉ fit trên train; giữ missing indicator ban đầu. Không đọc giá khi điền phòng.

Chọn thuộc tính/missing nếu MAPE giảm ít nhất 0,001 (0,1 điểm phần trăm), cải thiện >=3/5 fold; P95 không tăng >0,005 và Within20 không giảm >0,005; nếu không, giữ nhánh đơn giản. Nếu cả M1/M2 đạt, chọn MAPE thấp hơn, chênh <0,001 ưu tiên M1. Xem riêng tập vốn thiếu phòng. Sau đó bốn model dùng cấu hình cũ, chọn theo OOF MAPE.

Tối đa 30 fit CV + 4 full-fit (có reuse ET đã chạy); không search hyperparameter. Freeze cấu hình và tất cả dự báo target-free trước khi mở nhãn test để chấm. Test đã từng được xem, không phải holdout độc lập mới. SHAP dùng đúng model OOF trên mẫu 1.000 dòng chia đều 5 fold, thang log VND. Không chỉnh đặc trưng sau khi xem test/SHAP.
"""  # noqa: E501
    (OUT / "PRE_RUN_PLAN_VI.md").write_text(plan, encoding="utf-8")
    parser = BatdongsanDetailParser()
    cache, changes, statuses, normalized = {}, [], [], {}
    parser_counts = Counter()
    for population, rows in (("DEV_A", train), ("HISTORICAL_TEST", test)):
        for i, row in enumerate(rows):
            oid = row["observation_id"]
            source = corpus.get(oid, row)
            prov = source.get("provenance") or {}
            rel = prov.get("raw_snapshot_path")
            parsed = None
            if rel:
                path = (ROOT / rel).resolve()
                if not path.is_relative_to(ROOT):
                    raise ValueError("snapshot outside repository")
                if path.exists():
                    if rel not in cache:
                        try:
                            obj = parser.parse(
                                path.read_bytes(),
                                url=f"https://batdongsan.com.vn/pr{source['source_listing_id']}",
                            )
                            cache[rel] = (obj, sha(path))
                        except (ValueError, TypeError) as exc:
                            parser_counts[type(exc).__name__] += 1
                            cache[rel] = (None, None)
                    parsed = cache[rel][0]
            kind = source.get("observation_type")
            single = (
                kind == "confirmed_unit"
                and parsed is not None
                and parsed.multi_unit_listing is False
            )
            own = (
                str((source.get("unit_tuple") or {}).get("evidence") or "")
                if kind == "extracted_unit"
                else ""
            )
            evidence_text = (
                own
                if kind == "extracted_unit"
                else (
                    f"{parsed.title or ''} {parsed.description or ''}" if single else ""
                )
            )
            output = {f: None for f in FIELDS}
            for f in FIELDS:
                parser_name = f.removeprefix("listing_").replace(
                    "legal_status_claim", "legal_status"
                )
                raw = getattr(parsed, parser_name, None) if parsed else source.get(f)
                if f == "listing_legal_status_claim":
                    raw = (
                        getattr(parsed, "legal_status", None)
                        if parsed
                        else source.get("listing_legal_status")
                    )
                # Unit floor only from explicit structured unit field, never fallback prose.  # noqa: E501
                confident = single and (
                    f != "listing_floor"
                    or parsed.source_fields.get("floor") == "primary_dom"
                )
                value = normalize_attribute(f, raw) if confident else None
                if f == "listing_floor" and value is None and (single or own):
                    value = floor_from_unit_text(evidence_text)
                    confident = value is not None
                if f == "area_basis":
                    # Only explicit wording in safe unit-scoped text; conflicting bases stay unknown.  # noqa: E501
                    t = plain(evidence_text)
                    bases = [
                        v
                        for token, v in (("thong thuy", "net"), ("tim tuong", "gross"))
                        if token in t
                    ]
                    raw = " ".join(bases) or None
                    confident = len(bases) == 1
                    value = bases[0] if confident else None
                if (
                    f == "listing_building_tower"
                    and confident
                    and raw
                    and source.get("project_id")
                ):
                    # Conservative identity-only scope, no high-cardinality feature.
                    import re

                    tower = plain(raw)
                    token = re.fullmatch(
                        r"(?:(?:toa|to a|block|thap)\s*)?([a-z]?\d{1,3}|[a-z])", tower
                    )
                    value = (
                        f"{source['project_id']}::{token[1].upper()}" if token else None
                    )
                output[f] = value if f in USED else None
                statuses.append(
                    dict(
                        population=population,
                        observation_id=oid,
                        field=f,
                        source_present=raw is not None,
                        confidently_assigned=bool(raw is not None and confident),
                        ambiguous=bool(raw is not None and not confident),
                        normalized_valid=value is not None,
                        model_eligible=output[f] is not None,
                        observation_type=kind or "unknown",
                    )
                )
                if value is not None:
                    changes.append(
                        dict(
                            population=population,
                            observation_id=oid,
                            field=f,
                            old=None,
                            source_value=str(raw)[:90],
                            new=value,
                            model_eligible=f in USED,
                            evidence="structured_primary_dom"
                            if f != "area_basis"
                            else "unit_scoped_explicit_area_basis",
                            snapshot_path=rel,
                            snapshot_sha256=cache.get(rel, (None, None))[1],
                        )
                    )
            for f in ("bedrooms", "bathrooms"):
                old = row.get(f)
                output[f] = old
                if old is None:
                    value = getattr(parsed, f, None) if single else None
                    if value is None:
                        value = recover_rooms(evidence_text, f)
                    if value is not None and (
                        0 <= value <= 8 if f == "bedrooms" else 1 <= value <= 8
                    ):
                        output[f] = value
                        changes.append(
                            dict(
                                population=population,
                                observation_id=oid,
                                field=f,
                                old=old,
                                source_value=str(value),
                                new=value,
                                model_eligible=True,
                                evidence="unit_tuple_explicit_room_count"
                                if own
                                else "single_unit_snapshot_room_count",
                                snapshot_path=rel,
                                snapshot_sha256=cache.get(rel, (None, None))[1],
                            )
                        )
            normalized[oid] = output
            if i % 500 == 0:
                print(population, i, "snapshots", len(cache), flush=True)
    pd.DataFrame(statuses).to_csv(OUT / "attribute_assignment_audit.csv", index=False)
    frame = pd.DataFrame(statuses)
    coverage = (
        frame.groupby(["population", "field"])[
            [
                "source_present",
                "confidently_assigned",
                "ambiguous",
                "normalized_valid",
                "model_eligible",
            ]
        ]
        .sum()
        .reset_index()
    )
    coverage.to_csv(OUT / "attribute_coverage.csv", index=False)
    csv("attribute_room_change_ledger.csv", changes)
    missing = []
    for population, rows in (("DEV_A", train), ("HISTORICAL_TEST", test)):
        for r in rows:
            for f in ("bedrooms", "bathrooms"):
                missing.append(
                    dict(
                        population=population,
                        field=f,
                        observation_type=corpus.get(r["observation_id"], r).get(
                            "observation_type", "unknown"
                        ),
                        source=corpus.get(r["observation_id"], r).get(
                            "source", "unknown"
                        ),
                        city=r.get("city"),
                        originally_missing=r.get(f) is None,
                        missing_after=normalized[r["observation_id"]][f] is None,
                        zero=r.get(f) == 0,
                        implausible=r.get(f) is not None and not 0 <= float(r[f]) <= 8,
                    )
                )
    pd.DataFrame(missing).groupby(
        ["population", "field", "observation_type", "source", "city"], dropna=False
    ).agg(
        N=("originally_missing", "size"),
        originally_missing=("originally_missing", "sum"),
        missing_after=("missing_after", "sum"),
        zero=("zero", "sum"),
        implausible=("implausible", "sum"),
    ).to_csv(OUT / "room_missing_audit.csv")
    write(
        OUT / "input_audit.json",
        dict(
            train=len(train),
            test=len(test),
            fold_isolation=audit,
            sources={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    OLD / "DEV_A/development_rows.jsonl",
                    OLD / "DEV_A/fold_assignments.jsonl",
                    OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl",
                    corpus_path,
                    OLD / "selected_final_configs_frozen_v1.json",
                ]
            },
            parser_errors=dict(parser_counts),
            unique_snapshots=len(cache),
            versions={
                n: importlib.metadata.version(n)
                for n in [
                    "numpy",
                    "scikit-learn",
                    "lightgbm",
                    "xgboost",
                    "catboost",
                    "shap",
                ]
            },
        ),
    )
    joblib.dump(
        dict(train=train, test=test, folds=folds, normalized=normalized),
        OUT / "prepared.joblib",
    )
    print("PREPARED", flush=True)


def metrics(y, p):
    error = np.asarray(p) - np.asarray(y)
    ape = abs(error) / y
    return dict(
        N=len(y),
        MAPE_percent=float(100 * np.mean(ape)),
        MdAPE_percent=float(100 * np.median(ape)),
        MAE_VND=float(np.mean(abs(error))),
        RMSE_VND=float(np.sqrt(np.mean(error**2))),
        P90_APE_percent=float(100 * np.quantile(ape, 0.9)),
        P95_APE_percent=float(100 * np.quantile(ape, 0.95)),
        signed_percentage_bias=float(100 * np.mean(error / y)),
        Within20_percent=float(100 * np.mean(ape <= 0.2)),
    )


def recover_floor_context():
    """One source-only repair before CV; no model scores or labels consulted."""
    from lxml import html

    data = joblib.load(OUT / "prepared.joblib")
    status = pd.read_csv(OUT / "attribute_assignment_audit.csv")
    safe_single_ids = set(
        status.loc[
            status.confidently_assigned & (status.observation_type == "confirmed_unit"),
            "observation_id",
        ]
    )
    corpus = read(
        ROOT
        / "data/processed/national_avm_v0434_candidate"
        / "batdongsan-national-avm-v1.14-32bad1199895/modeling_dataset.json"
    )
    source = {r["observation_id"]: r for r in corpus["records"]}
    ledger = pd.read_csv(OUT / "attribute_room_change_ledger.csv").to_dict("records")
    ledger = [r for r in ledger if r["field"] != "listing_floor"]
    floor_mask = status.field == "listing_floor"
    status.loc[
        floor_mask, ["confidently_assigned", "normalized_valid", "model_eligible"]
    ] = False
    status.loc[floor_mask, "ambiguous"] = status.loc[floor_mask, "source_present"]
    for record in data["normalized"].values():
        record["listing_floor"] = None
    added = 0
    for population, rows in (
        ("DEV_A", data["train"]),
        ("HISTORICAL_TEST", data["test"]),
    ):
        for row in rows:
            oid = row["observation_id"]
            r = source.get(oid, row)
            rel = (r.get("provenance") or {}).get("raw_snapshot_path")
            text = ""
            path = None
            if r.get("observation_type") == "extracted_unit":
                text = str((r.get("unit_tuple") or {}).get("evidence") or "")
            elif oid in safe_single_ids and rel:
                path = (ROOT / rel).resolve()
                assert path.is_relative_to(ROOT)
                if path.exists():
                    tree = html.fromstring(path.read_text(encoding="utf-8"))
                    nodes = tree.xpath(
                        '//*[contains(concat(" ",normalize-space(@class)," ")," re__pr-description ")]'  # noqa: E501
                    )
                    nodes = (
                        tree.xpath(
                            '//h1[contains(concat(" ",normalize-space(@class)," ")," re__pr-title ")]'  # noqa: E501
                        )
                        + nodes
                    )
                    text = " ".join(" ".join(n.itertext()) for n in nodes)
            value = floor_from_unit_text(text)
            if value is None:
                continue
            data["normalized"][oid]["listing_floor"] = value
            mask = (status.observation_id == oid) & (status.field == "listing_floor")
            status.loc[
                mask,
                [
                    "source_present",
                    "confidently_assigned",
                    "normalized_valid",
                    "model_eligible",
                ],
            ] = True
            status.loc[mask, "ambiguous"] = False
            ledger.append(
                dict(
                    population=population,
                    observation_id=oid,
                    field="listing_floor",
                    old=None,
                    source_value="unit_text:" + value,
                    new=value,
                    model_eligible=True,
                    evidence="explicit_unit_floor_context; building-total contexts excluded",  # noqa: E501
                    snapshot_path=rel,
                    snapshot_sha256=sha(path) if path and path.exists() else None,
                )
            )
            added += 1
    status.to_csv(OUT / "attribute_assignment_audit.csv", index=False)
    status.groupby(["population", "field"])[
        [
            "source_present",
            "confidently_assigned",
            "ambiguous",
            "normalized_valid",
            "model_eligible",
        ]
    ].sum().reset_index().to_csv(OUT / "attribute_coverage.csv", index=False)
    csv("attribute_room_change_ledger.csv", ledger)
    joblib.dump(data, OUT / "prepared.joblib")
    write(
        OUT / "floor_source_correction_before_cv.json",
        dict(
            added=added,
            reason="all floor values initially primary_text; recover safe unit context before CV selection",  # noqa: E501
            previous_partial_fit_discarded="aborted_prior_floor_fold0.joblib; no candidate OOF score available; never used in selection",  # noqa: E501
        ),
    )
    print("FLOOR SOURCE RECOVERED", added, flush=True)


def pipeline(family, config, strategy, c, seed=42):
    n = len(c.numeric_columns)
    if strategy == "M0":
        pre = build_historical_preprocessor(c)
    else:
        numeric = (
            StandardScaler()
            if strategy == "M1"
            else Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(strategy="median", keep_empty_features=True),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )
        )
        parts = [
            ("numeric", numeric, list(range(n))),
            ("numeric_missing", MissingIndicator(features="all"), list(range(n))),
            ("district_missing", "passthrough", [n]),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(range(n + 1, len(c.logical_order))),
            ),
        ]
        if strategy == "M2":
            parts.append(
                (
                    "original_room_missing",
                    "passthrough",
                    [len(c.logical_order), len(c.logical_order) + 1],
                )
            )
        pre = ColumnTransformer(parts, sparse_threshold=0)
    steps = [("rooms", GroupRoomImputer(c.logical_order))] if strategy == "M2" else []
    return Pipeline(
        steps
        + [("preprocessor", pre), ("regressor", _build_estimator(family, config, seed))]
    )


def enrich(matrix, ids, normalized, enabled, c):
    a = matrix.copy()
    if enabled:
        for i, oid in enumerate(ids):
            for f, v in normalized[str(oid)].items():
                a[i, list(c.logical_order).index(f)] = (
                    v
                    if v is not None
                    else (np.nan if f in {"bedrooms", "bathrooms"} else "UNKNOWN")
                )
    return a


def fit_pipe(p, x, rows):
    kwargs = (
        {"rooms__cluster_ids": [r["property_cluster_id"] for r in rows]}
        if "rooms" in p.named_steps
        else {}
    )
    p.fit(x, np.log([r["asking_price_vnd"] for r in rows]), **kwargs)
    return p


def passes(candidate, base):
    good = sum(
        candidate["folds"][i]["MAPE_percent"] < base["folds"][i]["MAPE_percent"]
        for i in range(5)
    )
    a, b = candidate["metrics"], base["metrics"]
    return (
        a["MAPE_percent"] <= b["MAPE_percent"] - 0.1
        and good >= 3
        and a["P95_APE_percent"] <= b["P95_APE_percent"] + 0.5
        and a["Within20_percent"] >= b["Within20_percent"] - 0.5
    )


def evaluate():
    # Export only a controlled phrase, never free-form names/contact text.
    import re

    ledger_path = OUT / "attribute_room_change_ledger.csv"
    ledger = pd.read_csv(ledger_path)
    furniture = ledger.field == "listing_furniture"

    def safe_furniture(value):
        match = re.search(
            r"khong noi that|chua noi that|ban giao tho|nha tho|co ban|day du|"
            r"full noi that|full do|full|noi that cao cap|co noi that|noi that",
            plain(value),
        )
        return match[0] if match else "[source category; free text redacted]"

    ledger.loc[furniture, "source_value"] = ledger.loc[furniture, "source_value"].map(
        safe_furniture
    )
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig")
    if (OUT / "run_complete.json").exists():
        raise FileExistsError(
            "run already scored; do not rerun selection on exposed test"
        )
    write(
        OUT / "source_code_pins_before_cv.json",
        {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__),
                ROOT / "src/avm/modeling/apartment_preprocessing.py",
                ROOT / "src/avm/modeling/preprocessing.py",
                ROOT / "src/avm/modeling/reference_features.py",
                ROOT / "scripts/run_final_4model_round.py",
            ]
        },
    )
    data = joblib.load(OUT / "prepared.joblib")
    train, test, folds, normalized = (
        data[k] for k in ("train", "test", "folds", "normalized")
    )
    c = contract()
    selected = read(OLD / "selected_final_configs_frozen_v1.json")
    assert sha(OLD / "scope_manifest.json") == selected["scope_manifest_sha256"]
    configs = selected["selected_models"]
    assert all(
        v["population"] == "DEV_A" and v["feature_width"] == 34
        for v in configs.values()
    )
    byid = {r["observation_id"]: r for r in train}
    ids = [r["observation_id"] for r in train]
    y = np.array([r["asking_price_vnd"] for r in train])
    originally_missing = np.array(
        [r.get("bedrooms") is None or r.get("bathrooms") is None for r in train]
    )
    cache_manifest = read(
        OLD / "fold_feature_cache_attempt_004/feature_cache_manifest.json"
    )
    matrices = []
    for f in cache_manifest["families"]["DEV_A"]["folds"]:
        path = OLD / f["matrix_npz_path"]
        assert sha(path) == f["matrix_npz_sha256"]
        z = np.load(path, allow_pickle=True)
        assert historical_matrix_hash(z["fit_34"]) == f["fit_matrix_34_sha256"]
        assert historical_matrix_hash(z["query_34"]) == f["query_matrix_34_sha256"]
        assert all(
            folds[str(oid)] == f["fold_id"] for oid in z["query_observation_ids"]
        )
        _assert_no_identity_overlap(
            [byid[str(o)] for o in z["fit_observation_ids"]],
            [byid[str(o)] for o in z["query_observation_ids"]],
            f"cache_{f['fold_id']}",
        )
        matrices.append({k: z[k] for k in z.files if "52" not in k})
    runs = {}
    modeldir = OUT / "models"
    modeldir.mkdir(exist_ok=True)

    def summarize(name, pred, enabled, strategy, family):
        result = dict(
            name=name,
            attributes=enabled,
            strategy=strategy,
            family=family,
            metrics=metrics(y, pred),
            missing_metrics=metrics(y[originally_missing], pred[originally_missing]),
            folds=[
                metrics(
                    y[np.array([folds[o] == f for o in ids])],
                    pred[np.array([folds[o] == f for o in ids])],
                )
                for f in range(5)
            ],
        )
        runs[name] = result
        csv(
            f"oof_{name}.csv",
            [
                dict(
                    observation_id=o,
                    fold_id=folds[o],
                    target_vnd=float(t),
                    prediction_vnd=float(p),
                )
                for o, t, p in zip(ids, y, pred, strict=True)
            ],
        )
        write(OUT / "cv_progress.json", runs)
        return result

    baseline_path = OLD / selected["primary_model"]["oof_predictions_path"]
    assert sha(baseline_path) == selected["primary_model"]["oof_predictions_sha256"]
    baseline_rows = lines(baseline_path)
    baseline = {r["observation_id"]: r for r in baseline_rows}
    assert set(baseline) == set(ids) and all(
        baseline[o]["fold_id"] == folds[o]
        and baseline[o]["target_vnd"] == byid[o]["asking_price_vnd"]
        for o in ids
    )
    base = summarize(
        "ET_locked_M0",
        np.array([baseline[o]["prediction_vnd"] for o in ids]),
        False,
        "M0",
        "ExtraTreesRegressor",
    )

    def cv(name, family, enabled, strategy):
        prediction = {}
        for f, z in enumerate(matrices):
            fitids, queryids = z["fit_observation_ids"], z["query_observation_ids"]
            x = enrich(z["fit_34"], fitids, normalized, enabled, c)
            q = enrich(z["query_34"], queryids, normalized, enabled, c)
            path = modeldir / f"{name}_fold{f}.joblib"
            if path.exists():
                p = joblib.load(path)
            else:
                p = fit_pipe(
                    pipeline(family, configs[family], strategy, c, seed=42 + f),
                    x,
                    [byid[str(o)] for o in fitids],
                )
                joblib.dump(p, path, compress=3)
            pred = np.exp(p.predict(q))
            assert np.isfinite(pred).all() and (pred > 0).all()
            assert np.array_equal(p.predict(q), joblib.load(path).predict(q))
            prediction.update(zip(map(str, queryids), pred, strict=True))
            print(name, "fold", f, "done", flush=True)
        return summarize(
            name, np.array([prediction[o] for o in ids]), enabled, strategy, family
        )

    attrs = cv("ET_attributes_M0", "ExtraTreesRegressor", True, "M0")
    enabled = passes(attrs, base)
    control = attrs if enabled else base
    native_status = {}
    try:
        # Probe the entire installed pipeline, including categorical unknown and reload.
        z = matrices[0]
        xx = enrich(
            z["fit_34"][:80], z["fit_observation_ids"][:80], normalized, enabled, c
        )
        xx[:, 1] = np.nan
        qq = xx[:5].copy()
        qq[:, -1] = "unseen_native_probe"
        probe = fit_pipe(
            pipeline(
                "ExtraTreesRegressor",
                {
                    "params": {
                        "n_estimators": 3,
                        "min_samples_leaf": 3,
                        "max_features": 0.8,
                    }
                },
                "M1",
                c,
            ),
            xx,
            [byid[str(o)] for o in z["fit_observation_ids"][:80]],
        )
        joblib.dump(probe, OUT / "native_nan_probe.joblib")
        assert np.array_equal(
            probe.predict(qq), joblib.load(OUT / "native_nan_probe.joblib").predict(qq)
        )
        native_status = {"supported": True, "end_to_end_reload_parity": True}
    except (ValueError, TypeError, AssertionError) as exc:
        native_status = {"supported": False, "reason": str(exc)}
    write(OUT / "native_nan_support.json", native_status)
    candidates = []
    if native_status["supported"]:
        candidates.append(
            cv("ET_selected_attributes_M1", "ExtraTreesRegressor", enabled, "M1")
        )
    candidates.append(
        cv("ET_selected_attributes_M2", "ExtraTreesRegressor", enabled, "M2")
    )
    chosen = control
    for candidate in candidates:
        if passes(candidate, control) and (
            chosen is control
            or candidate["metrics"]["MAPE_percent"]
            < chosen["metrics"]["MAPE_percent"] - 0.1
        ):
            chosen = candidate
    strategy = chosen["strategy"]
    finalruns = {"ExtraTreesRegressor": chosen}
    # A reused baseline still needs fold models for the new, held-out SHAP sample.
    if chosen["name"] == "ET_locked_M0":
        replay = cv("ET_locked_M0_replay", "ExtraTreesRegressor", False, "M0")
        assert np.allclose(
            pd.read_csv(OUT / "oof_ET_locked_M0.csv").prediction_vnd,
            pd.read_csv(OUT / "oof_ET_locked_M0_replay.csv").prediction_vnd,
            rtol=1e-12,
        )
        finalruns["ExtraTreesRegressor"] = replay
    for family in ("LightGBM", "XGBoost", "CatBoost"):
        # CatBoost's direct NaN support is also exercised by its real fit/reload.
        finalruns[family] = cv(f"{family}_{strategy}", family, enabled, strategy)
    primary = min(finalruns, key=lambda f: finalruns[f]["metrics"]["MAPE_percent"])
    freeze = dict(
        attributes=enabled,
        strategy=strategy,
        primary=primary,
        configs=configs,
        final_runs={f: r["name"] for f, r in finalruns.items()},
        selection="train OOF only",
        test_history="previously exposed historical test; not an independent fresh holdout",  # noqa: E501
        logical_order=list(c.logical_order),
        logical_input_count=len(c.logical_order),
        active_attribute_fields=sorted(USED) if enabled else [],
        native_nan=native_status,
    )
    write(OUT / "configuration_frozen_before_test.json", freeze)
    csv(
        "missing_strategy_comparison.csv",
        [
            dict(
                arm=r["name"],
                attributes=r["attributes"],
                strategy=r["strategy"],
                **r["metrics"],
                missing_room_MAPE_percent=r["missing_metrics"]["MAPE_percent"],
                fold_MAPE_std=float(np.std([f["MAPE_percent"] for f in r["folds"]])),
            )
            for r in [control, *candidates]
        ],
    )
    csv(
        "attribute_comparison.csv",
        [dict(arm=r["name"], **r["metrics"]) for r in [base, attrs]],
    )
    csv(
        "oof_metrics.csv",
        [dict(model_family=f, **r["metrics"]) for f, r in finalruns.items()],
    )
    fold_table = []
    for r in runs.values():
        prediction = pd.read_csv(OUT / f"oof_{r['name']}.csv").set_index(
            "observation_id"
        )
        pred = prediction.loc[ids, "prediction_vnd"].to_numpy()
        for f in range(5):
            mask = np.array([folds[o] == f for o in ids])
            for label, subset in (
                ("all", mask),
                ("originally_missing_rooms", mask & originally_missing),
            ):
                fold_table.append(
                    dict(
                        arm=r["name"],
                        fold=f,
                        subset=label,
                        **metrics(y[subset], pred[subset]),
                    )
                )
    csv("oof_fold_and_missing_subgroup_metrics.csv", fold_table)
    # Full fit references generated with the SAME original nested crossfit helper.
    full, _, audit = _build_training_matrices(
        train, c, include_profile=False, audit_path=None
    )
    qraw = [_historical_replay_geo_row(r) for r in test]
    query, _, qaudit = _build_outer_query_matrices(
        train, qraw, c, include_profile=False, outer_fold=-1, audit_path=None
    )
    testids = [r["observation_id"] for r in test]
    full = enrich(full, ids, normalized, enabled, c)
    query = enrich(query, testids, normalized, enabled, c)
    np.savez_compressed(
        OUT / "full_fit_matrices.npz",
        train=full,
        test=query,
        train_ids=ids,
        test_ids=testids,
    )
    predictions = []
    modelaudit = []
    for family in finalruns:
        p = fit_pipe(pipeline(family, configs[family], strategy, c), full, train)
        path = modeldir / f"{family}_full.joblib"
        joblib.dump(p, path, compress=3)
        logpred = p.predict(query)
        assert np.array_equal(logpred, joblib.load(path).predict(query))
        predictions.extend(
            dict(model_family=family, observation_id=o, prediction_vnd=float(v))
            for o, v in zip(testids, np.exp(logpred), strict=True)
        )
        modelaudit.append(
            dict(
                model_family=family,
                path=str(path.relative_to(OUT)),
                sha256=sha(path),
                reloaded_prediction_exact=True,
                encoded_feature_names=list(
                    p.named_steps["preprocessor"].get_feature_names_out()
                ),
            )
        )
        print("FULL FIT", family, flush=True)
    csv("targetfree_test_predictions.csv", predictions)
    write(
        OUT / "predictions_frozen_before_scoring.json",
        dict(
            prediction_sha256=sha(OUT / "targetfree_test_predictions.csv"),
            configuration_sha256=sha(OUT / "configuration_frozen_before_test.json"),
            pipelines=modelaudit,
            training_reference_audit=audit,
            test_reference_audit=qaudit,
        ),
    )
    # First label access in this runner: AFTER all four target-free prediction files freeze.  # noqa: E501
    scored = lines(
        OLD
        / "closeout_v2/sol_review/replay_geo_repair_v1/corrected_scored_predictions.jsonl"  # noqa: E501
    )
    labels = {
        r["observation_id"]: float(r["target_vnd"])
        for r in scored
        if r["version"] == "V2"
    }
    assert set(labels) == set(testids)
    csv(
        "test_metrics.csv",
        [
            dict(
                model_family=family,
                **metrics(
                    np.array([labels[o] for o in testids]),
                    np.array(
                        [
                            r["prediction_vnd"]
                            for r in predictions
                            if r["model_family"] == family
                        ]
                    ),
                ),
            )
            for family in finalruns
        ],
    )
    # Honest OOF baseline reference from the cached outer-query matrix.
    ref = []
    j = list(c.logical_order).index("area_times_reference_price_log")
    for z in matrices:
        ref.extend(
            dict(
                observation_id=str(o),
                reference_price_vnd=float(np.exp(float(x[j]))),
                support_clusters=int(round(np.expm1(float(x[5])))),
                fallback=str(x[-1]),
            )
            for o, x in zip(z["query_observation_ids"], z["query_34"], strict=True)
        )
    csv("oof_reference_predictions.csv", ref)
    refbyid = {r["observation_id"]: r for r in ref}
    csv(
        "reference_vs_model.csv",
        [
            dict(
                method="reference_times_area",
                **metrics(
                    y, np.array([refbyid[o]["reference_price_vnd"] for o in ids])
                ),
            ),
            dict(method=primary, **finalruns[primary]["metrics"]),
        ],
    )
    write(
        OUT / "run_complete.json",
        dict(
            primary=primary,
            attributes=enabled,
            strategy=strategy,
            completed_model_scoring=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "floor-context", "evaluate"])
    stage = parser.parse_args().stage
    {"prepare": prepare, "floor-context": recover_floor_context, "evaluate": evaluate}[
        stage
    ]()
