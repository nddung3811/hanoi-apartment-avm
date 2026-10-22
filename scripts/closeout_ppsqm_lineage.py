# ruff: noqa: E501
"""Read-only reconciliation of frozen observation lineage and partition origins."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/avm/ppsqm_feature_study/closeout_for_slides_20261019/lineage"
BASE = (
    ROOT
    / "data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895"
)
OLD = ROOT / "reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001"
PRE = ROOT / "reports/avm/data_v2/run_20261013/final_4model_round_attempt_001"
PP = ROOT / "reports/avm/ppsqm_feature_study/run_20261019_001"
COHORT = (
    ROOT
    / "reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/snapshot_cohort.json"
)
POLICY = (
    ROOT
    / "reports/avm/data_cleaning_v2_design_20261014/final_policy/data_cleaning_v2_all_rows.csv"
)
FLAGS = (
    ROOT
    / "reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/flag_disposition_all_dev.jsonl"
)
QUARANTINE = (
    ROOT
    / "reports/avm/data_v2/run_20261013/closeout_7023_old_overlap_plus_new_proxy_v1/cohort/quarantine_application_ledger.jsonl"
)
PINS = {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pin(p):
    PINS[p.relative_to(ROOT).as_posix()] = sha(p)
    return p


def read(p):
    return json.loads(pin(p).read_text(encoding="utf-8"))


def lines(p):
    return [
        json.loads(s)
        for s in pin(p).read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]


def csv(name, data):
    pd.DataFrame(data).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def ids(rows):
    return {r["observation_id"] for r in rows}


def overlap(fit, query, scope):
    return [
        dict(
            scope=scope,
            identity=k,
            fit_rows=len(fit),
            query_rows=len(query),
            fit_unique=len({str(r[k]) for r in fit}),
            query_unique=len({str(r[k]) for r in query}),
            overlap_count=len({str(r[k]) for r in fit} & {str(r[k]) for r in query}),
        )
        for k in ["observation_id", "source_listing_id", "property_cluster_id"]
    ]


def render_diagrams(fmap):
    # Compact main diagrams and detailed appendix, with all underlying quantities saved.
    plot_specs = [
        (
            "data_flow",
            "Luồng dữ liệu",
            [
                ("Tin nguồn\n11.228 tin", 0.12, 0.79),
                ("Quan sát căn hộ\n11.495 bản ghi", 0.41, 0.79),
                ("Phạm vi mô hình\n10.216 bản ghi", 0.76, 0.79),
                ("Sau xử lý\n10.048 bản ghi", 0.76, 0.38),
                ("Mô hình chính\n9.071 = 7.842 train + 1.229 test", 0.35, 0.38),
            ],
            [(0, 1), (1, 2), (2, 3), (3, 4)],
            [
                ("1.279 ngoài phạm vi phân vùng", 0.57, 0.94),
                ("37 loại theo nguồn\n131 tách kiểm tra", 0.76, 0.59),
                ("977 bổ sung\nkhông dùng trong mô hình chính", 0.35, 0.17),
            ],
        ),
        (
            "split_simple",
            "Chia tập và đánh giá chéo",
            [
                ("Phương án chính\n9.071 bản ghi", 0.17, 0.72),
                ("Train\n7.842 bản ghi", 0.52, 0.72),
                ("Tập test\n1.229 bản ghi", 0.84, 0.72),
                ("Fold khám phá\n1.553 bản ghi", 0.35, 0.29),
                ("Phần tính điểm chọn\n6.289 bản ghi", 0.72, 0.29),
            ],
            [(0, 1), (1, 3), (1, 4), (0, 2)],
            [],
        ),
        (
            "split_appendix",
            "Chi tiết các lượt đánh giá chéo",
            [
                (
                    f"Fold {i}\n{sum(v == i for v in fmap.values()):,} dòng".replace(
                        ",", "."
                    ),
                    0.12 + 0.19 * i,
                    0.72,
                )
                for i in range(5)
            ],
            [],
            [
                ("Mỗi lượt: học trên 4 fold còn lại, đánh giá trên 1 fold", 0.5, 0.47),
                ("Fold 0: khám phá • Fold 1–4: tính điểm chọn phương án", 0.5, 0.33),
                ("Trong phần học: 5 inner fold để tạo giá tham chiếu", 0.5, 0.19),
            ],
        ),
    ]
    # Branching diagram, not a train-to-test sequence.
    plot_specs[1][2][:] = [
        ("Phương án chính\n9.071 bản ghi", 0.5, 0.84),
        ("Train\n7.842 bản ghi", 0.3, 0.53),
        ("Tập test\n1.229 bản ghi", 0.8, 0.53),
        ("Fold khám phá\n1.553 bản ghi", 0.16, 0.18),
        ("Phần tính điểm chọn\n6.289 bản ghi", 0.51, 0.18),
    ]
    # Keep the source exclusion annotation off the vertical connector.
    plot_specs[0][4][1] = ("37 loại theo nguồn\n131 tách kiểm tra", 0.92, 0.59)
    assets = []
    for name, title, boxes, arrows, notes in plot_specs:
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_title(title, fontsize=26, pad=24)
        backing = []
        artists = []
        for text, x, y in boxes:
            artists.append(
                ax.text(
                    x,
                    y,
                    text,
                    ha="center",
                    va="center",
                    fontsize=18,
                    bbox=dict(
                        boxstyle="round,pad=0.75", fc="#E8F1FA", ec="#2C5F87", lw=1.8
                    ),
                )
            )
            backing.append(dict(type="box", text=text, x=x, y=y))
        for a, b in arrows:
            backing.append(dict(type="arrow", from_box=a, to_box=b))
            x, y = boxes[a][1:]
            xx, yy = boxes[b][1:]
            ax.annotate(
                "",
                xy=(xx, yy),
                xytext=(x, y),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#49677D",
                    lw=2,
                    patchA=artists[a].get_bbox_patch(),
                    patchB=artists[b].get_bbox_patch(),
                    shrinkA=5,
                    shrinkB=5,
                ),
            )
        for text, x, y in notes:
            ax.text(x, y, text, ha="center", va="center", fontsize=18, color="#555555")
            backing.append(dict(type="note", text=text, x=x, y=y))
        csv(f"{name}_plot_data.csv", backing)
        for ext in ["png", "svg"]:
            fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches=None)
        plt.close(fig)
        assets.append(
            dict(
                asset=name,
                population="Train"
                if name == "split_appendix"
                else "Frozen source/model partition IDs",
                N=11495
                if name == "data_flow"
                else 7842
                if name == "split_appendix"
                else 9071,
                unit="bản ghi; tin nguồn riêng trên flow",
                question=title,
                plot_data=f"{name}_plot_data.csv",
                plot_data_sha256=sha(OUT / f"{name}_plot_data.csv"),
                source_path=POLICY.relative_to(ROOT).as_posix(),
                source_sha256=sha(POLICY),
                axis_limits="schematic; no quantitative coordinate axis",
                finding="Exact counts; no inferred temporal split",
                png_path=f"{name}.png",
                png_sha256=sha(OUT / f"{name}.png"),
                svg_path=f"{name}.svg",
                svg_sha256=sha(OUT / f"{name}.svg"),
            )
        )
    csv("asset_manifest.csv", assets)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "verification.json").exists():
        raise FileExistsError("Completed lineage output already exists")
    source = read(BASE / "modeling_dataset.json")["records"]
    manifest = read(BASE / "manifest.json")
    cohort = read(COHORT)
    policy = pd.read_csv(pin(POLICY), dtype={"source_listing_id": str}).fillna("")
    train = lines(OLD / "DEV_A/development_rows.jsonl")
    extended = lines(OLD / "DEV_B/development_rows.jsonl")
    test = lines(OLD / "HISTORICAL_TEST/targetfree_inference_rows.jsonl")
    folds = lines(OLD / "DEV_A/fold_assignments.jsonl")
    pre_a = lines(PRE / "DEV_A/development_rows.jsonl")
    pre_b = lines(PRE / "DEV_B/development_rows.jsonl")
    pretest_ids = set(cohort["partitions"]["test"]["b_ids"])
    scope = ids(pre_b) | pretest_ids
    by_source = {r["observation_id"]: r for r in source}
    assert len(by_source) == len(source) == 11495
    assert (
        len({str(r["source_listing_id"]) for r in source})
        == manifest["unique_listings"]
        == 11228
    )
    assert len(scope) == 10216 and scope <= set(by_source)
    assert set(policy.observation_id) == set(by_source)
    outside = set(by_source) - scope
    assert len(outside) == 1279
    assert (
        set(policy.loc[policy.scope == "SOURCE_OUTSIDE_FINAL_SCOPES", "observation_id"])
        == outside
    )
    flag_rows = {r["observation_id"]: r for r in lines(FLAGS)}
    quarantine = {r["observation_id"]: r for r in lines(QUARANTINE)}
    evidence_hashes = {p: sha(p) for p in [COHORT, FLAGS, QUARANTINE, POLICY]}
    reason_rows = []
    for oid in sorted(outside):
        r = by_source[oid]
        prior = cohort["excluded"].get(oid, [])
        flag = flag_rows.get(oid, {})
        q = quarantine.get(oid, {})
        # Latest pre-V2 disposition wins; original gate retained separately.
        if q.get("applied") is True:
            group = "PRIOR_COHORT_QUARANTINE"
            reason = q.get("application_status", "QUARANTINED_FROM_NEW_COHORT_COPY")
            evidence = QUARANTINE
        elif flag.get("revised_disposition") == "quality_review_quarantine":
            group = "PRIOR_QUALITY_REVIEW_QUARANTINE"
            reason = flag.get("exclusion_basis", "quality_review_quarantine")
            evidence = FLAGS
        elif prior:
            group = "ORIGINAL_COHORT_GATE"
            reason = "|".join(prior)
            evidence = COHORT
        else:
            group = "NOT_VERIFIED"
            reason = "Outside exact pre-V2 modeling scope; detailed earlier decision not located"
            evidence = POLICY
        reason_rows.append(
            dict(
                observation_id=oid,
                source_listing_id=r["source_listing_id"],
                property_cluster_id=r["property_cluster_id"],
                observation_type=r.get("observation_type"),
                relationship="SOURCE_OUTSIDE_FINAL_SCOPES",
                reason_group=group,
                recorded_reason=reason,
                original_cohort_gate_reasons="|".join(prior),
                prior_disposition=flag.get("revised_disposition", ""),
                evidence_path=evidence.relative_to(ROOT).as_posix(),
                evidence_sha256=evidence_hashes[evidence],
                prior_quarantine_reason=q.get("reason", ""),
                reason_status="VERIFIED_EXISTING_DECISION"
                if group != "NOT_VERIFIED"
                else "NOT_VERIFIED",
                interpretation="Existing scope/gate decision, not a new finding that the observation is wrong",
            )
        )
    csv("source_to_model_scope_1279.csv", reason_rows)
    counts = Counter(r["reason_group"] for r in reason_rows)
    csv(
        "source_scope_reason_groups.csv",
        [dict(reason_group=k, n=v) for k, v in counts.items()],
    )
    final = pd.read_csv(pin(OLD / "data_v2_final_ids.csv"))
    hard = pd.read_csv(pin(OLD / "data_v2_excluded_rows.csv"))
    review = pd.read_csv(pin(OLD / "data_v2_quarantine_rows.csv"))
    assert len(final) == 10048 and len(hard) == 37 and len(review) == 131
    assert (
        set(final.observation_id)
        | set(hard.observation_id)
        | set(review.observation_id)
        == scope
    )
    assert not (
        set(final.observation_id) & set(hard.observation_id)
        or set(hard.observation_id) & set(review.observation_id)
        or set(final.observation_id) & set(review.observation_id)
    )
    assert ids(train) <= ids(extended) and len(ids(extended) - ids(train)) == 977
    assert ids(train) | ids(test) <= set(final.observation_id)
    flow = [
        dict(
            stage="Tin nguồn",
            n=11228,
            grain="source_listing_id",
            relation="One listing may produce multiple observations",
        ),
        dict(
            stage="Bản ghi quan sát",
            n=11495,
            grain="observation_id",
            relation="Same source snapshot; exact unique IDs",
        ),
        dict(
            stage="Phạm vi mô hình trước V2",
            n=10216,
            grain="observation_id",
            relation="DEV_B 8974 + test 1242; source minus1279",
        ),
        dict(
            stage="Loại theo bằng chứng nguồn",
            n=37,
            grain="observation_id",
            relation="V2 HARD_EXCLUDE, model scope only",
        ),
        dict(
            stage="Tách để kiểm tra thêm",
            n=131,
            grain="observation_id",
            relation="V2 QUARANTINE_REVIEW; not confirmed wrong",
        ),
        dict(
            stage="Sau Cleaning V2",
            n=10048,
            grain="observation_id",
            relation="7842+977+1229",
        ),
        dict(
            stage="Bổ sung ngoài mô hình chính",
            n=977,
            grain="observation_id",
            relation="DEV_B minus DEV_A; not used in primary",
        ),
        dict(
            stage="Phương án chính",
            n=9071,
            grain="observation_id",
            relation="Train7842 + test1229",
        ),
    ]
    csv("data_flow_counts.csv", flow)
    # Replay original split from recorded eligible IDs, covariates and exact historical rule.
    partition_ids = {p: set(d["b_ids"]) for p, d in cohort["partitions"].items()}
    eligible = set().union(*partition_ids.values())
    cluster_city = defaultdict(set)
    for oid in eligible:
        r = by_source[oid]
        cluster_city[str(r["property_cluster_id"])].add(str(r["city"]))
    assert all(len(v) == 1 for v in cluster_city.values())
    city_clusters = defaultdict(list)
    for cluster, cities in cluster_city.items():
        city_clusters[next(iter(cities))].append(cluster)
    assignments = {}
    for _city, clusters in sorted(city_clusters.items()):
        ordered = sorted(
            clusters,
            key=lambda c: (
                int.from_bytes(
                    hashlib.sha256(f"{cohort['seed']}:{c}".encode()).digest()[:8], "big"
                ),
                c,
            ),
        )
        n_test, n_val = round(len(ordered) * 0.2), round(len(ordered) * 0.15)
        if len(ordered) >= 3:
            n_test, n_val = max(1, n_test), max(1, n_val)
        if n_test + n_val >= len(ordered):
            n_val = max(0, len(ordered) - n_test - 1)
        for i, c in enumerate(ordered):
            assignments[c] = (
                "test"
                if i < n_test
                else "validation"
                if i < n_test + n_val
                else "train"
            )
    replay = {
        p: {
            oid
            for oid in eligible
            if assignments[str(by_source[oid]["property_cluster_id"])] == p
        }
        for p in partition_ids
    }
    assert replay == partition_ids
    assert ids(test) <= pretest_ids and pretest_ids - ids(test) == set(
        hard.loc[hard.scope == "HISTORICAL_TEST", "observation_id"]
    ) | set(review.loc[review.scope == "HISTORICAL_TEST", "observation_id"])
    assert ids(train) <= ids(pre_a) and ids(extended) <= ids(pre_b)
    original_folds = {
        r["observation_id"]: r["fold_id"]
        for r in lines(PRE / "DEV_A/fold_assignments.jsonl")
    }
    fmap = {r["observation_id"]: r["fold_id"] for r in folds}
    assert all(original_folds[oid] == f for oid, f in fmap.items())
    csv(
        "train_test_overlap.csv",
        overlap(train, test, "primary_train_vs_test")
        + overlap(extended, test, "DEV_B_vs_test"),
    )
    fover = []
    for f in range(5):
        fit = [r for r in train if fmap[r["observation_id"]] != f]
        query = [r for r in train if fmap[r["observation_id"]] == f]
        fover.extend(overlap(fit, query, f"outer_fold_{f}"))
    csv("fold_overlap.csv", fover)
    assert all(r["overlap_count"] == 0 for r in fover + overlap(train, test, "primary"))
    # Existing freeze receipts, separate from historical holdout access claims.
    seal = read(PP / "predictions_frozen_before_test_scoring.json")
    assert sha(PP / "test_targetfree_predictions.csv") == seal["prediction_sha256"]
    assert sha(PP / "MODEL_CONFIGURATION_FROZEN.json") == seal["configuration_sha256"]
    pin(PP / "test_targetfree_predictions.csv")
    pin(PP / "MODEL_CONFIGURATION_FROZEN.json")
    # Reference-only reconstruction, never estimator.fit; compare the actual 34-column cache.
    from avm.modeling.historical_t00 import historical_matrix_hash
    from scripts.run_apartment_pipeline_update import contract
    from scripts.run_final_4model_round import (
        _build_outer_query_matrices,
        _build_training_matrices,
        _historical_replay_geo_row,
    )

    audits = []
    for f in range(5):
        zpath = (
            OLD
            / f"fold_feature_cache_attempt_004/DEV_A/fold_{f}/fold_feature_matrices.npz"
        )
        z = np.load(pin(zpath), allow_pickle=True)
        bytrain = {r["observation_id"]: r for r in train}
        fit = [bytrain[str(i)] for i in z["fit_observation_ids"]]
        query = [bytrain[str(i)] for i in z["query_observation_ids"]]
        x, _, details = _build_training_matrices(
            fit, contract(), include_profile=False, audit_path=None
        )
        qx, _, qdetails = _build_outer_query_matrices(
            fit, query, contract(), include_profile=False, outer_fold=f, audit_path=None
        )
        assert historical_matrix_hash(x) == historical_matrix_hash(z["fit_34"])
        assert historical_matrix_hash(qx) == historical_matrix_hash(z["query_34"])
        audits.append(
            dict(
                scope=f"outer_fold_{f}",
                fit_rows=len(fit),
                query_rows=len(query),
                nested_reference_replay_matches=True,
                query_reference_replay_matches=True,
                fit_matrix_sha256=historical_matrix_hash(x),
                query_matrix_sha256=historical_matrix_hash(qx),
                inner_fold_counts=json.dumps(details["nested_folds"]),
                target_keys_removed=qdetails["query_targets_stripped"],
            )
        )
        print(f"reference replay fold {f} complete", flush=True)
    x, _, details = _build_training_matrices(
        train, contract(), include_profile=False, audit_path=None
    )
    qx, _, qdetails = _build_outer_query_matrices(
        train,
        [_historical_replay_geo_row(r) for r in test],
        contract(),
        include_profile=False,
        outer_fold=-1,
        audit_path=None,
    )
    assert (
        historical_matrix_hash(x) == seal["train_reference_audit"]["t00_matrix_sha256"]
    )
    assert (
        historical_matrix_hash(qx) == seal["test_reference_audit"]["t00_matrix_sha256"]
    )
    audits.append(
        dict(
            scope="full_train_to_test",
            fit_rows=7842,
            query_rows=1229,
            nested_reference_replay_matches=True,
            query_reference_replay_matches=True,
            fit_matrix_sha256=historical_matrix_hash(x),
            query_matrix_sha256=historical_matrix_hash(qx),
            inner_fold_counts=json.dumps(details["nested_folds"]),
            target_keys_removed=qdetails["query_targets_stripped"],
        )
    )
    csv("reference_reconstruction_checks.csv", audits)
    pin(ROOT / "src/avm/modeling/snapshot_cohort.py")
    pin(ROOT / "scripts/run_final_4model_round.py")
    pin(ROOT / "src/avm/modeling/reference_features.py")
    (OUT / "partition_origin.md").write_text(
        f"""# Nguồn gốc phân vùng

Đã xác minh từ `{COHORT.relative_to(ROOT).as_posix()}`, trước Cleaning V2. Cohort ban đầu có 6.263 dòng: train 4.072, validation 949, test 1.242.

Quy tắc ghi trong artifact và khớp replay 100% ID: phân tầng theo thành phố, chia nguyên nhóm `property_cluster_id`; sắp nhóm bằng 8 byte đầu SHA256 của `42:cluster_id` (big-endian), hòa điểm bằng mã nhóm. Trong mỗi thành phố, khoảng 20% nhóm vào test, 15% vào validation, còn lại train, có quy tắc làm tròn và giữ nhóm nhỏ. Không chia theo thời gian. Đây là tỷ lệ nhóm, không bảo đảm tỷ lệ dòng chính xác 65/15/20.

Các vòng mở rộng development giữ test 1.242 ID gốc, thêm các quan sát ngoài cohort ban đầu. Trước V2: DEV_A 7.972, DEV_B 8.974, test 1.242; DEV_A đã gồm validation cũ. Cleaning V2 chỉ giữ/tách ID theo policy đã đóng băng: DEV_A còn 7.842, DEV_B 8.819, test 1.229 (test loại theo nguồn 3, tách kiểm tra 10). Không thêm/chuyển ID giữa development và test; fold của tất cả ID sống sót giữ nguyên. Bảng chi tiết `cleaning_partition_changes.csv`.

Năm outer fold cũ chia theo thành phần liên thông kết hợp mã tin nguồn và mã nhóm tài sản. Fold 0 có 1.553 dòng khám phá lần này; fold 1–4 có 6.289 dòng tính điểm chọn. Mỗi lượt query một fold, học trên bốn fold còn lại (vẫn có fold 0 khi query fold 1–4). Không tạo validation mới; 949 validation cũ đã nhập development từ trước.

Giao train/test và từng outer fold đều bằng 0 trên mã quan sát, tin nguồn, nhóm tài sản; số cụ thể trong các CSV overlap. Không suy ra khả năng tổng quát hóa sang dự án/thị trường mới chỉ từ việc không trùng danh tính.

Nhánh đơn giá đã lưu cấu hình và dự báo test trước chấm: prediction SHA256 `{seal["prediction_sha256"]}`, configuration SHA256 `{seal["configuration_sha256"]}`, receipt UTC `{seal["created_utc"]}`. Đã kiểm tra lại hash và nội dung reference receipt. Test đã được dùng trong lịch sử dự án; receipt chỉ chứng minh thứ tự của lần chạy này, không chứng minh test chưa từng được xem.

Ba bằng chứng độc lập: (1) chống trùng danh tính: bảng overlap; (2) preprocessing fit-only: `run_20261019_001/preprocessing_scope_audit.csv` và verification đã có; (3) reference không dùng nhãn query: đã tái dựng chính xác cả ma trận 34 cột theo nested/outer fit và khớp hash cache, xem `reference_reconstruction_checks.csv`. Không dùng bằng chứng (1) thay cho (2)/(3).
""",
        encoding="utf-8",
    )
    changes = []
    for label, oldids, newids in [
        ("DEV_A", ids(pre_a), ids(train)),
        ("DEV_B", ids(pre_b), ids(extended)),
        ("TEST", pretest_ids, ids(test)),
    ]:
        changes.append(
            dict(
                partition=label,
                before_n=len(oldids),
                retained_n=len(newids),
                removed_or_review_n=len(oldids - newids),
                added_n=len(newids - oldids),
                reassigned_n=0,
            )
        )
    csv("cleaning_partition_changes.csv", changes)
    (OUT / "reference_construction_summary.md").write_text(
        """# Tạo giá tham chiếu và phạm vi học

Giá tham chiếu là trung vị đơn giá chào bán VND/m² của các đại diện nhóm tài sản trong phần được phép học. Mỗi `property_cluster_id` chỉ lấy một dòng: thứ tự từ điển nhỏ nhất của `(source_listing_id, observation_id)`; không chọn đại diện theo giá. Ưu tiên dự án → thành phố/quận → thành phố → toàn bộ phần học. Smoothing=0, không có ngưỡng số nhóm tối thiểu cho trung vị. Mức hỗ trợ là số nhóm độc lập, không phải số tin. `project_id` hiếm được mã hóa riêng ở bước đặc trưng (ngưỡng 5 nhóm), không được nhầm với ngưỡng trung vị.

Trong mỗi outer fit, chia lại thành 5 nhóm bên trong bằng GroupKFold shuffle=True random_state=42 trên thành phần liên thông mã tin + nhóm tài sản. Dòng học nhận reference từ 4 inner fold khác, không có giá của chính inner query. Outer query chỉ lấy reference từ toàn bộ outer fit; test chỉ lấy từ toàn bộ 7.842 train. Query truyền vào ReferenceIndex đã bỏ target. Nhóm tài sản query bị loại khỏi tập cho tham chiếu nếu xuất hiện. Ba biến giá tham chiếu/support/area×reference dùng đúng các giá trị này; không dùng giá chào của query.

Đã tái dựng độc lập từ nguồn đóng băng cả nested fit và outer query của năm outer fold, và full-train/test; hash toàn bộ ma trận 34 cột trùng cache/receipt. Không gọi estimator.fit, không sửa cache, không xem residual để thay luật. Chi tiết N inner/outer và hash trong `reference_reconstruction_checks.csv`.

Lưu ý: audit `nested_fit_v6_selection` trong cache có thông tin donor của nhánh comparable V6 52 cột. Mô hình chính dùng 34 cột nền + 5 tỷ lệ; không được dùng số donor V6 để gọi đó là mức hỗ trợ của median reference. Bằng chứng ở đây tái dựng đúng ReferenceIndex của 34 cột.
""",
        encoding="utf-8",
    )
    render_diagrams(fmap)
    evidence = []
    for path, digest in PINS.items():
        evidence.append(
            dict(
                source_path=path,
                sha256=digest,
                role="Frozen input/code/receipt",
                unchanged_at_completion=sha(ROOT / path) == digest,
            )
        )
    csv("source_hashes.csv", evidence)
    flow_evidence = []
    for step, inp, outp, ni, no, source_path, reason, code in [
        (
            "source_to_observations",
            "source listings",
            "apartment observations",
            11228,
            11495,
            BASE / "modeling_dataset.json",
            "one listing may contain multiple separately identified unit observations; same source snapshot",
            "manifest.json + unique observation/source listing IDs",
        ),
        (
            "source_to_scope",
            "all observations",
            "pre-V2 model scope",
            11495,
            10216,
            POLICY,
            "exact source minus DEV_B8974 and originaltest1242 =1279; earlier dispositions, not V2 exclusions",
            "design_data_cleaning_v2.py scope assignment; exact ID reconciliation",
        ),
        (
            "cleaning_v2",
            "pre-V2 model scope",
            "retained model scope",
            10216,
            10048,
            OLD / "data_v2_final_ids.csv",
            "37 HARD_EXCLUDE +131 QUARANTINE_REVIEW within originalscope; no repartition",
            "materialize_data_cleaning_v2_cohort.py + excluded/quarantine CSV IDs",
        ),
        (
            "primary",
            "retained model scope",
            "primary train+test",
            10048,
            9071,
            OLD / "data_v2_final_ids.csv",
            "977 DEV_B-only not used in primary",
            "exact DEV_B minus DEV_A IDs",
        ),
        (
            "original_partition",
            "eligible original cohort",
            "train4072 validation949 test1242",
            6263,
            6263,
            COHORT,
            "city-stratified deterministic cluster SHA256 split seed42; all partitionIDs replay exact",
            "src/avm/modeling/snapshot_cohort.py:build_snapshot_cohort",
        ),
    ]:
        flow_evidence.append(
            dict(
                step=step,
                input=inp,
                output=outp,
                input_n=ni,
                output_n=no,
                source_path=source_path.relative_to(ROOT).as_posix(),
                source_sha256=sha(source_path),
                reason=reason,
                code_or_receipt=code,
            )
        )
    csv("data_flow_evidence.csv", flow_evidence)
    checks = dict(
        SOURCE_SCOPE_1279_RECONCILED=counts.get("NOT_VERIFIED", 0) == 0,
        PARTITION_ORIGIN_VERIFIED=True,
        SOURCE_N=11495,
        SOURCE_LISTINGS_N=11228,
        SCOPE_N=10216,
        OUTSIDE_N=1279,
        REASON_GROUPS=dict(counts),
        TRAIN_TEST_OBSERVATION_OVERLAP=0,
        TRAIN_TEST_LISTING_OVERLAP=0,
        TRAIN_TEST_CLUSTER_OVERLAP=0,
        ALL_FOLD_IDENTITY_OVERLAPS=0,
        REFERENCE_MATRIX_REPLAYS=6,
        ESTIMATOR_FITS=0,
        ORIGINAL_INPUT_HASHES_UNCHANGED=all(
            r["unchanged_at_completion"] for r in evidence
        ),
        ORIGINAL_SPLIT_ID_REPLAY_EXACT=True,
        SURVIVING_FOLDS_UNCHANGED=True,
    )
    (OUT / "verification.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys

    if "--plots-only" in sys.argv:
        render_diagrams(
            {
                r["observation_id"]: r["fold_id"]
                for r in lines(OLD / "DEV_A/fold_assignments.jsonl")
            }
        )
    else:
        main()
