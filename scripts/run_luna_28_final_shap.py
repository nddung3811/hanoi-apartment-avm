"""Replay pinned TASK25 T00 and explain a fixed trainval sample without test labels."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from avm.modeling import luna_25_final_evaluation as t25
from avm.modeling import luna_21_recovered_f2 as t21

BASE = ROOT / "reports/avm/coordination_v115/luna_delivery"
HIST = BASE / "TASK25_final_validation_and_test/run_20261010T_task25_final_test_locked_t00_v2"
LOCK = BASE / "final_model_selection/run_20261010T_final_model_selection_lock_v1/model_selection_lock.json"
LOCK_SHA = "03046e06674e4177db70977f7f0d76af6b76b2ce52b31c8cb89e9a9dc225050b"
VI = dict(zip([
    "area_log", "bedrooms", "bathrooms", "project_cluster_count_log1p",
    "reference_ppsqm_log", "reference_support_clusters_log1p", "area_times_reference_price_log",
    "distance_primary_center_m", "distance_major_road_m", "distance_airport_m",
    "distance_coast_m", "distance_lake_m", "distance_river_m", "poi_density_1km",
    "poi_diversity_1km", "road_density_1km", "parks_1km", "schools_1km",
    "hospitals_2km", "malls_3km", "urban_rail_stations_2km", "cultural_pois_3km",
    "district_missing", "district", "city", "listing_floor", "listing_furniture",
    "listing_legal_status_claim", "listing_house_orientation", "listing_balcony_orientation",
    "area_basis", "project_id", "listing_building_tower", "reference_fallback_level",
], [
    "Diện tích (log)", "Số phòng ngủ", "Số phòng tắm", "Số cụm trong dự án (log)",
    "Đơn giá tham chiếu (log)", "Số cụm hỗ trợ tham chiếu (log)", "Diện tích × đơn giá tham chiếu (log)",
    "Khoảng cách đến trung tâm", "Khoảng cách đến đường lớn", "Khoảng cách đến sân bay",
    "Khoảng cách đến biển", "Khoảng cách đến hồ", "Khoảng cách đến sông", "Mật độ tiện ích trong 1 km",
    "Đa dạng tiện ích trong 1 km", "Mật độ đường trong 1 km", "Công viên trong 1 km", "Trường học trong 1 km",
    "Bệnh viện trong 2 km", "Trung tâm thương mại trong 3 km", "Ga đường sắt đô thị trong 2 km", "Điểm văn hóa trong 3 km",
    "Cờ thiếu quận/huyện", "Quận/huyện theo nguồn", "Thành phố", "Tầng căn hộ", "Nội thất",
    "Pháp lý theo tin", "Hướng cửa", "Hướng ban công", "Cơ sở diện tích", "Định danh dự án", "Tòa nhà/tháp", "Cấp giá tham chiếu",
], strict=True))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    Path(path).write_text(unicodedata.normalize("NFC", text) + "\n", encoding="utf-8")


def main():
    started = time.perf_counter()
    run_id = sys.argv[1] if len(sys.argv) == 2 else "run_20261010_final_t00_shap_v1"
    assert all(c.isalnum() or c in "_-" for c in run_id)
    out = BASE / "28_final_t00_shap" / run_id
    out.mkdir(parents=True, exist_ok=False)
    assert sha(HIST / "manifest.json") == "297102ab3e3651aa8e8900cfd536b7b8df712698928a108faf78981e6f089199"
    historical = read(HIST / "manifest.json")
    for name, digest in historical["output_hashes_excluding_manifest_and_handoff"].items():
        assert sha(HIST / name) == digest, name
    assert sha(ROOT / "src/avm/modeling/luna_25_final_evaluation.py") == historical["code_hashes"]["module"]
    gate = t25.validate_selection_lock(str(LOCK), LOCK_SHA)
    assert gate["ready"], gate
    code_paths = [Path(__file__), Path(t25.__file__), Path(t21.__file__)]
    from avm.modeling import luna_15_limited_tuning, reference_features, snapshot_features_v3
    code_paths += [Path(m.__file__) for m in (luna_15_limited_tuning, reference_features, snapshot_features_v3)]
    code_pins = {p.relative_to(ROOT).as_posix(): sha(p) for p in code_paths}
    snapshot = out / "code_snapshot"
    for p in code_paths:
        dest = snapshot / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    write(out / "execution_input_lock.json", {"selection_lock": {"path": LOCK.relative_to(ROOT).as_posix(), "sha256": LOCK_SHA}, "task25_manifest_sha256": sha(HIST / "manifest.json"), "code_pins": code_pins, "label_policy": "train_and_validation_only; no test labels", "sample_policy": "512 stable SHA256(seed42,clusterID) sorted cluster representatives from final training pool"})
    payload = read(LOCK)
    rows, source = t25._task24_model_rows(t25.TASK24_OBSERVATIONS, payload)
    train = [r for r in rows if r["partition"] == "train"]
    val = [r for r in rows if r["partition"] == "validation"]
    train_labels, train_pin = t25._load_label_pointer(t25.TASK24_LABEL_POINTER, [r["observation_id"] for r in train], "train", gate)
    val_labels, val_pin = t25._load_label_pointer(t25.TASK24_LABEL_POINTER, [r["observation_id"] for r in val], "validation", gate)
    train = t25._attach_fit_targets(train, train_labels)
    replay = t25._run_historical_locked_scope(gate, "validation", train, val, train_labels, val_labels)
    parity = t25._validation_replay_parity(payload, replay)
    assert parity["status"] == "PASS"
    write(out / "validation_replay_parity.json", parity)
    fit_rows = train + t25._attach_fit_targets(val, val_labels)
    matrix, refs, ref_meta = t21.build_matrix(fit_rows, fit_rows, training_features=True)
    pipeline, config = t25._historical_pipeline(gate["normalized_contract"])
    assert t25._historical_matrix_hash(matrix) == read(HIST / "matrix_contract.json")["matrix_hashes"]["fit_raw34"]
    pipeline.fit(matrix, np.log(luna_15_limited_tuning.target(fit_rows)))
    transformer = pipeline.named_steps["preprocess"]
    encoded = transformer.transform(matrix)
    names = list(transformer.get_feature_names_out())
    historical_matrix = read(HIST / "matrix_contract.json")
    actual_hashes = {"fit_raw34": t25._historical_matrix_hash(matrix), "fit_encoded": t25._historical_matrix_hash(encoded), "encoded_feature_names": hashlib.sha256(json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()}
    for key, digest in actual_hashes.items():
        assert digest == historical_matrix["matrix_hashes"][key], key
    assert encoded.shape == (5021, 493)
    logical = list(historical_matrix["matrix_order"])
    assert logical == list(gate["normalized_contract"]["feature_contract"]["logical_model_inputs"])
    # Derive every encoded-to-logical mapping from fitted transformers, not name prefix guesses.
    mapping = []
    categorical = transformer.named_transformers_["categorical"].named_steps["one_hot"]
    for name, fitted, cols in transformer.transformers_:
        if name == "remainder":
            continue
        if name == "categorical":
            for col, categories in zip(cols, categorical.categories_, strict=True):
                mapping.extend([int(col)] * len(categories))
        else:
            mapping.extend(int(c) for c in cols)
    assert len(mapping) == encoded.shape[1] and set(mapping) == set(range(34))
    representatives = {}
    for i, row in enumerate(fit_rows):
        cluster = row["property_cluster_id"]
        old = representatives.get(cluster)
        if old is None or row["observation_id"] < fit_rows[old]["observation_id"]:
            representatives[cluster] = i
    selected = sorted(representatives.values(), key=lambda i: hashlib.sha256(("42:" + fit_rows[i]["property_cluster_id"]).encode()).hexdigest())[:512]
    sample = encoded[selected]
    booster = pipeline.named_steps["model"].booster_
    contributions = np.asarray(booster.predict(sample, pred_contrib=True, num_threads=1))
    raw = np.asarray(booster.predict(sample, raw_score=True, num_threads=1))
    add_error = float(np.max(np.abs(contributions.sum(axis=1) - raw)))
    assert add_error < 1e-6, add_error
    grouped = np.zeros((len(selected), 34))
    for j, k in enumerate(mapping):
        grouped[:, k] += contributions[:, j]
    grouped_error = float(np.max(np.abs(grouped.sum(axis=1) + contributions[:, -1] - raw)))
    assert grouped_error < 1e-6
    importance = np.mean(np.abs(grouped), axis=0)
    order = np.argsort(-importance, kind="stable")
    booster.save_model(str(out / "replayed_final_model.txt"))
    np.savez_compressed(out / "shap_contributions.npz", encoded_shap=contributions[:, :-1], grouped_shap=grouped, base_value=contributions[:, -1], raw_score=raw, sample_encoded=sample)
    write(out / "sample_manifest.json", {"sample_scope": "final_trainval_fit_rows_inner_oof_reference; descriptive_in_sample_model_explanation", "sample_n": len(selected), "unique_clusters": len(selected), "seed": 42, "rows": [{"observation_id": fit_rows[i]["observation_id"], "property_cluster_id": fit_rows[i]["property_cluster_id"], "partition": fit_rows[i]["partition"]} for i in selected]})
    write(out / "encoded_to_logical_mapping.json", {"logical_order": logical, "encoded_names": names, "encoded_to_logical_index": mapping, "rule": "sum signed SHAP across OHE and missing-indicator columns belonging to each logical feature; then mean(abs(grouped SHAP))"})
    with (out / "logical_importance.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "feature", "label_vi", "mean_abs_grouped_shap_log_vnd"])
        for rank, k in enumerate(order, 1):
            writer.writerow([rank, logical[k], VI[logical[k]], float(importance[k])])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    figures = out / "figures"
    figures.mkdir()
    top = order[:12][::-1]
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.barh([VI[logical[k]] for k in top], importance[top], color="#5068BD")
    ax.set_xlabel("Trung bình trị tuyệt đối đóng góp SHAP (đơn vị log giá VND)")
    ax.set_title("Những đặc trưng ảnh hưởng nhiều đến dự đoán của mô hình", loc="left", fontsize=19, pad=18)
    fig.text(0.02, 0.02, "T00 LightGBM • 512 đại diện cụm từ tập học + kiểm định • SHAP gộp theo đặc trưng\nGiải thích mô hình đã học; không đo quan hệ nhân quả hoặc mức giảm sai số.", fontsize=11)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(figures / "shap_top12_logical_vi.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 8))
    rng = np.random.default_rng(42)
    for y, k in enumerate(top):
        ax.scatter(grouped[:, k], y + rng.uniform(-0.23, 0.23, len(selected)), s=12, alpha=0.5, color="#168E9D", rasterized=True)
    ax.set_yticks(range(len(top)), [VI[logical[k]] for k in top])
    ax.axvline(0, color="#8593A1", linewidth=0.8)
    ax.set_xlabel("Đóng góp SHAP: giảm ← dự đoán log giá → tăng")
    ax.set_title("Phân bố đóng góp theo từng bản ghi được giải thích", loc="left", fontsize=19, pad=18)
    fig.text(0.02, 0.02, "512 đại diện cụm • Chấm thể hiện đóng góp gộp; màu không biểu thị giá trị cao/thấp của biến\nCác đặc trưng có thể tương quan; thứ hạng phụ thuộc mẫu và mô hình.", fontsize=11)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(figures / "shap_grouped_distribution_vi.png", dpi=180)
    plt.close(fig)
    for path, digest in code_pins.items():
        assert sha(ROOT / path) == digest, f"code_drift:{path}"
    checks = {"pass": True, "validation_prediction_parity": parity["status"], "final_fit_matrix_hash_parity": actual_hashes, "encoded_columns": 493, "logical_features": 34, "sample_unique_clusters": 512, "max_encoded_additivity_error_log_vnd": add_error, "max_grouped_additivity_error_log_vnd": grouped_error, "test_targets_loaded": False, "new_test_predictions_created": False}
    write(out / "checks.json", checks)
    limitations = ["TASK25 did not serialize its fitted model; this is a deterministic locked replay with matching validation predictions, final fit matrix/config/feature order. No historical serialized-model byte parity is available.", "Sample is from the final training pool: this explains the fitted model, not held-out prediction accuracy.", "SHAP explains raw log-price output; values are not VND and must not be exponentiated feature by feature.", "Grouped SHAP uses signed sums before absolute means; ranking is not mean-absolute encoded SHAP summed across columns.", "Correlated reference/area/location features can share attribution. No causal or model-selection inference."]
    write(out / "limitations.json", limitations)
    summary = {"status": "complete_locked_replay_shap", "fit_count": 2, "fit_scope_final": 5021, "test_targets_loaded": False, "sample_n": 512, "output_units": "raw_log_price_vnd", "top_features": [{"feature": logical[k], "label_vi": VI[logical[k]], "mean_abs_grouped_shap": float(importance[k])} for k in order[:12]], "official_adoption": False}
    write(out / "summary.json", summary)
    write(out / "figure_index.json", {"figures": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in sorted(figures.glob("*.png"))], "sample_n": 512, "scope": "descriptive_trainval_finalfit"})
    write(out / "runtime.json", {"python": platform.python_version(), "lightgbm": __import__("lightgbm").__version__, "numpy": np.__version__, "seconds": time.perf_counter() - started, "command": f"python -B scripts/run_luna_28_final_shap.py {run_id}", "model_fit_count": 2, "shap_backend": "LightGBM native TreeSHAP pred_contrib=True"})
    write(out / "label_source_pins.json", {"train": train_pin, "validation": val_pin, "test_label_source_opened": False})
    output_hashes = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(out / "manifest.json", {"status": summary["status"], "input_lock_sha256": sha(out / "execution_input_lock.json"), "output_hashes": output_hashes, "checks": checks})
    write(out / "handoff.json", {"status": summary["status"], "manifest_path": (out / "manifest.json").relative_to(ROOT).as_posix(), "manifest_sha256": sha(out / "manifest.json"), "figure_index_path": (out / "figure_index.json").relative_to(ROOT).as_posix(), "figure_index_sha256": sha(out / "figure_index.json"), "units": "log giá VND", "sample_scope": "512 cluster representatives in final training pool", "official_adoption": False})
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
