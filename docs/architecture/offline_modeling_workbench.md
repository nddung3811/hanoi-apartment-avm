# Offline EDA và model workbench

**Loại:** hợp đồng workbench temporal để tái lập, cập nhật khi code tương ứng đổi. Baseline hiện hành xem [cohort snapshot](snapshot_modeling_cohort.md); công việc ở [PLAN.md](../PLAN.md), kết quả lịch sử ở [EDA](../research/avm_snapshot_eda.md#kết-quả-temporal-lịch-sử-trên-v114).

**Đối chứng snapshot A/B mới:** [snapshot_modeling_cohort.md](snapshot_modeling_cohort.md) mô tả gate, split theo `property_cluster_id` không dùng ngày và hai nhánh xử lý thuộc tính thiếu. Workbench temporal bên dưới vẫn được giữ để tái lập các kết quả chẩn đoán cũ; không dùng nó làm baseline chính thức cho v1.15 theo quyết định hiện tại.

`scripts/run_offline_avm_experiment.py` là workbench temporal đời trước, dùng để tái lập báo cáo lịch sử. Luồng cho baseline snapshot hiện tại là `scripts/build_avm_snapshot_cohort.py`, `scripts/run_avm_snapshot_ab.py` và `scripts/audit_avm_snapshot_eda.py`, được mô tả trong [hợp đồng cohort snapshot](snapshot_modeling_cohort.md). Luồng mới chia theo cụm căn, không dùng ngày làm feature hoặc tiêu chí chia.

## Hợp đồng input của workbench temporal cũ

Model registry: B0 global median/m², B1 district median/m², B2 Ridge, B3 HistGradientBoosting, B4 Random Forest, B5 XGBoost, B6 LightGBM, B7 CatBoost, B8 scikit-learn MLP (64/32), B9 PyTorch MLP (64/32). Learned models fit log asking price on the same four core features. B8/B9 are small diagnostic neural networks, not a production DL architecture. The default run requests all models; missing optional packages appear as `unavailable` in `model_status` and are not included in validation or model selection. An installed model that fails fitting causes the run to fail rather than being silently omitted.

Install only what is needed: `pip install -e ".[ml]"` for B0–B4/B8, `pip install -e ".[ml-boost]"` for tree boosting, `pip install -e ".[ml-dl]"` for PyTorch, or `pip install -e ".[ml-full]"` for all. Use `--models B0_global_median_unit_price B4_random_forest B9_pytorch_mlp` to select a subset. All adapters default to CPU; the PyTorch adapter runs a fixed 120-epoch full-batch training loop. Optional runtime environments must be verified after installation.

Đầu vào `.json` (list hoặc object có `records`) hoặc `.parquet`. Mỗi observation cần các cột:

`observation_id`, `source`, `source_listing_id`, `property_cluster_id`, `observed_at` (ISO timestamp có timezone), `avm_eligibility`, `target_quality`, `asking_price_vnd`, `area_m2`, `bedrooms`, `bathrooms`, `district`; `city` là cột tùy chọn. Dataset model phải thuộc một city. Chỉ các dòng có cả `avm_eligibility=clean` và `target_quality=clean`, cluster ID không rỗng, giá/diện tích dương và core features hợp lệ được train/evaluate. Các dòng không đủ điều kiện vẫn được đếm trong EDA. `target_quality` phải được quyết định bởi quality pipeline; runner không tự gán `clean` từ số giá.

CLI chỉ đọc những cột trên; title, description, price text, giá/m² của chính tin, URL, listing ID và cluster ID **không** là model features. V1 dùng `area_m2`, `bedrooms`, `bathrooms`, `district`. Các nhánh project/GEO/history sẽ thêm sau khi có gate riêng và timestamp `available_at` đáng tin.

```powershell
python scripts/run_offline_avm_experiment.py --input data/processed/<gated_dataset>.parquet --eda-only
python scripts/run_offline_avm_experiment.py --input data/processed/<gated_dataset>.parquet
```

Output local trong `reports/avm/`: EDA JSON, experiment JSON, split JSON. Mỗi báo cáo có SHA-256 của input; split lưu exact observation IDs và cutoff. Không ghi model artifact hay động tới crawler.

## Hợp đồng đánh giá của workbench temporal cũ

Rows được xếp theo `observed_at` UTC. 15% cuối là test, 15% trước đó là validation, phần đầu là train. Cùng `property_cluster_id` không được xuất hiện ở hai tập: row thuộc cluster của tập muộn hơn bị purge khỏi tập sớm hơn. Nếu timestamp không tạo được ba tập hoặc purge làm rỗng một tập, runner dừng với lỗi thay vì fallback sang random split.

B0 median giá/m² toàn train, B1 median theo district có global fallback; tất cả model học máy khả dụng đều fit **chỉ train** để chọn bằng validation MAE. Model thắng được fit lại trên train+validation và đánh giá test đúng một lần. Báo cáo test chỉ chứa metric của model đã chọn, tránh chọn lại model theo test. Đây vẫn là diagnostic asking-price benchmark, không phải định giá giao dịch.

`observed_at` phải phản ánh lúc dữ liệu thực sự khả dụng, không lấy ngày hiện tại để lấp thiếu. Khi chưa có lịch sử nhiều đợt crawl hoặc cluster ID đáng tin, `--eda-only` là chế độ phù hợp; không tuyên bố temporal test có ý nghĩa từ một snapshot ngắn.
