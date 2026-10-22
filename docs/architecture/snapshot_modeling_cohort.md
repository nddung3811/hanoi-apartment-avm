# Hợp đồng cohort và runner snapshot A/B

**Loại:** hợp đồng kỹ thuật cập nhật tại chỗ. **Cập nhật:** 07/10/2026. Kết quả các lượt chạy nằm trong [EDA snapshot](../research/avm_snapshot_eda.md); phần code cần bổ sung nằm trong [PLAN.md](../PLAN.md).

## Cổng cohort mặc định

`scripts/build_avm_snapshot_cohort.py` gọi `src/avm/modeling/snapshot_cohort.py` để tạo manifest ID; không sửa dataset và không train model. Gate hiện có yêu cầu `avm_eligibility=clean`, `target_quality=clean`, tổng giá/diện tích hữu hạn và dương, `price_quality=valid`, không `price_outlier_reason`, observation thuộc `confirmed_unit`/`extracted_unit`, identity không `review_possible`/`review_pending`, và có cluster ID. Số phòng ngoài 0–10 bị giữ để review; cluster trải nhiều city bị loại. Mọi lý do loại được lưu theo ID.

`clean` chưa đủ để vào supervised train. Ca chưa giải quyết trong audit và nhãn cực trị cách ly phải bị giữ ngoài cohort; đối soát phần gate/overlay còn cần hoàn thiện trước release ở A6/B4 trong PLAN.

```powershell
python scripts/build_avm_snapshot_cohort.py `
  --input <dataset_dir>/modeling_dataset.json `
  --price-area-audit <audit_for_this_manifest.json> `
  --seed <predeclared_seed> `
  --output reports/avm/<version>_snapshot_cohort.json
```

Không truyền audit chỉ dùng cho chẩn đoán code; không coi trạng thái `pending_source_price_audit` là cohort đã được duyệt.

## Audit và quyết định thủ công

`--price-area-audit` kiểm tra hash manifest, toàn bộ observation ID/giá/diện tích/quality class/source path và hash HTML của các ca bị giữ. Đề xuất `manual_review` và `quarantine` đều ngoài split; `keep` chỉ không thêm loại trừ, không vượt gate khác. Manifest lưu hash audit và trạng thái pending manual review.

CLI còn nhận `--review-exclusions`, object `{ "observation_id": { "decision": "keep|quarantine|manual_review", "reason": "..." } }`; reason dạng string cũng được hỗ trợ. **Hai tùy chọn loại trừ nhau**. Cơ chế hiện hành dùng `--price-area-audit` cùng `--source-review-decisions` để hợp nhất quyết định hash-bound; kiểm tra manifest/dataset/audit/ID/giá/diện tích/HTML. Chỉ quyết định approved hợp lệ mới gỡ audit hold; partial decisions giữ nguyên các ca pending. `--review-exclusions` là giao diện legacy, không thay cơ chế hash-bound khi nghiệm thu.

## Split và missing

Split tính một lần trên tất cả dòng qua gate, theo cluster và city, khoảng 65/15/20% số cụm train/validation/test. Không dùng ngày hoặc target để gán partition. A là subset đủ district/bedrooms/bathrooms; B cho phép thiếu các trường đó, cả hai có city. Cùng ID luôn cùng partition; common validation/test dùng để so A/B, nhóm B missing báo riêng coverage/sai số.

Không có cluster hoặc listing trải nhiều partition. Các bước impute/encode/transform chỉ fit trên train tương ứng. B dùng median imputer và missing indicator cho bedrooms/bathrooms, district thiếu là `UNKNOWN`; không bù phòng từ căn điển hình dự án. Không nội suy target/diện tích căn. Feature allowlist ở [model_feature_contract.md](model_feature_contract.md).

## Runner core lịch sử và artifact

Dependency core là extra `ml` trong `pyproject.toml`; không cần cài thêm model chỉ để đọc report.

```powershell
python scripts/run_avm_snapshot_ab.py `
  --input <dataset_dir>/modeling_dataset.json `
  --cohort reports/avm/<version>_snapshot_cohort.json `
  --output reports/avm/<version>_snapshot_ab.json `
  --artifacts-dir reports/avm/<version>_train_val_test_artifacts
```

Runner kiểm tra input SHA-256, IDs và giao cluster. Models hiện có là median giá/m² city–district–bedroom với fallback, Ridge, ElasticNet và HistGradientBoosting. Core gồm log area, bedrooms, bathrooms, city, district; không ngày, project/GEO, giá/m² của chính tin, ID/URL hay văn bản giá.

Chọn model bằng MAE trên common validation; sau đó fit lại model thắng trên train+validation của nhánh và đánh giá common test. Prediction validation từ model chỉ fit train, prediction test từ model refit; artifact lưu observation IDs và manifest/hash. Thư mục artifact phải trống.

Ngưỡng phân khúc giá/diện tích cao và project ít mẫu lấy từ train A, áp cùng cho A/B. Runner có bootstrap ghép cặp theo cluster cho MAE B−A. Runner hiện chọn best model riêng từng nhánh; để đo riêng missing phải bổ sung so cùng model/cấu hình, và so model–median nếu muốn kết luận cải thiện. Các yêu cầu này đã được thực thi ở protocol v3 riêng bên dưới; không đổi kết quả runner lịch sử.

## EDA và giới hạn test

`scripts/audit_avm_snapshot_eda.py --input <dataset> --cohort <cohort> --output <eda.json>` kiểm tra hash và xuất distributions, missing, city/district/project và drift từng partition. Script hiện có thể đọc target test; quy trình chính thức phải defer phần đó đến sau model lock hoặc bổ sung chế độ covariate-only trước khi dùng, không giả định code đã bảo vệ test.

Test candidate đã được xem khi phát triển. Ghi seed/split trước metric giúp tái lập nhưng đổi seed không tạo test độc lập trên corpus đã xem. Baseline snapshot có phiên bản chỉ là tham chiếu trong cùng giai đoạn; kiểm chứng độc lập cần holdout bảo vệ hoặc dữ liệu mới đối soát cùng-căn. Temporal là thí nghiệm riêng khi có nhiều đợt và trusted time. Tiêu chí nghiệm thu ở C1–C4 trong PLAN.

## Core policy v4 và protocol v3 hiện hành

Cohort/view được nghiệm thu tại `reports/avm/coordination_v115/agent4/run_20261006_leader_core_policy_v4/`; hashes/counts chính xác tại [CURRENT_STATUS.md](../CURRENT_STATUS.md). Không chọn run theo mtime hoặc dùng run v2/v3.

- CLI có `--core-only-policy`, `--source-review-decisions` và output modeling view/manifest riêng. 829 exception có bằng chứng chỉ bypass coordinate_not_valid; không nâng quality source, sửa target hoặc gỡ hold khác.
- Population B 6.263, A 5.186; train B/A 4.072/3.380, validation 949/767, test 1.242/1.039. IDs/split giữ nguyên; cluster/listing/observation không giao partition. District là tên đường bị withholding giữ missing.
- 343 quyết định approved, 790 proposed; pending không vào split. Repair giá/crosswalk chưa duyệt không áp vào candidate/cohort.
- Runner `scripts/run_avm_snapshot_protocol_v3.py` chọn cấu hình chung A/B theo mean MAPE trên common validation; tie-break mean MAE rồi registry order. Winner refit train+validation; test là diagnostic sau evaluation, không dùng chọn phương pháp.
- Reference support tính riêng train A/B và refit train+validation bằng unique cluster; unseen train A không tự là unseen train B. Thresholds lấy từ train, không lấy test.
- EDA core run_20261006T085744Z dùng train-target và allowlist covariates validation/test. Script EDA legacy nêu trên chưa mặc nhiên an toàn trước lock.

B5 release/parser gates độc lập với việc nghiệm thu cohort diagnostic; cohort này không phải thông báo v1.15 chính thức.
