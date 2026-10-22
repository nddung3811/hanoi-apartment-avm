# Data v2 — exclusion cờ quality và baseline T00 mới

**Review lịch sử tiếp theo:** bản review đã xác nhận replay/matrix/reference và xác định chính xác 2.191 held-out IDs trong audit từng bị parse toàn file. Review này được lưu tại `reports/repository_cleanup_20261022/historical_docs/docs/research/data_v2_root_resume_review_vi.md` trên máy. Kết quả và phạm vi hiện hành xem [CURRENT_STATUS](../CURRENT_STATUS.md).

**Trạng thái:** cohort DEV 8.035 dòng đã freeze; baseline T00 năm fold đã chạy và replay pass. Đây là OOF development trên cohort đã đổi, không phải fresh holdout hay kết quả FINAL.

## Cohort mới

Áp dụng đúng cờ đã tồn tại `city_robust_price_per_sqm_outlier_review_signal=true`; không đổi ngưỡng, không dùng residual/APE để chọn dòng. 40 dòng được chuyển sang artifact quality-review quarantine, source rows gốc không bị xóa hay sửa.

| Population | Trước | Chuyển quarantine | DEV sau freeze |
|---|---:|---:|---:|
| `old_overlap` | 4.072 | 3 | 4.069 |
| `new_clean` | 1.031 | 19 | 1.012 |
| `new_proxy` | 2.972 | 18 | 2.954 |
| **Tổng** | **8.075** | **40** | **8.035** |

Cohort mới có 7.752 `property_cluster_id`, 7.822 `source_listing_id`, 1.083 project ID khác nhau và 40 city khác nhau. Mọi DEV observation ID không flagged giữ nguyên raw row, `property_cluster_id`, `source_listing_id` và fold ID cũ. Không reshuffle folds. Historical validation/test membership không đổi.

## T00 baseline được fit lại

Dùng cùng corrected-T00 feature contract 34 logical inputs, reference construction, preprocessing, LightGBM estimator và metric protocol; chỉ cohort DEV thay đổi. Fit 5 lần theo cùng fold IDs; mỗi saved fold pipeline được replay chính xác. Mỗi fold dùng target của phần fit để học model/reference. Target query DEV được ghép vào prediction sau khi tạo OOF để tính metric; không được dùng để fit hoặc dựng reference cho fold đang dự đoán hàng đó.

| Nhóm | N | MAPE | MdAPE | P90 APE | P95 APE | MAE | RMSE | Bias có dấu | Within 20% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DEV tổng** | **8.035** | **11,431%** | **7,207%** | **25,242%** | **34,366%** | **782,0 triệu VND** | **3,892 tỷ VND** | **+0,830 pp** | **84,667%** |
| `old_overlap` | 4.069 | 10,631% | 6,689% | 23,517% | 32,676% | 799,0 triệu VND | 3,111 tỷ VND | −0,875 pp | 86,434% |
| `new_clean` | 1.012 | 16,574% | 11,637% | 32,675% | 41,234% | 1,257 tỷ VND | 5,338 tỷ VND | +7,451 pp | 74,209% |
| `new_proxy` | 2.954 | 10,770% | 6,656% | 24,240% | 32,177% | 595,9 triệu VND | 4,256 tỷ VND | +0,909 pp | 85,816% |

Bias là trung bình phần trăm có dấu `(prediction − target)/target`, đơn vị điểm phần trăm. P90/P95 dùng quantile tuyến tính theo protocol. Đây là **retrained revised-cohort baseline**; MAPE 11,65% trước đó của các dòng unflagged chỉ là phép chẩn đoán từ prediction cũ và không được dùng thay kết quả này. Chênh lệch với baseline 8.075 dòng không phải apples-to-apples model improvement vì population đã thay đổi.

## Kiểm tra leakage và replay

- Tất cả 8.035 survivor IDs xuất hiện đúng một lần trong cohort, fold map, OOF và scored OOF; mỗi ID giữ đúng fold ID ban đầu.
- Cả năm fold có 0 giao nhau fit/query theo `property_cluster_id` và `source_listing_id`; reference preflight cũng báo 0 donor overlap với query.
- 5/5 saved pipeline replay khớp prediction OOF; 5 estimator fits và 5 preprocessor fits.
- Không mở validation/test label source để fit hoặc chọn model; không thay heldout membership. Các kết quả trong bảng chỉ dùng target của revised DEV.
- Hai lần thử setup trước đều dừng ở `fit_count=0`: attempt 001 có receipt status không khớp runner; attempt 002 review bắt lỗi so sánh fold ID. Cả hai được giữ nguyên. Fit chỉ chạy ở baseline attempt 002 sau protocol v3, reviewer PASS và root gate PASS.

## Pins chính

- Parent cohort manifest: `5ade98877b4e98d673c338771e159a2a5cb6f6fa62a71d936ce15c26d2754086`
- Revised cohort manifest: `a26754e3c46bb6f0c2ff60826ca83890019851a92675e714e2899efd6a380910`
- Revised DEV rows: `14a7de02fb5432a4fb4ebd257cbf42bd51216cee66730773980912273465aaff`
- Preserved fold assignments: `3d970b658cf293491cd0da3dfef377ff39601d3f51e95e726899b63c3d274bfc`
- Excluded source rows quarantine: `770498f9abe8896e2c4fde7e20e8e71c241f3cf76bb7a1d3c037ec8927c9951e`
- Baseline protocol v3: `aab57dd0ad9eea10491fe8723264f8de494bdef30e840497692bf3fdbbd6dd83`
- Preflight: `8b05ce8cc926380eec03d154bf3a0dbf0d94afaae805a3c956bdbe1aabaa0361`
- Reviewer gate: `895364108c72b8b92e91cdc57df5f5daacbb3f23308831dcec017be91fffcede`; root gate: `7a51673ca1b8421e85132c5479c799f5e7542cdee15840409c1affb7c743a39e`
- Fit manifest: `bd7ab347028b9ac197accad4492290b76a66c871561ba4f023791721c14871b6`
- OOF predictions: `ac898aa2c8bd24cbbea02f4659b0655e266d51528a77ea4dedd5424fcda1be1e`; scored DEV OOF: `bf861a34edf931cf7650544c828962e5a5ea472f7d511120f5f4c4a75547bab5`
- Postfit replay review: `673bee259f40fa90156918901071f6fd0c9f7bcc97ba1a0a8495e4b44ab60674`

## Giới hạn phạm vi truy cập khi tra cờ

Runner fit/scoring T00 chỉ đọc cohort DEV đã sửa. Riêng bước tra cờ đã dùng `json.loads` trên toàn bộ `price_area_audit.json` gồm 11.495 dòng rồi mới chọn ID thuộc DEV. Không giữ lại, tổng hợp hay dùng cờ, target, prediction hoặc metric ngoài DEV; nhưng chưa đối chiếu chính xác ID trong audit với membership validation/test lịch sử. Vì vậy không thể khẳng định cách ly ở cấp file hoặc loại trừ khả năng nội dung gắn với held-out đã được giải mã thoáng qua trong bước tra cờ. Các target validation/test không được dùng để fit hay chọn mô hình. Trường `validation_test_targets_or_raw_text_accessed=false` trong reviewer áp dụng cho đường fit/scoring, không chứng minh file-level isolation của bước tra cờ. Bản đính chính append-only: [reviewer_access_scope_correction_v1.json](../../reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/review_attempt_001/reviewer_access_scope_correction_v1.json), SHA-256 `64a6518bbed429615900b5fdd6559b03b3759c16a974c60d8697d7bb6fb3ac98`.

## Artifact paths

- Frozen revised cohort: `reports/avm/data_v2/run_20261012/candidate_attempt_004/`
- 40 quarantined rows and ID ledger: `reports/avm/data_v2/run_20261012/quality_exclusion_attempt_001/`
- Fitted baseline, pipelines, scope states and OOF: `reports/avm/data_v2/run_20261012/baseline_quality_exclusion_attempt_002/candidate_attempt_001/`
- Versioned scripts: `scripts/build_data_v2_quality_exclusion_cohort.py`, `scripts/prepare_data_v2_quality_exclusion_protocol_v3.py`, `scripts/run_data_v2_quality_exclusion_baseline_v3.py`, `scripts/review_data_v2_quality_exclusion_v3.py`.

Không chạy full pytest suite trong lượt này; xác nhận dựa trên preflight, reviewer gate, 5-fold fit, saved-pipeline replay và ID/isolation assertions được pin ở trên.
