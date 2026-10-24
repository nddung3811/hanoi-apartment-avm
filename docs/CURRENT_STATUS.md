# Trạng thái hiện tại

Cập nhật: 30/11/2026. Đây là mục lục kết quả hiện hành, không thay thế manifest gốc của từng nghiên cứu.

## Đánh giá lại U1 trên split cố định

[Báo cáo ExtraTrees/U1 split nhóm 70/15/15](research/u1_grouped_resplit_review.md) giữ cohort 9.071 observations, feature và cấu hình U1 lịch sử. Split mới gồm 6.350 train, 1.361 validation và 1.360 test. Test đạt MAPE 9,627300%, MdAPE 6,245391%, MAE 723.641.563 VND. Đây là đánh giá nội bộ trên cohort đã sử dụng, với nhóm listing/property không giao nhau; chưa có temporal holdout đáng tin cậy cho toàn cohort. Các số liệu slide dưới đây tiếp tục mô tả nghiên cứu lịch sử của chúng.

[Phân tích MAE và tuning validation](research/u1_mae_diagnostics_and_validation_tuning.md) dùng tám cấu hình ExtraTrees cố định, chọn bằng MAE validation và giữ nguyên manifest. Cấu hình gốc leaf 3, max_features 0.8 vẫn đứng đầu; lưới thử chưa giảm MAE validation.

[Thử mục tiêu học và rà nguồn](research/u1_learning_objectives_and_source_review.md) giữ cùng split, thử bốn candidate trên validation rồi chọn hệ số đầu ra từ validation. Test sau hiệu chỉnh đạt MAE 723.938.662 VND, MAPE 9,599079%, MdAPE 6,093111%; chưa giảm MAE test. Audit mười mẫu train cực trị có chín mẫu khớp evidence và một trường hợp proxy nhiều căn cần kiểm tra tiếp; chưa áp dụng thay đổi nhãn.

[Review cấu trúc feature và phân khúc](research/u1_structural_feature_review.md) so tám candidate cấu trúc và 21 tổ hợp theo MAE validation. Lựa chọn 75% U1 + 25% CatBoost tổng giá giảm MAE validation từ 486,744 xuống 484,354 triệu VND, nhưng test tăng lên 746,338 triệu VND. MdAPE test 5,899905%; phân khúc từ 20 tỷ trở lên là nơi MAE tổ hợp xấu hơn rõ nhất. Chưa có bằng chứng cải thiện MAE ngoài validation.

## Bản bàn giao

[Audit nguồn nhóm từ 20 tỷ](research/u1_high_value_source_review.md) đã đối chiếu 226 observations, trong đó 58 mẫu cần review thêm và 30 mẫu vẫn mơ hồ. Không sửa nhãn, diện tích hoặc loại mẫu khi chưa có giá trị thay thế được xác minh. Giữ nguyên manifest; replay xác nhận các metric cũ, chưa có cải thiện MAE.

[Ablation bỏ tạm 27 mẫu train](research/u1_train_exclusion_ablation.md) giữ nguyên validation/test và train lại U1 cùng tổ hợp 75% U1 + 25% CatBoost. MAE validation U1 tăng từ 486,744 lên 500,523 triệu VND; tổ hợp tăng từ 484,354 lên 496,381 triệu VND. MAE test U1 gần như không đổi, 723,642 lên 723,779 triệu; tổ hợp tăng từ 746,338 lên 748,130 triệu. Lựa chọn đã khóa là tổ hợp dùng train đầy đủ; không áp dụng overlay vào dữ liệu hoặc pipeline mặc định.

[Chuyên gia cho nhóm từ 20 tỷ](research/u1_high_value_specialists.md) so tám candidate với routing không đọc giá thật của query. Validation chọn CatBoost chuyên gia trộn 50% khi dự báo nền từ 20 tỷ, MAE giảm từ 484,354 xuống 483,814 triệu. Test MAE tăng từ 746,338 lên 764,497 triệu; nhóm 20–80 tỷ cải thiện nhưng từ 80 tỷ xấu hơn. Train/validation/test chỉ có 1/0/4 mẫu từ 80 tỷ, giữ nguyên split và pipeline mặc định.

[Hedonic Ridge ngoại suy](research/u1_hedonic_extrapolation.md) thử tám candidate không dùng giá tham chiếu trong expert, kèm stress giữ riêng nhóm từ 40 tỷ ngay trong train. Validation chọn train từ 10 tỷ, alpha 10, strength 0.5; MAE 479,030 triệu. Test MAE 766,093 triệu so nền 746,338 triệu, chưa cải thiện. Nhóm từ 80 tỷ giảm lỗi so chuyên gia cây trước nhưng vẫn kém nền; giữ nguyên dữ liệu, split và pipeline mặc định.

- [Slide v13](../output/slides/NguyenDuyDung_AVM_mentor_review_v13.pptx): bản hiện hành, giữ nguyên cả các sửa trực tiếp của người dùng.
- [Kịch bản v13](../output/slides/NguyenDuyDung_AVM_kich_ban_thuyet_trinh_v13.md).
- [Nguồn LaTeX](../report/README.md): nghiên cứu tổng giá trước nhánh đơn giá. Không thay số liệu báo cáo bằng số liệu slide khi chưa biên tập lại nghiên cứu tương ứng.

## Nghiên cứu dùng cho slide

Nguồn: `reports/avm/ppsqm_feature_study/closeout_for_slides_20261019/SLIDE_DATA_PACK/SLIDE_FACTS.json` và các manifest tại cùng thư mục. Nghiên cứu gốc: `reports/avm/ppsqm_feature_study/run_20261019_001/`.

| Nội dung | Giá trị |
|---|---:|
| Mô hình | ExtraTrees / U1 |
| Biến dự đoán | ln(giá chào VND / diện tích m²) |
| Huấn luyện | 7.842 bản ghi |
| Phần khám phá | 1.553 bản ghi |
| Phần tính điểm chọn cấu hình | 6.289 bản ghi |
| Dự báo OOF đủ năm phần | 7.842 bản ghi |
| Test | 1.229 bản ghi |
| MAPE chọn cấu hình | 9,640435% |
| MAPE OOF đủ năm phần | 9,637646% |
| MAPE test | 8,742734% |
| MdAPE test | 5,936395% |
| MAE test | 504.351.346 VND |

Đầu vào có 39 trường logic, 36 trường thay đổi và 669 cột sau mã hóa khi fit toàn phần huấn luyện. Dự báo tổng giá bằng đơn giá dự đoán nhân diện tích quan sát.

Train/test không giao listing hoặc property cluster theo bằng chứng bàn giao. Dự báo tham chiếu dùng dữ liệu huấn luyện tương ứng. Phần test đã được sử dụng trong lịch sử; chưa đánh giá trên một holdout mới hoặc dữ liệu giai đoạn sau. SHAP trong slide dùng 800 bản ghi OOF trên thang ln(VND/m²), không phải đóng góp trực tiếp bằng VND hay quan hệ nhân quả.

## Dữ liệu và phạm vi

11.228 tin tạo 11.495 bản ghi. Phạm vi mô hình/đánh giá trước làm sạch có 10.216 bản ghi; sau loại 37 trường hợp có bằng chứng và tách 131 trường hợp cần kiểm tra còn 10.048. Phạm vi chính gồm 7.842 train + 1.229 test = 9.071; 977 bản ghi bổ sung thuộc phạm vi nghiên cứu riêng. Không coi toàn bộ phần bổ sung hoặc phần cần kiểm tra là dữ liệu sai.

Phần 1.279 bản ghi ngoài phạm vi được đối soát trong `source_to_model_scope_1279.csv` của gói bàn giao, không được tự gọi là trùng lặp hoặc toàn bộ thiếu giá. Xem thêm `data_flow_counts.csv`, `data_flow_evidence.csv` và `partition_origin.md`.

## Kiểm tra và tái lập

Các đầu mối cần dùng tại máy:

- `reports/avm/ppsqm_feature_study/closeout_for_slides_20261019/SLIDE_DATA_PACK/README.md`.
- `PACK_HASHES.csv`, `PACK_VERIFICATION.json`, `lineage/` trong cùng gói.
- `reports/avm/apartment_pipeline_update/run_20261019_002/`: tiền xử lý và nghiên cứu tổng giá trước đó; không dùng run 001 thay run 002.
- Các entry point: `scripts/run_ppsqm_feature_models.py`, `scripts/closeout_ppsqm_pack.py`, `scripts/closeout_ppsqm_lineage.py` và mã được ghim trong manifest gốc. Kiểm tra CLI/manifest trước khi tái chạy.

Dữ liệu, dự báo, SHAP matrix và mô hình vẫn giữ tại máy trong `data/` và `reports/`; Git chỉ chứa code, tài liệu và các bản giao đã chọn. Những kết quả kiểm thử ghi trong gói là kết quả của lần chạy gốc, không phải kiểm thử lại trong đợt dọn repository.

## Dọn repository

Xem [inventory](../repo_cleanup_inventory.md). Slide cũ, gói nộp trùng và file dựng tạm đã được dọn theo danh sách. Lịch sử trạng thái/kế hoạch trước đây được giữ tại `reports/repository_cleanup_20261022/historical_docs/` để không mất bằng chứng; chúng không còn là kế hoạch đang thực hiện.

Đợt dọn 22/10 đã kết thúc. Lần đánh giá U1 ngày 30/11 được ghi riêng trong báo cáo trên, giữ các artifact nghiên cứu lịch sử để đối chiếu.
