# Nghiên cứu nguồn và đối chiếu

Quy chuẩn cập nhật theo chủ đề xem [README gốc](../../README.md#documentation-conventions). Kết quả tham chiếu ở [CURRENT_STATUS.md](../CURRENT_STATUS.md); trạng thái bảo trì ở [PLAN.md](../PLAN.md). Vòng benchmark hiện đã đóng; các báo cáo dưới đây giữ bằng chứng của từng thử nghiệm.

## Fixed-split model studies

Các nghiên cứu này giữ cohort 9.071 observations và split nhóm 6.350 / 1.361 / 1.360. Chọn cấu hình bằng validation, ghi rõ việc test đã được dùng trong nghiên cứu nội bộ. Không gộp metric của các split thành một kết quả.

| Báo cáo | Câu hỏi | Kết quả chính |
| --- | --- | --- |
| [ExtraTrees/U1 trên split nhóm](u1_grouped_resplit_review.md) | Giữ pipeline lịch sử, đánh giá với manifest mới | Tham chiếu: test MAPE 9,63%, MdAPE 6,25%, MAE 723,64 triệu VND |
| [Chẩn đoán MAE và tuning](u1_mae_diagnostics_and_validation_tuning.md) | Phân rã đuôi giá, so tám cấu hình ExtraTrees | Cấu hình U1 gốc vẫn đứng đầu lưới validation |
| [Mục tiêu học và rà nguồn](u1_learning_objectives_and_source_review.md) | Đổi loss/target và hiệu chỉnh đầu ra | Test MAE 723,94 triệu; chưa giảm so tham chiếu |
| [Feature, residual và donor profiles](u1_structural_feature_review.md) | Native categories, tham chiếu, donor profiles và blends | Tổ hợp chọn trên validation có test MAE 746,34 triệu |
| [Audit nguồn từ 20 tỷ](u1_high_value_source_review.md) | Kiểm tra cặp giá–diện tích của 226 observations | 30 mẫu còn mơ hồ; chưa đủ bằng chứng sửa số |
| [Ablation bỏ 27 mẫu train](u1_train_exclusion_ablation.md) | Lọc tạm ambiguity, giữ dữ liệu gốc và holdout | Không cải thiện MAE; không áp dụng overlay |
| [Chuyên gia phân khúc cao cấp](u1_high_value_specialists.md) | Fit riêng nhóm từ 20 tỷ, routing không dùng query target | Test MAE 764,50 triệu; thiếu phủ ở vùng từ 80 tỷ |
| [Hedonic Ridge ngoại suy](u1_hedonic_extrapolation.md) | Log-linear, kiểm tra stress theo nhóm trong train | Validation MAE 479,03 triệu, test 766,09 triệu; chưa thay pipeline |

Các báo cáo giữ đầy đủ metric, protocol, provenance và giới hạn của kết luận. Không có candidate bổ sung nào được đẩy thành pipeline mặc định từ các kết quả trên.

## Báo cáo cập nhật theo chủ đề

| Tài liệu | Phạm vi |
| --- | --- |
| [EDA snapshot AVM](avm_snapshot_eda.md) | EDA, audit giá/diện tích, hàng đợi ngữ nghĩa/phạm vi/vị trí/GEO, provenance và A/B chẩn đoán; số liệu gắn với dataset/hash. |
| [Review parser hồ sơ dự án](batdongsan_project_parser_review.md) | Replay, DOM audit, coverage và review claim; ghi rõ phiên bản parser và corpus. |

Cập nhật hai file trên khi có lượt xử lý mới của cùng chủ đề. Giữ artifact và giới hạn của lượt trước khi chúng còn cần đối chiếu; không tạo Markdown theo ngày cho từng queue.

## Điều kiện truy cập nguồn

- [Batdongsan](source_access_batdongsan.md): policy mà acquisition tham chiếu.
- [Mogi](source_access_mogi.md): policy cho nhánh Mogi.

Hai file policy được cập nhật tại chỗ; các review cũ bên trong là bằng chứng lịch sử. Kết luận access trong báo cáo smoke không thay thế policy hiện hành.

## Bằng chứng lịch sử cần giữ

| Tài liệu | Lý do giữ |
| --- | --- |
| [Ngữ nghĩa tin rao 30/09/2026](batdongsan_listing_semantics_review_20260930.md) | Quy trình review, quyết định nguồn và cách tạo observation của corpus đó. |
| [Nguồn chuyển đổi chính thức Hà Nội](hanoi_official_conversion_attestation_20260924.md) | Nguồn, hash và giới hạn xác minh bảng chuyển đổi. |
| [Đánh giá địa chỉ Hà Nội](hanoi_administrative_address_assessment_20260923.md) | Khảo sát và thiết kế tại thời điểm đó; kế hoạch triển khai hiện hành xem PLAN. |
| [Crosswalk v0.1](hanoi_administrative_crosswalk_build_20260923.md) | Phạm vi nguồn và giới hạn bản thử, để đối chiếu việc thay thế. |
| [Crosswalk v0.2](hanoi_administrative_crosswalk_v0_2_report_20260923.md) | Sai lệch nguồn và các ca còn cách ly, không đồng nhất với bảng chuyển đổi chính thức. |
| [Khung hành chính toàn quốc](vietnam_administrative_temporal_framework_20260923.md) | Hợp đồng epoch/composition và coverage tại lúc kiểm chứng. |
| [Mogi category smoke 14/09/2026](mogi_category_smoke_20260914.md) | Raw/hash, coverage và card–detail comparison của hai snapshot; đã hợp nhất hợp đồng card parser từ phân tích tiền smoke. |

Ngày trong tên các file lịch sử chỉ xác định phạm vi bằng chứng, không biểu thị “bản mới nhất”. Không dùng các kế hoạch/cổng truy cập lịch sử trong đó để ghi đè kế hoạch hoặc policy hiện hành.
