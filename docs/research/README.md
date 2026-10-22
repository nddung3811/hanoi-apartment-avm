# Nghiên cứu nguồn và đối chiếu

Quy chuẩn cập nhật theo chủ đề xem [README gốc](../../README.md#quy-chuẩn-tạo-và-cập-nhật-tài-liệu). Trạng thái hiện hành ở [CURRENT_STATUS.md](../CURRENT_STATUS.md); thứ tự công việc ở [PLAN.md](../PLAN.md).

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
