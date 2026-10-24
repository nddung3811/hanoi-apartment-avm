# Trạng thái hiện tại

Cập nhật: 30/11/2026. Vòng nghiên cứu AVM đã khép lại; repo giữ code, demo và bằng chứng để tái lập. Không có benchmark mới hoặc tác vụ huấn luyện dữ liệu thật đang được mở.

## Kết quả tham chiếu trên split cố định

[Báo cáo ExtraTrees/U1 split nhóm 70/15/15](research/u1_grouped_resplit_review.md) giữ cohort 9.071 observations, 39 feature logic và cấu hình U1 lịch sử. Manifest gồm **6.350 train, 1.361 validation và 1.360 test**, với listing/property không giao nhau giữa các tập.

| Metric test | ExtraTrees / U1 |
| --- | ---: |
| MAPE | 9,627300% |
| MdAPE | 6,245391% |
| MAE tổng giá | 723.641.563 VND |

Đây là đánh giá nội bộ trên cohort đã được sử dụng, chưa có temporal holdout độc lập đáng tin cậy cho toàn cohort. Mô hình ước lượng giá chào bán. Các số liệu lịch sử của slide ở phần dưới tiếp tục thuộc nghiên cứu gốc, không thay bằng kết quả split mới.

## Nghiên cứu bổ sung

[Mục lục nghiên cứu trên cùng split](research/README.md#fixed-split-model-studies) tập hợp tuning, mục tiêu học, donor profiles, audit nguồn, thử loại 27 mẫu train, chuyên gia giá cao và hedonic Ridge. Giữ đầy đủ kết quả validation/test, kể cả khi không cải thiện MAE. Các thử nghiệm này chưa thay pipeline tham chiếu; dữ liệu gốc và manifest không đổi.

Giới hạn nổi bật ở đuôi giá: train chỉ có 1 mẫu từ 80 tỷ, validation không có mẫu nào và test có 4 mẫu. Không xóa hoặc sửa các căn đó chỉ vì residual cao; xem evidence và giới hạn trong từng báo cáo.

## Bản bàn giao

- [Slide v13](../output/slides/NguyenDuyDung_AVM_mentor_review_v13.pptx) và [kịch bản v13](../output/slides/NguyenDuyDung_AVM_kich_ban_thuyet_trinh_v13.md).
- [Nguồn LaTeX](../report/README.md): nghiên cứu tổng giá trước nhánh đơn giá.
- [README](../README.md#quick-checks): demo mô phỏng và kiểm tra workflow không cần dữ liệu nguồn.
- [Trạng thái bảo trì](PLAN.md): đóng vòng benchmark, giữ đường tái lập và giới hạn kết quả.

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
