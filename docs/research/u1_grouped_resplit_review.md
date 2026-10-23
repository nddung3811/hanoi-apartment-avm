# ExtraTrees/U1 trên split nhóm cố định mới

Thực hiện ngày 30/11/2026. Lần chạy giữ pipeline, cấu hình và cohort của nghiên cứu U1, thay phân hoạch đánh giá bằng split nhóm định danh 70/15/15 với seed 42. Kết quả được lưu trước khi biên tập báo cáo này.

## Pipeline và dữ liệu

Cohort gồm 7.842 observations train cũ và 1.229 test cũ, tổng 9.071 observations. Giữ 34 trường nền và 5 trường cấu trúc phòng, target ln(VND/m²), dự báo tổng giá bằng đơn giá dự báo nhân diện tích. Các thuộc tính đã chuẩn hóa được lấy từ artifact gốc để giữ nguyên quy tắc khôi phục nguồn.

ExtraTrees dùng 320 cây, `min_samples_leaf=3`, `max_features=0.8`, `criterion=squared_error`, `n_jobs=1`, `random_state=42`. Giữ 39 trường logic. Số cột mã hóa phụ thuộc các category xuất hiện trong phần fit; 669 là số của bản full-fit lịch sử.

Giá tham chiếu được dựng lại bằng nested train-only donors. Query validation chỉ dùng donors của train. Sau đánh giá validation, mô hình cố định được fit lại trên train + validation, rồi chấm test một lần. Không tuning sau khi xem test và không dùng lại matrix tham chiếu từ partition cũ.

## Phân hoạch

Các observations nối qua cùng listing hoặc property cluster tạo thành một nhóm liên thông. Toàn bộ nhóm được gán vào một partition. Manifest được ghi trước khi tạo matrix và fit mô hình.

| Partition | Số observations |
| --- | ---: |
| Train | 6.350 |
| Validation | 1.361 |
| Test | 1.360 |

Không thể xây temporal split có bằng chứng thời gian đầy đủ cho toàn cohort. Đối soát với nguồn v1.14 khớp 9.070 ID, trong đó 477 timestamp là thời gian file tạm dùng. Vì vậy lần chạy dùng grouped split, không đánh giá khả năng dự báo giai đoạn thị trường tương lai.

Audit độc lập kiểm tra manifest bao phủ đủ 9.071 observations. Cả ba cặp partition đều có 0 observation ID, 0 listing ID và 0 property cluster giao nhau. File dự báo có đúng 1.360 test ID. Có 198 observations trong test mới từng thuộc test lịch sử.

## Kết quả và đối chiếu

| Phạm vi | MAPE | MdAPE | MAE tổng giá |
| --- | ---: | ---: | ---: |
| Test lịch sử U1, 1.229 observations | 8,742734% | 5,936395% | 504.351.346 VND |
| Validation mới, 1.361 observations | 9,187421% | 5,930983% | 486.743.910 VND |
| Test mới, 1.360 observations | 9,627300% | 6,245391% | 723.641.563 VND |

Test mới tăng 0,884566 điểm phần trăm MAPE, 0,308995 điểm phần trăm MdAPE và 219.290.217 VND MAE so với test lịch sử. Cả cohort và pipeline được giữ, nhưng mẫu test và tập fit thay đổi. Chênh lệch này mô tả độ nhạy theo phân hoạch; chưa xác lập một mức cải thiện hoặc suy giảm có ý nghĩa thống kê trên cùng mẫu test.

MAPE, MdAPE và MAE đã được tính lại độc lập trực tiếp từ file dự báo test, khớp metric runner trong sai số số học.

Cohort đã tham gia các nghiên cứu trước, nên split mới vẫn là đánh giá nội bộ trên dữ liệu đã có. Các metric 12,09% MdAPE và 2,118 tỷ VND MAE của baseline bốn feature được ghi riêng trong [báo cáo current-crawl](current_crawl_temporal_review.md).

## Tái lập và kiểm tra

Từ repo root, với bộ artifact nghiên cứu gốc đặt tại `DATA_ROOT`, dùng một thư mục kết quả chưa tồn tại:

```bash
python -m scripts.run_u1_frozen_split --data-root "$DATA_ROOT" --output "$RUN_DIR" --split-mode grouped
python -m pytest tests/test_reference_features.py tests/test_unit_price_features.py tests/test_u1_frozen_split.py -q
```

Runner lưu manifest cùng checksum nguồn, dự báo validation/test và metric. Artifact local của lần chạy nằm tại `work/avm-u1-resplit-review/` của workspace review. Manifest có SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`. Bản runner đã thực thi được giữ cùng artifact với SHA-256 `92fc4b0014d29786960ad3a801c7a72ea7c04b12a875337c79926d5000e2f47a`.

Sau lần fit đã bổ sung guard từ chối bản sao nhãn mâu thuẫn hoặc thiếu nhãn. Nhãn hiện tại đã được audit khớp trước đó. Bộ 20 regression test về reference, U1 và split mới pass. Dữ liệu listing và dự báo từng observation được giữ local.
