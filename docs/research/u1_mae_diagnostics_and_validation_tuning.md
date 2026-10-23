# Chẩn đoán MAE và tối ưu bằng validation

Phân tích ngày 30/11/2026 sử dụng các file dự báo U1 đã khóa. Split giữ 6.350 train, 1.361 validation và 1.360 test, manifest SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`.

## Vì sao MAE tăng

| Thống kê test | Test lịch sử | Test split mới trước tuning |
| --- | ---: | ---: |
| MAE tổng giá | 504,35 triệu VND | 723,64 triệu VND |
| Median sai số tuyệt đối | 222,28 triệu VND | 205,06 triệu VND |
| Giá chào lớn nhất | 57 tỷ VND | 180 tỷ VND |
| Tỷ trọng tổng sai số của 5 mẫu sai lớn nhất | 10,51% | 29,78% |
| Số mẫu giá trên 20 tỷ VND | 28 | 30 |
| Tỷ trọng tổng sai số nhóm giá trên 20 tỷ | 19,21% | 40,92% |

Phần đuôi sai số có ảnh hưởng lớn đến mean absolute error khi thành phần test thay đổi. Trên 198 observations cùng xuất hiện trong cả hai test, MAE đổi từ 430,58 xuống 422,58 triệu VND. Đây là bằng chứng mô tả về thay đổi thành phần test và tập fit, chưa tách riêng ảnh hưởng nhân quả của từng yếu tố.

Đóng góp của nhóm giá từ 20 tỷ VND vào MAE toàn tập tăng từ 96,90 lên 296,14 triệu VND, chênh 199,24 triệu. Phép phân rã số học này chiếm 90,86% mức tăng ròng MAE 219,29 triệu VND giữa hai test.

Nếu chỉ tính mô tả sau khi loại năm sai số lớn nhất, MAE test mới là 510,03 triệu VND. Các mẫu này vẫn nằm trong test và metric chính vẫn tính đủ 1.360 observations. Không dùng phép cắt phần đuôi này để chọn cấu hình hoặc sửa dữ liệu.

## Giao thức tối ưu

Giữ U1 gồm 39 trường logic, target log đơn giá, 320 cây và seed 42. Chốt trước tám cấu hình từ `min_samples_leaf` trong `[1, 2, 3, 5]` và `max_features` trong `[0.8, 1.0]`. Cấu hình gốc là leaf 3, max_features 0.8.

Chọn theo MAE tổng giá trên validation. MAPE và MdAPE được báo cáo kèm để thấy đánh đổi. Khóa cấu hình và bảng validation trước khi dựng feature test; sau đó fit lại trên train + validation và chấm test đúng một lần. Các chẩn đoán test ở trên không được chuyển cho agent chọn cấu hình.

Test cố định đã được đánh giá ở lần U1 trước. Lần tuning này giữ việc lựa chọn dựa trên validation và công bố một lần đánh giá sau lựa chọn trên cùng holdout lịch sử. Cần dữ liệu giai đoạn sau để đánh giá khả năng khái quát hóa ngoài cohort này.

## Lựa chọn đã khóa

| Min leaf | Max features | Validation MAE, triệu VND | MAPE | MdAPE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,8 | 508,304 | 9,50664% | 5,91926% |
| 1 | 1,0 | 512,229 | 9,52387% | 5,91243% |
| 2 | 0,8 | 496,023 | 9,20745% | 5,91372% |
| 2 | 1,0 | 503,415 | 9,27130% | 5,95195% |
| **3** | **0,8** | **486,744** | **9,18742%** | **5,93098%** |
| 3 | 1,0 | 489,685 | 9,23573% | 6,08455% |
| 5 | 0,8 | 488,377 | 9,31168% | 6,00836% |
| 5 | 1,0 | 491,038 | 9,39387% | 6,16439% |

Cấu hình gốc đạt MAE validation thấp nhất, nên được giữ làm lựa chọn. Lưới tám cấu hình này chưa tìm được mức giảm MAE validation. File lựa chọn được khóa trước bước test, SHA-256 `087e1b087c63b25949793a5fbe88de3d66e8ff3fd6540b1332caa70f4c660dc1`.

Sau refit, đánh giá test một lần cho kết quả MAE 723.641.563 VND, MAPE 9,627300% và MdAPE 6,245391%, khớp baseline U1 trên cùng split. Mô hình được lưu cùng kết quả. Lần thử cung cấp giao thức tuning có kiểm chứng và chẩn đoán nguyên nhân MAE, chưa đem lại mức giảm sai số.

Bộ regression về reference, U1, split và thứ tự lựa chọn đạt 24 test pass. Audit độc lập xác minh lựa chọn đúng argmin MAE validation trước khi file kết quả test tồn tại.

## Tái lập

Từ repo root, dùng dữ liệu và artifact nghiên cứu gốc tại `DATA_ROOT`, manifest đã khóa tại `SPLIT_MANIFEST` và một thư mục output mới:

```bash
python -m scripts.tune_u1_validation --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --output "$RUN_DIR"
python -m pytest tests/test_reference_features.py tests/test_unit_price_features.py tests/test_u1_frozen_split.py tests/test_u1_validation_tuning.py -q
```

Runner lưu protocol, bản sao manifest nguyên byte, bảng metric validation của từng cấu hình, lựa chọn đã khóa, mô hình sau refit và dự báo test. Artifact local nằm tại `work/avm-u1-validation-tuning/`. Mô hình joblib nhận matrix U1 đã dựng đủ feature tham chiếu; cần dùng cùng quy trình dựng feature khi dự báo. Các artifact có định danh observations và dữ liệu nguồn được giữ local.
