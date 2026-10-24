# Hedonic log đơn giá cho vùng giá cao

Thử nghiệm ngày 30/11/2026, tiếp nối [chuyên gia giá cao bằng cây](u1_high_value_specialists.md). **Ridge được chọn trên validation đạt MAE test 766,093 triệu VND, chưa giảm so với nền tổ hợp 746,338 triệu hoặc U1 gốc 723,642 triệu.** Dạng hàm có thể ngoại suy theo diện tích nhưng chưa học được mức giá cực cao đủ tốt. Dữ liệu, split và pipeline mặc định giữ nguyên.

## Thiết kế đã khóa

Dự báo đơn giá bằng `exp(Ridge(features))`, tổng giá bằng đơn giá × diện tích quan sát. Feature gồm log diện tích, phòng, khoảng cách, POI, city/district/project, nội thất, pháp lý và cơ sở diện tích. Khoảng cách/count được chuyển log1p, numeric điền median và chuẩn hóa, category one-hot với unknown-ignore và nhóm ít nhất 3 mẫu. Tất cả thống kê tiền xử lý chỉ fit trên tập được phép.

**Không dùng** `reference_ppsqm_log`, `area_times_reference_price_log`, support giá tham chiếu hoặc các tích có giá trong expert hedonic. Vì vậy kiểm tra nội bộ không mang nhãn của nhóm giữ lại qua donor/reference. Có test thay các cột giá tham chiếu tùy ý mà dự báo hedonic không đổi. API query không nhận giá thật.

Bốn expert cố định gồm train từ 10 hoặc 20 tỷ, Ridge alpha 1 hoặc 10. Solver `lsqr`, tolerance `1e-8`, tối đa 5.000 iterations; target là log(VND/m²). Mỗi expert thử strength 0.5 và 1.0, tổng tám candidate. Không mở thêm lưới sau khi xem validation/test.

Routing giữ nguyên lựa chọn có thể triển khai của vòng trước: chỉ kích hoạt khi **dự báo nền tổ hợp từ 20 tỷ**, không dùng giá chào thật của query. Dự báo kết hợp là `(1 - strength) × nền + strength × expert` tại các query được kích hoạt; query còn lại giữ nền. Nền tổ hợp vẫn là 75% U1 + 25% CatBoost tổng giá.

Chọn theo **MAE validation toàn phần**, cùng ba đối chứng U1, nền tổ hợp và chuyên gia cây ở vòng trước. Kiểm tra stress trong train chỉ để chẩn đoán, không thay tiêu chí chọn. Ghi protocol trước khi train, selection trước test và marker chống chạy test lại. Test chỉ chấm lựa chọn toàn phần, candidate mới tốt nhất theo validation và các đối chứng.

Giữ nguyên 6.350 train, 1.361 validation, 1.360 test; không lọc 27 mẫu nguồn mơ hồ. Expert từ 10 tỷ có 638 mẫu train và 780 mẫu sau refit train + validation; expert từ 20 tỷ có 174 và 196 mẫu. Fit cuối toàn phần vẫn gồm 7.711 observations. Cache được đối chiếu nguồn, manifest, code tạo cache, ID/nhãn/diện tích và dự báo của model nền đã lưu.

## Kiểm tra nội bộ train theo nhóm

Giữ riêng toàn bộ connected component listing/property có ít nhất một mẫu từ 40 tỷ trong train. Kết quả có 6.302 fit và 48 query giữ lại; trong query có 36 mẫu từ 40 tỷ được chấm. Các bản đăng lại liên quan cũng bị giữ lại, không chỉ dòng có giá cao. Listing/property overlap bằng 0.

Đây là kiểm tra khó về ngoại suy: fit không còn nhóm chứa giá từ 40 tỷ, rồi dùng expert **độc lập**, không trộn dự báo nền đã từng thấy cả train. Chỉ dùng feature không chứa giá. Kết quả dưới đây được ghi trước validation và không dùng để chọn alpha.

| Ngưỡng train expert | Alpha | MAE stress, tỷ VND | MAPE stress |
| --- | ---: | ---: | ---: |
| 10 tỷ | 1 | 21,691 | 34,1107% |
| 10 tỷ | 10 | 25,906 | 41,2836% |
| 20 tỷ | 1 | 24,433 | 37,2000% |
| 20 tỷ | 10 | 24,969 | 38,2765% |

Kết quả cảnh báo underprediction ở vùng cao bị giữ lại. Candidate cuối cùng không đứng đầu stress; nó được chọn đúng theo validation như protocol. Stress không phải holdout mới hoặc một metric có thể so trực tiếp với validation thông thường do phân bố query được chủ đích đẩy lên cao.

## Validation

| Expert | Alpha | Strength | MAE, triệu VND |
| --- | ---: | ---: | ---: |
| U1 gốc, đối chứng | — | — | 486,744 |
| Nền tổ hợp, đối chứng | — | — | 484,354 |
| Chuyên gia cây trước, đối chứng | — | — | 483,814 |
| Ridge train từ 10 tỷ | 1 | 0.5 | 480,382 |
| Ridge train từ 10 tỷ | 1 | 1.0 | 484,800 |
| Ridge train từ 10 tỷ | 10 | 0.5 | **479,030** |
| Ridge train từ 10 tỷ | 10 | 1.0 | 485,561 |
| Ridge train từ 20 tỷ | 1 | 0.5 | 502,267 |
| Ridge train từ 20 tỷ | 1 | 1.0 | 529,374 |
| Ridge train từ 20 tỷ | 10 | 0.5 | 497,172 |
| Ridge train từ 20 tỷ | 10 | 1.0 | 525,549 |

Chọn `ridge_min10_alpha10_mix0.5`. MAE validation giảm 5,323 triệu, khoảng 1,10% so nền tổ hợp. MAPE 9,1244%, MdAPE 5,8200%. Nhóm validation từ 20 tỷ giảm MAE từ 4,796 xuống 4,683 tỷ; nhóm 10–20 tỷ giảm từ 1,363 xuống 1,323 tỷ. Lựa chọn được khóa bằng SHA-256 `e18dd919d32f00036900acc8dcabfd2fe21ec4b519e000530f1fded5cb8eb0e7` trước test.

## Test sau khi khóa lựa chọn

| Mô hình | MAE, triệu VND | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| U1 gốc | 723,642 | 9,6273% | 6,2454% |
| Nền tổ hợp | 746,338 | 9,5796% | 5,8999% |
| Chuyên gia cây trước | 764,497 | 9,5920% | 5,8954% |
| Ridge đã chọn | 766,093 | 9,6108% | 5,8954% |

MAE Ridge tăng 19,755 triệu so nền tổ hợp và tăng 1,596 triệu so chuyên gia cây trước. Không đổi alpha, strength hoặc gate từ kết quả này.

| Giá thật test | N | MAE nền tổ hợp, triệu VND | MAE Ridge, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 tỷ | 243 | 150,738 | 150,738 |
| 2–5 tỷ | 668 | 255,036 | 255,036 |
| 5–10 tỷ | 310 | 684,576 | 684,576 |
| 10–20 tỷ | 109 | 1.497,639 | 1.529,255 |
| Từ 20 tỷ | 30 | 14.418,841 | 15.199,526 |

Phân rã sâu hơn sau test, chỉ để giải thích

| Khoảng giá thật | N test | MAE nền / chuyên gia cây / Ridge, tỷ VND |
| --- | ---: | ---: |
| 20–40 tỷ | 21 | 4,507 / 4,157 / 4,270 |
| 40–80 tỷ | 5 | 7,936 / 6,873 / 11,273 |
| Từ 80 tỷ | 4 | 74,562 / 82,236 / 77,485 |

Ridge giảm lỗi ở nhóm từ 80 tỷ so với chuyên gia cây trước, nhưng vẫn kém nền tổ hợp và làm nhóm 40–80 tỷ xấu hơn. Mẫu 180 tỷ được dự báo 85,60 tỷ so nền 85,35 tỷ, cải thiện rất ít; mẫu 170 tỷ bị kéo từ 84,11 xuống 76,92 tỷ. Không sửa giá, loại mẫu hoặc chọn lại mô hình từ những trường hợp này.

## Dạng hàm ngoại suy và giới hạn dữ liệu

Với các covariate khác giữ nguyên, hệ số log diện tích tương ứng elasticity tổng giá khoảng 0,917 lúc chọn validation và 0,880 sau refit. Đây là hệ số liên hệ có điều kiện của mô hình, không phải quan hệ nhân quả hoặc quy luật thị trường. Nó cho phép ngoại suy nhưng không tự tạo mức premium đủ lớn cho các căn cực cao. Không áp thêm hệ số nâng giá bằng tay theo test.

Split vẫn chỉ có 1 mẫu train từ 80 tỷ, không có mẫu validation nào và 4 mẫu test. Đổi từ cây sang log-linear không bù được khoảng thiếu phủ đó trong thử nghiệm này. Cảnh báo underprediction ở stress train cũng không biến mất khi validation MAE tốt hơn. Chưa có bằng chứng đạt mục tiêu giảm MAE trên holdout hiện có bằng hướng này.

## Tái lập và kiểm tra

Module `src/avm/modeling/extrapolating_u1.py`, runner `scripts/run_u1_extrapolation_review.py`, test `tests/test_extrapolating_u1.py`.

```powershell
python -m scripts.run_u1_extrapolation_review validate `
  --data-root $DataRoot --split-manifest $Manifest `
  --validation-cache $ValidationMatrices --test-cache $TestMatrices `
  --baseline-run $BaselineRun --blend-run $BlendRun `
  --specialist-run $PreviousSpecialistRun --output $ExtrapolationRun
# Sau khi selection được ghi, chạy cùng tham số với stage evaluate.
```

Giữ manifest SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`. Protocol ghim source, cache, snapshot tạo cache, code, model nền và dự báo đối chứng. Stage evaluate kiểm tra lại provenance của ma trận fit/test và khớp dự báo nền đã lưu. Model lưu/đọc lại đã được đối chiếu với dự báo thực tế.

**73 test liên quan đã qua**, gồm ngoại suy trên dữ liệu mô phỏng, bỏ hoàn toàn feature giá tham chiếu, chặn query target, bảo toàn fit/heldout identity groups, chọn validation, kiểm tra cache, serialization và chặn chấm test lại. Ruff E9/F sạch. Kiểm tra độc lập sau chạy xác nhận nguồn dữ liệu/manifest và ID/nhãn/diện tích validation/test không đổi.

Chỉ chạy CPU tại máy với thư viện đã có, không dùng dịch vụ tính phí. Artifact chi tiết giữ tại máy; Git chứa code, test và báo cáo tổng hợp. Holdout đã được dùng trong các vòng trước, không phải một đánh giá độc lập mới. Kết quả này được lưu như thí nghiệm; chưa thay pipeline mặc định.
