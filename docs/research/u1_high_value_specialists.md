# Chuyên gia cho căn hộ từ 20 tỷ VND

Thử nghiệm ngày 30/11/2026 trên cùng cohort và manifest U1. **Chuyên gia được chọn trên validation có MAE test 764,497 triệu VND, cao hơn dự báo nền 746,338 triệu.** Nhóm 20–80 tỷ được cải thiện trong phân tích test, nhưng nhóm từ 80 tỷ xấu hơn mạnh. Chưa có cải thiện MAE toàn tập và chưa thay mô hình mặc định.

## Thiết kế và chống dùng giá thật để routing

Giữ nguyên 6.350 train, 1.361 validation, 1.360 test và toàn bộ giá/diện tích. Tiếp tục dùng đủ train, kể cả 27 mẫu mơ hồ đã audit; [ablation trước](u1_train_exclusion_ablation.md) không ủng hộ việc lọc chúng. Manifest SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`.

Giá thật chỉ dùng để chọn mẫu huấn luyện chuyên gia trong phần fit và làm target của classifier. Không dùng giá thật của query để quyết định có chuyển sang chuyên gia. Hai expert fit trên **174 mẫu train có giá từ 20 tỷ**

- `extra_log_unit`: ExtraTrees/U1 học log đơn giá, giữ 320 cây, leaf 3, max features 0.8, seed 42.
- `cat_total_mae`: CatBoost học trực tiếp tổng giá theo tỷ VND, MAE, 400 iterations, depth 4, learning rate 0.04, L2 10, seed 42, một CPU thread. Dự báo được quy về đơn giá để dùng cùng API.

Dự báo nền là tổ hợp hiện có 75% U1 + 25% CatBoost tổng giá. Hai cách routing được khai báo trước

- `base20`: bật chuyên gia nếu **tổng giá dự báo nền** từ 20 tỷ. Không đọc giá chào thật của query.
- `probability`: dùng xác suất thuộc nhóm từ 20 tỷ từ classifier CatBoost fit trên toàn train. Classifier dùng cùng feature không có target của U1/native categories; 300 iterations, depth 4, learning rate 0.05, L2 10, Logloss, seed 42, một CPU thread. Không giả định xác suất đã được calibration.

Mỗi expert/routing thử strength 0.5 và 1.0, tổng **8 candidate**. Dự báo đơn giá là `(1 - strength × gate) × base + strength × gate × expert`. Với routing xác suất, `gate` là xác suất; với `base20`, `gate` là 0 hoặc 1. Thêm U1 gốc và dự báo nền làm hai đối chứng.

Chọn theo **MAE validation toàn phần**; metric nhóm từ 20 tỷ dùng để giải thích. Không tối ưu ngưỡng, trọng số hoặc expert theo test. Cùng MAE thì ưu tiên đối chứng. Protocol được ghi trước train, selection trước test. Test chỉ chấm winner, specialist tốt nhất theo validation và hai đối chứng; lần này winner cũng là specialist tốt nhất.

Feature tham chiếu của train vẫn dùng 5 fold nhóm nội bộ. Query chỉ dùng donor thuộc fit. Ma trận validation gốc được tái sử dụng sau khi đối chiếu hash nguồn, manifest, snapshot runner đã tạo cache, row/target train và thứ tự diện tích validation. Bước test tính lại tham chiếu trên train + validation, tổng 7.711 mẫu, trong đó **196 mẫu fit chuyên gia**. Không có query target trong feature matrix.

## Validation

| Expert | Routing | Strength | MAE, triệu VND |
| --- | --- | ---: | ---: |
| U1 toàn tập, đối chứng | — | — | 486,744 |
| Tổ hợp nền, đối chứng | — | — | 484,354 |
| ExtraTrees log đơn giá | base20 | 0.5 | 490,471 |
| ExtraTrees log đơn giá | base20 | 1.0 | 498,827 |
| ExtraTrees log đơn giá | probability | 0.5 | 491,715 |
| ExtraTrees log đơn giá | probability | 1.0 | 502,043 |
| CatBoost tổng giá | base20 | 0.5 | **483,814** |
| CatBoost tổng giá | base20 | 1.0 | 484,774 |
| CatBoost tổng giá | probability | 0.5 | 487,275 |
| CatBoost tổng giá | probability | 1.0 | 492,253 |

Chọn `cat_total_mae_base20_0.5`: giữ dự báo nền cho query có dự báo dưới 20 tỷ; các query còn lại lấy 50% nền + 50% expert. Mức giảm MAE validation là **0,539 triệu, khoảng 0,11%**, rất nhỏ. Selection SHA-256 `77b9f2f916ab3e532eae0619e96e55f92af3c39c2eac97ca92f9f1bb3643e847` được khóa trước test.

| Phạm vi validation | N | MAE nền / chuyên gia, tỷ VND |
| --- | ---: | ---: |
| Từ 20 tỷ theo giá thật, chỉ để chấm | 22 | 4,796 / 4,531 |
| 10–20 tỷ theo giá thật | 120 | 1,363 / 1,405 |

Router `base20` bắt được 17/22 mẫu giá thật từ 20 tỷ, bỏ sót 5 và chuyển nhầm 5 mẫu dưới 20 tỷ. Lợi ích ở nhóm cao cấp bị bù trừ phần lớn bởi sai số tăng ở nhóm 10–20 tỷ. MAPE validation toàn tập tăng nhẹ từ 9,1475% lên 9,1543%; MdAPE giữ 5,8146%. Routing theo xác suất không được chọn.

## Test sau khi khóa lựa chọn

| Mô hình | MAE, triệu VND | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| U1 gốc | 723,642 | 9,6273% | 6,2454% |
| Tổ hợp nền | 746,338 | 9,5796% | 5,8999% |
| Nhánh chuyên gia đã chọn | 764,497 | 9,5920% | 5,8954% |

MAE chuyên gia tăng **18,159 triệu, khoảng 2,43%** so nền. MdAPE giảm rất nhẹ không bù được việc MAE/RMSE xấu hơn. Không chọn lại gate hoặc strength từ kết quả này.

| Giá thật trên test | N | MAE nền, triệu VND | MAE chuyên gia, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 tỷ | 243 | 150,738 | 150,738 |
| 2–5 tỷ | 668 | 255,036 | 255,036 |
| 5–10 tỷ | 310 | 684,576 | 684,576 |
| 10–20 tỷ | 109 | 1.497,639 | 1.558,684 |
| Từ 20 tỷ | 30 | 14.418,841 | 15.020,272 |

Router test bắt được 27/30 mẫu từ 20 tỷ, bỏ sót 3, chuyển nhầm 3 mẫu dưới 20 tỷ. Trong 30 mẫu cao cấp, 16 mẫu giảm absolute error, 11 tăng và 3 không đổi. Nhận diện phân khúc tốt hơn không bảo đảm expert dự báo giá tốt hơn ở đuôi rất cao.

## Thiếu phủ ở nhóm từ 80 tỷ

Phân rã dưới đây được thực hiện **sau test để giải thích**, không dùng để chọn hoặc sửa mô hình.

| Khoảng giá thật | N train | N validation | N test | MAE test nền / chuyên gia, tỷ VND |
| --- | ---: | ---: | ---: | ---: |
| 20–40 tỷ | 138 | 19 | 21 | 4,507 / 4,157 |
| 40–80 tỷ | 35 | 3 | 5 | 7,936 / 6,873 |
| Từ 80 tỷ | **1** | **0** | **4** | 74,562 / 82,236 |

Hai mẫu test có giá 180 và 170 tỷ là các trường hợp tăng sai số lớn nhất. Với mẫu 180 tỷ, dự báo nền 85,35 tỷ bị kéo xuống 69,06 tỷ; với mẫu 170 tỷ, dự báo 84,11 tỷ bị kéo xuống 71,82 tỷ. Riêng hai trường hợp làm tổng absolute error tăng khoảng 28,58 tỷ. Không loại chúng hoặc đổi giá để cải thiện metric; audit trước có evidence cặp giá–diện tích riêng trong nguồn.

Validation không có mẫu từ 80 tỷ nên không đánh giá được hành vi của chuyên gia ở vùng này trước test. Dữ liệu fit chuyên gia tập trung ở mức 20–80 tỷ, và thiết kế hiện tại chưa xử lý được đuôi cao hơn. Đây là kết quả cụ thể của thí nghiệm; chưa đủ cơ sở quy mọi lỗi cho dữ liệu hoặc khẳng định mọi mô hình chuyên gia đều không phù hợp.

## Tái lập và kiểm tra

Module model `src/avm/modeling/high_value_u1.py`, runner `scripts/run_u1_high_value_review.py`, test `tests/test_high_value_u1.py`.

```powershell
python -m scripts.run_u1_high_value_review validate `
  --data-root $DataRoot --split-manifest $Manifest `
  --validation-cache $ValidationMatrices `
  --baseline-run $BaselineRun --blend-run $BlendRun --output $SpecialistRun
# Chạy cùng tham số với stage evaluate sau khi selection đã được ghi.
```

Cache đi kèm snapshot `executed_runner.py` có hash trùng metadata. Protocol ghim cache, snapshot, nguồn dữ liệu, model nền, dự báo đối chứng và code mới. Bước test xác minh feature dựng lại cho đúng dự báo của model nền đã lưu. Mixture có API `predict(features)` không nhận giá thật; model lưu/đọc lại đã được đối chiếu với dự báo test.

**67 test liên quan đã qua**, gồm routing không nhận query target, fit expert chỉ trên nhãn train từ 20 tỷ, kiểm tra provenance cache, chống thay nhãn/diện tích, bảo toàn split và isolation của donor, chọn validation và chặn chấm test lại. Ruff E9/F sạch. Kiểm tra sau chạy xác nhận hash dữ liệu/manifest không đổi, mọi nhánh có cùng ID/nhãn/diện tích validation/test và fit-query overlap bằng 0.

Model, ma trận và dự báo chi tiết ở artifact riêng tại máy; Git chứa code, test và báo cáo tổng hợp. Tác vụ chạy CPU tại máy, không gọi dịch vụ tính phí. Holdout đã được sử dụng nhiều lần trong nghiên cứu nội bộ, không phải một đánh giá độc lập mới. Kết quả này được lưu như thí nghiệm, chưa thay pipeline mặc định.
