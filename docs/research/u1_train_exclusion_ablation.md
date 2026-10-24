# Ablation tạm loại 27 mẫu train mơ hồ

Thực hiện ngày 30/11/2026, tiếp nối [audit nguồn nhóm từ 20 tỷ](u1_high_value_source_review.md). Mục tiêu là đo tác động của việc tạm không dùng 27 observations train chưa xác định được một cặp giá–diện tích duy nhất từ nguồn. Đây là thử nghiệm độ nhạy với phạm vi train, không phải xác nhận 27 mẫu đó sai hoặc sửa dữ liệu gốc.

**Validation không ủng hộ việc áp dụng overlay này.** MAE tăng ở cả U1 và tổ hợp cố định; lựa chọn đã khóa là tổ hợp dùng train đầy đủ. Dữ liệu và cấu hình mặc định của repo được giữ nguyên.

## Thiết kế đã khóa trước khi chấm test

Danh sách loại lấy đúng các ID có `partition=train` và quyết định `retain_unresolved` trong ledger audit đã có. Không dựa vào residual, giá mô hình dự đoán hoặc kết quả test để thêm/bớt ID. Có 27 observations thuộc 24 tin nguồn, giá gốc 20–59 tỷ VND, gồm 18 `listing_form_proxy`, 6 `extracted_unit`, 2 `confirmed_unit` và 1 `uncertain_form_proxy`.

| Phần dữ liệu | Đối chứng | Ablation |
| --- | ---: | ---: |
| Train để chọn trên validation | 6.350 | 6.323 |
| Validation | 1.361 | 1.361 |
| Test | 1.360 | 1.360 |
| Fit cuối sau khi khóa lựa chọn, train + validation | 7.711 | 7.684 |
| Mẫu từ 20 tỷ trong train ban đầu | 174 | 147 |
| Mẫu từ 20 tỷ trong validation / test | 22 / 30 | 22 / 30 |

Giữ nguyên toàn bộ giá, diện tích và membership của manifest gốc. Ba mẫu test mơ hồ tiếp tục được chấm; không loại chúng khỏi metric. Không sửa file cohort, corpus, prepared covariates hay manifest. Overlay 27 ID và các model/dự báo mới chỉ lưu trong thư mục artifact riêng tại máy.

So bốn nhánh được khai báo trước

- U1 với train đầy đủ và U1 bỏ 27 mẫu.
- Tổ hợp 75% U1 + 25% CatBoost tổng giá với train đầy đủ và tổ hợp cùng trọng số bỏ 27 mẫu.

Giữ ExtraTrees 320 cây, leaf 3, max features 0.8 và seed 42. CatBoost giữ 600 iterations, depth 6, learning rate 0.04, MAE tổng giá và một CPU thread như nghiên cứu trước. Không thử thêm hyperparameter, feature mới hoặc trọng số tổ hợp.

Đối chứng dùng prediction artifacts đã có, kiểm tra ID, nhãn, đơn giá × diện tích, hash dữ liệu và nội dung code kiến trúc. Hai nhánh ablation được train thực tế. Tính lại reference features sau khi lọc, giữ chính sách 5 fold nhóm nội bộ. Các bản ghi đã loại không được xuất hiện trong fit rows hoặc donor index. Feature cho validation chỉ lấy donor train; sau khi chọn mới refit với train đã lọc + validation để dự báo test, theo cùng chính sách của đối chứng.

Chọn bằng MAE validation toàn phần, không chọn theo riêng nhóm giá cao. Nếu MAE bằng nhau, ưu tiên nhánh giữ train đầy đủ. Ghi `protocol.json` trước khi fit, `selection.json` trước test và marker chống chấm lại test. Chấm cả bốn nhánh đã định trước để đối chiếu; kết quả test không thay đổi lựa chọn validation.

## Kết quả validation

| Nhánh | MAE, triệu VND | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| U1, đủ train | 486,744 | 9,1874% | 5,9310% |
| U1, bỏ 27 | 500,523 | 9,3242% | 6,2565% |
| Tổ hợp, đủ train | **484,354** | 9,1475% | 5,8146% |
| Tổ hợp, bỏ 27 | 496,381 | 9,3007% | 6,1277% |

Bỏ 27 mẫu làm MAE validation U1 tăng 13,779 triệu, khoảng 2,83%; tổ hợp tăng 12,027 triệu, khoảng 2,48%. MAPE và MdAPE cũng xấu hơn. Lựa chọn `original_blend` được ghi trước khi bắt đầu evaluation, với SHA-256 selection `a920d3856f2e997989efa28564b47373f6d29d482ae9dd3f181b2169aeb5b321`.

| Phân khúc validation | N | MAE U1 đủ / bỏ 27, triệu VND | MAE tổ hợp đủ / bỏ 27, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 tỷ | 262 | 152,798 / 153,545 | 150,910 / 152,750 |
| 2–5 tỷ | 679 | 279,782 / 278,879 | 275,497 / 276,326 |
| 5–10 tỷ | 278 | 592,650 / 611,576 | 588,330 / 610,547 |
| 10–20 tỷ | 120 | 1.340,505 / 1.380,042 | 1.362,839 / 1.415,810 |
| Từ 20 tỷ | 22 | 4.856,187 / 5.272,750 | 4.795,819 / 4.922,681 |

Việc loại chỉ chiếm 0,43% train toàn phần nhưng giảm 15,52% số mẫu train từ 20 tỷ. Sai số tăng cả ở nhóm 5–20 tỷ và từ 20 tỷ. Điều này phù hợp với khả năng mất dữ liệu hỗ trợ và thay đổi tham chiếu khi lọc, nhưng ablation chưa tách riêng tác động donor, learner và inner folds để xác nhận nguyên nhân. Không thể từ kết quả này suy ra 27 nhãn đều đúng hoặc đều sai.

## Kết quả test sau khi khóa lựa chọn

Chấm cùng 1.360 ID, cùng nhãn và diện tích, sau khi selection đã được ghi. Các nhánh bỏ 27 được refit thực tế với 7.684 train + validation theo chính sách đã khóa. Hai đối chứng dùng dự báo đã lưu, được kiểm tra lại trên cùng tập.

| Nhánh | MAE, triệu VND | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| U1, đủ train | 723,642 | 9,6273% | 6,2454% |
| U1, bỏ 27 | 723,779 | 9,5219% | 6,0732% |
| Tổ hợp, đủ train | 746,338 | 9,5796% | 5,8999% |
| Tổ hợp, bỏ 27 | 748,130 | 9,5144% | 6,0612% |

U1 bỏ 27 có MAE tăng khoảng 0,137 triệu VND, tức 137 nghìn VND mỗi mẫu, gần như không đổi về mặt thực tiễn. MAPE và MdAPE test U1 giảm nhẹ, nhưng đó không phải tiêu chí chọn và MAE validation đã tăng. Với tổ hợp, MAE test tăng 1,792 triệu VND; MdAPE cũng tăng dù MAPE giảm. Không có cải thiện MAE test ở hai kiến trúc đã thử.

| Phân khúc test | N | MAE U1 đủ / bỏ 27, triệu VND | MAE tổ hợp đủ / bỏ 27, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 tỷ | 243 | 153,979 / 148,491 | 150,738 / 145,773 |
| 2–5 tỷ | 668 | 256,556 / 255,189 | 255,036 / 255,065 |
| 5–10 tỷ | 310 | 682,727 / 680,615 | 684,576 / 685,726 |
| 10–20 tỷ | 109 | 1.476,719 / 1.483,105 | 1.497,639 / 1.521,435 |
| Từ 20 tỷ | 30 | 13.424,949 / 13.504,677 | 14.418,841 / 14.441,309 |

Nhóm test từ 20 tỷ vẫn xấu hơn sau khi lọc. Lựa chọn validation giữ nguyên `original_blend`; không đổi sang nhánh khác từ bảng test. Không áp dụng overlay 27 mẫu vào pipeline mặc định. Thử nghiệm này chưa giải quyết được MAE cao, đồng thời không cung cấp căn cứ để xóa vĩnh viễn những mẫu nguồn còn mơ hồ.

Kiểm tra độc lập sau chạy xác nhận hash các file dữ liệu gốc và manifest không đổi; mọi nhánh có cùng ID, nhãn và diện tích validation/test. Audit feature có query targets được gỡ, không giao listing/property giữa fit và query. Artifact `integrity_checks.json` cùng model, dự báo và selection giữ tại máy.

## Tái lập

Entry point `scripts/run_u1_train_exclusion_review.py` có hai stage riêng. Dùng environment ML hiện có và chạy từ root repo.

```powershell
python -m scripts.run_u1_train_exclusion_review validate `
  --data-root $DataRoot --split-manifest $Manifest `
  --audit "$AuditDir/source_audit.json" --review "$AuditDir/review_decisions.json" `
  --baseline-run $BaselineRun --blend-run $BlendRun --output $AblationDir
# Sau khi selection được ghi, chạy cùng tham số với stage evaluate.
```

Manifest SHA-256 giữ nguyên `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`. Ledger SHA-256 `afb794d5bd36f26c717e3336827bd36548e109f0b58b75a4a3779d555fb7a456`. Protocol ghi thêm hash nguồn dữ liệu, code, prediction đối chứng và danh sách loại; danh sách ID không đưa lên Git.

62 test liên quan đã qua, gồm phạm vi loại train, giữ validation/test, bằng chứng nguồn, chống đổi nhãn, kiểm tra fit membership, chọn MAE validation, chặn chạy lại test, reference isolation và các learner hiện có. Ruff E9/F được kiểm tra cho runner/test mới. Tác vụ chỉ dùng CPU tại máy, không gọi dịch vụ tính phí.

## Giới hạn

Đây là ablation trên cohort và holdout nội bộ đã dùng nhiều lần. Ledger được tạo từ audit nguồn ở cả ba phần theo yêu cầu, nên không tuyên bố test chưa từng được xem. Chỉ có 22 mẫu validation và 30 mẫu test từ 20 tỷ; các căn rất đắt có evidence rõ vẫn được giữ. Các số liệu chỉ mô tả phạm vi này, chưa chứng minh độ chính xác trên dữ liệu thời gian sau. Việc lọc còn làm thay đổi donor pool và cách chia nhóm nội bộ; đó là một phần của pipeline được fit lại sau khi giảm train.
