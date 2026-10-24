# Review cấu trúc feature và sai số theo phân khúc

Đợt nghiên cứu ngày 30/11/2026 giữ split 6.350 train, 1.361 validation và 1.360 test. Manifest SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`. Các feature tham chiếu được dựng lại từ đúng donors của phần fit, với nested crossfit cho train và query riêng cho validation/test.

## Chẩn đoán train và validation

Train có median giá chào 3,5 tỷ VND, P95 15 tỷ, P99 31 tỷ và giá lớn nhất 250 tỷ. Thiếu số phòng ngủ ở 7,15% rows, thiếu phòng tắm ở 11,37% và thiếu nhóm GEO ở 3,70%. Đây là tỷ lệ thiếu theo đầu vào trước preprocessing, không phải tỷ lệ dữ liệu sai.

Trong 1.361 rows validation có 1.273 tham chiếu cấp project, 78 cấp city/district và 10 cấp city. Mô hình giá tham chiếu đơn thuần được đưa vào như baseline để đo giá trị bổ sung của mô hình học. Phân tích lỗi dùng các khoảng giá cố định 0–2, 2–5, 5–10, 10–20 và từ 20 tỷ VND. Mỗi khoảng báo N, MAE, MAPE và tổng absolute error để tránh kết luận từ trung bình toàn tập.

## Những thay đổi có cơ sở

U1 gốc học mức log đơn giá tuyệt đối trên ma trận one-hot. Một hướng khác là học residual `log(đơn giá thật) - log(giá tham chiếu)`, sau đó cộng lại tham chiếu lúc dự báo. Cách này dùng giá tham chiếu như một anchor tường minh và để mô hình học mức chênh lệch.

Các candidate native-category dùng 39 feature U1 và thêm ba feature không sử dụng nhãn: `city_district`, `room_missing_count`, `project_reference_available`. Khoảng cách được chuyển `log1p` để giảm độ lệch thang đo. Giá trị khoảng cách âm chuyển thành missing. LightGBM học vocabulary category từ fit, category mới ở query chuyển thành missing. CatBoost nhận category dạng chuỗi. Các mô hình giữ missing numeric để thư viện xử lý, đồng thời có chỉ báo thiếu phòng.

| Candidate | Thiết kế |
| --- | --- |
| `u1_baseline` | ExtraTrees U1 gốc, 320 cây, leaf 3, max features 0.8 |
| `reference_only` | Dự báo trực tiếp từ giá tham chiếu fit-only |
| `extra_reference_residual` | ExtraTrees cấu hình gốc, học residual log đơn giá quanh tham chiếu |
| `cat_absolute_total` | Native-category CatBoost, MAE trên tổng giá tỷ VND |
| `cat_weighted_reference_residual` | CatBoost MAE residual log, trọng số theo tổng giá tham chiếu |
| `lgb_weighted_reference_residual` | LightGBM L1 residual log, trọng số theo tổng giá tham chiếu |

CatBoost cố định 600 iterations, depth 6, learning rate 0.04, L2 5. LightGBM cố định 500 trees, 15 leaves, learning rate 0.035, min child 20, L2 2. Tất cả seed 42, một CPU thread cho learner. Trọng số residual là tổng giá tham chiếu chia median tổng giá tham chiếu của fit; nó xấp xỉ việc ưu tiên sai số VND khi residual log nhỏ, không là loss MAE tổng giá chính xác.

Các thay đổi feature và learner được so theo từng candidate gộp. Lần thử chưa phải factorial ablation để quy tác động riêng cho từng feature.

## Hồ sơ donor và tổ hợp dự báo

Tiếp tục vòng validation, bổ sung 18 feature donor profile đã có trong codebase. Chúng gồm ước lượng giá từ căn so sánh, premium so với tham chiếu, diện tích/phòng của donors, độ tương đồng, độ phân tán, effective support và tỷ trọng cùng project/địa bàn. Membership donor được chọn theo thông tin covariate; giá donor chỉ lấy từ phần fit. Mỗi training query dùng donors của inner-fold khác, mỗi validation query dùng donors train. Các kiểm tra overlap loại trùng listing và property cluster được giữ.

Hai candidate dùng 57 trường logic: U1 + donor profile, một học log đơn giá, một học residual quanh giá tham chiếu. Numeric profile được điền median và thêm missing indicator, chỉ fit imputation trên training. Categorical fallback tier dùng one-hot unknown-ignore.

| Candidate | MAE validation, triệu VND |
| --- | ---: |
| U1 baseline | 486,744 |
| Reference only | 535,521 |
| ExtraTrees residual | 508,430 |
| CatBoost MAE tổng giá | 531,364 |
| CatBoost weighted residual | 526,062 |
| LightGBM weighted residual | 527,032 |
| U1 + donor profile, log đơn giá | 492,091 |
| U1 + donor profile, residual | 503,197 |

Các mô hình đơn lẻ chưa vượt baseline. Sau đó thử tổ hợp hai mô hình: U1 làm thành phần nền, mỗi mô hình còn lại làm partner với trọng số 0.25, 0.5 hoặc 0.75. Protocol của 21 tổ hợp này được ghi trước khi tính metric blend. Dự báo được trộn trên thang đơn giá VND/m²; tổng giá tương đương tổ hợp tổng giá vì dùng cùng diện tích quan sát. So cùng tám mô hình đơn lẻ bằng MAE validation, không dùng test để chọn partner hoặc trọng số.

Validation chọn **75% U1 baseline + 25% CatBoost MAE tổng giá**, MAE **484,354 triệu VND**, giảm 2,390 triệu, khoảng 0,49% so baseline. MAPE validation 9,147501%, MdAPE 5,814644%. Mô hình CatBoost trong tổ hợp dùng native categories và ba feature mới đã mô tả; model profile không được chọn.

| Giá chào, tỷ VND | N validation | MAE U1, triệu VND | MAE tổ hợp, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 | 262 | 152,798 | 150,910 |
| 2–5 | 679 | 279,782 | 275,497 |
| 5–10 | 278 | 592,650 | 588,330 |
| 10–20 | 120 | 1.340,505 | 1.362,839 |
| Từ 20 | 22 | 4.856,187 | 4.795,819 |

Tổ hợp cải thiện bốn khoảng giá validation nhưng làm xấu khoảng 10–20 tỷ. Selection SHA-256 `92ecdee64430ee816ece3c13f4d71b5c6441e4dffed7a97f5db953a385ac0c96` được ghi trước bước test. Chỉ tổ hợp thắng được refit và chấm test trong đợt này; các candidate khác dừng ở validation.

## Test sau lựa chọn

| Metric | U1 cùng split | Tổ hợp chọn bằng validation |
| --- | ---: | ---: |
| MAE tổng giá | 723,642 triệu VND | 746,338 triệu VND |
| MAPE | 9,627300% | 9,579599% |
| MdAPE | 6,245391% | 5,899905% |

MAE test tăng 22,696 triệu VND, khoảng 3,14%, dù MAE validation giảm 0,49%. Hiệu quả validation chưa chuyển thành lợi ích MAE trên holdout. Hai metric phần trăm cải thiện nhưng chưa đáp ứng mục tiêu giảm MAE tổng giá.

| Giá chào, tỷ VND | N test | MAE U1, triệu VND | MAE tổ hợp, triệu VND |
| --- | ---: | ---: | ---: |
| Dưới 2 | 243 | 153,979 | 150,738 |
| 2–5 | 668 | 256,556 | 255,036 |
| 5–10 | 310 | 682,727 | 684,576 |
| 10–20 | 109 | 1.476,719 | 1.497,639 |
| Từ 20 | 30 | 13.424,949 | 14.418,841 |

Nhóm từ 20 tỷ có nhiều sai số tiền lớn và hiệu quả khác giữa validation và test. Chỉ có 22 mẫu trong validation và 30 mẫu trong test ở nhóm này. Đây là dấu hiệu giới hạn độ ổn định của lựa chọn trên một phân hoạch, chưa xác định được nguyên nhân là nhãn sai hay covariate shift. Các nhóm dưới 5 tỷ cải thiện MAE trong cả hai tập, nhưng mức cải thiện không bù được phần đuôi giá cao.

Đã tính lại MAPE, MdAPE và MAE từ file dự báo, kiểm tra đủ 1.360 test ID và xác minh hash selection khớp bản trước evaluate. Không thay đổi split, không loại observations hoặc điều chỉnh trọng số sau khi xem test. Các kết quả thử nghiệm được công bố, không thay số liệu mô hình U1 lịch sử trên slide.

## Protocol và tái lập

Sáu candidate được ghi vào protocol trước khi fit. Feature matrices của validation được dựng một lần, cache trong chính thư mục chạy và không lấy từ cache phân hoạch lịch sử. Chọn cấu hình chỉ theo MAE validation, khóa selection trước evaluate, sau đó refit train + validation và chấm test một lần. Dữ liệu gốc và mọi membership được giữ nguyên. Source review của đợt trước được ghi tại [báo cáo nguồn](u1_learning_objectives_and_source_review.md).

```bash
python -m scripts.run_u1_structural_review validate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --output "$RUN_DIR"
python -m scripts.run_u1_comparable_review validate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --structural-run "$RUN_DIR" --output "$PROFILE_RUN_DIR"
python -m scripts.run_u1_blend_review validate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --structural-run "$RUN_DIR" --profile-run "$PROFILE_RUN_DIR" --output "$BLEND_RUN_DIR"
python -m scripts.run_u1_blend_review evaluate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --structural-run "$RUN_DIR" --profile-run "$PROFILE_RUN_DIR" --output "$BLEND_RUN_DIR"
python -m pytest tests/test_structural_u1.py tests/test_reference_features.py tests/test_unit_price_features.py tests/test_u1_frozen_split.py tests/test_u1_validation_tuning.py tests/test_u1_learning_review.py -q
```

Artifacts local tại `work/avm-u1-structural-review/`, gồm protocol, bản sao manifest nguyên byte, EDA, metric từng phân khúc và lựa chọn ban đầu. Các artifact chứa định danh được giữ local. Đây vẫn là đánh giá nội bộ trên cohort và holdout đã được dùng trong các vòng nghiên cứu trước. Việc thử nhiều hướng trên cùng validation có thể làm tăng sai số lựa chọn; cần dữ liệu giai đoạn mới để đánh giá khả năng khái quát hóa.

Các feature profile được lưu tại `work/avm-u1-comparable-review/`; selection cuối, model và dự báo test ở `work/avm-u1-blend-review/`. Bộ test liên quan đạt 51 pass, gồm kiểm tra native category chưa từng thấy, target columns bị từ chối, profile thiếu dữ liệu, tổng metric phân khúc và lưu/load lại tổ hợp với kết quả dự báo khớp chính xác.
