# Data v2 — đối chiếu cờ city-robust trên OOF

**Trạng thái:** chẩn đoán OOF đã đóng băng; không fit model, không đổi cohort, không loại hoặc sửa dòng.

## Phạm vi và cách tính

So sánh cờ có sẵn `city_robust_price_per_sqm_outlier_review_signal` giữa `old_overlap`, `new_clean`, `new_proxy`, và gộp toàn bộ 8.075 dòng DEV. Cờ lấy từ `price_area_audit.json` (`records[].review.suspected_causes`); nhóm, target và prediction được nối theo `observation_id` với cohort manifest/ledger và OOF đã lưu.

APE là `abs(prediction_vnd - target_vnd) / abs(target_vnd)`. MAPE, MdAPE, P90/P95 và cumulative APE được trình bày theo phần trăm; cumulative APE là tổng APE tính theo điểm phần trăm. P90/P95 dùng nearest-rank `sorted[ceil(p*n)-1]`; ngưỡng đuôi là nghiêm ngặt `APE > 50%` và `APE > 100%`. “Tỷ trọng APE của flagged” là cumulative APE flagged chia cumulative APE của toàn nhóm tương ứng.

## Kết quả

| Nhóm (N) | Trạng thái | N | MAPE | MdAPE | P90 | P95 | APE >50% | APE >100% | Tổng APE (điểm %) | Tỷ trọng tổng APE nhóm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old_overlap (4.072) | Flagged | 3 | 90,15% | 74,40% | 127,81% | 127,81% | 3 (100,00%) | 1 (33,33%) | 270,45 | 0,61% |
| old_overlap (4.072) | Unflagged | 4.069 | 10,78% | 6,77% | 23,68% | 33,37% | 72 (1,77%) | 14 (0,34%) | 43.846,57 | — |
| new_clean (1.031) | Flagged | 19 | 7.209,28% | 51,58% | 1.249,53% | 134.728,31% | 11 (57,89%) | 5 (26,32%) | 136.976,24 | 88,99% |
| new_clean (1.031) | Unflagged | 1.012 | 16,75% | 11,78% | 33,69% | 41,00% | 29 (2,87%) | 6 (0,59%) | 16.954,73 | — |
| new_proxy (2.972) | Flagged | 18 | 36,58% | 18,94% | 109,62% | 156,74% | 5 (27,78%) | 2 (11,11%) | 658,40 | 1,97% |
| new_proxy (2.972) | Unflagged | 2.954 | 11,12% | 6,87% | 24,98% | 35,56% | 56 (1,90%) | 8 (0,27%) | 32.843,28 | — |
| DEV gộp (8.075) | Flagged | 40 | 3.447,63% | 40,28% | 127,81% | 202,98% | 19 (47,50%) | 8 (20,00%) | 137.905,08 | 59,56% |
| DEV gộp (8.075) | Unflagged | 8.035 | 11,65% | 7,39% | 25,68% | 35,93% | 157 (1,95%) | 28 (0,35%) | 93.644,58 | — |
| DEV gộp (8.075) | Tất cả | 8.075 | 28,67% | 7,43% | 25,96% | 36,47% | 176 (2,18%) | 36 (0,45%) | 231.549,66 | 100,00% |

## Diễn giải có giới hạn

- Cờ làm giàu các lỗi đuôi trong cả ba nhóm: `old_overlap` có 3/3 dòng flagged trên 50% (nhưng chỉ có 3 dòng); `new_proxy` có 5/18 trên 50% so với 56/2.954 unflagged; `new_clean` có 11/19 so với 29/1.012.
- Mức tập trung tổng APE khác hẳn giữa các nhóm. Flagged chiếm 88,99% tổng APE của `new_clean`, nhưng chỉ 0,61% của `old_overlap` và 1,97% của `new_proxy`. Trên toàn DEV, 40 dòng flagged (0,50% cohort) chiếm 59,56% tổng APE; phần tập trung này chủ yếu đến từ 19 dòng flagged trong `new_clean`.
- Vì vậy cờ có giá trị ưu tiên rà soát, đặc biệt cho 19 dòng `new_clean`, nhưng chưa chứng minh target/area của chúng sai và không tạo căn cứ loại hàng loạt. Nó là review signal dựa trên tỷ lệ giá/diện tích và phân bố theo city, không phải adjudication nguồn độc lập.
- Kết quả không thay đổi trạng thái dữ liệu. Không chạy comparable candidate trong bước này; cohort và artifact OOF giữ nguyên trong khi chờ quyết định quality cho nhóm flagged `new_clean`.

## Artifact và kiểm tra

Bảng máy: [city_robust_flag_oof_comparison.json](../../reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/city_robust_flag_oof_comparison.json), SHA-256 `449fbf9100802d473f1ee046a5612e89e0ce4fa3e19d39ab571506248e67c67f`.

Inputs được pin trong JSON: scored train OOF SHA-256 `03cd7cf01b6836630be53422cc67e3b2595d8448fc110785829dda475edd4cae`; development rows SHA-256 `14fe3fa2aa9eafc1d209819e51943865d72033a0a73a24db437ccb464cc51c2d`; decision ledger SHA-256 `f8ffa6f1f26d859dbb48cc0ba7ac8e63bcd6358958a659e674464aff3ca3e2d1`; cờ audit SHA-256 `6cf172377d648e457d45dc5f15bc587803983b43d49ee59621bf1d5eed440021`.

Đã xác nhận đủ 8.075 DEV IDs có đúng một OOF row và một giá trị cờ; group counts là 4.072/1.031/2.972 và flagged counts là 3/19/18. Để truy cờ theo ID, parser đã nạp tạm thời cả file audit 11.495 record; chỉ ID thuộc DEV được giữ và tổng hợp. Không dùng target, prediction hay metric ngoài DEV, nhưng không tuyên bố file-level isolation. Không chạy full test suite vì không sửa code chạy mô hình.
