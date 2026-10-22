# Chẩn đoán sai số `new_clean` — Round 2 extension

Ngày 12/10/2026. **Phân loại: MIXED, nghiêng về sai lệch dương đã hiện diện trong project reference anchor, cùng với chênh lệch thành phần/unit quality và một tín hiệu semantic có sẵn cần audit.** Đây là so sánh mô tả OOF trên DEV; không xác lập nguyên nhân, không chứng minh giá/diện tích đúng và không phải căn cứ mở thêm exclusion.

## Kết quả chính

Control là cohort `candidate_attempt_004` đúng 8.035 DEV ID và baseline năm fold đã lưu. MAPE/bias được ghép theo đúng ID từ scored DEV OOF; bias là `100 * mean((prediction - asking_price) / asking_price)` điểm phần trăm.

| Nhóm | N | MAPE | Bias | P95 APE | Within 20% |
|---|---:|---:|---:|---:|---:|
| `old_overlap` | 4.069 | 10,631% | −0,875 pp | 32,676% | 86,434% |
| `new_clean` | 1.012 | 16,574% | +7,451 pp | 41,234% | 74,209% |
| `new_proxy` | 2.954 | 10,770% | +0,909 pp | 32,177% | 85,816% |

Khoảng cách MAPE của `new_clean` là +5,943 pp so với `old_overlap` và +5,804 pp so với `new_proxy`; khoảng cách bias tương ứng +8,326 pp và +6,542 pp.

## Ghép covariate-only trong cùng project

Match được khóa bằng trường không phải outcome: cùng `project_id`, `bedrooms`, `bathrooms`; chọn control có `abs(log(area_query / area_control)) <= 0,10`, gần nhất theo log-area, tie-break bằng observation ID. Cho phép control được dùng lại; asking price không tham gia chọn cặp. Mỗi `new_clean` được ghép riêng với hai control pool.

| Control | Cặp | Query cluster | Control cluster / row riêng | Project | Query MAPE / control MAPE | Gap MAPE | Query bias / control bias | Gap bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `old_overlap` | 442 | 440 | 336 / 336 | 220 | 14,194% / 7,641% | +6,553 pp | +8,521 / −1,173 pp | +9,693 pp |
| `new_proxy` | 264 | 262 | 176 / 176 | 126 | 13,618% / 7,657% | +5,961 pp | +8,815 / +0,654 pp | +8,160 pp |

Match phủ 43,7% của 1.012 hàng so với `old_overlap`, 26,1% so với `new_proxy`. Nguyên nhân unmatched loại trừ nhau: 265 hàng thiếu project/bed/bath/area; không có cùng project và bed/bath là 221 (`old_overlap`) hoặc 418 (`new_proxy`); vượt caliper area là 84 hoặc 65. Do đó match là lát common support nhỏ, không đại diện hết `new_clean`. Có 106 lần sử dụng control vượt số hàng control riêng ở phép old và 88 ở phép proxy.

Trong chính các cặp đó, asking-price/diện tích được ghi nhận của `new_clean` thấp hơn control: trung bình log-ratio là −0,0738 (old) và −0,0690 (proxy), tương đương geometric ratio khoảng 0,929 và 0,933. Bootstrap percentile theo project ID (2.000 lần lấy mẫu; điều kiện trên các cặp đã khóa) cho 95% CI lần lượt [−0,0914; −0,0565] và [−0,0990; −0,0411]. Đây là mức giá rao trên diện tích ghi nhận, không phải giao dịch đã xác thực hay diện tích cùng basis.

Với `R = ln(saved reference anchor / asking_price)` và `F = ln(saved final OOF prediction / asking_price)`, chênh lệch query-control trung bình lần lượt là:

| Control | R gap | F gap | 95% project bootstrap CI R | CI F |
|---|---:|---:|---:|---:|
| `old_overlap` | +0,0808 | +0,0878 | [0,0624; 0,0996] | [0,0685; 0,1078] |
| `new_proxy` | +0,0724 | +0,0745 | [0,0448; 0,1017] | [0,0450; 0,1058] |

Các kết quả này cho thấy anchor đã lệch cùng chiều và final model hầu như giữ lại chênh lệch đó; chúng không chứng minh anchor là nguyên nhân duy nhất. Bootstrap resample theo project, gom các lần control reuse trong project và điều kiện trên match; nó không truyền bất định dùng chung của fold/model.

## Thành phần project và hỗ trợ donor

Chuẩn hóa lại theo phân bố project của `new_clean` trên common support vẫn để lại MAPE gap +6,372 pp so với old (327 project; 858/1.012 query, 84,8% coverage) và +7,414 pp so với proxy (213 project; 644/1.012, 63,6%). Mức gap không giảm sau reweighting này, nên project mix đơn thuần không giải thích phần lớn chênh lệch trong phần common support. Đây không phải decomposition nhân quả; vùng ngoài common support chưa được chuẩn hóa.

Tách project novelty của outer-fit khỏi hỗ trợ reference lưu trong scope state:

- 885/1.012 `new_clean` có project xuất hiện trong outer fit; 127 không có. Fallback reference lưu sẵn: 885 project, 125 city-district, 2 city; không fallback global. Median support của reference cell được chọn là 11 cluster.
- Trên mọi nhóm, số hàng query không có project outer-fit là 329 old, 127 new_clean, 184 proxy; do vậy `project_id` ngoài scope không phải hiện tượng riêng của `new_clean`.
- Trong các query `new_clean` có project, đếm trực tiếp donor rows trong cùng `project_id` và outer-fit scope cho median 9 row / 8 cluster. Thành phần donor median là 5 old_overlap, 1 new_clean, 1 new_proxy cluster; 127 query không có same-project donor. Đây là đếm nhóm trong outer scope, không khẳng định từng dòng đóng góp vào median sau bước đại diện một hàng mỗi cluster.

Anchor-only trên toàn nhóm có MAPE/bias 19,193%/+10,262 pp cho `new_clean`, so với 11,163%/+0,659 pp old và 11,880%/+2,242 pp proxy. Việc bias R đã có trước mô hình cuối củng cố giả thuyết ưu tiên kiểm tra cách tham chiếu/hiệu chỉnh project, trong khi chênh lệch asking-price/m² matched vẫn có thể là unit mix, basis diện tích, thiếu thuộc tính hoặc chất lượng giá.

## Tín hiệu semantic có trước

Trong DEV rows đã khóa, `new_clean` có 21/1.012 semantic review label không phải `single_unit` (16 `multi_unit`, 5 `inventory_catalog`); old có 25/4.069 (7, 18), proxy có 562/2.954. Các trường semantic review/rule đã được truyền đến row hiện hành từ pipeline có trước; không dùng residual để tìm/chọn các hàng này. Tỷ lệ label xung đột này cao hơn trong `new_clean` (~2,1%) so với old (~0,6%), nhưng số lượng nhỏ và không xác nhận nhãn đúng hoặc sai. Đây là tín hiệu kiểm tra độc lập có cơ sở để audit precedence/propagation giữa semantic disposition và admission group; không tự động loại hàng. `semantic_review_*` không được dùng làm outcome hay tiêu chí match ở đây.

## Kết luận, độ tin cậy và bước kiểm tra tiếp

Kết luận hữu ích nhất hiện tại là **MIXED**: có bằng chứng trực tiếp rằng sai lệch dương đã nằm trong anchor R, và nó tồn tại trong cặp cùng project/bed/bath/area; project-mix reweight không xóa gap. Đồng thời `new_clean` có recorded-area PPSQM thấp hơn trong lát matched và có một số semantic label không phải single-unit được giữ lại. Vì thế “reference bias” là cơ chế ưu tiên để kiểm tra/hiệu chỉnh, chưa phải nguyên nhân được nhận dạng; hidden unit/area/quality/semantic và giá rao tự chọn còn confounding.

Giả thuyết comparable kế tiếp: ở các project/bed/bath/area có hỗ trợ trong outer fit, project median PPSQM có thể quá cao đối với loại căn new_clean; thử một reference shrinkage dùng donor tương tự theo covariate và semantic disposition có trước, nested hoàn toàn trong donor fit scope. Khóa donor hierarchy, khoảng cách, missing-support fallback, protocol và code trước candidate; không chọn hệ số bằng query residual. So paired OOF R/F và coverage trên đúng ID/fold; xử lý semantic conflict như audit/provenance, không biến thành exclusion tự động.

## Phạm vi, blocker và receipts

Đã xác minh đúng cohort manifest, DEV rows, preserved folds, fit manifest, OOF và scored OOF hashes theo checkpoint root. Sidecar `flag_disposition_all_dev.jsonl` có 8.075 hàng parent; công cụ đã index identity và JSON-decode đúng 8.035 ID whitelist của cohort hiện tại. Không đọc `price_area_audit.json`, không giải mã ID ngoài DEV, không truy cập held-out, không fit estimator/preprocessor, không đổi cohort/fold/value hoặc sealed/core file.

Lần chạy `_attempt_001` ban đầu dừng vì giả định sai sidecar có đúng 8.035 hàng; nó bị giữ nguyên append-only. `_attempt_002` chạy lại với whitelist chính xác và có phần bổ sung R/F + donor scope. Không còn blocker dữ liệu cho targeted diagnostic; lưu ý coverage matching thấp là giới hạn support, không phải lỗi input. Receipt ghi input/output/code hashes và kiểm tra invariant; chạy chẩn đoán thành công. Không chạy full test suite hoặc benchmark model.

Artifacts:

- [Analysis JSON](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/analysis.json)
- [Matched rows và PPSQM/R/F](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/matched_price_area_and_R_F_rows.csv)
- [Outer-fit donor support](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/outer_fit_same_project_donor_support.csv)
- [Project composition](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/project_composition.csv)
- [Supplement + CI](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/matched_price_area_and_R_F_supplement.json)
- [Semantic DEV rows](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/semantic_signal_dev_rows.csv)
- [Base receipt](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/receipt.json) · [Supplement receipt](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/supplement_receipt.json)

## Phiên bản bổ sung: kiểm tra identity giữa hai phía match

Rà soát độc lập sau bản `_attempt_002` tìm thấy một identity giao nhau nhỏ. Trong 442 cặp `old_overlap`, có 1 cặp chia sẻ `property_cluster_id` giữa query và control; không có `source_listing_id` giao nhau. Trong 264 cặp `new_proxy`, không có giao nhau cluster hoặc listing giữa hai phía. Chạy sensitivity bỏ cặp có cùng cluster **hoặc** listing làm old còn 441 cặp; MAPE gap đổi từ +6,553 lên +6,568 pp, bias gap từ +9,693 lên +9,715 pp; log PPSQM gap −0,0740, R-gap +0,0810 và F-gap +0,0880. Proxy giữ nguyên 264 cặp và các gap +5,961 / +8,160 pp. Đây không làm đổi kết luận MIXED; con số chính vẫn giữ đủ matches ban đầu và sensitivity được báo riêng, không thay cohort hay mẫu chính.

Chi tiết và hash: [identity sensitivity](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/match_identity_sensitivity_attempt_001.json) và [receipt v1](../../reports/avm/round2_extension/run_20261012/new_clean_anomaly_attempt_002/identity_sensitivity_receipt_v1.json). Phép rà soát dùng đúng DEV IDs đã lưu trong match list, nối `source_listing_id`/`property_cluster_id` từ 8.035 DEV rows; không đụng held-out và không fit.
