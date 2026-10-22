# Khôi phục `listing_house_orientation`: phân tích OOF

## Kết luận

Biến thể thêm riêng `listing_house_orientation` bị xếp **REGRESSIVE theo tiêu chí mô tả đã chốt**: MAPE điểm tăng 0,08586 điểm phần trăm (pp), P95 APE tăng 0,49723 pp, MAE tăng 11,565 triệu VND và 4/5 fold có MAPE xấu hơn. T00 vẫn là champion. Bootstrap 95% vẫn chứa 0, nên kết quả không chứng minh mức giảm/tăng có ý nghĩa thống kê; đây không phải quy tắc promotion.

## Phạm vi và tính toàn vẹn

So sánh paired trên 4.072 quan sát train, 3.921 property clusters, theo đúng năm Group-OOF fold đã khóa cho corrected T00. Chỉ thay một logical field: `listing_house_orientation`; giữ tám hướng la bàn riêng và giữ `UNKNOWN`. Không mở target validation/test, không fit lại control. Biến thể dùng 5 fold fits; thời gian fit cộng 4,614 giây, tổng lượt chạy 23,756 giây. Control fit time không có vì dùng lại OOF/state đã lưu.

Artifact đầu vào được kiểm tra SHA-256 bởi runner và ghi trong [manifest phân tích](../../reports/avm/phase3a_field_recovery/run_20261012/house_orientation/analysis/candidate_attempt_001/manifest.json). Preflight chứng minh cùng 4.072 ID/fold/label, 33 logical field còn lại giữ nguyên, control replay sai khác tối đa 0, không giao property cluster với fit fold hoặc donor. Feature nằm ở logical slot 28, được one-hot thành 9 cột theo fold (tám hướng và `UNKNOWN`); số cột encoded toàn mô hình là 388–395. Các cột house orientation có split-use ở mọi fold. Đây là bằng chứng mô hình sử dụng field, không phải bằng chứng field cải thiện dự báo.

## Kết quả ghép cặp

| Chỉ số | T00 control | House orientation | Chênh lệch candidate − control |
|---|---:|---:|---:|
| MAPE | 11,59655% | 11,68241% | **+0,08586 pp** |
| MdAPE | 7,18187% | 7,25382% | +0,07194 pp |
| MAE | 790,990 triệu VND | 802,555 triệu VND | +11,565 triệu VND |
| P90 APE | 26,00246% | 25,89893% | −0,10353 pp |
| P95 APE | 34,97964% | 35,47686% | **+0,49723 pp** |
| Tỷ lệ APE ≤10% | 62,03340% | 61,41945% | −0,61395 pp |
| Tỷ lệ APE ≤20% | 84,30747% | 84,28291% | −0,02456 pp |
| R² | 0,84453 | 0,84102 | −0,00351 |

Bootstrap ghép cặp theo `property_cluster_id`, 2.000 lần, seed 42, giữ nguyên multiplicity các hàng trong cluster. CI percentile 95% cho ΔMAPE là **[−0,02038; +0,19966] pp**. Điểm Δ thực nghiệm là +0,08586 pp; bootstrap mean +0,08664 pp và median +0,08584 pp được báo riêng, không thay điểm thực nghiệm. Năm fold có 1 fold tốt hơn và 4 fold xấu hơn; fold không phải năm thí nghiệm độc lập.

## Bao phủ hướng và phân nhóm

Train có 2.095 giá trị hướng quan sát được và 1.977 `UNKNOWN`. Số hàng theo hướng: E 154, N 141, NE 358, NW 365, S 203, SE 505, SW 283, W 86. Mỗi giá trị query đều đã xuất hiện trong outer-fit tương ứng; không có category unseen. Tỷ lệ MAPE candidate − control theo nhóm: E +0,390 pp (n=154), N +0,262 (141), NE +0,281 (358), NW −0,096 (365), S +0,452 (203), SE +0,268 (505), SW −0,089 (283), W +0,343 (86), `UNKNOWN` −0,022 (1.977). Nhóm giá trị quan sát được cộng gộp tăng +0,188 pp (n=2.095).

Các nhóm nhỏ, đặc biệt W, chỉ mang tính mô tả. So sánh nhóm không tách được ảnh hưởng hướng khỏi thành phố, dự án, diện tích hay thành phần listing. Hướng là nội dung người đăng khai báo, chưa được kiểm chứng bằng tọa độ/địa chỉ; kết quả không chứng minh quan hệ nhân quả hoặc độ đúng ngữ nghĩa của hướng.

## Sai số còn lại và giới hạn

APE của candidate ở ngưỡng P95 là 35,477%; có 204 hàng thuộc/đạt ngưỡng, tương ứng 201 clusters. Trong so sánh từng hàng, 2.004 hàng cải thiện APE, 2.068 hàng xấu đi; trung vị chênh APE candidate − control là +0,034 điểm phần trăm. Kết quả tổng hợp hơi xấu hơn dù có một số phân nhóm nhỏ cải thiện.

Phân tích residual theo city/district/project, outer-fit project support, selected-reference-cell support, donor-pool support, hướng đã thấy trong fold, missingness và tail được lưu trong `feature_context_diagnostics.json`. Các liên hệ residual chỉ mô tả. Không dùng residual để suy ra listing sai, parser lỗi, hay dữ liệu nguồn lỗi. Đây là OOF train-only, không thay thế kiểm chứng trên một đợt thu thập mới, chưa mở nhãn.

## Artifact và tái lập

- [Paired OOF metrics và bootstrap](../../reports/avm/phase3a_field_recovery/run_20261012/house_orientation/analysis/candidate_attempt_001/paired_oof_analysis.json)
- [Residual, hỗ trợ và phân nhóm](../../reports/avm/phase3a_field_recovery/run_20261012/house_orientation/analysis/candidate_attempt_001/feature_context_diagnostics.json)
- [Manifest và hash đầu vào/đầu ra](../../reports/avm/phase3a_field_recovery/run_20261012/house_orientation/analysis/candidate_attempt_001/manifest.json)
- Runner: [run_phase3a_house_orientation_analysis.py](../../scripts/run_phase3a_house_orientation_analysis.py)

Phân tích dùng đúng OOF, audit và manifest đã pin; runner kiểm SHA trước khi đọc. Không có model fit trong bước phân tích này.
