# T00 residual baseline và hướng nghiên cứu tiếp

## Phạm vi và kiểm tra lineage

Đây là mô tả residual của corrected T00 trên 4.072 hàng train OOF, 3.921 property clusters và năm fold cố định. Prediction/target lấy riêng từ Phase2B control OOF. Bổ sung context theo observation ID từ OOF house đã preflight, nơi các trường T00 được đối chiếu cùng ID/fold; bổ sung donor descriptors từ Phase2B donor audit. Không dùng prediction house để tính chỉ số T00. Không mở nhãn validation/test, không fit mô hình.

Runner kiểm SHA-256 OOF, manifest, fold audit, donor audit và joined OOF context trước khi chạy. [Manifest residual](../../reports/avm/phase3a_field_recovery/run_20261012/t00_residual_context/manifest.json) ghi hash từng input; [JSON residual theo hàng/nhóm](../../reports/avm/phase3a_field_recovery/run_20261012/t00_residual_context/t00_residual_context.json) chứa đầy đủ số liệu.

## T00 toàn bộ cohort

MAPE 11,5966%; MdAPE 7,1819%; MAE 790,99 triệu VND; RMSE 2,897 tỷ VND; P90/P95 APE 26,0025%/34,9796%; signed percentage bias +0,5720%; 62,03% hàng có APE ≤10%, 84,31% ≤20%. Reference R có MAPE 12,1206% trên cùng Phase2B artifact. Đây là train OOF baseline, không phải holdout độc lập.

Target asking price lệch phải: trung bình 6,009 tỷ VND, trung vị 3,950 tỷ; q90 11,563 tỷ, q99 36,415 tỷ, cực đại 180 tỷ. Trung bình/trung vị =1,521 là chỉ báo skew thô, không phải kiểm định phân phối. Log-price q01 20,644, median 22,097, q99 24,318. APE q95 34,980%, q99 66,832%, cực đại 333,498%. Ngưỡng/quantile ở đây mô tả đúng cohort train, không phải quy tắc loại listing hay policy.

## Residual theo ngữ cảnh

- Project có mặt trong outer-fit: 3.596 hàng / 3.462 clusters, MAPE 9,22%, P95 APE 26,65%, đóng góp 75,14% tổng absolute error.
- Project không có trong outer-fit nhưng có `project_id`: 362 hàng / 351 clusters, MAPE 28,12%, P95 72,42%, đóng góp 19,92% tổng absolute error.
- Thiếu `project_id`: 114 hàng / 108 clusters, MAPE 34,17%, P95 94,66%, đóng góp 4,94% absolute error và 8,25% tổng APE mass.
- Fallback `project`: 3.596 hàng, MAPE 9,22%; `city_district`: 463 hàng, 29,29%; `city`: 10 hàng, 42,95%; `global`: 3 hàng, 28,25%. Nhóm city/global quá nhỏ để khái quát.
- City lớn nhất theo số hàng: Hanoi 1.099 (MAPE 11,52%), Da Nang 684 (12,37%), Binh Duong 657 (7,57%), Ho Chi Minh City 558 (13,55%). Đây là mô tả thành phần và residual, không tách được city khỏi project mix.
- Train target quantile bands q1–q4 có MAPE lần lượt 12,84%, 10,25%, 10,08%, 13,18%. Area quantile bands theo ngưỡng 53,8 / 67,2 / 85,0 m² có MAPE 11,94%, 9,57%, 10,49%, 14,42%. Price/area bins được tính trên train cohort, dùng retrospective target price bands; không dùng nhãn query.

Ba đại lượng support được báo riêng: số cluster của project trong outer-fit, support của selected reference cell, và số donor cluster đủ điều kiện. `reference_selected_cell_support` và `allowed_donor_pool_support` có số đếm tương ứng trong artifact hiện tại vì reference donor pool là selected cell; ý nghĩa định nghĩa vẫn khác project outer-fit support và không được thay thế lẫn nhau. Support 1–2: 719 hàng, MAPE 12,62%; 3–5: 910 hàng, 9,78%; 6+: 2.443 hàng, 11,97%. Xu hướng không đơn điệu; support count riêng không giải thích được chất lượng.

Trong 4.072 hàng, 204 hàng (201 clusters) đạt/vượt ngưỡng P95 APE. Paired residual lớn nhất/nhỏ nhất vẫn không cho biết nguồn lỗi. Bảng group có signed bias, P90/P95, tỷ trọng absolute error và APE contribution trong JSON. Liên hệ project, area, price, missingness, fallback hay donor dispersion là mô tả có thể bị confound bởi thành phố, dự án, source, và chất lượng asking-price claim; không được diễn giải là nguyên nhân hay data-error proof.

## Quyết định về reference và model

Phase2B đã kiểm chứng đúng mapping R→F cho corrected T00: 4.072 outer Group-OOF rows; mỗi query property cluster bị loại khỏi model/preprocessor fit và donor pool; selected reference cell khớp support/median trên toàn bộ hàng; không có donor overlap. Mô hình F giảm MAPE so R 0,524 pp nhưng cải thiện reference APE trên 1.969 hàng và làm xấu hơn 2.103; ở reference APE <5%, MAPE tăng 2,316%→5,286%. Donor IQR có Spearman rho mô tả .290 với reference APE và .259 với độ lớn log adjustment; các correlation chưa điều chỉnh confounding.

Các kết quả này đủ để định hướng câu hỏi reliability, nhưng chưa đủ để kết luận reference nên bị loại, sửa hoặc chuyển thành residual/gating architecture. IQR làm feature chưa được chạy. Không đề xuất tự động thử IQR trong lượt kế; chỉ xem xét nếu các thử nghiệm single-field đã được root cho phép kết thúc mà chưa có gain đáng tin và backlog audit hoàn tất. Khi được phép, đó phải là một biến thể duy nhất, fold-safe tính từ đúng allowed donor pool, giữ nguyên reference, T00, bảy UNKNOWN slot và outer folds; không thêm confidence weighting đồng thời. Ngưỡng lợi ích/chi phí phải được hiệu chỉnh theo nghiệp vụ, không kế thừa con số promotion giả định.

Furniture cho ΔMAPE điểm −0,00778 pp với CI 95% [−0,09980,+0,09072] pp: NEUTRAL. House orientation cho ΔMAPE +0,08586 pp, CI [−0,02038,+0,19966] pp; P95 APE +0,49723 pp và bốn trong năm fold xấu hơn: REGRESSIVE theo tiêu chí mô tả. Hai kết quả không có CI loại trừ 0; T00 vẫn là champion tạm thời, không phải kết luận đã thử hết mọi feature/model/reference.

CatBoost TASK23 lịch sử (`run_20261010T140000Z_luna`) có cohort/fold-manifest cùng kích thước nhưng đối chứng TASK21 recovered F2 và feature set F2-GEO-location-poi, CatBoost 500 iterations/depth 6, categorical trực tiếp, khác corrected T00 LightGBM 34 logical fields. TASK23 báo OOF ΔMAPE +0,28838 pp (CI [+0,00106,+0,59177] pp) và validation +0,34625 pp so TASK21 F2. Vì đối chứng, feature contract, estimator khác, số này không đo tác động CatBoost so corrected T00; không rerun CatBoost trong giai đoạn này do câu hỏi ưu tiên là single-field recovery, không phải benchmark estimator. Không dùng validation lịch sử như holdout mới.

Ba candidate liên tiếp chưa có gain đáng tin là điều kiện dừng lượt feature-recovery hiện tại theo quyết định điều phối; dừng không đồng nghĩa bão hòa mọi feature/reference/model. Với hiện trạng hai candidate đã phân tích, house/balcony phải được phân biệt riêng; chỉ chạy balcony nếu preflight code/input lineage được root chấp thuận. Nếu balcony không tạo gain đáng tin, báo backlog/hypotheses chưa thử thay vì kết luận model đã tối ưu toàn cục.

## Xác nhận cuối trên dữ liệu mới

Chỉ dùng acquisition tương lai chưa được mở nhãn. Trước khi release label: chốt snapshot/cohort manifest, code/config/environment/model hash; lọc duplicate/repost và mọi property-cluster overlap với development; xác định semantics giá asking-price, coverage/abstention và metric/CI; giữ label source tách khỏi pipeline dự báo. Đánh giá một lần trên cohort mới, báo cả coverage và mọi trường hợp abstain. Validation 949 và test 1.242 hiện có đều đã được quan sát trong lịch sử/không đủ điều kiện làm holdout confirmatory mới.

Không có ngưỡng promotion số học mới được đề xuất tại đây. OOF/cluster bootstrap mô tả bất định có điều kiện trên cohort/fold/fitting; không thay thế variation theo acquisition, thời gian hay phụ thuộc không gian/project.
