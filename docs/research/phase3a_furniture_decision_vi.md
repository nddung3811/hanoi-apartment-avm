# Phase 3A — quyết định về `listing_furniture`

## Kết luận

**NEUTRAL; T00 tiếp tục là champion.** Candidate chỉ khôi phục đúng một logical slot `listing_furniture`; 33 slot khác, config T00, reference, 4.072 ID/fold cố định giữ nguyên. Năm fold là partition của một Group-OOF, không phải năm lần thử độc lập. Chỉ nhãn train OOF được dùng; không mở nhãn validation/test.

MAPE điểm giảm 0,00778 điểm phần trăm (pp), nhưng CI bootstrap 95% bao gồm cải thiện lẫn suy giảm. Metric khác và nhóm con không cho thấy cải thiện ổn định. Đây là kết luận cho biến thể này, không chứng minh claim nội thất không có giá trị.

## Kết quả toàn mẫu

| Metric | T00 | Furniture | Δ điểm Furniture − T00 | Bootstrap mean Δ; CI 95% |
|---|---:|---:|---:|---:|
| MAPE | 11,5966% | 11,5888% | −0,00778 pp | −0,00654 pp; [−0,09980; +0,09072] pp |
| MdAPE | 7,1819% | 7,2232% | +0,04129 pp | +0,04857 pp; [−0,13616; +0,23860] pp |
| MAE | 790.989.908 VND | 795.352.508 VND | +4.362.600 VND | +4.333.583 VND; [−5.512.621; +13.856.448] VND |
| RMSE | 2.897.177.826 VND | 2.863.176.871 VND | −34.000.954 VND | Không bootstrap |
| P90 APE | 26,0025% | 25,9329% | −0,06952 pp | Không bootstrap |
| P95 APE | 34,9796% | 35,2912% | +0,31154 pp | +0,21805 pp; [−1,03449; +1,39620] pp |
| Trong 10% | 62,0334% | 62,1071% | +0,07367 pp | Không bootstrap |
| Trong 20% | 84,3075% | 84,4057% | +0,09823 pp | Không bootstrap |
| Signed percentage bias | +0,5720% | +0,6129% | +0,04092 pp | Không bootstrap; lệch xa zero hơn |

Δ điểm là chênh lệch metric tính trên toàn bộ OOF. Bootstrap mean và CI là thống kê thứ cấp từ 2.000 mẫu bootstrap theo cluster; riêng P95, empirical point Δ là +0,31154 pp, còn bootstrap mean là +0,21805 pp. Đây là hai ước lượng khác nhau. CI percentile được tính trên phân phối bootstrap, không phải CI quanh con số bootstrap mean theo một mô hình khác.

Bootstrap paired theo `property_cluster_id`, cùng 2.000 lần rút mẫu cho hai nhánh, seed 42; giữ mọi dòng trong cluster và lặp dòng khi cluster được rút lặp. N=3.921 clusters. CI mô tả bất định lấy mẫu có điều kiện theo tập ID/fold/model, không phải kiểm định ý nghĩa thống kê hay quy tắc promote.

## Độ ổn định và nhóm claim

MAPE giảm ở 3/5 fold, tăng ở 2/5 fold; delta theo fold lần lượt +0,20258, +0,08755, −0,14649, −0,05814 và −0,12490 pp. Fold cố định không phải các lần thử độc lập.

| Nhóm claim | Dòng / cluster | ΔMAPE pp | ΔP95 APE pp |
|---|---:|---:|---:|
| Có claim (gộp bốn giá trị biết) | 3.285 / 3.154 | +0,00881 | +0,44367 |
| `UNKNOWN` | 787 / 768 | −0,07706 | −0,44410 |
| `fully_furnished` | 1.985 / 1.888 | −0,00537 | +0,55884 |
| `basic_furnishing` | 1.068 / 1.039 | −0,02966 | −0,33806 |
| `unfurnished` | 166 / 166 | +0,17123 | +0,88550 |
| `furnished_unspecified` | 66 / 64 | +0,64953 | +2,09950 |

Lợi ích tập trung ở UNKNOWN/basic; nhóm claim đã biết gộp lại hơi xấu hơn, hai nhóm nhỏ có point estimate xấu hơn. Nhóm nhỏ chưa đủ cơ sở cho kết luận riêng. Claim listing không phải kiểm kê căn hộ; không suy nhân quả từ các nhóm.

Ở cấp dòng, APE giảm 2.034 dòng, tăng 2.038, hòa 0 trong dung sai `1e-12`. P95/P99 APE candidate 35,29%/67,45%, control 34,98%/66,83%. City-project groups cải thiện/xấu nhất chủ yếu chỉ 1–2 clusters nên chỉ dùng để khoanh vùng rà soát.

## Mức sử dụng, giới hạn và lineage

Hậu kiểm ánh xạ chính xác logical slot thứ 26 vào `categorical__x26_*` theo encoded names/preprocessor đã lưu. Cả năm dummy có mặt trong năm fold; split count [454, 404, 445, 453, 477]. Điều này cho biết booster đã dùng cột furniture, không đo đóng góp dự báo hoặc chứng minh lợi ích nhân quả. Hậu kiểm chỉ bổ sung metadata, không thêm fit/đổi prediction.

Chi tiết nhóm city/project, quantile target train-only, diện tích, residual, missingness, outer-fit project support, selected-cell reference support và donor-pool support nằm trong [paired OOF](../../reports/avm/phase3a_furniture_recovery/run_20261011/analysis/candidate_attempt_003/paired_oof_analysis.json) và [residual context](../../reports/avm/phase3a_furniture_recovery/run_20261011/analysis/candidate_attempt_003/error_context_diagnostics.json). Ba loại support là các đại lượng riêng. Residual association không nhận diện lỗi nguồn/parser/unit.

Control OOF được tái sử dụng; runtime huấn luyện đối chứng không có để so trực tiếp. Validation 949 dòng đã được quan sát trong các phân tích lịch sử, không phải holdout mới; nhãn test 1.242 dòng không mở. Xác nhận cuối cần cohort thu thập về sau, lọc trùng property-cluster với development, đóng băng model/config/code trước khi mở nhãn, đánh giá một lần và báo coverage/abstention cùng lỗi.

CatBoost lịch sử TASK23 (`run_20261010T140000Z_luna`) dùng cùng kích thước cohort được báo cáo (4.072 train/3.921 clusters; 949 validation/905 clusters) và cùng fold-manifest hash `549c3f…`, nhưng trả lời câu hỏi khác: primary control là TASK21 recovered F2, feature set `F2-GEO-location-poi`, CatBoost 500 iterations/depth 6, categorical trực tiếp dạng string (không OHE); corrected T00 hiện tại là LightGBM với feature contract 34 cột logical và đối chứng OOF lưu riêng. Run TASK23 ghi OOF ΔMAPE +0,28838 pp (CI95 [+0,00106; +0,59177] pp) và validation ΔMAPE +0,34625 pp so với TASK21 F2; status `HOLD_OR_TRADEOFF`. Vì khác model/feature/control, số đó không ước lượng tác động furniture so với T00. Validation 949 dòng đã được chấm trong báo cáo lịch sử; không dùng làm holdout mới. Manifest ghi không đọc test target.

Theo quyết định điều phối, bước kế tiếp chỉ thử `listing_house_orientation` so với T00 gốc, không kèm furniture. Dùng đúng `f1_values.listing_entrance_orientation`, giữ riêng tám hướng la bàn và `UNKNOWN`; Phase 2E ghi nhận 2.095 train đã biết. Furniture chưa đủ để promote nhưng không bác bỏ giả thuyết hướng nhà độc lập.

**Lineage:** candidate OOF SHA-256 `a2e1f1da321d124867c1033f5ebc30ac044b0aeb216f87c84bee0a81bb4141c0`; control OOF `b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58`; hậu kiểm encoded mapping `876b3ba37fe1b6334a21752958b1c75637ff567273fe19129601660c7c75b2ab`; paired report `353efa79be5ad431cb3e9a2d0e7869228687210473d9dd2a8131504befa3dce6`; residual context `fffb864cdc8d83b39444059546be2327c484e8a033c32de9636ccbb037ee1546`. 5 candidate fits; analysis không fit control.
