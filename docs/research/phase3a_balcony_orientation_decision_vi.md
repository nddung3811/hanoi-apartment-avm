# Phase 3A — khôi phục hướng ban công

## Phạm vi và nguồn dữ liệu

Ứng viên duy nhất khôi phục `listing_balcony_orientation` từ giá trị chuẩn hóa đã được duyệt ở `f1_values.listing_balcony_orientation`. Tám hướng la bàn được giữ riêng; ô trống tiếp tục là `UNKNOWN`. Không gộp nhóm, đặt ngưỡng hiếm, sửa mô hình hay thay các trường khác.

So sánh dùng 4.072 quan sát train và 3.921 cụm bất động sản trong đúng năm fold Group-OOF đã khóa. Có 2.185 giá trị hướng ban công được ghi nhận và 1.887 `UNKNOWN`. OOF của ứng viên khớp tập ID, fold, target, reference, support và donor scope với T00; đối chiếu từng giá trị hướng với ledger Phase 2E cho kết quả 0/4.072 khác biệt. Mỗi fold giữ nguyên 33/34 logical slot khác; không có query-cluster/donor overlap, và tất cả tám nhóm hướng đã xuất hiện trong outer fit. Không mở target validation/test hay nguồn query.

Candidate OOF SHA256 `b75a5dfae23d886091b15b4cc387aace3ef773e2c8bc71405a87db75ed34ff23`; fold audit `ec15ec4c3d03359a663e5a8d7a1d5c30cb959c788e394b85d2ded10c9c2500ca`; run manifest `77992d39a05de1f20c47cbe359e6929318733d94cf0f8246cf0fada0212f724f`. Phân tích tái lập từ script đã khóa input hash; không fit thêm.

## Kết quả tổng thể

Δ được tính là ứng viên trừ T00 trên cùng các dòng OOF; số âm có lợi cho ứng viên. Với các tỷ lệ, chênh lệch được ghi bằng điểm phần trăm (pp).

| Chỉ số | T00 | Hướng ban công | Δ |
|---|---:|---:|---:|
| MAPE | 11,5966% | 11,6453% | +0,0488 pp |
| MdAPE | 7,1819% | 7,0283% | −0,1535 pp |
| MAE | 790,990 triệu VND | 795,899 triệu VND | +4,909 triệu VND |
| RMSE | 2.897,178 triệu VND | 2.899,515 triệu VND | +2,337 triệu VND |
| P90 APE | 26,0025% | 25,7193% | −0,2832 pp |
| P95 APE | 34,9796% | 35,9395% | +0,9599 pp |
| Trong 10% | 62,0334% | 61,9106% | −0,1228 pp |
| Trong 20% | 84,3075% | 84,5285% | +0,2210 pp |
| Bias phần trăm có dấu | +0,5720% | +0,7685% | +0,1965 pp |
| R² | 0,844532 | 0,844281 | −0,000251 |

MAPE tăng nhẹ; MdAPE, P90 APE và độ bao phủ 20% tốt hơn, trong khi MAE, RMSE, P95, độ bao phủ 10%, bias và R² xấu hơn. Hai fold có MAPE tốt hơn và ba fold xấu hơn. 2.012 dòng giảm APE, 2.060 dòng tăng APE, không dòng nào hòa theo sai số APE.

Bootstrap theo cụm bất động sản dùng 2.000 lần lấy mẫu ghép cặp, seed 42; mỗi lần lấy lại cụm giữ nguyên mọi dòng trong cụm và bội số lấy mẫu. Khoảng dưới đây là percentile 95%; chúng mô tả độ bất định của chênh lệch trong cohort này, không phải ngưỡng ý nghĩa hay promotion.

| Chỉ số | Δ thực nghiệm | Trung bình bootstrap | CI 95% |
|---|---:|---:|---:|
| MAPE | +0,0488 pp | +0,0486 pp | [−0,0507; +0,1590] pp |
| MdAPE | −0,1535 pp | −0,1360 pp | [−0,3450; +0,0655] pp |
| MAE | +4,909 triệu VND | +4,872 triệu VND | [−4,499; +14,395] triệu VND |
| P95 APE | +0,9599 pp | +0,7759 pp | [−0,4770; +1,9497] pp |

CI MAPE chứa 0 và kết quả giữa các metric/fold không nhất quán. Không có bằng chứng về mức cải thiện đủ tin cậy để đổi T00.

## Nhóm hướng và độ phức tạp

| Giá trị | Số dòng | ΔMAPE |
|---|---:|---:|
| `UNKNOWN` | 1.887 | +0,0253 pp |
| N | 151 | −0,2685 pp |
| NE | 400 | +0,0658 pp |
| E | 147 | +0,1297 pp |
| SE | 672 | +0,1821 pp |
| S | 173 | +0,1443 pp |
| SW | 279 | −0,0292 pp |
| W | 75 | +0,7859 pp |
| NW | 288 | −0,1810 pp |
| Các hướng quan sát được | 2.185 | +0,0690 pp |

Các nhóm nhỏ, nhất là W, có ít cụm; đây là mô tả phân nhóm, không phải ước lượng tác động của hướng. Candidate one-hot tạo 9 cột hướng trong mỗi fold, tổng độ rộng encoded là 382–395 cột. Số split dùng các cột hướng cộng theo fold lần lượt là 459, 464, 480, 450 và 523. Control dùng saved states nên thời gian fit đối chứng không có; không so trực tiếp thời gian candidate với một lần fit control mới.

### Phân tầng theo support dự án trong outer fit

OOF JSONL không serialize `project_cluster_count_log1p`. Trường này được lấy bổ sung từ query raw matrix đã lưu của control T00, logical index 3; SHA của query matrix khớp audit trong cả năm fold và mọi ID/fold khớp candidate. Giá trị reconstructed `round(expm1(log1p_count))` khớp số nguyên trong sai số `1e-8`. Đây là số cụm dự án trong outer training pool tương ứng với từng query row. Nó khác support ô reference và số donor đủ điều kiện.

| Cụm dự án trong outer fit | Số dòng | Số cụm | MAPE T00 | MAPE ứng viên | ΔMAPE | P95 T00 | P95 ứng viên |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 476 | 459 | 29,5681% | 29,8176% | +0,2494 pp | 77,5052% | 73,8308% |
| 1–2 | 689 | 620 | 12,0038% | 12,1934% | +0,1896 pp | 32,9871% | 33,7335% |
| 3–5 | 882 | 854 | 8,9625% | 9,0217% | +0,0592 pp | 25,5132% | 25,7172% |
| 6+ | 2.025 | 1.988 | 8,3808% | 8,3299% | −0,0509 pp | 23,9611% | 24,2126% |

Các lát cắt nhỏ-support có ΔMAPE dương; nhóm 6+ có ΔMAPE âm nhưng P95 tăng nhẹ. Đây là mô tả cohort OOF, không xác lập quan hệ nhân quả hoặc lợi ích ổn định ngoài mẫu. Bằng chứng và hash đầy đủ trong [project-support context JSON](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/project_support_context_diagnostics_v2.json), [analysis manifest v2](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/project_support_analysis_manifest_v2.json), và [nguồn context manifest v2](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/project_support_context_manifest_v2.json). Reference selected-cell support và donor-pool support vẫn được giữ thành các nhóm riêng.

Artifact nhóm và bối cảnh: [paired OOF metrics](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/paired_oof_analysis.json), [context diagnostics](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/feature_context_diagnostics.json), [analysis manifest](../../reports/avm/phase3a_field_recovery/run_20261012/balcony_orientation/analysis/candidate_attempt_001/manifest.json).

## Quyết định

Phân loại: **NEUTRAL — chưa có cải thiện đủ tin cậy**. T00 tiếp tục là mô hình chuẩn. Đây là ứng viên thứ ba liên tiếp không cho thấy mức tăng đủ tin cậy theo quy tắc dừng đã khóa; dừng vòng thử nghiệm feature recovery hiện tại. Kết quả này không chứng minh mô hình đã bão hòa toàn cục, không bác bỏ mọi cách biểu diễn khác và không xác nhận chất lượng vật lý của hướng ban công.

Đánh giá vẫn có giới hạn của train Group-OOF và các giá rao không phải giá giao dịch. Xác nhận sau cùng cần cohort tương lai chưa từng dùng, sàng lọc trùng căn/cụm với tập phát triển, khóa code/config/môi trường trước khi mở nhãn và chỉ đánh giá một lần. Không dùng lại validation/test đã lộ để chọn phương án.
