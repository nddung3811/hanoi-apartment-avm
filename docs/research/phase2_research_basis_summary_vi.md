# Phase 2 — Tóm tắt research basis

Phạm vi đã dừng ở diagnostics/research basis. Không bật lại bảy trường `UNKNOWN`, không đổi reference/preprocessing/model, không fit candidate, tuning hay chọn feature; validation/test chỉ là dữ liệu chẩn đoán. Baseline OOF corrected-T00 được chạy năm outer folds đã khóa theo ủy quyền để tạo bộ tham chiếu còn thiếu; không có fit candidate hay experiment Phase 3.

## 1. 2A — Cohort EDA và test sai kỳ vọng

Test cũ đòi 80 dòng trong khi fixture hiện tại từ `tests/test_snapshot_ab.py::_rows` tạo 120 ID sạch `obs-0..obs-119`; cohort builder hiện giữ đủ 120 và chia B thành 78/18/24. EDA `rows` đếm số dòng đầu vào, không phải số eligible của cohort. Không có manifest/expected-ID list gắn với test và các file liên quan không có lịch sử Git để chứng minh từng tồn tại 80 ID. Vì vậy phân loại là **stale literal test expectation theo fixture/API hiện tại**; không thể khẳng định nguồn gốc lịch sử của 40 ID thiếu hay đổi cohort trước đây. `obs-80..obs-119` chỉ là phép dựng minh họa theo cardinality, không phải ID lịch sử đã xác nhận. Không có bằng chứng Phase 1 làm thay đổi đường xử lý này.

Test được sửa để so `result["rows"]` với `len(rows)`, xác nhận hợp các ID partition đúng bằng input IDs và tổng partition bằng `eligible_rows`; không ép cohort về 80. Chi tiết và giới hạn truy nguyên: [báo cáo 2A](phase2_2a_cohort_report.md), [trace JSON](../../reports/avm/phase2_research_basis/run_20261011/2a_cohort/cohort_trace.json) (SHA-256 `4eb9bd17eb7ed8060740c50b188210c511bb0e47019f7c29540dd971725415da`). Target test trước đó đạt 1 passed; full suite cuối bên dưới đạt 950 passed.

## 2. 2B — Reference dependence corrected-T00

Phạm vi là 4.072 train observations với năm fold Group-OOF cố định; query property cluster bị loại khỏi model/preprocessor fit và reference donor pool. Validation 949 và test 1.242 không dùng cho chọn model. Không có corrected-T00 OOF lịch sử đủ điều kiện để so prediction parity; đây là OOF baseline mới theo semantics/config đóng băng, không phải đối chiếu OOF lịch sử.

| Chỉ số | Reference R | Model F |
|---|---:|---:|
| MAE | 804,31 triệu VND | 790,99 triệu VND |
| MAPE | 12,1206% | 11,5966% |
| MdAPE | 6,9265% | 7,1819% |
| Bias phần trăm có dấu | +3,0946% | +0,5720% |
| P90 / P95 APE | 24,8907% / 37,6795% | 26,0025% / 34,9796% |
| APE ≤20% | 85,3880% | 84,3075% |

MAPE giảm 0,524 điểm phần trăm, nhưng cải thiện không đồng đều: model cải thiện reference trên 1.969/4.072 dòng (48,35%) và làm xấu hơn trên 2.103 (51,65%). Các cờ hướng điều chỉnh được phép chồng lấp: 2.342 dòng đi đúng hướng, 1.566 đi đúng hướng nhưng chưa đủ, 377 vượt qua sai số reference ban đầu; trong 761 dòng reference đã có APE ≤5%, model đổi dự đoán đáng kể mà không cải thiện theo định nghĩa đã khóa. Ở bin reference <5%, MAPE tăng 2,316%→5,286% và 69,55% dòng xấu đi; các bin lỗi reference cao cải thiện thường xuyên hơn. Fallback project MAPE 8,832%→9,218%; city+district 35,987%→29,288%; city/global lần lượt chỉ có n=10/3 nên không khái quát. Support count riêng lẻ không tạo xu hướng đơn điệu; nhóm >10 vẫn có MAPE reference cao 16,638%.

Donor dispersion có tương quan mô tả: IQR với APE reference ρ=.290 và độ lớn hiệu chỉnh log ρ=.259; donor MAD lần lượt .288/.265. Area similarity, bedroom similarity, same-project share và strict listing-valid geodistance cũng có các thống kê/correlation kèm coverage trong bảng máy. Đây là tương quan hồi cứu chưa điều chỉnh confounding, không chứng minh nhân quả hay information gain độc lập. Selected donor cell được kiểm tra khớp support và median reference ở cả 4.072 dòng; không có query-donor overlap. Tọa độ chỉ nhận khi provenance listing-valid đủ điều kiện.

Grouped SHAP dùng model wrapper `predict(pred_contrib=True)`; sai số cộng tối đa là `9.59e-14` raw log-price với ngưỡng kiểm tra `1e-6`. Bốn nhóm chính rời nhau phủ đủ 34 logical features; `district_missing` thuộc nhóm categorical/project. Nhóm phụ missing/reliability chồng lấp có chủ ý ở `district_missing`, support và fallback. Mean absolute contribution được tính sau khi cộng encoded contribution về logical feature theo từng dòng, rồi lấy mean absolute theo logical field. SHAP mô tả attribution của model, không phải phần trăm hay quan hệ nhân quả. Perturbation ±5%/±10% dịch đồng thời hai input reference-derived; prediction cơ sở tái tạo OOF và elasticity có phân bố theo fallback/support. Các bảng đủ A–H và từng dòng nằm trong [báo cáo 2B](phase2_2b_reference_audit.md), [reference audit JSON](../../reports/avm/phase2_research_basis/run_20261011/2b_reference/reference_audit_summary.json), [donor reliability JSON](../../reports/avm/phase2_research_basis/run_20261011/2b_reference/donor_reliability_summary.json), [perturbation JSON](../../reports/avm/phase2_research_basis/run_20261011/2b_reference/reference_perturbation_summary.json), [grouped SHAP JSON](../../reports/avm/phase2_research_basis/run_20261011/2b_reference/grouped_shap_summary.json), cùng các JSONL tương ứng.

OOF nguồn không bị sửa trong diagnostics. Hashes: `oof_predictions.jsonl` `b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58`; `fold_audit.json` `82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e`; `manifest.json` `bbf87e9a9644290e0d68dc90f0ef547413a0a11c41e328e3bf41d4cfd98b829e`; `fold_states.joblib` `4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee`. SHAP summary SHA-256 `96824e5df7a662b49d908a3ae0d2b8df18378087f0ebe0a280d1fb96be572f96`; SHAP row artifact `2f3ec4887f444ffe3a0d4be07260908235a17590e346a4edd7dd9422b4f255bb`; reference summary `ab1c05ce984261556ee0e6890cc63cee779a94215a17a95e155ebce19585fa06`.

## 3. 2C — Baseline variability và promotion basis

Đây là cùng OOF 4.072 dòng, 3.921 property clusters. Reproduction exact của Phase 1 là khả năng tái lập kỹ thuật; config LightGBM đã khóa `random_state=42`, `n_jobs=1`, `deterministic=true`, `force_col_wise=true`, subsampling và column sampling tắt. Không chạy seed lặp và không tuyên bố empirical seed SD bằng 0. Năm fold là partition mô tả, không phải năm thí nghiệm độc lập.

| Metric | OOF | CI percentile 95% theo property cluster |
|---|---:|---:|
| MAE | 790,99 triệu VND | 705,11–917,38 triệu VND |
| MAPE | 11,5966% | 11,0933–12,1203% |
| MdAPE | 7,1819% | 6,8452–7,5106% |
| P95 APE | 34,9796% | 33,0548–37,8503% |

Bootstrap: 2.000 resamples, seed 42, percentile 95%; lấy cụm có hoàn lại và giữ mọi dòng của cụm, kể cả multiplicity; cùng lượt rút cụm dùng cho các metric. Không mô hình hóa phụ thuộc không gian/project giữa các cluster, nên CI có thể hẹp. Chi tiết N/cụm, metric, city và fallback từng fold nằm trong [JSON 2C](../../reports/avm/phase2_research_basis/run_20261011/2c_variability/baseline_variability.json) (SHA-256 `ae2ee215a8623364085528fa4bf5b0c7a66745942bda024be6225ec085854e5d`) và [báo cáo 2C](phase2_2c_variability_report.md).

Đề xuất quyết định cho tương lai: `Δ = loss(candidate) − loss(control)` trên cùng OOF IDs; Δ<0 là tốt hơn. “Đáng điều tra” cần point Δ<0 cùng cơ chế và bằng chứng độ phủ. Cổng OOF đề xuất yêu cầu upper 95% CI(Δ)<−δ_practical và upper CI delta cho từng tail/subgroup ≤τ; thiếu N/coverage thì defer. `δ_practical`, `τ`, N tối thiểu và ngân sách độ phức tạp chưa có cơ sở số trong baseline, cần hiệu chuẩn theo chi phí nghiệp vụ/rủi ro trước khi thử candidate. Không lấy CI baseline tuyệt đối làm sàn nhiễu của paired delta. Mọi promotion cần holdout tương lai mới, chưa mở; validation/test hiện tại chỉ chẩn đoán.

## 4–5. Giả thuyết xếp hạng và thí nghiệm kiểm soát (đều chưa chạy)

Các mức information gain/độ phức tạp dưới đây là định tính, không phải điểm đo hay promotion threshold.

| Hạng | Giả thuyết / bằng chứng | Information gain dự kiến; độ phức tạp; leakage risk | Phép đo kiểm soát đề xuất |
|---:|---|---|---|
| 1 | Độ phân tán tương đối của donor trong selected cell cung cấp tín hiệu tin cậy reference ngoài support count. Bằng chứng: IQR ρ=.290 với reference APE; support >10 vẫn có MAPE reference cao. | Cao nhất trong các câu hỏi có thể thử kế tiếp; thấp–vừa; thấp nếu donor pool và hash khóa đúng. Incremental gain chưa chứng minh. | **Chỉ một candidate, một cột** `relative_donor_iqr=(Q75−Q25)/median(ppsqm)`. Giữ model/config/remaining inputs T00 nguyên trạng. Tính cho từng hàng train bằng nested cross-fit donor pool loại property cluster của hàng; OOF query dùng đúng fold fit pool. So paired trên cùng IDs/folds với T00 bằng cluster bootstrap; báo coverage/support, subgroup/tail. Nếu qua cổng research, xác nhận sau này trên holdout tương lai chưa mở. Chưa chạy.
| 2 | Tỷ lệ donor cùng project có thể bổ sung tính tương đồng nội-cell. Bằng chứng: tương quan mô tả với độ lớn điều chỉnh log ρ=−.373. | Vừa; thấp–vừa; thấp với cùng donor gating, nhưng nguy cơ lặp lại project identity hiện có. | Sau khi hạng 1 được đánh giá riêng, thử duy nhất `same_project_share`, cùng nested/outer fold-safe construction, cùng paired IDs/metrics/bootstrap; không ghép với IQR trong candidate này. Chưa chạy.
| 3 | Sai số phụ thuộc fallback tier; nhóm city/global còn ít dữ liệu để kết luận. Bằng chứng: city+district lỗi cao nhưng cải thiện trung bình; city n=10, global n=3. | Information gain qua giám sát/thu thập dữ liệu; độ phức tạp thấp; leakage thấp. Đây là **diagnostic/data coverage**, không phải candidate. | Không fit candidate: báo n/clusters, uncertainty và coverage theo tier trên các tập tương lai; ưu tiên thu thêm dữ liệu cho tier ít mẫu trước mọi kết luận/chỉnh sửa. Chưa chạy.
| 4 | Một hàm hiệu chỉnh residual có điều kiện theo độ tin cậy có thể giảm thay đổi không cần thiết khi reference tốt. Bằng chứng: reference APE<5% có MAPE 2,316% nhưng final 5,286%, và 761 dòng reference tốt bị thay không cải thiện. | Information gain tiềm năng cao nhưng bằng chứng cơ chế chưa đủ; độ phức tạp cao; leakage/model-selection risk cao hơn do cần khóa hàm/fit trong folds. | Chỉ ở vòng sau IQR: đề xuất `w=sigmoid(b0+b1*log1p(relative_donor_iqr))`; `F_gate=exp((1−w)logR+wlogF)`. Ước lượng `b0,b1` chỉ từ inner-OOF predictions/labels thuộc outer fit, loại outer query; objective MALE. Optimizer/bounds, tiêu chí và holdout phải khóa trong protocol Phase 3 trước khi chạy; hiện chưa đủ protocol và không chạy. |
| 5 | Listing-valid geodistance có thể mô tả tương đồng không gian bổ sung. Bằng chứng: coverage 3.519/4.072 và rho=.162 với reference APE. | Thấp hơn do coverage/confounding; vừa; leakage thấp nếu chỉ dùng listing-valid coords, nhưng coverage-selection risk. | Nếu được ưu tiên về sau, thử đúng một scalar: median khoảng cách listing-valid từ subject tới donor trong selected pool. Tính train bằng nested pool loại cluster; outer query dùng fold fit pool. Khóa trước nhánh missingness; giữ cùng coverage/control comparison, paired trên cùng fold IDs và cùng cluster-bootstrap. Không thay bằng proxy tọa độ hay giá trị suy diễn. Cần protocol và holdout trước khi chạy; hiện chưa chạy. |

**Thí nghiệm duy nhất được đề xuất chạy đầu tiên (chưa được chạy):** hạng 1, chỉ thêm relative donor IQR như cột mới theo phép tính nested/outer donor pool đã nêu. Không thêm residual gate, same-project share hay bất kỳ feature nào khác trong cùng candidate. Yêu cầu hiệu chuẩn `δ_practical`/`τ`, protocol khóa trước và holdout tương lai trước khi xem xét promotion.

## 6. Kiểm tra và trạng thái kết thúc

- Target test 2A: 1 passed; Phase2 variability/diagnostic tests được agent sở hữu báo 6 passed và Ruff pass.
- Full suite cuối sau các sửa 2B: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider` — **950 passed in 51.58s**.
- SHAP code assert bốn primary group union bằng toàn bộ 34 logical feature và pairwise-disjoint; secondary missing/reliability overlap được khai báo. Summary/artifact hashes đã kiểm tra thực tế.
- Phase 2 dừng tại đây. Không candidate nào được tạo/chạy, không quyết định promotion; cần review của chủ sở hữu trước Phase 3.
