# Phase 2C — mức biến thiên baseline corrected T00

## Phạm vi và nguồn OOF

Phân tích chỉ dùng 4.072 dự đoán Group-OOF trên **train** của corrected T00.
OOF được fit mới theo năm fold outer đã khóa vì không có OOF corrected-T00 cũ
đủ điều kiện dùng lại. Đây là năm fit baseline đã được ủy quyền, không phải
candidate hay thử nghiệm nhiều seed. Báo cáo không dùng 949 validation hay
1.242 test.

Artifact Luna B: [manifest.json](../../reports/avm/phase2_research_basis/run_20261011/oof/manifest.json),
[oof_predictions.jsonl](../../reports/avm/phase2_research_basis/run_20261011/oof/oof_predictions.jsonl),
[fold_audit.json](../../reports/avm/phase2_research_basis/run_20261011/oof/fold_audit.json).
SHA-256: OOF `b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58`;
fold audit `82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e`;
outer fold manifest `549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856`.
Train ID hash `ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3`.

Kiểm tra độc lập xác nhận 4.072 ID duy nhất, danh sách và hash ID query khớp
ở cả năm fold, hash ID fit khớp, và query cluster không trùng tập
fit/preprocessor/reference donor pool. Mỗi dòng OOF ghi
`query_cluster_excluded=true` và `donor_overlap_count=0`. Manifest ghi 5 lần
fit, 0 dòng validation và 0 dòng test.

## Phân biệt bốn nguồn biến thiên

### A. Biến thiên tái lập

Lần replay corrected-T00 Phase 1 khớp chính xác matrix, predictions và metrics.
Đây là **khả năng tái lập kỹ thuật**, không phải ước lượng bất định tổng quát
hóa và không thay thế phân tích train OOF ở đây.

### B. Tính ngẫu nhiên của mô hình

Config LightGBM T00 đã khóa dùng `random_state=42`, `n_jobs=1`,
`deterministic=true`, `force_col_wise=true`, `subsample=1.0`,
`subsample_freq=0`, và `colsample_bytree=1.0`. Manifest khớp anchor.
Theo cấu hình đã khóa, không kỳ vọng biến thiên do seed; không chạy thêm fit
seed dư thừa. SD/range thực nghiệm theo seed vì vậy **chưa được ước lượng**;
không kết luận phương sai đo được bằng 0.

### C. Biến thiên giữa các fold cố định

Metrics tính trên các dòng OOF của từng fold; MAPE/MdAPE/P95 APE là tỷ lệ,
MAE là VND. Bảng đầy đủ số lượng/tỷ trọng theo từng thành phố và fallback của
mỗi fold nằm trong [baseline_variability.json](../../reports/avm/phase2_research_basis/run_20261011/2c_variability/baseline_variability.json)
(SHA-256 `ae2ee215a8623364085528fa4bf5b0c7a66745942bda024be6225ec085854e5d`).

| Fold | Dòng OOF | Cụm căn | MAE (VND) | MAPE | MdAPE | P95 APE | Dòng theo fallback: project / city+district / city / global |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 801 | 785 | 752,093,509 | 12.4951% | 7.1969% | 35.9591% | 699 / 99 / 2 / 1 |
| 1 | 837 | 784 | 603,406,994 | 10.4728% | 6.6673% | 32.6163% | 744 / 88 / 3 / 2 |
| 2 | 808 | 784 | 768,001,380 | 11.9248% | 7.1856% | 35.2154% | 714 / 94 / 0 / 0 |
| 3 | 812 | 784 | 1,067,056,141 | 11.7196% | 7.3013% | 36.7070% | 719 / 90 / 3 / 0 |
| 4 | 814 | 784 | 769,579,424 | 11.4193% | 7.7763% | 33.1001% | 720 / 92 / 2 / 0 |

Fold 1 có MAPE và MAE thấp nhất; fold 3 có MAE và P95 APE cao nhất. Thành phần
thành phố thay đổi giữa các fold (JSON lưu đủ số lượng/tỷ trọng), nên chênh lệch
này chỉ mang tính mô tả, không xác định nguyên nhân. Năm fold là các phân vùng
cố định, không phải năm thử nghiệm độc lập; không chạy Group split lặp.

### D. Bất định lấy mẫu theo cụm căn

Metrics OOF tổng thể là MAE **790.989.908 VND**, MAPE **11,5966%**, MdAPE
**7,1819%**, và P95 APE **34,9796%** trên 4.072 observation và 3.921 cụm căn.

Bootstrap dùng 2.000 mẫu lặp, seed 42, khoảng percentile 95%. Mỗi lần lấy mẫu
3.921 cụm căn có hoàn lại, giữ mọi observation của cụm được chọn và giữ số lần
lặp của các cụm. Cùng một lượt rút cụm được dùng cho mọi metric baseline trong
mỗi resample. Metrics có trọng số theo observation, đồng thời giữ cấu trúc số
dòng bên trong từng cụm.

| Metric | Ước lượng OOF | Bootstrap 2,5% | Trung vị bootstrap | Bootstrap 97,5% |
|---|---:|---:|---:|---:|
| MAE (VND) | 790,989,908 | 705,108,284 | 786,294,385 | 917,380,208 |
| MAPE | 11.5966% | 11.0933% | 11.5943% | 12.1203% |
| MdAPE | 7.1819% | 6.8452% | 7.1819% | 7.5106% |
| P95 APE | 34.9796% | 33.0548% | 35.0244% | 37.8503% |

Khoảng dùng phương pháp percentile, không phải BCa. Phương pháp giả định các
cụm căn là đơn vị lấy mẫu có thể hoán đổi. Tương quan dư theo dự án hoặc địa lý
có thể làm khoảng quá hẹp; bootstrap này không mô hình hóa phân cấp không gian
hay dự án. Có thể dùng cùng lượt rút cụm để tính delta ghép cặp giữa candidate
và control sau này; báo cáo này chưa tính delta nào.

## Cơ sở promotion — chỉ là đề xuất

Phase 2 chưa hiệu chỉnh hay áp dụng cổng promotion. Cổng tương lai cần được
định trước khi chạy candidate, dùng cùng ID Group-OOF cố định, delta bootstrap
ghép cặp theo cụm căn và guardrail cho đuôi/phân nhóm.

- **Đáng nghiên cứu tiếp:** cần giả thuyết có cơ chế rõ và tín hiệu OOF gắn với
  nhóm/câu hỏi cụ thể, đủ để biện minh cho phép đo có kiểm soát kế tiếp. Không
  đặt một mức tăng phần trăm chung tùy ý.
- **Đưa candidate qua cổng OOF:** định trước metric chính và mức cải thiện tối
  thiểu có ý nghĩa theo chi phí sử dụng; dùng khoảng tin cậy delta ghép cặp theo
  cùng lượt bootstrap cụm. Delta cần có hướng cải thiện và vượt mức tối thiểu
  đã định. Không dùng độ rộng khoảng baseline tuyệt đối làm “nhiễu” cho delta:
  hai khoảng này không phải cùng đại lượng.
- **Đuôi và phân nhóm:** định trước metric guardrail và giới hạn không thua kém
  theo chi phí thực tế, dùng delta ghép cặp trên đúng các observation/clusters.
  Khoảng baseline hiện tại cho biết độ chính xác của metric đơn lẻ nhưng chưa
  cho biết độ chính xác delta candidate-control.
- **Chi phí độ phức tạp:** ghi trước yêu cầu dữ liệu mới, độ phủ, bảo trì,
  khả năng diễn giải và chi phí vận hành; chỉ so với lợi ích đã định.
- **Promotion cuối cùng:** cần holdout mới, chưa mở và phù hợp mục đích sử dụng.
  Validation/test cũ đã lộ và chỉ là phạm vi chẩn đoán.

Khoảng 95% baseline đo được có độ rộng: MAE khoảng 212,3 triệu VND, MAPE 1,027
điểm phần trăm, MdAPE 0,665 điểm và P95 APE 4,796 điểm. Đây là giới hạn độ
chính xác mô tả baseline; **không** phải ngưỡng cải thiện hay sàn nhiễu của
delta. Độ chính xác của delta chỉ tính được khi có cặp dự đoán control/candidate
trên cùng OOF ID và cùng lượt bootstrap cụm.

Delta bootstrap candidate/control và ngưỡng số theo chi phí hiện chưa được tính
hoặc phê duyệt. Phase 2C dừng tại đây; không chạy candidate.


### Quy tắc quyết định vận hành đề xuất (chưa áp dụng)

Quy ước Δ = loss(candidate) − loss(control) trên cùng các ID OOF; Δ < 0 là tốt hơn. Dùng cùng lượt bootstrap cụm cho hai mô hình và lấy CI percentile của các delta ghép cặp.

- **Đáng điều tra:** điểm ước lượng Δ < 0 cho metric chính *và* có cơ chế đã nêu trước cùng bằng chứng về độ phủ (nhóm/đối tượng được tác động); đây chỉ cho phép một phép đo candidate có kiểm soát, chưa phải promotion.
- **Qua cổng promotion OOF:** cận trên CI 95% của delta metric chính phải < −δ_practical, trong đó δ_practical > 0 là cải thiện tối thiểu có ý nghĩa theo chi phí nghiệp vụ và phải được ấn định trước. Đồng thời, cận trên CI của delta ở từng metric đuôi/phân nhóm bảo vệ phải ≤ τ theo ngân sách suy giảm đã định trước. Không đặt giá trị số δ_practical hoặc τ trong báo cáo này vì baseline đơn lẻ không thể nhận dạng các ngưỡng đó.
- **Cỡ mẫu/độ phủ không đủ:** hoãn quyết định cho tới khi có số quan sát/cụm đủ theo kế hoạch phân tích đã định trước; không diễn giải CI rộng thành bằng chứng an toàn hoặc có hại.
- **Độ phức tạp:** khai báo trước ngân sách triển khai/bảo trì, dữ liệu mới, độ phủ và khả năng diễn giải; chỉ cân nhắc nếu lợi ích vượt ngưỡng thực dụng đã định.
- **Promotion cuối:** vẫn cần một holdout tương lai mới, chưa mở, phù hợp mục đích sử dụng và cổng được định trước. Validation/test hiện có đã lộ chỉ dành cho chẩn đoán.

Không suy ra δ_practical, τ, mức N/cụm tối thiểu hay mức độ bao phủ từ CI baseline tuyệt đối trong báo cáo: chúng cần chi phí sai số theo mục đích sử dụng, ngân sách rủi ro đuôi và phân nhóm, cùng kế hoạch power/precision. CI baseline mô tả độ bất định của metric control; nó **không** phải sàn nhiễu của delta ghép cặp. Độ bất định delta chỉ được ước lượng từ dự đoán candidate/control ghép cùng ID và cùng lượt bootstrap cụm.
