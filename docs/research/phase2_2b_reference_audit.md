# Phase 2B: kiểm toán mức phụ thuộc vào reference của corrected-T00

## Phạm vi và khả năng tái lập

Đây là kiểm toán mô tả, chỉ dùng train: đúng 4.072 quan sát trong manifest GroupKFold năm fold đã khóa. Mỗi dự đoán OOF thuộc về một mô hình mà property cluster của dòng đó bị loại khỏi tập fit, preprocessing và reference donor. Năm outer-fold fits dùng nguyên cấu hình T00 đã khóa; validation (949 dòng) và test (1.242 dòng) không được dùng. Không fit candidate. Đây là OOF mới tái lập từ corrected-T00; không tìm thấy OOF corrected-T00 cũ để đối chiếu từng dự đoán.

OOF nằm tại `reports/avm/phase2_research_basis/run_20261011/oof/`:

| Artifact | SHA-256 |
|---|---|
| `oof_predictions.jsonl` | `b50f7938a2405f3396d5169516528f11576e75f563fa678399a1a35940ea4a58` |
| `fold_audit.json` | `82f659009a1b62f6cc20cd9a655c287ccbb564c00ec2b73d7232af6900edba0e` |
| `fold_states.joblib` | `4c1ddd89d492aa2f31f831f800b73f9e8e1d27e3da0a159e58c5d2eb261091ee` |

SHA-256 của fold manifest đã khóa là `549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856`; SHA-256 canonical của tập train IDs đã sắp xếp là `ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3`. Kiểm tra membership cho thấy query cluster không có trong model/preprocessor fit hoặc donor pool của fold tương ứng; nested training OOF reference cũng loại query cluster khỏi donor pool. Với cả 4.072 dòng, donor membership, support và median giá/m² khớp đúng selected cell của `ReferenceIndex`. Artifact OOF dùng làm đầu vào diagnostics chỉ đọc; nested audit được ghi sang sidecar riêng.

## Kết quả

Ký hiệu `R = diện tích × giá reference/m²`, `F` là dự đoán OOF corrected-T00 và `Y` là giá asking quan sát được. Trên log-price: `log(F/Y) = log(R/Y) + log(F/R)`, trong đó `log(F/R)` là mức điều chỉnh từ reference.

| Chỉ số (n=4.072) | R | F |
|---|---:|---:|
| MAE | 804,31 triệu VND | 790,99 triệu VND |
| MAPE | 12,121% | 11,597% |
| MdAPE | 6,926% | 7,182% |
| Bias phần trăm có dấu | +3,095% | +0,572% |
| P90 APE | 24,891% | 26,002% |
| P95 APE | 37,680% | 34,980% |
| Tỷ lệ APE ≤20% | 85,388% | 84,307% |

MAPE giảm 0,524 điểm phần trăm, nhưng MdAPE, P90 APE và tỷ lệ trong 20% xấu đi. Mức thay đổi không đồng đều theo các chỉ số.

So sánh APE từng dòng `F` với `R`, dùng dung sai `1e-12`: tốt hơn 1.969/4.072 (48,35%), xấu hơn 2.103 (51,65%), không đổi 0. Các cờ hướng điều chỉnh được phép chồng lấp: đi về phía mục tiêu 2.342 dòng (57,51%); đúng hướng nhưng chưa tới 1.566 (38,46%); vượt quá sai số log ban đầu 377 (9,26%); reference vốn có APE ≤5%, đổi quá 2% trên log-scale nhưng không cải thiện 761 (18,69%). Ngưỡng 2% chỉ để mô tả và không phải ngưỡng quyết định.

Các bin chất lượng reference là `[0,5%)`, `[5,10%)`, `[10,20%)`, `[20,30%)`, `[30%,∞)`. Đúng 5% thuộc bin thứ hai nhưng vẫn thỏa điều kiện cờ reference chính xác `≤5%`. Theo thứ tự bin, số dòng là 1.573 / 1.025 / 879 / 292 / 303; tỷ lệ giảm APE là 30,45% / 54,83% / 57,68% / 64,38% / 76,90%. Ở bin đầu, MAPE cuối là 5,286% so với 2,316% của reference.

### Fallback, support và độ tin cậy donor

Theo cấp fallback (MAPE reference → MAPE cuối): project, n=3.596, 8,832% → 9,218%; city+district, n=463, 35,987% → 29,288%; city, n=10, 67,081% → 42,953%; global, n=3, 87,058% → 28,248%. Hai nhóm sau quá nhỏ để khái quát. Chỉ support count không tạo thành xu hướng đơn điệu: support 1, n=387, 11,975% → 14,237%; support 2, n=332, 10,257% → 10,727%; 3–5, n=910, 9,730% → 9,779%; 6–10, n=987, 8,345% → 8,459%; >10, n=1.456, 16,638% → 14,355%.

Độ phân tán donor (MAD/IQR) có tương quan Spearman dương với APE reference (ρ=.288/.290) và độ lớn điều chỉnh log (ρ=.265/.259). Trung vị chênh lệch log diện tích donor-query có ρ=.269/.270; chênh bedroom có ρ=.185/.192; tỷ lệ cùng project có ρ=−.320/−.373. Đây là tương quan hồi cứu chưa điều chỉnh theo city, project, diện tích hay nguồn dữ liệu, không chứng minh quan hệ nhân quả. Geodistance theo tọa độ listing hợp lệ có mặt ở 3.519 query và 65.237 cặp donor-query; trung vị khoảng cách có ρ=.162 với APE reference và ρ=.243 với độ lớn điều chỉnh. Chỉ chấp nhận coordinate có quality hợp lệ, độ phân giải listing-valid, nguồn listing-valid và lat/lon hữu hạn trong phạm vi hợp lệ. Không thay thế bằng proxy khoảng cách từ model. Chi tiết nằm trong `donor_reliability_summary.json`.

### Grouped SHAP và perturbation có phối hợp

TreeSHAP fold-specific dùng `model.predict(pred_contrib=True)` trên đúng model/preprocessor đã lưu. Sai số cộng tính tối đa so với prediction của cùng wrapper là `9,6e-14` đơn vị log-price (dung sai bắt buộc `1e-6`). Nhánh cũ `booster_.predict(pred_contrib=True)` lệch tối đa 0,00716 với wrapper sklearn; nguyên nhân chính xác chưa được xác minh, nên không dùng attribution từ nhánh đó.

| Nhóm | Trung bình trị tuyệt đối của tổng φ có dấu trong block | Tổng mean-abs φ sau khi gộp encoded→logical | Tổng mean-abs φ theo encoded feature (phụ lục) |
|---|---:|---:|---:|
| Reference (gồm area×reference) | 0,5327 | 0,5702 | 0,5705 |
| Structural | 0,0437 | 0,0496 | 0,0509 |
| GEO | 0,0332 | 0,0749 | 0,0757 |
| Categorical/project (gồm `district_missing`) | 0,0278 | 0,0371 | 0,0449 |
| Missing/reliability | 0,0164 | 0,0184 | 0,0225 |

Đơn vị là raw log model output, không phải phần trăm. Thống kê thứ nhất cộng contribution có dấu trong block theo từng dòng rồi lấy trị tuyệt đối và trung bình. Cột hai trước tiên cộng encoded contribution về từng logical feature theo dòng, sau đó lấy mean absolute value từng logical feature rồi cộng trong block. Với nhóm phụ `missing/reliability`, cột này chỉ tính ba logical field `district_missing`, `reference_support_clusters_log1p`, `reference_fallback_level`; không bao gồm mọi missing indicator khác. Cột cuối lấy mean absolute value ở encoded-feature level trước khi cộng nên là biến thể phụ. Bốn block chính rời nhau và phủ 34 logical inputs; `district_missing` thuộc block categorical/project. Nhóm phụ chồng lấp với một số trường reliability. Tương quan giữa predictors khiến attribution phụ thuộc model; SHAP không đo nhân quả hay tác động can thiệp.

Perturbation coherent dịch đồng thời `reference_ppsqm_log` và `area_times_reference_price_log` thêm `log(k)`, giữ các raw input khác cố định, rồi chạy lại preprocessor/model fold đã fit. Elasticity được định nghĩa `E_i(k) = [log(F_i(kR)) − log(F_i(R))] / log(k)`. Prediction baseline khớp OOF đã lưu. Trung bình elasticity tại k=0,90/0,95/1,05/1,10 lần lượt là 0,815/0,734/0,770/0,828; trung vị 0,823/0,683/0,703/0,836. Đuôi phân phối rộng (với ±5%, min −3,83/−6,10 và max 10,05/8,20), cho thấy phản ứng phi tuyến và khác nhau theo dòng. Đây là độ nhạy của model, không phải pass-through nhân quả hoặc tái ước lượng reference đồng bộ toàn thị trường.

## Diễn giải và đề xuất nghiên cứu tiếp theo (chưa chạy)

1. **Thí nghiệm ưu tiên tiếp theo: thêm đúng một feature relative donor IQR** `((Q75−Q25)/median(ppsqm))`. Tính trên chính selected donor pool; với hàng training dùng nested cross-fit pool đã loại cluster của hàng đó, với hàng outer query dùng fold fit pool đã khóa. Không đọc target query, không thay đổi bảy trường UNKNOWN/reference hiện có hay cấu hình T00; chỉ thêm feature này, đối chiếu paired với cùng baseline/folds. Báo coverage/support, paired property-cluster bootstrap và holdout tương lai chưa mở. Lý do chọn: donor IQR tương quan ρ=.290 với reference APE, nhóm support >10 vẫn có lỗi cao; độ phức tạp thấp và rủi ro leakage có thể kiểm toán qua pool hash. Rủi ro chính là tương quan với reference/area và phân tán nội-cell; incremental information chưa được chứng minh.
2. **Sau đó mới cân nhắc cùng-project donor share** như một feature đơn lẻ khác, tính cùng fold-safe pool; tương quan hồi cứu với độ lớn điều chỉnh là −.373. Rủi ro là nó có thể lặp lại project identity/context đã có trong T00 và không biểu thị độ tin cậy độc lập. Chạy riêng sau khi thí nghiệm 1 được đánh giá, không ghép ngay nhiều feature.
3. **Đánh giá fallback tiers riêng** trước mọi xử lý hỗn hợp: city+district có cải thiện trung bình nhưng project fallback xấu nhẹ; city/global mẫu quá ít. Đề xuất trước tiên là giám sát/thu thêm dữ liệu và báo bất định theo tier, chưa đặt tier nhỏ làm cơ sở thay đổi model.
4. **Chỉ nghiên cứu hiệu chỉnh residual/cân confidence ở vòng sau** nếu feature reliability fold-safe cho thấy thông tin tăng thêm trên holdout. Cần khóa công thức và hệ số trong training folds; không chọn bằng validation đã lộ. Rủi ro leakage và nhiều phép so sánh cao hơn feature đơn.
5. **Không ưu tiên địa lý ở vòng đầu**: geodistance chỉ phủ 3.519/4.072 query và tương quan yếu hơn các thống kê donor khác. Nếu sau này kiểm tra, phải giới hạn tọa độ listing-valid và phân tích paired coverage; không dùng tọa độ suy diễn thay thế.

Kiểm toán này không đưa ra quyết định promotion. Ngưỡng 2% chỉ là cờ mô tả; margin/tolerance để promotion cần được hiệu chỉnh nghiệp vụ và protocol xác nhận định trước, không kế thừa như hard gate. Năm fold không phải năm thí nghiệm độc lập; dùng paired property-cluster bootstrap của Phase 2C để định lượng độ bất định OOF. Không dùng validation 949 dòng đã lộ như bằng chứng xác nhận độc lập; xác nhận trên holdout tương lai chưa mở và tính đến nhiều phép so sánh giữa các ablation.
