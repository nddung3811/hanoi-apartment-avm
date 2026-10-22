# EDA snapshot AVM và kiểm toán nguồn

**Loại:** báo cáo theo chủ đề, cập nhật tại chỗ.  
**Cập nhật:** 02/10/2026.  
**Trạng thái:** baseline chẩn đoán v0.4.34/core v4/protocol v3; chưa phải v1.15.
**Cập nhật:** 07/10/2026.

## Phạm vi hiện hành và artifact đã chạy

Số liệu bên dưới thuộc lần kiểm tra lịch sử của tài liệu này. Kết quả cuối xem [CURRENT_STATUS.md](../CURRENT_STATUS.md). Candidate 32bad1199895 và cohort core policy v4 giữ source labels, không áp crosswalk proposed.

- EDA `reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z/eda_summary.json`: 8 biểu đồ, target chỉ train B; validation/test chỉ covariates. Train B 4.072 có 692 dòng thêm so với A 3.380; thiếu bathrooms 576/4.072, bedrooms 393/4.072, district 130/4.072. Không đổi split/outlier theo drift.
- Error analysis F0 `reports/avm/coordination_v115/eda_error_f0_v1/run_20261006T094318Z/error_analysis_summary.json`: metrics theo city/segments/missing/project, support unique clusters riêng train A/B/refit; top 30 Ridge-B và HGB-B chưa có bằng chứng đủ để phân xử data/model nên unresolved.
- Protocol v3 `reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/final_run_manifest.json`: F0/F1a/F1b/F2 đã select-lock-evaluate. Mean A/B MAPE common validation là tiêu chí selection; MAE tie-break. F2 winner đã có test slices/bootstrap, chưa có source triage tương đương top lỗi F0.
- SHAP cùng run tại `test_artifacts/shap/shap_report.json` passed; validation sample 256, train background 100, local 3 train, test 0. SHAP log tổng giá là giải thích mô hình, không phải tác động nhân quả hoặc độ chính xác độc lập.

Giá là giá chào, reference là snapshot OOF theo cluster, không chứng minh availability lịch sử. Test đã được xem trong phát triển; không tuning/chọn lại winner từ test. Thiếu GEO 829 dòng được giữ, source quality labels không bị nâng bởi core-only exception.

## Phạm vi lịch sử v0.4.0

Toàn bộ distributions/audit/metrics bên dưới thuộc candidate v0.4.0 và protocol core MAE tại thời điểm 02/10; giữ để truy vết, không dùng làm số liệu cohort v4 hoặc winner v3.

## Phạm vi đo

Nguồn EDA là candidate dùng parser dự án v0.4.0, gồm **11.495 observation**. Phân phối thị trường bên dưới mô tả toàn bộ observation, kể cả proxy và quarantine; số liệu huấn luyện dùng cohort riêng đã nạp [audit giá/diện tích](avm_snapshot_eda.md#price-area-audit). Audit giữ 1.992 đề xuất `manual_review`/`quarantine` ngoài split, để lại **5.091** dòng qua gate. Candidate chưa được duyệt làm v1.15.

Đầu vào mô hình có SHA-256 `77fa3a0388ad2fe33fb09b0f4e1988dd667f93fb3bee52c6a4cb7e4454a7ac35`; cohort có SHA-256 `67276c587373095fa7cd080f40a56380afcfdf336d7ed6c6f9e9c75c7bc5bf5a`. Các số chi tiết nằm trong `reports/avm/v040_candidate_price_screened_snapshot_eda.json` và `reports/avm/v040_candidate_price_screened_tvt_core_v1_20261002.json`.

## Phát hiện EDA

### Giá, diện tích và khác biệt địa phương

Các trung vị sau tính trên những dòng có giá trong từng thành phố; số observation ở cột đầu gồm cả dòng không có giá.

| Thành phố | Observation | Giá trung vị | Giá p90 | Giá/m² trung vị | Diện tích trung vị |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hà Nội | 2.561 | 6,80 tỷ | 17,00 tỷ | 80,9 triệu | 84 m² |
| TP.HCM | 1.461 | 5,70 tỷ | 17,20 tỷ | 73,5 triệu | 74 m² |
| Đà Nẵng | 1.885 | 4,20 tỷ | 8,10 tỷ | 67,4 triệu | 63 m² |
| Bình Dương | 1.619 | 2,42 tỷ | 3,90 tỷ | 42,4 triệu | 59 m² |
| Hải Phòng | 492 | 2,73 tỷ | 4,34 tỷ | 44,2 triệu | 66 m² |

Đây là **giá chào**, chưa phải giá giao dịch. Lớp clean có trung vị 4,20 tỷ và 63,8 triệu/m²; proxy là 2,70 tỷ và 47,4 triệu/m²; quarantine là 2,50 tỷ và 45,1 triệu/m². Ba lớp có phân phối khác nhau, vì vậy không trộn proxy/quarantine vào supervised train để tăng số dòng.

Trong lớp clean của candidate cũ, giá nhỏ nhất là 2,99 triệu VND; diện tích nhỏ nhất 1 m² và lớn nhất 10.676 m². Audit HTML đã xác nhận ca `/1m²` bị hiểu thành tổng giá và các ca rao đất/diện tích gộp; chúng được giữ ngoài cohort hiện tại. Bản candidate sau sửa parser/quality gate cần được dựng lại và audit lại.

Giá còn thay đổi mạnh giữa các quận/dự án, nhưng các bảng này vẫn là so sánh mô tả do diện tích và phân khúc khác nhau. Với quận có ít nhất 30 dòng: Gia Lâm (Hà Nội) có giá trung vị 3,20 tỷ trên 123 dòng, Ba Đình 17,60 tỷ trên 60 dòng; Quận 9 (TP.HCM) 3,80 tỷ trên 302 dòng, Bình Thạnh 9,50 tỷ trên 33 dòng. Với dự án có ít nhất 20 dòng: ở Hà Nội, `batdongsan:pj2766` là 2,80 tỷ trên 37 dòng còn `batdongsan:pj2292` là 20,00 tỷ trên 25 dòng; ở TP.HCM, `batdongsan:pj5328` là 2,80 tỷ trên 27 dòng còn `batdongsan:pj2517` là 24,30 tỷ trên 24 dòng. Cần giữ mức hỗ trợ mẫu khi đọc từng dự án, và không dùng `project_id` làm feature trong baseline core.

### Thiếu dữ liệu, dự án và cụm căn

Trên toàn bộ 11.495 dòng, tỷ lệ thiếu giá tổng là 10,5%, phòng ngủ 10,2%, phòng tắm 15,5%, quận/huyện 8,1%. Diện tích đất dự án thiếu 82,4%; ba mốc năm dự án thiếu khoảng 91,9–95,4%. Trên riêng 6.475 dòng clean, có 662 dòng thiếu phòng ngủ, 1.000 thiếu phòng tắm và 100 thiếu quận. Vì vậy nhánh B được đo riêng trên cùng test với nhánh A; không loại căn chỉ vì thiếu phòng ngủ/phòng tắm trước khi đánh giá.

Thiếu dữ liệu không đồng đều giữa thành phố. Trong toàn bộ observation, TP.HCM thiếu quận 11,0% và phòng tắm 21,2%; Hải Phòng thiếu phòng ngủ 19,1% và phòng tắm 25,8%. Bà Rịa–Vũng Tàu thiếu quận 98,4%, cần đối chiếu nguồn địa chỉ trước khi dùng district baseline ở địa phương này. Các tỷ lệ trên gồm mọi lớp chất lượng, không suy trực tiếp thành tỷ lệ missing của train.

Có 11.109 dòng nối dự án thuộc 1.285 `project_id`; 20 dự án nhiều tin nhất chiếm 14,2% toàn bộ observation. Có 11.123 cụm căn: 10.967 cụm chỉ một observation, 156 cụm có nhiều observation (528 dòng), cụm lớn nhất 36 dòng. Split theo `property_cluster_id` là điều kiện bắt buộc để một căn không xuất hiện ở cả train và test; cohort hiện kiểm tra thêm listing không vượt partition.

### Drift và nguy cơ rò rỉ

Split candidate sau audit có A **2.782/632/863** và B **3.313/772/1.006** dòng train/validation/test. Test chung A/B có 863 dòng. Tỷ số trung vị test/train lần lượt là:

| Nhánh | Giá tổng | Giá/m² | Diện tích |
| --- | ---: | ---: | ---: |
| A đủ thuộc tính | 1,012 | 0,993 | 0,991 |
| B cho phép thiếu | 1,000 | 0,992 | 0,990 |

Chênh tỷ trọng thành phố lớn nhất giữa test và train là 0,62 điểm phần trăm ở A và 1,17 điểm ở B. Cân bằng trung vị không bảo đảm các đuôi giá hoặc nhóm dự án cân bằng; báo cáo JSON giữ đầy đủ tỷ lệ thiếu và phân phối theo thành phố cho từng partition.

Có 9.695 dòng mang ít nhất một giá trị hồ sơ dự án, nhưng **0 dòng** có `available_at` theo từng giá trị dự án. Replay dự án là snapshot hiện tại; chưa chứng minh giá trị đó đã tồn tại tại thời điểm quan sát tin. Các trường dự án và GEO nằm ngoài `core_v1`; crawl date cũng không được dùng làm feature hay split cho baseline snapshot theo quyết định hiện tại. Không dùng giá/m² tính từ chính tin làm feature vì đó là biến đổi trực tiếp của target.

## Train/validation/test đã chạy để chẩn đoán

Code hiện tại dùng một manifest ID cho hai nhánh A/B. Chọn mô hình theo **MAE trên 632 dòng validation chung**. Sau khi chọn, fit lại mô hình thắng trên train + toàn bộ validation của từng nhánh rồi đánh giá một lần trên 863 dòng test chung. B còn được đo trên 143 dòng test thiếu thuộc tính. Median imputer của B chỉ fit trên tập huấn luyện tương ứng; các đặc trưng core là `log(area_m2)`, phòng ngủ, phòng tắm, quận và thành phố.

| Nhánh | Mô hình chọn | Test chung | MAE | MdAE | MdAPE | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A đủ thuộc tính | Trung vị quận/phòng ngủ | 863 | 1,219 tỷ | 0,540 tỷ | 13,63% | 0,747 |
| B cho phép thiếu | HistGradientBoosting | 863 | 1,232 tỷ | 0,544 tỷ | 13,77% | 0,768 |

Chênh MAE B−A là +13,4 triệu VND, bootstrap ghép cặp theo cụm 95% CI [−61,2; +84,4] triệu. Khoảng đi qua 0 nên lượt này chưa chứng minh nhánh nào tốt hơn. Trên 143 dòng test chỉ B xử lý được, MdAPE là 20,48%; đây là nhóm khác test chung, cần báo riêng coverage và sai số.

Sai số tập trung ở phân khúc khó: 79 dòng giá cao (ngưỡng p90 của train A là 12 tỷ) có MAE 5,38 tỷ ở A và 5,09 tỷ ở B; 84 dòng diện tích lớn (ngưỡng 115,94 m²) có MAE 3,75/3,93 tỷ; 297 dòng thuộc dự án có dưới 5 mẫu train có MAE 1,66/1,79 tỷ. Ngưỡng và số mẫu dự án được tính từ train A, không nhìn test để định nghĩa lát cắt.

Runner xuất mô hình đã fit, dự đoán validation/test theo `observation_id`, hash và số dòng trong [manifest artifact](../../reports/avm/v040_candidate_price_screened_tvt_core_v1_20261002/manifest.json). Đây là artifact **chẩn đoán**: audit còn 1.977 đề xuất `manual_review`, parser dự án chưa được duyệt và test candidate đã được xem khi phát triển.

## Bằng chứng audit và hàng đợi review

Các phần dưới thuộc cùng candidate v0.4.0 nêu ở đầu báo cáo. Cue và đề xuất của máy chưa phải quyết định nguồn đã được duyệt. JSON theo ID/hash là artifact chi tiết; cập nhật báo cáo này khi có lần audit mới.

<a id="price-area-audit"></a>

### Audit giá và diện tích

Trước khi nạp audit giá, gate candidate giữ 6.469/11.495 dòng: loại thêm năm dòng clean thuộc cluster trải nhiều city và một dòng 32 phòng ngủ/33 phòng tắm để review phạm vi. Sau audit giữ 5.091 dòng; đây là đối soát cùng candidate, không phải thay đổi số dòng của dataset.

Ngày 02/10/2026, [audit giá/diện tích](../../data/quality/avm_price_area_semantics_audit_v114_candidate_20261001.json) đã quét đủ 11.495 observation của candidate v0.4.0. Script `scripts/build_avm_snapshot_cohort.py` nhận trực tiếp báo cáo qua `--price-area-audit`, kiểm tra hash manifest và đối chiếu toàn bộ ID, giá, diện tích, lớp chất lượng và đường dẫn snapshot trước khi tạo split. Với mọi dòng bị giữ, script còn yêu cầu hash HTML nguồn đã được xác minh.

| Cổng | Số dòng |
| --- | ---: |
| Audit đề xuất `keep` | 9.503 |
| Audit đề xuất `manual_review` | 1.977 |
| Audit đề xuất `quarantine` | 15 |
| Bị giữ ngoài cohort vì hai đề xuất chưa thông qua | 1.992 |
| Trong số bị giữ, đang thuộc lớp `clean` | 1.380 |
| Qua đủ gate cohort sau audit | 5.091 |

Cả 7 dòng `clean` được audit đề xuất `quarantine` đều có `external_quality_review` trong manifest và không xuất hiện ở train/validation/test. Chín dòng có tín hiệu nhưng được đề xuất `keep` hiện đều thuộc lớp proxy hoặc quarantine, vì thế cũng không vào train. `keep` ở đây chỉ có nghĩa audit chưa đề xuất giữ thêm dòng; nó không nâng eligibility.

Trong 1.373 dòng `clean` có đề xuất `manual_review`, 29 dòng có thêm tín hiệu ngoài cảnh báo giá của trang (đơn giá lệch theo thành phố, đơn giá rất thấp hoặc diện tích trên 500 m²); 1.344 dòng chỉ có cảnh báo giá của trang. Nên mở và phân xử riêng 29 dòng đầu, sau đó lấy mẫu review mù phân tầng theo thành phố và dải đơn giá cho nhóm cảnh báo đơn thuần. Kết quả mẫu cần quyết định rule giữ/loại của cảnh báo trang trước khi giải phóng cả nhóm; hiện tại nhóm này vẫn nằm ngoài cohort.

Queue 29 dòng ưu tiên, tra `observation_id` trong JSON audit để mở đúng snapshot/hash và xem bằng chứng:

- Giá/m² rất thấp và lệch thành phố: `46322316:confirmed_unit`.
- Diện tích trên 500 m²: `45837145:confirmed_unit`, `46038646:confirmed_unit`, `46276245:confirmed_unit`, `46284507:confirmed_unit`, `46311787:extracted_unit:5`.
- Đơn giá lệch thành phố, Bình Dương: `42484581`, `44573144`, `44928559`, `45814599`, `45926527`, `46014954`, `46241966`, `46241970`, `46241971`, `46241976`, `46323310`, `46327870` (đều `confirmed_unit`).
- Đơn giá lệch thành phố, Hưng Yên: `45560550`, `45706372`, `46127979`, `46309868`, `46310758` (đều `confirmed_unit`).
- Đơn giá lệch thành phố, Hải Phòng: `45727124`, `45778541`, `45868317`, `46206507`, `46295536` (đều `confirmed_unit`).
- Đơn giá lệch thành phố, Hà Nội: `46298420:extracted_unit:1`.

Tái tạo từ root repo:

```powershell
python scripts/build_avm_snapshot_cohort.py `
  --input data/processed/national_avm_v040_candidate/batdongsan-national-avm-v1.14-7d7d647d6e59/modeling_dataset.json `
  --price-area-audit data/quality/avm_price_area_semantics_audit_v114_candidate_20261001.json `
  --output reports/avm/v040_candidate_price_screened_snapshot_cohort.json
```

<a id="semantics-review"></a>

### Hàng đợi ngữ nghĩa

`scripts/audit_avm_uncertain_semantics.py` đối chiếu 794 `uncertain_form_proxy` với `frozen_raw.json`, xuất `reports/avm/v040_candidate_uncertain_semantics.json` có ID, mã bằng chứng parser, độ dài mô tả và đường dẫn HTML gốc. Báo cáo không đọc giá trị parser dự án, không đổi nhãn hoặc eligibility.

Các nhóm **dấu hiệu cần review, có thể chồng lấn**: 340 tin nhiều diện tích nhưng không có bằng chứng parser về nhiều giá; 132 tin nhiều giá nhưng không có bằng chứng parser về nhiều diện tích; 45 tin có cả nhiều diện tích và nhiều giá nhưng chưa xác nhận cách ghép; 190 tin có nhiều cấu hình phòng ngủ; 186 tin có từ ngữ rổ hàng; 6 tin mô tả ngắn dưới 150 ký tự. Việc “không có bằng chứng parser” không đồng nghĩa nguồn chỉ có một giá/diện tích. Các số không cộng thành 794 vì một tin có thể thuộc nhiều nhóm.

Hàng review này giúp ưu tiên đọc HTML theo nguyên nhân. Chỉ nâng nhãn hoặc thêm rule khi trích được quan hệ căn–diện tích–tổng giá rõ và qua kiểm định mù. Tin mô tả loại căn, quảng cáo dự án hoặc thiếu bằng chứng tiếp tục giữ `proxy`/cách ly theo policy hiện hành; không dùng các bucket này như nhãn huấn luyện.

<a id="geo-review"></a>

### GEO đã cứu và hàng đợi vị trí

Nguồn: `data/processed/national_avm_v040_candidate/batdongsan-national-avm-v1.14-7d7d647d6e59/modeling_dataset.json`. Báo cáo theo ID và hash đầu vào: `reports/avm/v040_candidate_geo_rescue.json`. Tái chạy:

```powershell
python scripts/audit_avm_geo_rescue.py --input data/processed/national_avm_v040_candidate/batdongsan-national-avm-v1.14-7d7d647d6e59/modeling_dataset.json --output reports/avm/v040_candidate_geo_rescue.json
```

Trong candidate hiện có **2.518** dòng `coordinate_resolution_status=project_map_proxy`: **1.550 proxy**, **968 quarantine**. Kế hoạch trước ghi 984 dòng còn cách ly; số này **không khớp** v1.14 hoặc candidate hiện tại (cả hai đều 968 theo phép lọc trên). Cần truy lại phiên bản và định nghĩa phép đếm tạo số 984 trước khi cập nhật tài liệu tiến độ.

Trong 968 dòng cách ly, cả 968 có `target_quality=unresolved` và `price_quality=unresolved`. Theo ngữ nghĩa observation: 695 `uncertain_form_proxy`, 205 `confirmed_unit`, 68 `listing_form_proxy`. Trong nhóm 205 `confirmed_unit`, giá mục tiêu đều thiếu và có `price_outlier_reason=missing_or_non_positive_total_price`. Có 6 dòng mang `identity_status=review_possible`.

Trường `semantic_review_label` của 968 dòng này đều trống; cột `listing_semantics` trong báo cáo dùng `observation_type` làm dấu hiệu thay thế. Nó không phải kết luận review HTML mới.

**Không có dòng nào chỉ còn cờ tọa độ cũ** theo điều kiện đồng thời: đang quarantine vì `coordinate_not_valid`, GEO dự án đã giải quyết, `target_quality=clean`, `price_quality=valid`, định danh sạch và là căn xác nhận. Vì vậy không có cơ sở nâng tự động 968 dòng này thành proxy. Cần xử lý giá hoặc ngữ nghĩa riêng; giữ nguyên trạng thái hiện tại. Báo cáo đầy đủ có giao nhau của `coordinate_resolution_status`, `target_quality`, `identity_status`, ngữ nghĩa observation và `price_quality`, cùng observation ID của từng lớp.

#### Hàng chờ vị trí 411 dòng

`scripts/audit_avm_location_queue.py` tạo `reports/avm/v040_candidate_location_queue.json` với ID và mức sẵn có của các nguồn địa chỉ. Candidate có đúng 191 `project_city_mismatch`, 57 `project_map_point_cross_city`, 163 `unresolved`. Cả 411 có địa chỉ tin; nhóm lệch tỉnh có 186/191 địa chỉ dự án, nhóm điểm dùng qua nhiều tỉnh có 57/57, nhóm chưa giải quyết có 0/163. Đây mới là **mức sẵn có** của nguồn, chưa phải hai nguồn đồng thuận. Không tự dùng tọa độ dự án hay nâng trạng thái từ báo cáo này; mỗi ca vẫn cần đối chiếu địa chỉ tin, địa chỉ dự án, bản đồ dự án và đơn vị hành chính.

<a id="scope-review"></a>

### Hàng đợi phạm vi tài sản

#### Phạm vi và kết quả

Ngày 01/10/2026, script `scripts/audit_avm_property_scope.py` quét tiêu đề HTML gốc của 6.475 dòng đang có `avm_eligibility=clean` và `observation_type` là `confirmed_unit` hoặc `extracted_unit` trong candidate v0.4.0. Bộ quét tạo 72 hàng đợi review (khoảng 1,1% số dòng đã quét).

| Cue trong tiêu đề | Số dòng có cue |
| --- | ---: |
| Biệt thự, liền kề, nhà phố hoặc đất nền | 54 |
| Officetel hoặc văn phòng | 10 |
| Khách sạn | 6 |
| Shophouse hoặc căn thương mại | 2 |

Các nhóm không loại trừ lẫn nhau. Đây chỉ là đối sánh từ khóa có dấu tiếng Việt được chuẩn hóa; cue không phải nhãn loại tài sản và không tự làm thay đổi eligibility, observation hay train cohort. Ví dụ, từ “biệt thự” có thể chỉ xuất hiện trong câu quảng cáo về tầm nhìn/vị trí; tiêu đề cũng có thể không nêu loại tài sản dù phần mô tả có nêu.

#### Hạn chế và cách dùng

- Danh sách dùng để ưu tiên mở tin và kiểm tra HTML, không tự loại 72 dòng khỏi tập dữ liệu.
- Bộ quét chỉ đọc tiêu đề, không đọc mô tả để phân loại; vì thế có cả false positive và false negative.
- Tin khách sạn `44143183` nằm trong cue khách sạn; nguồn mô tả 32 phòng là khách sạn, phù hợp với cảnh báo số phòng bất thường đã ghi trong hợp đồng đặc trưng.
- Mọi quyết định sửa nhãn cần bằng chứng trong tin gốc và ghi lại theo `source_listing_id`, lý do, trường bị sửa và trạng thái trước/sau. Chưa có review thủ công nên không coi các cue là quyết định đã phân xử.

#### Tái tạo

Chạy từ root repo, thay đường dẫn input nếu candidate được lưu ở vị trí khác:

```powershell
python scripts/audit_avm_property_scope.py `
  --modeling data/processed/national_avm_v040_candidate/batdongsan-national-avm-v1.14-7d7d647d6e59/modeling_dataset.json `
  --frozen-raw data/processed/national_avm_v040_candidate/batdongsan-national-avm-v1.14-7d7d647d6e59/frozen_raw.json `
  --output reports/avm/v040_candidate_scope_review.json
```

JSON report lưu hash của hai đầu vào và ID/cue/tiêu đề của các dòng cần review. Số liệu này mô tả candidate hiện tại, chưa phải kết quả của bản dữ liệu v1.15.

### Kiểm tra provenance feature trên candidate

Bảy trường dự án được audit có field evidence, trạng thái parsed, hash HTML và fetched_at cho mọi giá trị không thiếu; giá trị phẳng/metadata/evidence khớp. Tuy nhiên chưa có confidence hoặc available_at theo từng giá trị. Bảy trường GEO mẫu có nguồn OSM, geo_point_id và trạng thái tọa độ cho 11.084 dòng có giá trị, nhưng chưa có confidence theo giá trị. Đây là kiểm tra metadata, không xác nhận claim đúng hoặc điểm đủ chính xác. Báo cáo chi tiết: `reports/avm/v040_candidate_feature_provenance.json`; tái lập bằng `scripts/audit_avm_feature_provenance.py --input <modeling_dataset.json> --output <report.json>`.

Kế hoạch và tiêu chí cho lần xử lý tiếp theo nằm tại [PLAN.md](../PLAN.md); hợp đồng thực thi ở [cohort snapshot](../architecture/snapshot_modeling_cohort.md) và [feature contract](../architecture/model_feature_contract.md).

## Kết quả temporal lịch sử trên v1.14

**Phạm vi:** AVM `batdongsan-national-avm-v1.14-3ec44db6e0fc`, workbench temporal cũ; artifact ở `reports/avm/v1_14_{hanoi,hcmc,danang,binhduong}/`. Các số sau không đại diện baseline snapshot mới.

Phần thử nghiệm temporal cũ áp cổng thời gian tin cậy nên còn 10.878 dòng; 6.122 dòng đạt lớp sạch và 5.254 dòng có đủ diện tích, phòng ngủ, phòng tắm, quận/huyện và giá. Dữ liệu chỉ phủ ngày 20–30/09/2026 nên kết quả temporal dưới đây chỉ là phép thử chẩn đoán pipeline. Theo kế hoạch hiện tại, baseline snapshot tiếp theo sẽ chia theo `property_cluster_id`, không dùng ngày làm đặc trưng hoặc tiêu chí chia.

| Thị trường | Dòng đủ đầu vào | Mô hình tốt nhất | MAE | MdAPE | R² |
|---|---:|---|---:|---:|---:|
| Hà Nội | 1.671 | HistGradientBoosting | 2,118 tỷ | 12,09% | 0,698 |
| TP.HCM | 607 | Ridge | 6,589 tỷ | 24,33% | -2,098 |
| Đà Nẵng | 988 | HistGradientBoosting | 1,724 tỷ | 19,91% | 0,412 |
| Bình Dương | 1.093 | Ridge | 0,545 tỷ | 15,13% | 0,225 |

Kết quả TP.HCM cho thấy phân phối test lệch mạnh và dữ liệu còn ít. Đây là kết quả của phép chia temporal cũ; không dùng để so với baseline snapshot theo cụm căn. Chưa thị trường nào đủ điều kiện công bố như mô hình triển khai thực tế.

