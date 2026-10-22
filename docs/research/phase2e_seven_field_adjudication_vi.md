# Phase 2E: đối soát nguồn và ngữ nghĩa 7 trường

## Phạm vi

Phân tích chỉ đọc các bản ghi đồng biến đã ghim cho 6.263 quan sát: 4.072 train, 949 validation và 1.242 test. Không đọc nhãn validation/test, không đọc lại HTML gốc, không sửa dữ liệu hay anchor, không fit mô hình. Mọi số đếm theo partition là coverage covariate; tổng `fit` ở đây là train + validation để đối chiếu audit lịch sử, không hàm ý dùng nhãn validation.

Cache chung [manifest](../../reports/avm/phase2e_data_adjudication/run_20261011/shared/manifest.json) pin cohort và các stage. [Ledger theo observation ID](../../reports/avm/phase2e_data_adjudication/run_20261011/provenance/seven_field_row_ledger.jsonl) ghi đường dẫn trường, key/value status, bằng chứng provenance và adapter. Giá trị nhãn mục tiêu không có trong cache.

## Coverage và chuyển trạng thái

Mỗi dòng dưới đây lần lượt là full cohort / train+validation / train / validation / test, chỉ đếm giá trị canonical đã biết:

| Trường | Full | Fit audit | Train | Validation | Test covariate |
|---|---:|---:|---:|---:|---:|
| `area_basis` | 355 | 282 | 224 | 58 | 73 |
| `listing_floor` | 770 | 608 | 488 | 120 | 162 |
| `listing_furniture` | 5.006 | 4.037 | 3.285 | 752 | 969 |
| `listing_legal_status_claim` | 5.550 | 4.445 | 3.602 | 843 | 1.105 |
| `listing_house_orientation` | 3.183 | 2.550 | 2.095 | 455 | 633 |
| `listing_balcony_orientation` | 3.357 | 2.673 | 2.185 | 488 | 684 |
| `listing_building_tower` | 804 | 633 | 512 | 121 | 171 |

Ở cả bảy trường, adapter được ghim đưa `None` vào TASK25; mô hình nhận hằng `UNKNOWN`, nên thông tin nguồn không được tiêu thụ. Đây là phát hiện về đường đi dữ liệu hiện tại, không phải bằng chứng rằng adapter cố ý bỏ qua hay rằng trường có ích dự báo.

Các lý do có bằng chứng theo từng observation được lưu trong [category/support artifact](../../reports/avm/phase2e_data_adjudication/run_20261011/categories/seven_field_category_support.json). `listing_floor` có 1.405 hàng với candidate band và policy `policy_filtered` được ghi trực tiếp: 892 train, 227 validation, 286 test; con số 1.119 chỉ là train+validation. Không suy rộng trạng thái parser/policy từ chênh lệch tổng hợp. `area_basis` có 5 hàng parser-ambiguous; các trường hợp không có chứng cứ nguồn cụ thể vẫn unresolved. `SOURCE_MISSING` trong các artifact chỉ nói về evidence của structured/F1 snapshot đã ghim, không nói rằng listing HTML ban đầu thiếu trường.

## Nhận định ngữ nghĩa

- `listing_furniture`: bốn nhãn canonical là `fully_furnished`, `basic_furnishing`, `unfurnished`, `furnished_unspecified`; có 234 giá trị source→canonical trong snapshot. Các biến thể chấm câu/hoa thường và diễn đạt tiếng Việt đã được ánh xạ trong artifact, nhưng chưa chuẩn hóa lại; `basic_furnishing` và `furnished_unspecified` không chứng minh “partial” hay đồ đạc thực tế. Giữ nguyên bốn nhóm claim. Support theo source/city/district/project/property-cluster nằm trong category artifact.
- `listing_legal_status_claim`: có 99 giá trị source→canonical và năm nhóm canonical; giữ hậu tố `_claim`, composite riêng, các claim vague/unsupported chưa xác minh. Không diễn giải thành pháp lý đã xác minh.
- `listing_house_orientation` và `listing_balcony_orientation`: giữ riêng; mỗi trường có tám hướng compass. Không gộp hướng nhà/ban công hoặc suy diễn hướng combined/invalid thành compass hợp lệ.
- `listing_floor`: giữ tầng số riêng với band định tính. 1.405 band được chứng minh đúng hàng; không gán band thành số tầng. Phân biệt numeric, low/middle/high và unavailable.
- `area_basis`: mapping `net`/`gross` được lấy từ parsed F1 `features.area_basis` và row-level provenance liên kết explicit area label với observation area (279 net, 76 gross). Đây là metadata evidence từ snapshot đã pin; nội dung HTML không được mở. Coverage thấp nên chưa đại diện cohort.
- `listing_building_tower`: mapping dùng khóa gắn project; 482 khóa canonical/633 hàng fit. Có hậu tố tower/block có thể là tên tòa; collision suffix xuyên project không được gộp.

Ba chiều sẵn sàng được tách riêng: provenance ở đây là bằng chứng snapshot/canonical đã pin, không phải replay HTML; semantic confidence mô tả nghĩa field như lời khai; coverage là số hàng train có canonical. Không có ngưỡng N phổ quát nên readiness là quyết định đăng ký nghiên cứu, không phải model adoption.

| Field | Provenance | Semantic confidence | Train coverage | Readiness |
|---|---|---|---:|---|
| `area_basis` | Matched F1 evidence `features.area_basis` + row-level provenance nối explicit area label với observation area | Cao trên hàng matched | 224/4.072 | Có thể nghiên cứu subgroup; coverage không đại diện cohort |
| `listing_floor` | Band row-level có candidate và `policy_filtered`; numeric/band có path riêng | Cao cho phân biệt numeric và qualitative band | 488 numeric +892 band candidate (không cộng như cùng representation) | Có thể đăng ký riêng sau khi câu hỏi representation được chốt |
| `listing_furniture` | Snapshot source/canonical mapping; HTML chưa replay | Trung bình; listing claim, không inventory xác minh | 3.285/4.072 | Đủ cơ sở cho thử nghiệm claim-only có điều kiện; chọn làm thử nghiệm đầu |
| `listing_legal_status_claim` | Source→canonical mappings và per-row claims | Trung bình; claim-only, mixed/vague cần vocab review | 3.602/4.072 | Có thể nghiên cứu claim-only sau review từ vựng; không cần giả định claim là sự thật pháp lý |
| `listing_house_orientation` | Giá trị canonical qua các stage snapshot đã pin | Cao cho tám hướng dạng claim | 2.095/4.072 | Đủ để cân nhắc study riêng; xếp sau furniture |
| `listing_balcony_orientation` | Giá trị canonical qua các stage snapshot đã pin | Cao cho tám hướng dạng claim | 2.185/4.072 | Đủ để cân nhắc study riêng; luôn tách house orientation |
| `listing_building_tower` | Source→canonical/project-scoped keys đã pin | Trung bình; suffix có thể là block hay building name | 512/4.072; 482 khóa fit | Chưa ưu tiên vì key thưa và collision cần giữ project scope |

Phân bố hạng mục, nguồn→canonical và hỗ trợ theo hàng/cụm/city/district/project có trong [adjudication ngữ nghĩa](../../reports/avm/phase2e_data_adjudication/run_20261011/seven_fields/seven_field_semantic_adjudication.json) và [rà soát category hiếm](../../reports/avm/phase2e_data_adjudication/run_20261011/categories/rare_category_adjudication.json). Không đặt ngưỡng support phổ quát, không tự gộp category.

## Chuẩn bị preprocessing và đề xuất thí nghiệm

Không chọn preprocessing và không chạy thí nghiệm. Đề xuất duy nhất đứng đầu backlog là thử nghiệm có điều kiện `E2E-01`: trong một cấu hình phiên bản mới được phê duyệt riêng, khôi phục riêng giá trị canonical `listing_furniture` về đúng slot contract T00 đã có; giữ nguyên cách xử lý categorical UNKNOWN/rare/OHE đã đóng băng của T00, giữ missing thành `UNKNOWN`, giữ bốn category riêng, và giữ nguyên 33 slot còn lại, model, reference cùng mọi cấu hình khác. Không đổi encoding, không chuẩn hóa category, không sửa anchor T00 đã seal. Nếu không xác nhận được slot/transformer hiện hữu có thể khôi phục mà không đổi xử lý đã khóa, thí nghiệm chưa sẵn sàng. Chỉ được thực hiện sau phê duyệt Phase 3 với group folds cố định và nhãn train-only; hiện trạng là **chưa chạy**.

Artifacts máy đọc: [preprocessing](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/preprocessing_preparation.json), [feature gap](../../reports/avm/phase2e_data_adjudication/run_20261011/feature_gap/feature_gap_phase2e.json), [backlog](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/experiment_backlog.json), [register đề xuất](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/integrated_data_fix_register.json), và [decision matrix](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/focused_decision_matrix.json).

## Giới hạn

Không có replay HTML, không xác minh được listing claim ngoài snapshot đã pin; trường hợp thiếu provenance không được gán nguyên nhân giả định. Không đánh giá hiệu năng hay giá trị nhân quả. Không đổi feature, preprocessing, dữ liệu, anchor, model, hay reference trong Phase 2E.
