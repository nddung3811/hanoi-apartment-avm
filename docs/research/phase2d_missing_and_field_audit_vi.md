# Phase 2D — kiểm kê trường và missingness

## Phạm vi và kết luận

Phân tích dùng anchor corrected T00 đã ghim: 6.263 observation, gồm 4.072 train,
949 validation và 1.242 test. U0 chỉ có 5.021 train+validation; không gộp U0 vào
mẫu corrected T00. Nguồn nhãn riêng chỉ giải mã 4.072 target train sau khi lọc ID;
949 target validation bị bỏ qua và query/test label source không được mở. Không fit
mô hình, thử candidate, sửa dữ liệu hay bật trường nào trong lượt này.

Stage reader đối chiếu 100% ID của cohort corrected với structured candidate,
parsed F1, approved F1, corrected T24 và U0 strict GEO. Mỗi stage có 6.263 ID
cohort trùng khớp; artifact nguồn có 11.495 dòng ở structured candidate và U0 GEO,
6.263 ở ba stage F1/T24. Raw HTML không được ghim để replay; các con số này không
phải census HTML.

## Phân biệt trường và việc dùng trong model

Inventory có 256 tên trường/metadata sau khi loại lỗi flatten list-index; 236 có
coverage profile từ các stage đã đọc. 34 tên xuất hiện trong logical feature order
đã ghim. Bảy trường bên dưới có cột encoded constant `UNKNOWN` theo contract và
không có tree split; đây là `NOT_CONSUMED_CONSTANT_UNKNOWN`. Với 27 logical field
còn lại, có mặt trong matrix không chứng minh estimator đã dùng chúng trong split;
split use của chúng được để `UNKNOWN_UNRESOLVED_FROM_AVAILABLE_PINNED_EVIDENCE`.
Metadata/ID được giữ trong inventory nhưng loại khỏi danh sách biến dự báo.

`asking_price_vnd` được liệt kê riêng là outcome: đúng 4.072 giá train được đọc.
Validation/test là `WITHHELD_NOT_DECODED`. `log_asking_price_vnd` và
`price_per_m2_target` có descriptive summary trên 4.072 train rows trong bảng target
của B; các trường này không được lưu thành feature column. Derived target summary
validation/test không tính. Target được tách khỏi covariate rows trong loader.

## Bảy trường không được đưa vào model

| Trường | Có giá trị corrected / 6.263 | Fit Phase 0 / 5.021 | Train target: có / thiếu | Đánh giá coverage |
|---|---:|---:|---:|---|
| `area_basis` | 355 | 282 | 224 / 3.848 | Hai loại quan sát; chỉ exploratory, không đại diện |
| `listing_floor` | 770 | 608 | 488 / 3.584 | Coverage hạn chế; nhiều nhóm hiếm và dải floor ngữ nghĩa chưa kiểm chứng |
| `listing_furniture` | 5.006 | 4.037 | 3.285 / 787 | Có thể mô tả các category được hỗ trợ; không đồng nghĩa cho phép dùng |
| `listing_legal_status_claim` | 5.550 | 4.445 | 3.602 / 470 | Coverage rộng; đây là claim listing, chưa phải trạng thái pháp lý đã xác minh |
| `listing_house_orientation` | 3.183 | 2.550 | 2.095 / 1.977 | Chỉ exploratory; tính đại diện và cách hiểu chưa xác minh |
| `listing_balcony_orientation` | 3.357 | 2.673 | 2.185 / 1.887 | Chỉ exploratory; tính đại diện và cách hiểu chưa xác minh |
| `listing_building_tower` | 804 | 633 | 512 / 3.560 | Coverage hạn chế; category hiếm/ý nghĩa tower chưa xác minh |

Fit counts là train+validation theo Phase 0 contract, mẫu số 5.021; train target
counts có mẫu số 4.072 và chỉ thống kê target theo trạng thái field. Không suy ra
missingness MCAR/MAR/MNAR từ các chênh lệch target. Các bảng category nêu row count,
property-cluster support theo từng category và city/project concentration. Cluster
support giữa các category có thể chồng lắp; union chính xác được đánh dấu unavailable
nếu chỉ có aggregate. Không đặt ngưỡng N phổ quát. Coverage rộng chỉ cho phép review
descriptive của nhóm quan sát; không chứng minh semantic validity hay lợi ích dự báo.

## Provenance missingness

Taxonomy gồm `SOURCE_MISSING`, `PARSER_FAILED`, `POLICY_FILTERED`,
`SEMANTICALLY_UNKNOWN`, `STRUCTURALLY_ABSENT`, `LOST_IN_ADAPTER`,
`UNKNOWN_UNRESOLVED`. `NOT_CONSUMED` là trạng thái tiêu thụ độc lập, không phải lý do
missing.

Stage evidence hiện hỗ trợ transition corrected_TASK24 → TASK25_input ở mức cohort:
với từng field, số corrected values không thiếu được phân loại
`LOST_IN_ADAPTER` vì code/contract adapter đặt field bằng `None`, trên cohort ID đã
join 100%. Các giá trị null ở corrected được giữ `UNKNOWN_UNRESOLVED`; không có
provenance upstream theo row để phân biệt source, parser hay policy. `area_basis`
không có field tương ứng ở structured-source schema theo contract. Contract ghi nhận
floor có 1.119 low-confidence qualitative bands bị policy-filtered ở mức tổng hợp
fit scope; không gán nhãn này cho từng listing vì không có row-linked trace. Vì vậy
bảng stage transitions xác nhận phần thông tin đã mất ở adapter nhưng không tuyên bố
đã giải thích hết null upstream.

`area_basis` corrected có 355 giá trị trong 6.263, còn Phase 0 fit có 282 trong
5.021; các mẫu số khác nhau giải thích chênh lệch. Structured stage cho floor 1.727
giá trị, nhưng approved/corrected fit có 608; con số tổng hợp policy filter không
đủ để quy toàn bộ chênh lệch thành một nguyên nhân theo row.

## Missingness, target và category support

Các bảng train-only so sánh phân phối target giữa rows có/không có giá trị field,
đồng thời có strata city/district/project với mẫu số hiển thị. Đây là thống kê mô tả,
không phải test missingness mechanism hay tác động nhân quả. Validation/test chỉ có
covariate coverage, missingness và category novelty; không có target summary.

Category support xuất đầy đủ theo split, cùng n rows, n property clusters, city và
project concentration, rare `<5` rows và category mới so với train. Các ngưỡng hiếm
chỉ là cờ kiểm kê để ưu tiên review, không phải quyết định gộp category. Không chạy
target encoding.

## Feature gap và hành động đề xuất

Feature-gap table phân biệt availability ở source/canonical/adapter/encoded stages,
consumption và tính engineerable. Nó ghi hypothesis, rủi ro leakage, yêu cầu dữ liệu
mới và thí nghiệm tương lai; đây là backlog nghiên cứu, chưa phải yêu cầu tạo feature.
Các action ưu tiên là hoàn thiện trace row-level bảy trường; adjudicate semantics;
review category support/normalization; xác minh nguồn/quality đối với records bị gắn
cờ; và chỉ sau khi được duyệt mới đăng ký một thử nghiệm có protocol. Không sửa
parser, dữ liệu, preprocessing hay model trong Phase 2D.

## Artifact index (15 bảng máy đọc được)

Tất cả nằm dưới `reports/avm/phase2d_data_eda/run_20261011/`; hash và input provenance
được ghi ở `manifest.json`.

| Output | Artifact |
|---|---|
| Field inventory | `inventory/field_inventory.json` |
| Target/outcome roles | `inventory/target_role_field.json` |
| Stage cohort coverage | `inventory/stage_coverage.json` |
| Per-field, per-stage coverage | `inventory/field_stage_coverage.json` |
| Full missingness | `missingness/full_missingness.json` |
| Co-missing patterns | `missingness/co_missing_patterns.json` |
| Seven-field audit | `seven_fields/seven_field_audit.json` |
| Categorical support | `categorical/categorical_support.json` |
| Feature gap | `feature_gap/feature_gap.json` |
| Decision matrix | `decisions/decision_matrix.json` |
| Preprocessing backlog | `decisions/preprocessing_backlog.json` |
| Feature engineering backlog | `decisions/feature_engineering_backlog.json` |
| Proposed data fixes | `decisions/data_fixes.json` |
| Open questions | `decisions/open_questions.json` |
| Top five next actions (proposal only) | `decisions/top5_next_actions.json` |

Implementation details are in `src/avm/diagnostics/phase2d_missing.py` and
`src/avm/diagnostics/phase2d_stages.py`. The field tables can be refreshed from the
saved tables without rereading the large pinned source artifacts with
`python scripts/refresh_phase2d_field_tables.py`.
