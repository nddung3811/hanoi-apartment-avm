# Data v2 — điều tra provenance nhóm `new_clean`

**Phạm vi lịch sử:** chủ sở hữu đã duyệt exclusion exact pre-existing flag cho 40 DEV rows trên toàn cohort; attempt 004 gồm 8.035 rows đã freeze và baseline fit/replay. Blocker chờ quyết định cohort bên dưới thuộc thời điểm điều tra. Các packet điều phối cũ được lưu cùng bằng chứng tại máy; xem [trạng thái hiện hành](../CURRENT_STATUS.md) trước khi dùng số liệu. Nội dung và kết quả điều tra gốc được giữ nguyên.

**Trạng thái: chặn comparable fitting, chờ quyết định lại cohort.** Điều tra chỉ đối chiếu 1.031 `new_clean` với 4.072 `old_overlap` và 2.972 `new_proxy` trên development OOF. Không sửa dữ liệu, không loại dòng và không chạy model mới.

## Kết luận cần xử lý

Có một cờ rà soát chất lượng được định nghĩa trước khi chạy OOF nhưng bị mất ý nghĩa khi admission Data v2 chỉ xét cặp giá–diện tích dương/hữu hạn: `city_robust_price_per_sqm_outlier_review_signal`.

Rule đánh dấu khi `abs(0.6745 × (log10(giá/diện tích) − median_city) / MAD_city) ≥ 5`, chỉ tính ở city có ít nhất 30 dòng. Đây là **review signal**, không phải điều kiện loại tự động. Các thông số và rule nằm trong [audit giá–diện tích](../../data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json) và [mã audit](../../scripts/audit_avm_candidate_price_area_semantics.py).

Trong `new_clean`, rule bắt **19/1.031** dòng; cả 19 trước đó có action `manual_review`. Trong OOF, **11/19 có APE >50%** và **5/19 >100%**. Nhóm cờ có MAPE 7.209%, P95 APE 1.347%; 1.012 dòng không cờ có MAPE 16,75%, P95 41,00%, với 29 dòng APE >50% và 6 dòng >100%. 19 dòng chiếm khoảng **89% tổng APE cộng dồn** của `new_clean`. Đây là tập trung lỗi theo rule độc lập với residual, không phải lý do để tự xóa dòng.

Cùng dấu hiệu xuất hiện trong control: `old_overlap` có 3 dòng cờ, cả 3 APE >50%; `new_proxy` có 18 dòng cờ, 5 APE >50% và 2 >100%. Vì nhóm cờ nhỏ, đặc biệt ở old overlap, các tỷ lệ này chỉ là mô tả. Tuy vậy, mức làm giàu lỗi của `new_clean` đủ để dừng comparable fitting đến khi quyết định lại trạng thái 19 dòng.

## Truy nguyên admission và pair giá–diện tích

Trong cohort Data v2 hiện tại, cả 1.031 được ghi `quality_eligibility=clean`, `quality_reason=null`, `target_quality=clean`, `price_quality=valid`, `price_outlier_reason=null`, `avm_eligibility=clean`; ledger chấp nhận theo `source_clean_finite_main_pair`. Audit chất lượng trước đó cũng ghi `quality_class=clean`, nhưng 1.027 dòng có `suggested_action=manual_review`, chỉ 4 dòng là `keep`.

Không tìm thấy cờ loại legacy hay lý do loại theo từng ID trong các record đã ghim. Vì vậy không thể khẳng định cả 1.031 từng bị loại do quality: điều có thể xác nhận là chúng ở ngoài tập OOF T00 cũ; audit trước đó đã đưa đa số vào hàng chờ rà soát. `manual_review` là action rà soát, không đồng nghĩa tự động quarantine.

Các trường target và diện tích đang dùng khớp chính xác với cặp số trong audit trước đó cho cả 1.031 dòng. Có 917 `confirmed_unit` và 114 `extracted_unit`. Với cả 114 extracted rows, tuple có `eligibility=clean`, có `source_row`, giá và diện tích dạng số khớp chính xác với cặp được đưa vào cohort. Đây xác nhận tính nhất quán giữa các artifact, nhưng không xác nhận đơn vị diện tích là thông thủy/tim tường hoặc chứng minh mọi claim giá là đúng.

Các tag semantics cho thấy 224 `single_unit`, 16 `multi_unit`, 5 `inventory_catalog`, còn 786 không có semantic review label. Mười sáu dòng mang tag `multi_unit` không có APE >50%; nhóm inventory có một dòng >50%. Các code `conflicting_area` (16), `conflicting_price` (10), và `multiple_distinct_targets` (17) không có dòng nào >50%. `gross_net_same_unit` xuất hiện ở 45 dòng, trong đó 4 dòng >50% và 1 dòng >100%. Audit không gắn cờ `combined_apartment_area_not_single_unit_area` hoặc `explicit_land_listing_not_apartment_area` cho `new_clean`. Không có cờ `from/range` rõ ràng trong các code review đã lưu; điều đó không chứng minh source text không có wording mơ hồ.

## Các nguyên nhân cũ và provenance

Các action/cause code của audit có thể chồng lấp: source-page price warning xuất hiện ở 1.013 dòng; cờ city robust ở 19; diện tích >500 m² ở 5; very-low price-per-area ở 1. Source warning quá phổ biến trong nhóm để tự giải thích đuôi lỗi: 33/1.013 dòng có APE >50%, trong khi nhóm 18 dòng không có warning có 7 trường hợp >50% (mẫu nhỏ). Cờ city robust là tín hiệu phân biệt rõ hơn.

Toàn bộ 1.031 dòng cùng nguồn `batdongsan`, cùng parser `batdongsan-detail-prototype-v0.1.5`; `raw_snapshot_path` có đủ 1.031 dòng và tọa độ đều `listing_valid`. Vì vậy không có đối chứng source/parser/template trong population này. Template ID không có trong record; timestamp evidence đều `not_provided`. Audit cũ có HTML hash trace cho 1.027 dòng có review finding; bốn dòng còn lại không mở HTML do không kích hoạt review. Điều này xác nhận trace/hash, không phải xác nhận ngữ nghĩa listing.

Project ID được nối bằng `explicit_project_href` với confidence 1.0 ở 970 dòng; 61 dòng unresolved. Trong 40 dòng APE >50%, 31 có project ID và 9 không có; 8/11 trường hợp >100% có project ID. Có 406 project ID, project lớn nhất chứa 21 dòng; năm project có nhiều dòng lỗi nhất chỉ chứa 5/31 lỗi >50% trong các dòng có project. Lỗi trải qua cả bảy city; Hanoi có 13/40 lỗi >50% và 5/11 lỗi >100%, nhưng không đủ để quy lỗi cho một city hoặc project.

## So sánh OOF với hai nhóm control

| Nhóm | N | MAPE | MdAPE | P90 APE | P95 APE | APE >50% | APE >100% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old overlap | 4.072 | 10,83% | 6,78% | 23,71% | 33,66% | 75 | 15 |
| New clean | 1.031 | 149,30% | 12,12% | 34,93% | 44,18% | 40 | 11 |
| New proxy | 2.972 | 11,27% | 6,91% | 25,11% | 35,85% | 61 | 10 |

MAPE của `new_clean` bị kéo lên mạnh bởi một đuôi lỗi nhỏ; median và P95 toàn nhóm không tăng tương ứng với MAPE. Phần lớn 1.031 dòng không mang cờ city-robust có phân bố lỗi gần control hơn, còn 19 dòng được cờ chứa phần lớn tổng APE. Tuy vậy, 29 dòng không cờ vẫn có APE >50%; không có căn cứ loại chúng.

## Giới hạn truy nguyên và quyết định

Cờ robust là rule có trước model, nhưng nó dùng `asking_price/area` và city median/MAD trên audit source-population 11.495 dòng; thống kê đó không fold-scoped. Vì vậy đây chỉ là bằng chứng sàng lọc hồi cứu, không phải feature leakage-safe, không chứng minh giá/diện tích sai, và không được dùng để tự động loại. Không mở snapshot HTML; các trường free-text trong audit không được xem, phân loại hay đưa vào báo cáo.

File audit giá–diện tích đã được parse để nối ID. Mọi phép tổng hợp lỗi và nhóm trong báo cáo chỉ dùng ba nhóm development nêu trên; không tính metric từ ngoài ba nhóm. Tuy nhiên, file có 11.495 record nên parser đã transiently nạp các record ngoài development; không thể tuyên bố file-level isolation. Không có giá trị ngoài ba nhóm được tổng hợp hoặc dùng để chọn model. Đây là giới hạn phạm vi được ghi lại.

**Quyết định:** giữ nguyên 1.031 dòng và mọi artifact cũ; **không fit comparable tiếp trên cohort này** cho đến khi chủ sở hữu quyết định cách xử lý 19 dòng city-robust/manual-review. Không sửa giá/diện tích và không đổi identity/folds dựa trên residual. Sau khi quyết định cohort được freeze lại, comparable research có thể tiếp tục trên cohort đã chốt.

Machine-readable summary và SHA pins nằm ở [summary.json](../../reports/avm/data_v2/run_20261012/provenance_investigation_attempt_001/summary.json).
