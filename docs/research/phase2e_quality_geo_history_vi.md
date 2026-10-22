# Phase 2E — quality, GEO và lịch sử listing

## Phạm vi và kiểm soát

Phần B chỉ đọc dữ liệu đã pin và cache target-free. Cache cohort [phase2e_cohort.jsonl](../../reports/avm/phase2e_data_adjudication/run_20261011/shared/phase2e_cohort.jsonl) có SHA-256 `89926e3e964e6ec0344288cf4557eba70738132bc0cf06814be484668106428f`, gồm 6.263 ID duy nhất: 4.072 train, 949 validation và 1.242 test. Cả năm stage nguồn khớp đủ 6.263 ID. Cache không có key target/label; label source chưa mở trong lượt quét. Giá chỉ được đọc từ các trường `*_train_only` của queue cho train. Không đọc giá validation/test, không sửa dữ liệu, không loại hàng, không fit model và không chạy experiment.

## 145 hàng trong quality queue

Queue có 145 hàng: 131 train, 8 validation và 6 test. Có 118 hàng mang ít nhất một flag dựa trên giá hoặc price/area ratio; cả 118 đều ở train. Hai mươi bảy hàng còn lại chỉ có flag cấu trúc hoặc GEO. `area_basis` thiếu ở 145/145 hàng, nên không thể xem ratio theo diện tích là đơn vị đã xác minh. Giá và ratio được để trống cho cả 14 hàng validation/test.

Disposition từng ID gồm 120 `NEEDS_SOURCE_REVIEW` và 25 `PLAUSIBLE_BUT_UNVERIFIED`. Quy tắc disposition đã khai báo trước khi tổng hợp: `NEEDS_SOURCE_REVIEW` nếu hàng có marker `coordinate_not_valid` hoặc ít nhất một flag train-only price/ratio; `PLAUSIBLE_BUT_UNVERIFIED` nếu chỉ có flag cấu trúc. Không hàng nào đủ chứng cứ để gọi `CONFIRMED_DATA_ERROR` hoặc `CONFIRMED_VALID`; chưa có repost/history nào được xác nhận. Trong 145 hàng, 46 có marker `coordinate_not_valid`, 118 có flag giá/ratio, phần giao nhau là 44 hàng; union là 120. Flags là multilabel và chỉ dùng để chọn hàng cần xem, không phải nhãn lỗi. Pointer tới snapshot và hash artifact xác nhận lineage của dữ liệu đã pin, nhưng không xác minh nội dung HTML; raw HTML không được đọc lại. Chi tiết từng ID, giá train-only, area/phòng và pointer nguồn nằm ở [quality_dispositions.json](../../reports/avm/phase2e_data_adjudication/run_20261011/quality/quality_dispositions.json); số tổng hợp ở [quality_summary.json](../../reports/avm/phase2e_data_adjudication/run_20261011/quality/quality_summary.json).

Đây là erratum diễn giải Phase 2D, không sửa artifact đã seal: “145 hàng trong queue” không có nghĩa “145 hàng có target train”. Chỉ 131 hàng thuộc train; 14 hàng query có flag cấu trúc và target/ratio null.

## GEO reason ledger

Trên 6.263 ID có 5.434 cặp tọa độ finite và 829 hàng không có cặp finite. ID-level join phân loại 829 hàng này thành 632 `city_reference_missing`, 134 `city_mismatch` và 63 `suspicious_default_coordinate` theo metadata GEO đã pin. Theo partition, số hàng không có cặp lần lượt là train=545, validation=124, test=160.

Marker TASK24 `coordinate_not_valid` chỉ có ở 669 hàng: 503 `city_reference_missing`, 114 `city_mismatch` và 52 `suspicious_default_coordinate`. Đây chính xác là train=545 cộng validation=124; test có 0 marker. Toàn bộ 160 hàng test không có cặp finite và marker `quality_reason` để trống. Vì vậy chênh lệch 160 nằm trọn ở test scope; không phải ngẫu nhiên thiếu 160 ID trong join. Artifact không giải thích vì sao marker vắng ở test, nên không kết luận rằng các hàng này hợp lệ hay lỗi đã được adjudicate. Ledger từng ID và cross-tab nằm ở [geo_reason_ledger.json](../../reports/avm/phase2e_data_adjudication/run_20261011/geo/geo_reason_ledger.json) và [geo_summary.json](../../reports/avm/phase2e_data_adjudication/run_20261011/geo/geo_summary.json).

Không có bằng chứng xác nhận geocoder failure và không có tọa độ nào bị sửa. Số POI bằng 0 được giữ như giá trị, không coi là missing. Có 50 `distance_lake_m = 0`; cả 50 có cặp finite và metadata `coordinate_quality=valid`, nguồn `listing_valid` (34 train, 7 validation, 9 test). Vẫn cần geometry/point-in-waterbody evidence để kết luận đúng sai; overlay metadata chỉ chứng minh giá trị và nguồn đã lưu, không chứng minh geometry ngoài đời.

## 42 nhóm source_listing_id lặp

42 nhóm gồm 200 observations (158 observations nhiều hơn một hàng mỗi group); không group nào bị gộp. Mỗi group cùng một `observed_at` crawler timestamp và cả 42 đều ghi `timestamp_evidence_status=not_provided`. Có 39 group mà toàn bộ ID có dạng `extracted_unit:N`; 3 group không thuần loại đó. Theo split, 29 group/136 row thuộc train, 10 group/42 row validation và 3 group/22 row test. Các hàng có area/phòng khác nhau. Mẫu này **phù hợp với** giả thuyết bung nhiều unit trong cùng lần thu thập, nhưng chưa xác nhận source span thực sự có các unit riêng. Không group nào chứng minh repost, revision, duplicate ingestion hoặc thay đổi giá theo thời gian. Giữ nguyên từng observation và không collapse theo `source_listing_id`. Chi tiết từng ID nằm ở [repeated_listing_history.json](../../reports/avm/phase2e_data_adjudication/run_20261011/history/repeated_listing_history.json).

Trong sáu group giao với quality queue có 12 observation rows trong queue: 5 group train có 11/15 giá train-only được thấy qua queue; group validation có một queue row và target bị giữ lại. Giá khác nhau giữa một số unit không tạo bằng chứng thay đổi theo thời gian, vì các group có cùng acquisition timestamp và nguồn listing-time chưa có.

## Data Fix Register đóng góp

1. **SAFE_CORRECTION, metadata only:** ghi rõ 145 = 131 train-target-eligible + 14 query covariate-only; không sửa Phase 2D đã seal.
2. **SAFE_CORRECTION, metadata only:** giữ reason GEO theo ID; không đổi tọa độ hoặc tự gán geocoder failure.
3. **NEEDS_MORE_EVIDENCE:** không áp dụng rule history/merge cho các listing lặp trước khi có bằng chứng source span và listing timestamp.

Không có data fix làm thay đổi model input được khuyến nghị trước modeling từ phần audit này. Các field của ba mục nằm ở [data_fix_register_contribution.json](../../reports/avm/phase2e_data_adjudication/run_20261011/data_fix_register_contribution.json); SHA-256 và input pins nằm ở [manifest_contributions.json](../../reports/avm/phase2e_data_adjudication/run_20261011/manifest_contributions.json).

## Giới hạn

Các bản ghi structured/corrected và metadata đã ID-link theo cache. Raw HTML không được replay. Query target không được đọc. Tọa độ, distance và source status ở đây là những giá trị đã lưu trong pinned overlay, không phải kiểm chứng độc lập ngoài đời. Các kết luận `NEEDS_SOURCE_REVIEW` và `PLAUSIBLE_BUT_UNVERIFIED` cần giữ như vậy cho đến khi có chứng cứ listing phù hợp. Phần B không chọn treatment hay modeling experiment; việc đó cần tích hợp với phần A sau peer review.
