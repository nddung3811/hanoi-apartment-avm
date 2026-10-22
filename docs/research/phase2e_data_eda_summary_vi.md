# Phase 2E: tổng hợp data EDA và quyết định

## Kết quả và phạm vi

Phase 2E đối soát provenance bảy trường bị bỏ khỏi adapter, phân loại hỗ trợ category, rà quality/GEO/lịch sử và lập backlog có điều kiện. Phân tích dùng cohort covariate đã pin: 6.263 observation (4.072 train, 949 validation, 1.242 test). Không fit, tuning, chạy candidate, thay feature/preprocessing/model/reference, mở nhãn validation/test, sửa dữ liệu hay sửa anchor. HTML gốc không được đọc hoặc replay.

| Hạng mục nghiệm thu | Kết quả |
|---|---|
| A — Còn blocker dữ liệu nào? | Chưa có blocker chứng minh dữ liệu đầu vào phải sửa trước mọi thí nghiệm. Giới hạn quan trọng: HTML chưa replay; history chưa chứng minh repost/revision; marker GEO test vắng nguyên nhân; 7 giá trị có thể khôi phục hiện đang mất ở adapter. Trước thí nghiệm furniture cần xác nhận rõ slot/transformer T00 hiện hữu có thể khôi phục đúng treatment mà không đổi cấu hình còn lại. |
| B — Trường nào đủ điều kiện đăng ký riêng? | `listing_furniture` được chọn cho thí nghiệm đầu có điều kiện nhờ provenance mapping, nghĩa claim rõ ở mức listing, và 3.285/4.072 train known. Hai orientation có semantic compass rõ và coverage 2.095/2.185 train, đủ cân nhắc study riêng ở lượt sau. `listing_legal_status_claim` có coverage tốt nhưng cần review từ vựng claim/mixed trước đăng ký. Readiness từng chiều tách trong [bảng bảy trường](phase2e_seven_field_adjudication_vi.md). Không field nào đã được thử nghiệm. |
| C — Trường nào chưa đủ bằng chứng cho quyết định rộng? | `area_basis` chỉ 224/4.072 train; subgroup study có thể làm nhưng không đại diện cohort. Floor có 892 train qualitative bands và 488 train numeric; cần xác định representation trước khi đặt protocol. Tower có 512 train/482 khóa fit, collision project scope và ngữ nghĩa tower/block cần review. Những giới hạn này không đồng nghĩa cấm nghiên cứu subgroup. |
| D — Sửa dữ liệu nào trước, uncertainty nào giữ? | Chỉ đề xuất hai cập nhật metadata an toàn trước modeling: sửa cách diễn giải queue 145 hàng và giữ các bucket GEO tách biệt, không sửa dữ liệu/coordinate. Repeated listing giữ nguyên đến khi có timestamp/source evidence. Furniture là uncertainty về adapter/model input, không phải sửa dữ liệu áp dụng trước; cần duyệt riêng versioned experiment. |
| E — Một thí nghiệm duy nhất? | Có điều kiện: phục hồi riêng giá trị canonical `listing_furniture` vào đúng slot contract T00, giữ categorical UNKNOWN/rare/OHE, missing=`UNKNOWN`, 33 slot khác/model/reference/cấu hình bất biến. Cần phê duyệt cấu hình phiên bản mới; không sửa T00 đã seal; hiện chưa chạy. |

## Kết quả chính

### Provenance và bảy trường

Cache [manifest](../../reports/avm/phase2e_data_adjudication/run_20261011/shared/manifest.json) và [cohort target-safe](../../reports/avm/phase2e_data_adjudication/run_20261011/shared/phase2e_cohort.jsonl) giữ 6.263 hàng. Giá trị nhãn bị loại trước khi giải mã; không có target trong shared cache. [Ledger observation × field](../../reports/avm/phase2e_data_adjudication/run_20261011/provenance/seven_field_row_ledger.jsonl) theo dõi đường dẫn structured/F1/approved/corrected/adapter và phân biệt `SOURCE_MISSING`, `PARSER_FAILED`/ambiguous, `POLICY_FILTERED`, `SEMANTICALLY_UNKNOWN`, `STRUCTURALLY_ABSENT`, `LOST_IN_ADAPTER`, `NOT_CONSUMED` và `UNKNOWN_UNRESOLVED` theo evidence cụ thể. Trạng thái tiêu thụ là trục riêng: cả bảy giá trị canonical được tìm thấy trong snapshot vẫn đi vào TASK25 dưới dạng `None` → constant `UNKNOWN`.

Canonical coverage full cohort / train+validation / train / validation / test: `area_basis` 355/282/224/58/73; `listing_floor` 770/608/488/120/162; `listing_furniture` 5.006/4.037/3.285/752/969; `listing_legal_status_claim` 5.550/4.445/3.602/843/1.105; `listing_house_orientation` 3.183/2.550/2.095/455/633; `listing_balcony_orientation` 3.357/2.673/2.185/488/684; `listing_building_tower` 804/633/512/121/171. Đây là coverage covariate, không phải metric trên test.

Với floor, 1.405 candidate band (`low`, `middle`, `high_unspecified`) có evidence row-level `policy_filtered`; gồm 892 train +227 validation +286 test, nên con số fit là 1.119. Không thay thế band bằng floor số. `listing_furniture` có bốn nhóm listing-claim, không phải xác nhận inventory thật. Legal là claim chưa xác minh; orientation nhà và ban công tách biệt; tower key phải giữ project scope; `area_basis` chỉ nhận net/gross có chứng cứ tường minh.

### Quality, GEO, lịch sử

- Quality queue có 145 hàng: 131 train, 8 validation, 6 test. Có 120 `NEEDS_SOURCE_REVIEW` và 25 `PLAUSIBLE_BUT_UNVERIFIED`; query/val/test không có giá/ratio được đọc. Đây là metadata erratum cho Phase 2D, không sửa artifact seal.
- GEO có 6.263 observation duy nhất; 5.434 cặp tọa độ hữu hạn, 829 không hữu hạn: 669 có marker `coordinate_not_valid` và 160 không marker, toàn bộ 160 thuộc test. Có 632 `CITY_REFERENCE_MISSING`, 134 `CITY_MISMATCH`, 63 `SUSPICIOUS_DEFAULT`. Marker vắng ở test không chứng minh lỗi join/geocoder; nguyên nhân marker không có trong nguồn. 50 khoảng cách hồ bằng 0 chưa được xác minh bằng hình học.
- Lịch sử lặp có 42 nhóm/200 observation: 29 nhóm/136 train, 10 nhóm/42 validation, 3 nhóm/22 test. Mỗi nhóm chỉ có một timestamp crawler và thiếu chứng cứ timestamp lịch sử; đây có thể là fan-out nhiều unit cùng lần crawl. Không kết luận repost, duplicate hay biến động giá, và không gộp observation.

Chi tiết và ledger: [quality/GEO/history report](phase2e_quality_geo_history_vi.md), [quality dispositions](../../reports/avm/phase2e_data_adjudication/run_20261011/quality/quality_dispositions.json), [GEO reasons](../../reports/avm/phase2e_data_adjudication/run_20261011/geo/geo_reason_ledger.json), [repeated-listing history](../../reports/avm/phase2e_data_adjudication/run_20261011/history/repeated_listing_history.json).

## Đề xuất xử lý

Register chỉ là đề xuất, chưa áp dụng. Metadata correction queue/GEO có thể được ghi nhận ngoài sealed Phase 2D; lịch sử cần thêm evidence. Một thay đổi ảnh hưởng model được ưu tiên có điều kiện: chỉ `listing_furniture` được khôi phục vào slot contract T00 vốn có trong cấu hình thí nghiệm phiên bản mới được duyệt. Giữ nguyên categorical UNKNOWN/rare/OHE, bốn category, missing=`UNKNOWN`, 33 slot khác, model/reference và toàn bộ cấu hình. Không đổi encoding, không chuẩn hóa, không sửa T00 đã seal. Nếu đường đi/slot hiện hữu không thể khôi phục đúng như trên thì chưa đăng ký chạy. Không có thí nghiệm nào được thực hiện trong Phase 2E.

## 10 đầu ra Phase 2E

1. [Tóm tắt provenance 7 trường](../../reports/avm/phase2e_data_adjudication/run_20261011/categories/seven_field_category_support.json) và [ledger theo observation](../../reports/avm/phase2e_data_adjudication/run_20261011/provenance/seven_field_row_ledger.jsonl).
2. [Semantic/alias review 7 trường](phase2e_seven_field_adjudication_vi.md) và [artifact semantic](../../reports/avm/phase2e_data_adjudication/run_20261011/seven_fields/seven_field_semantic_adjudication.json).
3. [Rare-category adjudication](../../reports/avm/phase2e_data_adjudication/run_20261011/categories/rare_category_adjudication.json).
4. [145-row quality disposition](../../reports/avm/phase2e_data_adjudication/run_20261011/quality/quality_dispositions.json) và [summary](../../reports/avm/phase2e_data_adjudication/run_20261011/quality/quality_summary.json).
5. [GEO reason ledger](../../reports/avm/phase2e_data_adjudication/run_20261011/geo/geo_reason_ledger.json) và [summary](../../reports/avm/phase2e_data_adjudication/run_20261011/geo/geo_summary.json).
6. [Repeated-listing history](../../reports/avm/phase2e_data_adjudication/run_20261011/history/repeated_listing_history.json) và [summary](../../reports/avm/phase2e_data_adjudication/run_20261011/history/history_summary.json).
7. [Data-fix register](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/integrated_data_fix_register.json).
8. [Preprocessing decision preparation](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/preprocessing_preparation.json).
9. [Feature-gap table](../../reports/avm/phase2e_data_adjudication/run_20261011/feature_gap/feature_gap_phase2e.json).
10. [Ranked experiment backlog](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/experiment_backlog.json).

[Focused decision matrix](../../reports/avm/phase2e_data_adjudication/run_20261011/decisions/focused_decision_matrix.json) and [manifest/hash register](../../reports/avm/phase2e_data_adjudication/run_20261011/manifest.json) cross-link the evidence and pin files.

## Giới hạn kết luận

`SOURCE_MISSING` chỉ phản ánh pinned structured/F1 evidence; không khẳng định HTML gốc thiếu giá trị. Không có nguồn replay HTML nên chưa giải quyết provenance upstream cho mọi trường. Support count mô tả cohort này, không phải ngưỡng đủ dữ liệu phổ quát. Không suy luận cơ chế missingness, giá trị dự báo hay quan hệ nhân quả từ các bảng mô tả. Validation/test chỉ dùng covariates để mô tả coverage và marker; không dùng target.

## Kiểm tra artifact

- `scripts/run_phase2e_seven_field_audit.py`: đọc 6.263 hàng trong shared cache một lần sau khi sửa project identity fallback; category support kiểm tra có `source_support` và source→canonical, bao gồm `area_basis` từ parsed F1 `features.area_basis`.
- `scripts/compose_phase2e_outputs.py`: tạo lại semantic, rare-category, feature-gap, preprocessing, backlog, fix register và decision matrix.
- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_phase2e_shared_cache.py tests/test_phase2e_adjudication.py`: 9 passed.
- `.venv\Scripts\python.exe -m ruff check src/avm/diagnostics/phase2e_shared_cache.py src/avm/diagnostics/phase2e_adjudication.py scripts/run_phase2e_shared_cache.py scripts/run_phase2e_seven_field_audit.py scripts/compose_phase2e_outputs.py scripts/finalize_phase2e_manifest.py tests/test_phase2e_shared_cache.py tests/test_phase2e_adjudication.py`: All checks passed.
- [Manifest cuối](../../reports/avm/phase2e_data_adjudication/run_20261011/manifest.json) chứa SHA256 của báo cáo, ledger, artifacts B, script và shared cache.

Không chạy full test suite hoặc model fit trong lượt này.
