# Kiến trúc repo AVM căn hộ

**Loại:** hợp đồng kiến trúc cập nhật tại chỗ. **Cập nhật:** 02/10/2026. Trạng thái/artifact ở [CURRENT_STATUS.md](../CURRENT_STATUS.md); công việc và phụ thuộc ở [PLAN.md](../PLAN.md).

## Phạm vi và nguyên tắc

Mục tiêu gần là ước lượng **giá chào bán** căn hộ từ dữ liệu web tự thu thập, báo cáo theo từng thành phố có đủ mẫu. Giá giao dịch và “giá trị hợp lý” không phải nhãn của phiên bản này. Crawl nhiều thành phố không tự chứng minh mô hình đủ điều kiện triển khai ở từng thị trường.

Repo nên tiếp tục là **modular monolith, offline-first**: script điều phối các bước, thư viện `src/avm` chứa logic có thể test, artifact local có manifest. Chưa cần service, message queue hoặc database production. Một thay đổi parser/quality/model phải replay được từ raw đã lưu mà không crawl lại. Các bước downstream không được sửa raw hoặc checkpoint của crawler.

```text
source adapters ──> discovery + immutable snapshots ──> source-specific parsing
                                                  │
                                                  v
                                  quality + identity decisions
                                  (price, coordinates, project, duplicates)
                                                  │
                                                  v
                         canonical listing/property observations
                                  │                 │
                                  v                 v
                    versioned GEO/project     listing history
                       enrichment              + past-only comps
                                  └────────┬────────┘
                                           v
                              feature snapshot at as_of
                                           v
                         baseline AVM + leakage-aware evaluation
```

Mỗi mũi tên là một artifact versioned, có `run_id`, input hashes, phiên bản code/schema, số dòng vào/ra và báo cáo quality. Trạng thái `Clean / Proxy / Quarantine` là quyết định có giải thích và có thể tính lại, không phải thuộc tính bất biến của raw.

## Grain và định danh

| Entity | Một dòng đại diện cho | Khóa / lưu ý |
| --- | --- | --- |
| `discovery_observation` | Một lần thấy ID trên category/search | `source`, `source_listing_id`, `observed_at`, search/page/rank; không đồng nhất với một căn hộ. |
| `raw_snapshot` | Một lần fetch detail/category | `snapshot_id`, `fetched_at`, URL/status, `body_sha256`, đường dẫn raw; byte trùng vẫn có thể là hai lần quan sát. |
| `parsed_listing_revision` | Kết quả parser của một snapshot | `snapshot_id` + `parser_version`; giữ raw field, normalized field và field provenance riêng. |
| `listing_observation` | Một listing tại một thời điểm có thể dùng cho phân tích | `source`, `source_listing_id`, `snapshot_id`; một quảng cáo nhiều căn có thể sinh nhiều unit observations nhưng không được giả là nhiều property chắc chắn. |
| `property_cluster` | Giả thuyết các listing/repost nói về cùng căn hộ | `property_cluster_id` + `identity_version` + confidence; không dùng giá để ép hai căn thành một. |
| `project` | Dự án đã canonicalize | `project_id` + registry version; alias yếu giữ unresolved. |
| `geo_point` | Điểm tọa độ đã qua quality gate | `geo_point_id` + coordinate provenance/quality; dùng với cache GEO đã versioned. |
| `feature_snapshot` | Feature khả dụng tại thời điểm dự đoán | `observation_id`, `as_of`, feature-set version; mọi aggregate ghi rõ cửa sổ và nguồn. |

Không dùng `source_listing_id` làm property identity; không dùng project name hay tọa độ làm khóa căn hộ. `first_seen`/`last_seen` đến từ discovery/snapshot của chính hệ thống; `published_at` là lời khai trên trang và có thể khác thời điểm quan sát.

## Ranh giới module và artifact

| Trách nhiệm | Hiện có | Hướng đích / contract |
| --- | --- | --- |
| Crawl + provenance | `avm.sources`, `avm.acquisition`; Batdongsan nationwide trong `experiments/scraping` | Source adapter chỉ fetch/validate/store. Script live có cap, checkpoint, safe stop; không mang logic ML/quality. Giữ raw bất biến. |
| Parse + normalize | `avm.parsing`, script chuẩn hóa Batdongsan | Parser per-source sinh typed revision và `source_fields`; normalize giá/diện tích tách khỏi quyết định eligibility. Replay deterministically trên snapshot. |
| Quality | `avm.quality` cho Batdongsan; `avm.parsing.quality` cho nhánh Mogi | Các trục chất lượng và reason theo phiên bản; `Clean/Proxy/Quarantine` là kết quả tổng hợp có policy. Các contract scope/semantic riêng phải phân biệt với field đã triển khai. |
| Identity/project | `avm.national_dataset`, project ingestion và artifact review định danh | Project ID/alias/evidence, cluster và cạnh review; trường hợp mơ hồ giữ unresolved. Registry lịch sử đầy đủ vẫn là hướng đích. |
| GEO/GIS | `avm.geo`, GEO v4 đã review | Chỉ nhận tọa độ qua gate; output kèm status, OSM snapshot/schema/cache version. Không đổi GEO computation để chữa tọa độ đầu vào. |
| History + comps | Chưa có module ổn định | Event/snapshot history theo listing và cluster; inventory/price change/local median tính **past-only** tại `as_of`. |
| Canonical + modeling | `avm.national_dataset` cho Batdongsan; `avm.canonical` cho Mogi; `avm.modeling` có cohort/runner snapshot | Build đọc artifact đã gate; baseline và validation dùng split/version cố định, train-only transform. Hợp đồng snapshot và temporal là hai chế độ đánh giá khác nhau. |

Đặt code reusable vào `src/avm/<domain>/`, script trong `scripts/` chỉ nhận tham số, gọi thư viện và ghi artifact. Giữ `experiments/` cho thử nghiệm; chỉ chuyển một phần sang `src/avm` khi contract và test đã rõ. Không di chuyển pipeline đang chạy chỉ để làm đẹp cấu trúc.

`data/raw/` chứa payload/checkpoint gốc; `data/interim/` chứa parser revision và evidence; `data/processed/` chứa listing/observation/canonical/feature snapshot; `data/quality/` chứa manifest, quyết định và mẫu review; `reports/` chứa tổng hợp không phải source of truth. Artifact sinh ra vẫn local/ignored theo chính sách repo; không commit dữ liệu crawl hoặc thông tin liên hệ.

## Quality gates trước canonical và GEO

1. **Provenance:** 100% row được dùng có `source_listing_id`, snapshot reference/hash và parser version. Raw/listing/observation ID đối soát được; exception không mất âm thầm. Fetch time phải có chứng cứ crawler khi dùng temporal; `mtime` chỉ là thời gian provisional, không tự chặn baseline snapshot nếu các gate khác đạt.
2. **Target:** phân biệt total price, unit price, range, “from”, deposit, negotiable và missing. Unit tuple phải có evidence cùng clause; giá/diện tích cực trị vào review, không tự động coi là `clean` chỉ vì parse được số. Observation proxy/quarantine không vào train target mặc định.
3. **Tọa độ:** kiểm tra CRS/range, city phù hợp, sentinel/centroid lặp lại, provenance và độ chính xác (căn hộ/tòa/project/khu vực). Sai city hoặc placeholder vào quarantine GEO; giữ nguyên raw coordinate để audit, không thay bằng centroid giả.
4. **Identity:** project alias cần evidence; match cùng property cần nhiều tín hiệu độc lập (project/tòa, diện tích, phòng, tầng, text/image/time) và trạng thái `MATCH / POSSIBLE / DISTINCT`. Giá chỉ có thể là tín hiệu review phụ, không dùng để làm rò target vào split.
5. **Scope:** cohort từng thành phố chỉ nhận đúng city và phạm vi căn hộ. Cảnh báo parser theo market; tiêu đề có từ khóa đất/khách sạn/thương mại tạo review, chưa tự là nhãn loại tài sản.

Các gate phải xuất số lượng vào/ra, lý do bị loại, mẫu lỗi và phân bố theo source/city/time. Mỗi gate có test fixture cho bug đã gặp: tọa độ Hà Nội lặp trên listing HCM/Đà Nẵng, giá quá thấp, unit tuple giá cực trị, district HCM thiếu, và quảng cáo nhiều căn.

## Chống leakage và đánh giá

- Target là total asking price của unit observation đủ tin cậy; `price_text`, giá/m² của cùng listing, câu quảng cáo mang giá và derived target không được đi vào feature tại thời điểm dự đoán.
- Chọn `as_of` trước khi build feature. Project metadata, trạng thái ga/OSM và listing history phải có `available_at <= as_of`; nếu không chứng minh được lịch sử nguồn, gắn `current-map-only` và không dùng trong backtest lịch sử.
- Price change và local/project median chỉ dùng quan sát **trước** `as_of`; loại cùng `property_cluster_id` và repost của căn đang dự đoán khỏi comps. Aggregate, imputation, encoding và feature selection fit trên train fold.
- Baseline snapshot hiện dùng split theo `property_cluster_id` và city; ngày không là feature hoặc tiêu chí chia. Temporal evaluation là thí nghiệm riêng khi có lịch sử nhiều đợt và thời gian đáng tin. Mỗi chế độ báo giới hạn, seen/unseen project và city.
- Log input dataset hash, quality/identity/GEO/feature versions, cutoff, split IDs và metric theo strata. Không tối ưu model mạnh trước khi các gate trên ổn định.

## Hợp đồng hiện có và phần đề xuất

Tập AVM Batdongsan đã có observation, quality/identity review, cluster và enrichment; phạm vi thực tế và phiên bản ở [CURRENT_STATUS.md](../CURRENT_STATUS.md). History/comps past-only và khả dụng theo từng giá trị vẫn là phần cần hoàn thiện, không suy ra đã có chỉ từ sơ đồ kiến trúc.

GEO v4 được kiểm tra trong phạm vi nguồn/mẫu đã ghi; điều đó không xác nhận tọa độ mọi listing. Project replay/audit là kết quả parser nguồn, không tự xác nhận metadata đúng thời điểm listing hoặc duyệt candidate/model. Các task và tiêu chí triển khai được cập nhật duy nhất trong [PLAN.md](../PLAN.md).

Các hợp đồng Batdongsan, GEO, cohort snapshot và nhánh Mogi được phân loại trong [mục lục kiến trúc](README.md). Tài liệu này định nghĩa ranh giới giữa chúng; không giữ thêm bảng tiến độ hoặc lộ trình riêng.
