# Kiến trúc repo AVM căn hộ

## Phạm vi và nguyên tắc

Mục tiêu gần là ước lượng **giá chào bán** căn hộ từ dữ liệu web tự thu thập, trước mắt đánh giá cho Hà Nội. Giá giao dịch và “giá trị hợp lý” không phải nhãn của phiên bản này. Crawl nhiều thành phố là nguồn dữ liệu/kiểm thử parser; không tự động mở rộng phạm vi mô hình Hà Nội.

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
| Quality | `avm.parsing.quality`, audit scripts | Các trục riêng: `target_quality`, `coordinate_quality`, `scope_quality`, `semantic_quality`; decision + reason + rule version. `Clean/Proxy/Quarantine` là kết quả tổng hợp có policy. |
| Identity/project | canonical Mogi v0.x, alias project giới hạn | Registry project có ID/alias/evidence; duplicate/repost resolver sinh cluster và cạnh match có confidence. Review thủ công cho trường hợp mơ hồ. |
| GEO/GIS | `avm.geo`, GEO v4 đã review | Chỉ nhận tọa độ qua gate; output kèm status, OSM snapshot/schema/cache version. Không đổi GEO computation để chữa tọa độ đầu vào. |
| History + comps | Chưa có module ổn định | Event/snapshot history theo listing và cluster; inventory/price change/local median tính **past-only** tại `as_of`. |
| Canonical + modeling | `avm.canonical`, `avm.modeling` diagnostic v0.x | Canonical build đọc artifact đã gate, không đọc trực tiếp HTML; baseline và validation dùng split/version cố định, train-only transform. |

Đặt code reusable vào `src/avm/<domain>/`, script trong `scripts/` chỉ nhận tham số, gọi thư viện và ghi artifact. Giữ `experiments/` cho thử nghiệm; chỉ chuyển một phần sang `src/avm` khi contract và test đã rõ. Không di chuyển pipeline đang chạy chỉ để làm đẹp cấu trúc.

`data/raw/` chứa payload/checkpoint gốc; `data/interim/` chứa parser revision và evidence; `data/processed/` chứa listing/observation/canonical/feature snapshot; `data/quality/` chứa manifest, quyết định và mẫu review; `reports/` chứa tổng hợp không phải source of truth. Artifact sinh ra vẫn local/ignored theo chính sách repo; không commit dữ liệu crawl hoặc thông tin liên hệ.

## Quality gates trước canonical và GEO

1. **Provenance:** 100% row được dùng có `source_listing_id`, snapshot reference, parser version và thời điểm fetch. Raw/listing/observation ID đối soát được; exception không bị mất âm thầm.
2. **Target:** phân biệt total price, unit price, range, “from”, deposit, negotiable và missing. Unit tuple phải có evidence cùng clause; giá/diện tích cực trị vào review, không tự động coi là `clean` chỉ vì parse được số. Observation proxy/quarantine không vào train target mặc định.
3. **Tọa độ:** kiểm tra CRS/range, city phù hợp, sentinel/centroid lặp lại, provenance và độ chính xác (căn hộ/tòa/project/khu vực). Sai city hoặc placeholder vào quarantine GEO; giữ nguyên raw coordinate để audit, không thay bằng centroid giả.
4. **Identity:** project alias cần evidence; match cùng property cần nhiều tín hiệu độc lập (project/tòa, diện tích, phòng, tầng, text/image/time) và trạng thái `MATCH / POSSIBLE / DISTINCT`. Giá chỉ có thể là tín hiệu review phụ, không dùng để làm rò target vào split.
5. **Scope:** một listing ngoài Hà Nội có thể hợp lệ cho collection nhưng không thuộc cohort model Hà Nội. Cảnh báo parser phải theo market thay vì dùng hộp Hà Nội cho toàn quốc.

Các gate phải xuất số lượng vào/ra, lý do bị loại, mẫu lỗi và phân bố theo source/city/time. Mỗi gate có test fixture cho bug đã gặp: tọa độ Hà Nội lặp trên listing HCM/Đà Nẵng, giá quá thấp, unit tuple giá cực trị, district HCM thiếu, và quảng cáo nhiều căn.

## Chống leakage và đánh giá

- Target là total asking price của unit observation đủ tin cậy; `price_text`, giá/m² của cùng listing, câu quảng cáo mang giá và derived target không được đi vào feature tại thời điểm dự đoán.
- Chọn `as_of` trước khi build feature. Project metadata, trạng thái ga/OSM và listing history phải có `available_at <= as_of`; nếu không chứng minh được lịch sử nguồn, gắn `current-map-only` và không dùng trong backtest lịch sử.
- Price change và local/project median chỉ dùng quan sát **trước** `as_of`; loại cùng `property_cluster_id` và repost của căn đang dự đoán khỏi comps. Aggregate, imputation, encoding và feature selection fit trên train fold.
- Split chính theo thời gian và group theo `property_cluster_id`; thêm báo cáo seen/unseen project và source/city. Split listing ngẫu nhiên hiện có chỉ là diagnostic, không là metric headline.
- Log input dataset hash, quality/identity/GEO/feature versions, cutoff, split IDs và metric theo strata. Không tối ưu model mạnh trước khi các gate trên ổn định.

## Lộ trình triển khai có thứ tự

1. **Đóng băng và audit snapshot hiện tại:** manifest cho 2.967 listing, đối soát raw/processed; chạy lại quality report trên denominator hiện tại. Không sửa crawler state.
2. **Quality v1:** price semantics/target gate và coordinate gate; sửa cảnh báo Hà Nội-hardcoded theo city. Tiêu chí: không có tọa độ sai city/placeholder hoặc giá không rõ ngữ nghĩa trong tập `clean` đưa vào GEO/train.
3. **Identity v1:** project registry và candidate duplicate/repost; review mẫu hard cases. Tiêu chí: mỗi merge có evidence/version, split không cắt cùng property cluster qua train/test.
4. **Canonical v1:** một schema chung cho Mogi/Batdongsan với raw provenance và observation eligibility tách biệt. Tiêu chí: build offline tái lập, row-count reconciliation, không mất record mà thiếu exclusion reason.
5. **History/comps v1:** thu nhiều mốc thời gian thật; `first_seen`/`last_seen`, price changes, inventory và 30/90-day comps. Tiêu chí: test time-travel chứng minh không đọc dữ liệu sau `as_of`.
6. **Baseline và validation:** median baseline, model nhỏ, temporal + cluster-disjoint holdout, error slices. Chỉ thêm macro/social khi chuỗi thời gian đủ dài và có `available_at` đáng tin.

## Trạng thái hiện tại cần phân biệt

GEO v4 đã được manual review ở phạm vi mẫu và có thể dùng **với giới hạn đã ghi nhận**; điều đó không xác nhận tọa độ listing đầu vào. Snapshot Batdongsan hiện tại chưa qua quality gate của kiến trúc này: audit gần nhất chỉ bao phủ 2.849/2.967 listing, còn tọa độ lặp/sai city và một số target giá cực trị. `property_cluster_id`, project registry quốc gia và history past-only là **thiết kế đích**, chưa được coi là đã triển khai.

Các contract chi tiết đang có tiếp tục nằm trong `acquisition.md`, `semantic_parsing.md`, `canonical_baseline.md`, `project_spatial_enrichment.md`, `national_geo_enrichment.md` và `geo_v1_contract.md`. Tài liệu này định nghĩa ranh giới và thứ tự tích hợp giữa chúng, không thay thế các contract chuyên biệt.
