# Hanoi Apartment AVM — Research Synthesis & Execution Decision v1

## 1. Mục tiêu dự án

Xây dựng một **Automated Valuation Model (AVM) cho căn hộ Hà Nội từ dữ liệu web tự thu thập**, với chuỗi:

`web acquisition → raw snapshots → parsing → data quality → entity resolution → canonical property dataset → feature engineering → leakage-aware validation → ML → explainability`

### Phạm vi V1 đã chốt

V1 nên được mô tả là:

> **Mô hình dự đoán giá rao bán (asking price) căn hộ Hà Nội từ dữ liệu listing web.**

Không gọi V1 là mô hình “giá trị thị trường thật” hay “giá giao dịch” nếu chưa có transaction-level ground truth.

Primary target đề xuất:

`log(total asking price)`

chỉ trên các observation SINGLE_UNIT, có exact total price, focal-unit area rõ ràng, không có conflict price/area chưa giải quyết và có observation timestamp.

---

## 2. Bài học từ Kaggle / Ames

Kaggle House Prices dùng **79 explanatory variables** trên Ames Housing để dự đoán `SalePrice`. Điểm quan trọng không phải con số 79 mà là dataset đã rất sạch:

- row gần với một giao dịch bất động sản cụ thể;
- target là realized sale price;
- assessor-style attributes đã được chuẩn hóa;
- location, area, age, quality, rooms, garage, basement... đã được codify;
- không phải xử lý HTML, broker text, repost, cross-portal duplicates;
- unit of observation sạch hơn nhiều so với dữ liệu web Việt Nam.

Kết luận:

> **Ames dễ hơn chủ yếu vì nhiều uncertainty của data engineering đã được giải quyết trước modeling.**

Không cần tái tạo đúng 79 feature. Cần tìm các **information blocks** có predictive signal tốt và support đủ lớn.

---

## 3. Các nhóm signal nên ưu tiên

### Core property
- area;
- bedrooms;
- bathrooms;
- floor;
- tower/building;
- corner unit;
- view;
- balcony/direction;
- furniture/condition;
- legal status.

### Project / location
- canonical project ID;
- ward/district;
- coordinates;
- developer;
- handover year;
- project size/towers/units;
- project segment;
- compact spatial accessibility features.

### Listing history
- first_seen;
- last_seen;
- price revisions;
- description revisions;
- listing age.

### Local comparable / historical
- past-only project median price/m²;
- past-only ward/local median;
- recent comparable listings;
- support counts.

### Text
Description có thể chứa tower, floor, unit code, view, corner, furniture, renovation, legal information. Phải redact target-bearing text trước NLP/embedding.

### Macro / market
- interest rates;
- credit;
- CPI;
- supply;
- inventory;
- transaction volume.

Macro chưa phải ưu tiên V1 nếu chỉ có vài tháng dữ liệu vì property-level row count không tạo ra temporal sample size độc lập.

---

## 4. Rủi ro data quan trọng nhất

Thứ tự hiện tại:

1. **Unit-of-observation error**
2. **Duplicate / property identity**
3. **Target semantics**
4. **Project/location normalization**
5. **Temporal leakage**
6. **Text/aggregate leakage**
7. **Feature support / missingness**
8. **Model choice**

### Một listing không nhất thiết là một apartment

Nhiều quảng cáo có dạng quỹ căn, bảng hàng, danh sách căn, nhiều `(area, bedrooms, price)` trong cùng description.

`1 URL != 1 property`

### Một apartment có thể xuất hiện nhiều lần

Cùng căn có thể do nhiều broker đăng, owner + broker, repost, nhiều portal, nhiều thời điểm.

`N_raw listings >> N_unique properties`

Nếu cùng property xuất hiện ở cả train và test, score có thể bị thổi phồng.

### Asking price != transaction price

Web portal chủ yếu cung cấp giá niêm yết. V1 là asking-price model.

---

## 5. Data model nên dùng

Không ép mọi thứ thành một bảng listing duy nhất.

- **Discovery observation**: listing được discover ở đâu, lúc nào, page/filter/rank nào.
- **Snapshot**: trạng thái raw của listing tại một thời điểm crawl.
- **Source listing**: identity của quảng cáo trên từng portal.
- **Offer mention**: một listing có thể nói về một hoặc nhiều offer/unit candidate.
- **Canonical property entity**: căn hộ vật lý tiềm ẩn sau entity resolution.
- **Project entity**: dự án chuẩn hóa.
- **ML observation**: observation đủ quality để modeling.

---

## 6. Feature engineering

Không tối ưu theo số lượng feature. Mỗi feature/group phải “earn its place” bằng ablation.

Đề xuất ladder:
- A0: area
- A1: + beds/baths
- A2: + district/ward
- A3: + project ID
- A4: + project metadata
- A5: + tower/floor/view/direction/corner
- A6: + explicit text-extracted attributes
- A7: + sanitized text embeddings
- A8: + compact spatial features
- A9: + past-only local comparables
- A10: + listing history/time
- A11: + macro
- A12: + ensemble

Thêm leave-one-group-out vì các feature groups tương quan mạnh.

---

## 7. Validation strategy

Headline evaluation không được là random split.

### Primary
- future temporal holdout;
- property-cluster disjoint;
- aggregates strictly past-only;
- feature availability đúng prediction time.

### Report riêng
- known-project interpolation;
- low-support projects;
- unseen-project / cold-start;
- spatial/project holdout stress test.

Random/group split chỉ dùng để đo **optimism gap**.

---

## 8. Baseline phải đủ mạnh

Ít nhất:
- B0: global median unit price × area;
- B1: district/ward past-only median × area;
- B2: project past-only median × area;
- B3: recent comparable/KNN baseline;
- B4: regularized hedonic model;
- B5: Random Forest;
- B6: CatBoost / LightGBM / XGBoost;
- B7: ensemble nếu OOF đúng chuẩn.

So sánh khoa học quan trọng:

> **ML vs leakage-free past-only local comparable baseline**

---

## 9. Leakage checklist cốt lõi

### Direct / text
- target price xuất hiện trong text;
- price/m² derived từ target;
- `5.8 tỷ`, `80 triệu/m²`, `giá từ`, `giá chỉ`, `cắt lỗ`, `giảm 500 triệu`, `giá net`, `thu về`, ranges, payment algebra, obfuscation như `5 tỷ 8`, `5xxx`.

### Aggregate
- project median tính trên full dataset;
- target encoding dùng test;
- local comparable chứa target row.

### Temporal
- future comps;
- future revisions;
- project metadata cập nhật sau prediction time;
- macro data chưa được công bố tại prediction time.

### Duplicate
- same property/cross-portal repost nằm ở hai split.

---

## 10. Kết quả nghiên cứu mới: Pilot-first vs Crawl-first

Kết luận:

> **Không nên pure Pilot-first, cũng không nên Crawl-everything-first.**

Chiến lược tốt nhất:

> **Compliance-safe parallel acquisition + early audit + gated scaling.**

Hay ngắn hơn:

> **Collect early → scale conditionally → model late.**

Điểm quan trọng nhất:

> **Raw storage làm parsing reversible, nhưng không làm observation process reversible.**

Raw HTML/JSON có thể parse lại, nhưng không thể phục hồi:
- listing chưa từng được discover;
- trạng thái trước lần crawl đầu tiên;
- price revision đã mất;
- listing xuất hiện và biến mất giữa hai lần crawl;
- discovery rank/page/filter không được lưu;
- evidence không capture từ request ban đầu.

Vì vậy temporal acquisition nên bắt đầu sớm, nhưng chỉ sau acquisition smoke gate.

---

## 11. Quyết định execution tiếp theo

### Không làm ngay
- không crawl 50k–100k;
- không train CatBoost/XGBoost;
- không build feature store;
- không làm embeddings;
- không canonicalize toàn corpus;
- không brute-force entity resolution.

### Phase hiện tại: Acquisition Foundation + Smoke Gate

Mục tiêu:
1. định nghĩa target population / acquisition frame;
2. review ToS/robots/access constraints cho từng portal;
3. xây append-only raw snapshot architecture;
4. lưu discovery provenance;
5. smoke-test vài chục URL representative;
6. xác minh payload đầy đủ/replayable;
7. bắt đầu conservative temporal collection cho source pass gate;
8. lấy audit sample từ live stream song song.

---

## 12. Minimum safe raw schema

### Snapshot metadata
- snapshot_id
- source
- fetched_at_utc
- request_url
- final_url
- source_listing_id_raw
- http_status
- content_type
- fetch_outcome
- error_type
- payload_sha256
- body_storage_path
- crawler_version

### Discovery provenance
- discovered_at
- source
- listing URL / listing ID
- discovery_url
- search/filter params
- sort order
- page/cursor
- rank_on_page
- promoted/sponsored raw flag

### Raw content
Nếu source/access cho phép:
- raw HTML;
- raw JSON / embedded JSON;
- title_raw;
- description_raw;
- raw attribute key-value pairs;
- price/area/project text raw;
- published/updated raw timestamps;
- image URLs + order.

### Chưa cần quyết định
- normalized price;
- normalized area;
- project_id;
- listing class;
- property cluster;
- geocoding;
- ML features.

---

## 13. Storage recommendation

Cho personal project:

```text
data/
  raw/
    <source>/<YYYY>/<MM>/<DD>/<payload_hash>.html.gz
  metadata/
    discoveries
    snapshots
  derived/
    parsed/
    offer_mentions/
    entity_candidates/
    canonical_properties/
```

Practical choice:
- gzip/zstd raw bodies;
- SHA-256 content-addressing;
- metadata bằng DuckDB/Parquet hoặc SQLite/Postgres;
- raw blobs ngoài relational rows;
- không download toàn bộ full-resolution image ở V1;
- giữ image URLs/order, hash/thumbnail subset khi ER cần.

---

## 14. Pilot / audit design cập nhật

Pilot không nên là một random 1,000 duy nhất.

### Semantic/data-quality track
Khoảng 800–1,500 listings, stratified theo portal, project size, page/rank strata, price, time, project-known/unknown, cộng deliberate hard cases.

### ER track
Khoảng 2k–5k candidate pairs từ plausible blocks, cộng 100–300 cluster reviews.

Pilot dùng để refine:
- unit taxonomy;
- target semantics;
- annotation guideline;
- required raw evidence;
- parser failure modes;
- project resolution;
- ER candidate features;
- rough valid-yield estimate.

Không dùng pilot 1k để chứng minh rare bugs đã hết, duplicate prevalence chính xác, weekly crawl đủ hay blocking recall đã solved.

---

## 15. Scale gates

### Trước ~5k raw
Pass acquisition integrity gate:
- access/ToS/robots reviewed;
- conservative request rate;
- target population defined;
- crawl frame documented;
- discovery provenance stored;
- timestamps/source IDs/raw body/hash preserved;
- block/error/interstitial pages distinguishable.

### Trước ~20k raw
Pass semantic gate:
- listing taxonomy stable;
- target semantics stable;
- annotation guideline versioned;
- parser fixtures/tests;
- project resolution approach;
- ER candidate generator;
- coverage inspected.

### Trước 50k+
Pass scaling-quality gate:
- crawl-frame bias measured;
- deep-page inventory sampled;
- temporal change rate measured;
- revisit cadence evidence-based;
- drift monitoring;
- ER blocking recall tested;
- cluster audit;
- dataset reproducibly rebuildable.

---

## 16. Temporal collection

Temporal state là dữ liệu không thể khôi phục nếu chưa từng quan sát.

Khuyến nghị:
- discovery: daily nếu source constraints cho phép;
- newly discovered listing: fetch detail một lần;
- active temporal panel 2–4 tuần đầu: khoảng 2–3 ngày/lần;
- sau đó adaptive cadence dựa trên observed change rate;
- không default full-corpus daily.

Nguyên tắc:

> **Tối ưu marginal information per request.**

---

## 17. Research contribution tiềm năng

Contribution mạnh hơn “new model”:

> **Định lượng bao nhiêu apparent performance của web-listing AVM đến từ measurement contamination, duplicates, target-bearing text và invalid validation; sau đó đo incremental value của structured/project/text/spatial/comparable/temporal information dưới leakage-aware evaluation.**

Có thể đóng góp:
- data-quality taxonomy cho Vietnamese apartment listings;
- listing vs offer mention vs latent property framework;
- ER benchmark;
- leakage inflation study;
- group-level feature ablation;
- known-project vs cold-start evaluation.

---

## 18. Research sources cốt lõi

1. Kaggle — House Prices: Advanced Regression Techniques
2. De Cock (2011), DOI: 10.1080/10691898.2011.11889627
3. Rosen (1974), DOI: 10.1086/260169
4. Antipov & Pokryshevskaya (2012), DOI: 10.1016/j.eswa.2011.08.077
5. Čeh et al. (2018), DOI: 10.3390/ijgi7050168
6. Deppner & Cajias, DOI: 10.1007/s11146-022-09915-y
7. Soltani et al. (2022), DOI: 10.1016/j.cities.2022.103941
8. Baur et al. (2023), DOI: 10.1016/j.eswa.2022.119147
9. Knight (2002), DOI: 10.1111/1540-6229.00038
10. Birkeland et al. (2021), DOI: 10.53383/100319
11. Elmagarmid et al. (2007), DOI: 10.1109/TKDE.2007.250581
12. Papadakis et al. (2020), DOI: 10.1145/3377455
13. RFC 7089 — Memento
14. RFC 9309 — Robots Exclusion Protocol
15. ISO 28500 — WARC

---

## 19. Quyết định cuối cùng trước khi code

**Bước code tiếp theo không phải model và cũng chưa phải crawler production.**

Bước tiếp theo:

> **Xây một acquisition foundation nhỏ, replayable, append-only, có provenance và smoke gate.**

Definition of done:
- repo có cấu trúc rõ;
- raw snapshot immutable;
- discovery provenance được lưu;
- content hash/dedup storage hoạt động;
- error/block pages được phân biệt;
- source adapter interface tồn tại;
- smoke crawl chạy trên fixture/small allowed sample;
- parser chưa cần hoàn chỉnh;
- chưa scale;
- có tests cho raw capture/replay;
- sẵn sàng lấy audit sample từ live stream.

Nguyên tắc ngắn gọn nhất:

> **Preserve information early; postpone interpretation. Start history early; start scale late.**
