# Trạng thái chuẩn và kế hoạch đồng bộ repo

**Ngày chốt kiểm kê:** 2026-09-29, sau lần replay và dựng lại offline.

**Vai trò:** tài liệu trạng thái duy nhất của repo.
**Nguyên tắc:** khi số liệu ở tài liệu khác mâu thuẫn với file này, ưu tiên
artifact được dẫn ở đây. Tài liệu theo ngày chỉ dùng để đọc lại lịch sử.

## 1. Cách hiểu trạng thái

Mỗi hạng mục phải được ghi ở một trong bốn mức sau:

| Mức | Ý nghĩa | Được phép báo cáo |
| --- | --- | --- |
| `CODED` | Logic đã có trong code và có kiểm thử | Đã viết xong code, chưa khẳng định dữ liệu đã được dựng lại |
| `REPLAYED` | Code đã chạy trên một tập đầu vào xác định | Có kết quả trên đúng tập và đúng phiên bản được dẫn |
| `FROZEN` | Đầu vào, đầu ra, phiên bản và hash đã được cố định | Có thể dùng làm mẫu số chính thức cho báo cáo |
| `VALIDATED` | Đã qua kiểm tra chất lượng và điều kiện nghiệm thu | Có thể chuyển sang bước phụ thuộc tiếp theo |

Không dùng từ “xong” nếu mới ở mức `CODED`. Không gọi thư mục có thời gian sửa
mới nhất là bản chính nếu chưa có manifest và kiểm tra hoàn tất.

## 2. Nguồn sự thật hiện tại

### 2.1. Bộ dữ liệu căn hộ đang dùng để phân tích

| Thuộc tính | Giá trị đã xác minh |
| --- | ---: |
| Phiên bản | `batdongsan-national-avm-v1.6-b47ddfba278e` |
| Tin rao duy nhất | 10.507 |
| Dòng căn hộ/ứng viên căn hộ | 10.558 |
| Đủ điều kiện sạch | 4.345 |
| Dùng có điều kiện | 1.307 |
| Cách ly | 4.906 |
| Có mã dự án trực tiếp | 10.195 |
| Nối được metadata dự án | 10.091 |
| Xung đột vị trí tin–dự án | 55 |
| Có thời gian crawl trực tiếp | 10.030 |
| Thời gian còn tạm theo mtime file | 528 |
| Sẵn sàng đánh giá theo thời gian | Không |

Nguồn:

- `data/processed/national_avm/batdongsan-national-avm-v1.6-b47ddfba278e/manifest.json`
- `data/processed/national_avm/batdongsan-national-avm-v1.6-b47ddfba278e/report.json`

Đây là bản đóng băng mới dùng parser listing `v0.1.5`, hồ sơ dự án `v0.3.3`
và GEO v4. Nó bao gồm 10.507 listing trong checkpoint hiện có; chưa có bằng
chứng cho một cohort hợp nhất hơn 20.000 tin. Dataset đã `FROZEN`, nhưng chưa
`VALIDATED` để công bố đánh giá mô hình theo thời gian.

### 2.2. GEO

| Thuộc tính | Giá trị đã xác minh |
| --- | ---: |
| Dòng có tọa độ qua cổng chất lượng | 7.925 |
| Dòng đã enrich | 7.925 |
| Dòng không qua cổng tọa độ | 2.633 |
| Phiên bản đặc trưng | `geo-v4` |
| OSM snapshot | `vietnam-260916` |

Nguồn:
`data/processed/national_geo/0ebd01003aa3-vietnam-260916-geo-v4/report.json`
và report dataset `v1.6-b47ddfba278e`.

Trạng thái: `VALIDATED` trên 7.925 điểm đủ điều kiện của cohort 10.558. Tám
điểm mới đã được tính trong lượt này. OSM là bản đồ hiện tại, không phải bản
đồ lịch sử.

### 2.3. HTML và parser dự án

| Thành phần | Trạng thái chính xác |
| --- | --- |
| Code parser | `v0.3.3`, mức `REPLAYED`; audit cấu trúc đạt, claim mơ hồ còn chờ review |
| Artifact parser mới nhất | `v0.3.3`, 1.094 dự án, mức `REPLAYED` |
| Manifest đóng băng dùng cho audit | 1.094 HTML dự án, SHA256 `6b529914ffa7…` |
| Manifest collection khi chốt | 1.094 HTML dự án hợp lệ |
| Collection checkpoint | 1.094 thành công, 69 còn lại; dừng do lỗi fetch được hoãn |

Parser `v0.3.3` đã replay toàn bộ 1.094 HTML và được dùng trong dataset mới.
Audit xác nhận 1.094 hash, 1.094 ID riêng, không lệch ID hoặc manifest. Độ phủ
trên 1.094 hồ sơ: địa chỉ 1.093; trạng thái 884; số tòa 643; số tầng 526;
số căn 523; năm khởi công 55; hoàn thành 62; bàn giao 116; diện tích đất 22.
Trên cùng cohort 840 cũ, vài giá trị quy mô/năm được giữ thành claim cần review
vì phạm vi mơ hồ hoặc mâu thuẫn; không coi việc để trống là lỗi mất dữ liệu.

Audit còn phân biệt tín hiệu đã có trong HTML với phần chưa thấy trong phạm vi
quét. Mỗi hàng dưới đây có mẫu số 1.094 dự án:

| Trường | Đã parse | Có tín hiệu nhưng chưa nhận giá trị sạch | Không thấy sau quét |
| --- | ---: | ---: | ---: |
| Năm khởi công | 55 | 224 | 815 |
| Năm hoàn thành | 62 | 211 | 821 |
| Năm bàn giao | 116 | 227 | 751 |
| Số tòa | 643 | 224 | 227 |
| Số tầng | 526 | 420 | 148 |
| Tổng số căn | 523 | 390 | 181 |
| Diện tích đất | 22 | 497 | 575 |
| Địa chỉ | 1.093 | 1 | 0 |

“Có tín hiệu” gồm claim dạng text, mơ hồ và vùng HTML có cấu trúc mà parser
chưa nhận; không phải số giá trị có thể điền an toàn. Trường hợp không thấy
sau quét cũng chưa chứng minh tuyệt đối nguồn không có thông tin.

Nguồn:

- `src/avm/parsing/batdongsan_project.py`
- `data/quality/batdongsan_project_snapshot_manifest_frozen_20260929_6b529914ffa7.json`
- `data/processed/batdongsan_project_source_records_batdongsan-project-v0.3.3.json`
- `data/quality/batdongsan_project_parser_audit_v0.3.3_1094.json`
- `data/quality/batdongsan_project_collection_report.json`
- `data/quality/batdongsan_project_snapshot_manifest.json`

### 2.4. Crawl tin bổ sung

Checkpoint hiện có ghi nhận:

- 10.700 ID được phát hiện;
- 10.511 lượt detail tải và parse thành công, tương ứng 10.507 mã tin riêng;
- 64 phân vùng: 15 `EXHAUSTED`, 41 `BLOCKED_PENDING_RETRY`, 8 `FAILED`;
- supervisor đang `paused_no_runnable_partitions`.

Nguồn:

- `data/quality/batdongsan_full_current_snapshot_checkpoint.json`
- `data/quality/batdongsan_full_supervisor.json`
- `data/quality/national_quality/snapshot-0d5497a7eff3/report.json`
- `data/quality/national_quality/snapshot-0d5497a7eff3/project_candidates_frozen.json`

Checkpoint này đã được đóng băng thành `snapshot-560db145ae73`, rồi replay
10.507/10.507 HTML bằng parser listing `v0.1.5`. Bản quality cuối là
`snapshot-0d5497a7eff3`; 50/50 mẫu replay đối chiếu khớp. Có 10.144 HTML
listing mang liên kết dự án, tương ứng 1.163 mã dự án riêng. Con số “hơn
20.000 tin bổ sung” chưa được một manifest hợp nhất trong repo xác nhận; không
dùng con số đó làm mẫu số báo cáo hiện tại.

### 2.5. Cổng đánh giá mô hình

EDA đã được sinh từ dataset `v1.6-b47ddfba278e` tại
`reports/avm/offline_avm_20260929T100431966096Z_eda.json`. Báo cáo sẵn sàng
phát hành ở `data/quality/release_readiness/batdongsan-national-avm-v1.6-b47ddfba278e/readiness.json`
ghi 292 cặp ứng viên cùng căn, ảnh hưởng 421 mã tin còn chờ duyệt; 55 xung
đột vị trí tin–dự án; 528 dòng của 492 tin chưa có bằng chứng thời gian crawl.
Trong 4.345 dòng sạch, runner EDA đánh dấu 3.808 dòng đủ các trường lõi để
chạy mô hình hiện tại. Số dòng sạch còn thiếu từng trường: phòng tắm 467,
phòng ngủ 323, quận/huyện 62; các nhóm thiếu có thể chồng nhau. Đây là độ
đầy đủ của tập mô hình, không phải phân loại thêm tin rác.
Audit thời gian riêng ở
`data/quality/timestamp_audit/batdongsan-timestamp-review-v2-5f6b300ee5fa/`
xác nhận chưa khôi phục được dòng nào từ nguồn hiện có. Cổng đánh giá theo
thời gian vẫn `BLOCKED`; các kết quả mô hình lúc này chỉ được ghi là thử nghiệm.

Phép thử baseline giới hạn ở Hà Nội, chỉ giữ thời gian crawl trực tiếp, nằm tại
`reports/avm/offline_avm_20260929T101629540649Z_experiment.json` cùng file
`_split.json`. Có 1.302 dòng đủ trường lõi, chia theo thời gian thành 911
train, 195 validation, 196 test và không có cluster bị loại khi chia. Trong
ba mô hình B0/B1/B2, B1 (trung vị giá/m² theo quận) được chọn theo MAE của
validation; MAE trên test khoảng 1,95 tỷ đồng. Đây là phép thử chẩn đoán trên
một đợt crawl gần đây, chưa phải kết quả đánh giá cuối hay khả năng dự đoán
cho một giai đoạn tương lai độc lập.

### 2.6. Chất lượng code

- `pytest`: 509 kiểm thử đạt ngày 2026-09-29.
- `ruff check src scripts tests`: đạt, không còn lỗi.
- Git working tree có nhiều file chưa được theo dõi; chưa thể coi HEAD hiện tại
  là bản có thể tái lập toàn bộ pipeline.

## 3. Các mâu thuẫn đã nhận diện

| Mâu thuẫn | Kết luận chuẩn |
| --- | --- |
| 779, 840 hay 1.094 dự án | 779 và 840 là cohort cũ; 1.094 đã replay/audit bằng `v0.3.3` |
| Parser dự án `v0.3.3` đã chạy chưa | Đã replay 1.094 HTML và được dùng trong dataset mới |
| 10.483/10.534 hay 10.507/10.558 | Cặp đầu là cohort cũ; cặp sau là tin/dòng của cohort mới |
| 10.511 hay hơn 20.000 tin mới | 10.511 lượt parse = 10.507 ID riêng; hơn 20.000 chưa có manifest hợp nhất |
| GEO đã xong chưa | 7.925/7.925 dòng đủ điều kiện trong cohort mới đã có GEO |
| Dataset hiện tại đã dùng project mới chưa | Có; manifest trỏ artifact project `v0.3.3` |

## 4. Quy trình đồng bộ repo

### Bước 0 — khóa đầu vào

1. Dừng toàn bộ crawler và xác nhận không còn process ghi checkpoint.
2. Sao chụp các checkpoint cần dùng sang manifest bất biến.
3. Ghi hash, số ID duy nhất, số snapshot hợp lệ và số lỗi.
4. Không sửa `data/raw/`; chỉ tạo manifest mới tham chiếu tới raw.

**Đầu ra bắt buộc:** một manifest listing và một manifest project có version,
hash và thời điểm chốt.

### Bước 1 — kiểm kê và hợp nhất listing

1. Liệt kê tất cả checkpoint/snapshot thuộc đợt bổ sung.
2. Hợp nhất theo `listing_id` và snapshot, không cộng số đếm thô giữa các đợt.
3. Kiểm tra snapshot tồn tại, hash khớp và parser có thể replay.
4. Xuất bảng: phát hiện, tải thành công, parse thành công, trùng, lỗi và thiếu.

**Điều kiện đạt:** tổng listing mới có thể truy ngược tới manifest; khi đó mới
được chốt hoặc bác bỏ con số hơn 20.000.

### Bước 2 — replay parser

1. Replay listing trên manifest mới bằng parser listing hiện tại.
2. Replay toàn bộ 1.094 HTML dự án bằng parser `v0.3.3`.
3. Chạy audit project và so sánh cùng cohort 840 với `v0.3.1`.
4. Chỉ nâng parser mặc định khi không giảm các trường ổn định và không làm tăng
   xung đột ngoài ngưỡng đã giải thích.

**Đầu ra bắt buộc:** source records có version, replay report, parser audit và
bảng chênh lệch trước/sau.

### Bước 3 — dựng lại chất lượng và canonical dataset

1. Chạy chuẩn hóa giá, diện tích và tách tin nhiều căn.
2. Chạy cổng ngữ nghĩa, tọa độ và giá cực trị.
3. Nối listing với project records `v0.3.3` theo ID trực tiếp.
4. Tạo hàng chờ cho xung đột vị trí và nhận diện cùng căn; không tự merge ca
   mơ hồ.
5. Xuất riêng `clean`, `proxy`, `quarantine`.

**Điều kiện đạt:** tổng ba trạng thái bằng tổng dòng; mọi dòng có provenance;
manifest không trỏ artifact cũ.

### Bước 4 — GEO và thời gian

1. Enrich GEO cho toàn bộ tọa độ qua cổng chất lượng.
2. Đối chiếu cache hit với số điểm đủ điều kiện.
3. Gắn reason cụ thể cho tọa độ chưa dùng được.
4. Khôi phục thời gian crawl từ snapshot/checkpoint khi có bằng chứng; phần còn
   lại giữ provisional.

**Điều kiện đạt:** `geo_cache_hits == geo_points_eligible`; không có tọa độ mặc
định lọt vào tập sạch; trạng thái sẵn sàng theo thời gian được báo đúng.

### Bước 5 — đóng băng và kiểm tra phát hành

1. Tạo một thư mục dataset duy nhất theo hash đầu vào.
2. Ghi toàn bộ đường dẫn, hash, parser version, GEO version và số lượng vào
   `manifest.json`.
3. Chạy invariants, kiểm thử, lint và release-readiness audit.
4. Sinh `report.json` và cập nhật file này từ artifact, không sửa số bằng tay.

**Điều kiện đạt:** test đạt; lint đạt; không còn input live; báo cáo tổng khớp
manifest; lệnh chạy lại được ghi rõ.

### Bước 6 — EDA và mô hình

Chỉ bắt đầu sau khi Bước 5 đạt. EDA, train và validation phải cùng dùng một
dataset hash. Metric chính chỉ được công bố khi split theo thời gian và nhóm căn
hộ không gây rò rỉ. Nếu chưa đạt, kết quả chỉ mang nhãn thử nghiệm.

## 5. Kế hoạch thực hiện tiếp theo

| Ưu tiên | Việc | Phụ thuộc | Kết quả cần có |
| ---: | --- | --- | --- |
| P0 | Kiểm kê và đóng băng listing trong checkpoint hiện có | Hoàn tất | 10.507 ID; `snapshot-560db145ae73` |
| P0 | Replay listing `v0.1.5` và project `v0.3.3` | Hoàn tất | 10.507 listing, 1.094 dự án, audit project |
| P0 | Dựng lại quality + canonical | Hoàn tất | Dataset `v1.6-b47ddfba278e` |
| P1 | Nối project | Hoàn tất phần ID | 10.091 dòng có metadata; 55 xung đột chờ review |
| P1 | Chạy GEO phần đủ điều kiện | Hoàn tất | 7.925/7.925 cache hit |
| P1 | Chốt nhận diện cùng căn | Chờ review từng ca | 292 cạnh, 421 tin đang bị loại khỏi train |
| P1 | Chốt bằng chứng thời gian | Chờ nguồn chứng cứ | 528 dòng của 492 tin còn provisional |
| P2 | EDA và baseline | Đã có phép thử Hà Nội | Báo cáo EDA và B0/B1/B2 cùng hash dataset; kết quả chỉ chẩn đoán |
| P2 | So sánh mô hình đầy đủ | Chưa bắt đầu | Chạy sau review identity/thời gian và đóng băng split cuối |

## 6. Quy tắc quản trị tài liệu

1. `docs/CURRENT_STATUS.md` là trang trạng thái duy nhất và phải được cập nhật
   sau mỗi lần đóng băng hoặc replay lớn.
2. Tài liệu nghiên cứu có ngày trong tên là bằng chứng lịch sử; không dùng số
   trong đó làm tiến độ hiện tại. Kế hoạch và báo cáo vận hành đã lỗi thời được
   bỏ sau khi kết luận còn giá trị chuyển vào trang này.
3. Tài liệu kiến trúc mô tả hợp đồng và thiết kế, không ghi số tiến độ live.
4. Mọi số tiến độ phải đi kèm đường dẫn artifact và mẫu số.
5. Mỗi báo cáo cần ghi rõ `CODED`, `REPLAYED`, `FROZEN` hay `VALIDATED`.
6. README chỉ tóm tắt một phiên bản có dẫn nguồn và liên kết đến trang này;
   không duy trì bảng tiến độ riêng.
7. Sau mỗi đợt chạy, kiểm tra tự động các số bất biến trước khi cập nhật doc.

## 7. Checklist cập nhật trạng thái

- [x] Crawler và process ghi dữ liệu đã dừng khi chốt đầu vào.
- [x] Manifest đầu vào được cố định và có hash.
- [x] Parser version trong code khớp artifact đầu ra.
- [x] Tổng `clean + proxy + quarantine` khớp tổng dòng.
- [x] Project và GEO dùng cùng cohort listing.
- [x] Báo cáo thời gian phản ánh đúng bằng chứng hiện có.
- [x] `pytest` đạt.
- [x] `ruff` đạt.
- [x] `docs/CURRENT_STATUS.md` đã cập nhật từ report mới.
- [x] Báo cáo vận hành cũ đã bỏ; nghiên cứu lịch sử được tách rõ trong mục lục.

## 8. Lệnh tái lập bản đóng băng này

Chạy tại thư mục gốc repo, bằng Python trong `.venv`. Các lệnh dùng đầu vào
đã đóng băng; không gọi website:

```powershell
.\.venv\Scripts\python.exe scripts/replay_batdongsan_listings.py --snapshot-dir data/quality/national_quality/snapshot-560db145ae73
.\.venv\Scripts\python.exe scripts/build_batdongsan_national_quality.py --raw data/quality/national_quality/snapshot-560db145ae73/raw.json --checkpoint data/quality/national_quality/snapshot-560db145ae73/checkpoint.json --listing-revision data/processed/batdongsan_listing_revisions/batdongsan-listing-revision-v1__snapshot-560db145ae73__batdongsan-detail-prototype-v0.1.5.json
.\.venv\Scripts\python.exe scripts/replay_batdongsan_projects.py --manifest data/quality/batdongsan_project_snapshot_manifest_frozen_20260929_6b529914ffa7.json --snapshot-root data/raw/project_html
.\.venv\Scripts\python.exe scripts/audit_batdongsan_project_parser_offline.py --manifest data/quality/batdongsan_project_snapshot_manifest_frozen_20260929_6b529914ffa7.json --records data/processed/batdongsan_project_source_records_batdongsan-project-v0.3.3.json --snapshot-root data/raw/project_html --output data/quality/batdongsan_project_parser_audit_v0.3.3_1094.json
.\.venv\Scripts\python.exe scripts/discover_batdongsan_projects_offline.py --snapshot-dir data/raw/detail_html --raw-records data/quality/national_quality/snapshot-0d5497a7eff3/raw.json --output data/quality/national_quality/snapshot-0d5497a7eff3/project_candidates_frozen.json
.\.venv\Scripts\python.exe scripts/build_batdongsan_avm_pipeline.py --quality-snapshot data/quality/national_quality/snapshot-0d5497a7eff3 --project-candidates data/quality/national_quality/snapshot-0d5497a7eff3/project_candidates_frozen.json --project-records data/processed/batdongsan_project_source_records_batdongsan-project-v0.3.3.json --with-geo
```

Lệnh cuối dùng OSM/cache local, xuất EDA và release-readiness. Khi cần chốt
một cohort khác, phải tạo manifest đầu vào mới và ghi lại các hash mới; không
đổi tên bản đóng băng này thành “mới nhất”.
