# Kiểm tra tác động địa chỉ Hà Nội trên snapshot đóng băng

**Loại:** đặc tả `PLANNED`, cập nhật tại chỗ. **Cập nhật:** 02/10/2026. Liên quan nhánh A4 trong [PLAN.md](PLAN.md); artifact hiện có ở [CURRENT_STATUS.md](CURRENT_STATUS.md).

Tài liệu này là **hướng dẫn việc cần làm**, chưa phải kết quả kiểm tra. Đã có
snapshot đóng băng để ghim đầu vào; không dùng checkpoint đang thay đổi để kết
luận. Chưa có lệnh `audit_hanoi_address_impact.py` trong repo; phần dưới là
đặc tả để triển khai lệnh đó và cách duyệt kết quả, **không phải lệnh đã chạy**.

## Mục tiêu

Trả lời bằng số liệu của một **snapshot (bản chốt dữ liệu bất biến)**:

1. Bao nhiêu tin Hà Nội đã ghi địa chỉ mới, bao nhiêu vẫn ghi địa chỉ cũ?
2. Với địa chỉ cũ, bao nhiêu trường hợp có đúng một đích theo bảng hành chính,
   bao nhiêu trường hợp bị chia địa bàn hoặc thiếu chứng cứ?
3. Bao nhiêu tin có `project_id` rõ ràng và thông tin địa chỉ dự án có thể giúp
   kiểm tra chéo? Bao nhiêu tin và dự án mâu thuẫn nhau?
4. Phần nào đáng xử lý tiếp để phục vụ định giá, thay vì chuyển toàn bộ địa chỉ
   một cách mù quáng?

Đầu ra là **báo cáo tác động và danh sách cần người duyệt**. Không ghi đè địa
chỉ gốc, không đổi `project_id`, không sửa listing, GEO v4 hay GEO cache.

## Khi nào làm

- Có thể thử lệnh trên **một snapshot đã chốt từ trước** khi crawler còn chạy,
  nhưng phải ghi rõ đây chỉ là chạy thử, không phải tỷ lệ cuối.
- Chỉ công bố tỷ lệ cho **corpus đã đóng băng** khi quality/parser thuộc cùng
  nguồn và người làm đã chọn đúng một thư mục dataset có `manifest.json`.
  Crawler có thể tiếp tục thu dữ liệu ngoài corpus đó; không gọi tỷ lệ trong
  snapshot là tỷ lệ cuối của toàn bộ đợt crawl hoặc toàn thị trường.
- Không chọn “thư mục mới nhất” theo giờ sửa file khi crawler/pipeline còn chạy.
  Ghi nguyên `snapshot ID`, `dataset version` và hash từ manifest vào báo cáo.

## Dữ liệu đầu vào cần ghim

| Đầu vào | Dùng để làm gì | Lưu ý |
| --- | --- | --- |
| `data/quality/national_quality/snapshot-<hash>/raw.json` | `full_location`, `ward`, `district`, `project` và nguồn parser của listing | Là bản parser đã chốt; không mở lại HTML live. Giữ nguyên `full_location`. |
| `data/processed/national_avm/<version>/modeling_dataset.json` và `manifest.json` | Tập observation (lần quan sát tin đăng), `source_listing_id`, `city`, `project_id`, chất lượng tọa độ và provenance (nguồn gốc) | Đếm cả số observation và số listing ID; không cộng lẫn hai đơn vị đếm. |
| Replay hồ sơ dự án có version/hash được chọn trong manifest | Địa chỉ do trang dự án công bố, nếu parser đã lấy được | Chỉ là claim nguồn, không phải bằng chứng hành chính chính thức. Ghi rõ schema/trường địa chỉ thực tế của replay; không chọn file default không phiên bản. |
| `reference/administrative/temporal_v2/` | Danh mục Hà Nội và quan hệ 01/2025 → 07/2025 | Có nhánh chia địa bàn và dòng mã Đặng Xá/Cổ Bi bị cách ly. |

Chỉ nối listing với dự án khi có `project_id` từ đường dẫn dự án tường minh.
Không ghép bằng tên gần giống hoặc tọa độ gần nhau trong lượt kiểm tra này.
Ngày đăng không tự chứng minh tin dùng tên phường của thời kỳ nào: tin mới vẫn có
thể viết địa chỉ cũ trong tiêu đề/mô tả.

## Các bước thực hiện

### 1. Chốt đầu vào và kiểm reference

Sau khi chọn dataset đóng băng, ghi chính xác đường dẫn và quality snapshot từ
manifest/output của lượt build đó. Không dùng checkpoint đang ghi làm đầu vào
thay thế. Kiểm bộ hành chính hiện có bằng:

```powershell
.\.venv\Scripts\python.exe scripts/build_hanoi_official_conversion_reference.py --check
.\.venv\Scripts\python.exe -m pytest tests/test_hanoi_official_conversion.py
```

Nếu `--check` lỗi do thiếu raw Excel, tải lại đúng URL và kiểm SHA-256 theo
[báo cáo nguồn](research/hanoi_official_conversion_attestation_20260924.md).
Không thay dữ liệu tham chiếu chỉ để lệnh pass.

### 2. Viết lệnh kiểm tra chỉ đọc

Đặt logic trong `src/avm/` và lệnh gọi mỏng trong `scripts/`. Lệnh dự kiến nhận
**đường dẫn tường minh** tới quality snapshot, dataset, project source records
và `temporal_v2`; không tự tìm bản mới nhất và không gọi mạng. Trước khi đếm,
kiểm tra `source_listing_id` nối được sang parsed `listing_id` và mọi đầu vào
có manifest/version. Dòng không nối được phải đưa vào danh sách lỗi, không bỏ
qua âm thầm.

Với mỗi listing, lưu `full_location`/`ward`/`district` nguyên dạng và phân vào
một trong các nhóm sau. Tên nhóm là gợi ý cho mã trạng thái, không phải dữ liệu
đã có sẵn:

| Nhóm | Ý nghĩa | Có được tự điền phường mới? |
| --- | --- | --- |
| `NEW_EXPLICIT` | Tin ghi rõ địa chỉ mới; tên/mã tồn tại trong danh mục hiện hành | Chưa: mới xác nhận claim khớp danh mục, chưa xác minh tòa nhà. |
| `OLD_UNIQUE_FULL` | Phường cũ đúng mã/ngữ cảnh và có đúng một quan hệ chuyển **toàn bộ** | Chỉ là ứng viên để duyệt; giữ phường cũ. |
| `OLD_SPLIT` | Một phường cũ có nhiều phường mới nhận địa bàn | Không; giữ toàn bộ ứng viên. |
| `OLD_PARTIAL_INCOMPLETE` | Chỉ còn một cạnh chuyển một phần hoặc nguồn có xung đột | Không. |
| `MIXED_OR_CONFLICT` | Tin/dự án ghi cả cũ–mới hoặc hai nguồn không nhất quán | Không; giữ từng claim và nguồn. |
| `MISSING_OR_UNRESOLVED` | Thiếu phường, trùng tên không có ngữ cảnh, sai niên bản hoặc không tìm thấy | Không. |

Trường hợp không xác định được thời kỳ hành chính của tên phường phải vào
`MISSING_OR_UNRESOLVED`, không chọn thời kỳ theo `posting_date` đơn thuần. Khi
chỉ có tên dự án, không tự suy phường từ dự án. Tọa độ không qua quality gate
không được dùng để giải ca chia địa bàn.

### 3. Tạo báo cáo có thể kiểm lại

Đề xuất ghi artifact mới trong
`data/quality/administrative_address_impact/<dataset-version>/`, gồm:

- `manifest.json`: hash của từng đầu vào, phiên bản parser, dataset, graph và
  mã kiểm tra; thời điểm chạy; không ghi PII.
- `summary.json`: số observation, listing ID và `project_id` theo từng nhóm,
  theo `Clean / Proxy / Quarantine`, theo quận cũ và theo dự án có nhiều tin.
- `review_queue.json`: chỉ các ca chia địa bàn, mâu thuẫn, thiếu ngữ cảnh; mỗi ca
  có ID, địa chỉ gốc, ứng viên, đường dẫn chứng cứ và lý do. Không chép số điện
  thoại, cookie hoặc nội dung nhạy cảm từ raw HTML.
- `report.md`: tỷ lệ có mẫu số rõ ràng; top dự án cần xử lý; điều gì vẫn chưa
  xác minh. Không gọi claim trên Batdongsan là “địa chỉ chính thức”.

Nếu một listing có nhiều observation, báo cáo cần cả hai cách đếm để tránh
nhầm một tin được crawl nhiều lần thành nhiều căn hộ. Có thể thêm số
`property_cluster_id` nhưng cluster chưa được duyệt không được coi là căn hộ
đã xác định.

### 4. Duyệt mẫu trước khi quyết định viết bộ đổi địa chỉ

Lấy mẫu ở từng nhóm và ở các dự án có nhiều tin; kiểm lại địa chỉ hiển thị,
project ID và nguồn hành chính. Duyệt **toàn bộ** ca mâu thuẫn mã trong mẫu và
không tự PASS ca chia địa bàn. Ghi số đúng/sai của parser, số claim dự án thiếu
`location`, và các lỗi lặp lại. Nếu phát hiện lỗi có tính hệ thống, sửa parser
hoặc rule rồi chạy lại trên cùng snapshot; không sửa tay file kết quả.

Sau báo cáo mới quyết định ưu tiên: địa chỉ mới đã rõ thì giữ trực tiếp dưới
dạng claim có nguồn; địa chỉ cũ chuyển toàn bộ thì có thể thử gắn trường phụ;
ca chia địa bàn cần ranh giới/tọa độ hoặc xác nhận tòa nhà. Nếu cohort thật có
tin cần tra cứu qua mốc trước 01/01/2025, hoàn thiện chặng 09/2024 → 01/2025
theo Nghị quyết 1286 trước khi ghép đường đi nhiều chặng.

## Điều kiện hoàn thành task này

1. Lệnh kiểm tra chỉ đọc chạy lại hai lần trên **cùng manifest** cho kết quả
   giống nhau; thay input hash phải tạo version mới.
2. Tổng số nhóm khớp tổng số listing ID Hà Nội đã chọn; các lỗi nối được đếm
   riêng, không mất dòng.
3. Cửa Nam cũ giữ đủ bốn ứng viên; Đặng Xá/Cổ Bi không được tự giải.
4. Có test cho tên trùng, thiếu phường, địa chỉ cũ + mới, `project_id` thiếu,
   nhiều observation cùng listing, snapshot khác niên bản và tọa độ bị loại.
5. Không thay `raw.json`, `modeling_dataset.json`, checkpoint, GEO v4 hoặc cache.
6. Báo cáo nêu rõ **còn bao nhiêu ca chưa xác định**; không gọi toàn bộ địa chỉ
   Hà Nội là đã chuẩn hóa khi còn những ca đó.

Đây là task đo tác động trước khi xây bộ chuyển đổi cho listing. Không cần chờ
crawl xong để viết và test lệnh bằng fixture nhỏ, nhưng **cần snapshot chốt**
để báo cáo tỷ lệ cuối.
