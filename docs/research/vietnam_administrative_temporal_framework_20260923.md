# Khung đối chiếu hành chính theo thời gian trên toàn quốc — 23/09/2026

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

## Kết luận

Đã thêm **khung dữ liệu dùng chung**, chạy ngoại tuyến và chia tệp theo phạm vi/niên bản. Hà Nội v0.2 được chuyển sang khung mới như **dữ liệu kiểm chứng kiến trúc**, không phải bảng đổi địa chỉ dùng trong sản xuất. Không sửa listing, canonical dataset, tọa độ, OSM, GEO `geo-v4` hay GEO cache. Không thu thập thêm dữ liệu của 62 tỉnh/thành còn lại.

## 1–3. Kiến trúc trước, chỗ phụ thuộc Hà Nội và kiến trúc mới

Trước đây `administrative.py` chỉ giữ quyết định tên có phiên bản; `administrative_crosswalk.py` kiểm tra hai artifact Hà Nội v0.1/v0.2. Validator v0.2 cố định mã `01`, ba mốc `2024-09-01 → 2025-01-01 → 2025-07-01`, số `579/526/126`, nguồn và số dòng. `hanoi_administrative_sources.py` là bộ trích nguồn riêng cho Nghị quyết 1656, PDF Cục Thống kê và hai bảng cộng đồng; ngoại lệ tên tại khoản 63 từng nằm trong Python. Những điều đó đúng cho fixture Hà Nội nhưng không thể là quy tắc quốc gia. Không thay đổi validator/artifact cũ để giữ khả năng đọc và tái sinh v0.1/v0.2.

Lớp mới (kể cả epoch scope `VN`, tệp unit vẫn chia theo `province_context`):

```text
nguồn đã ghim hash → parser theo văn bản/định dạng → unit theo epoch
                                     ↘ relation trực tiếp + provenance
source registry → validate → tệp units/relations theo phạm vi và epoch
                                  → coverage + manifest hash
                                  → compose_paths (chỉ quan hệ dẫn xuất)
```

`administrative_names.py` chứa chuẩn hóa khóa tìm kiếm dùng chung; đường import cũ từ `administrative_crosswalk.py` vẫn hoạt động. `administrative_temporal.py` giữ schema, validator, ID nội bộ, tính đường đi và độ phủ mà không chứa mã `01`/tên Hà Nội. `administrative_reference.py` định nghĩa `SourceParser`, `AdministrativeResolver` (chỉ giao diện; đầu vào có địa chỉ gốc, ngày listing, cấp tỉnh/quận/phường, tọa độ, project, epoch đích; đầu ra phải giữ mọi ứng viên/đường chứng cứ) và cách chia artifact; `hanoi_administrative_adapter.py` chuyển v0.2 Hà Nội. Parser nguồn Hà Nội cũ vẫn nằm trong module riêng; thêm tỉnh/nghị quyết mới bằng adapter theo nguồn xuất cùng schema, không sửa logic lõi. Lệnh build chung nhận `--graph`, `--source-registry`, `--expectations`, `--output`; mặc định dùng fixture Hà Nội để kiểm tra hồi quy. Giao diện parser mới **chưa** có parser toàn quốc hay bộ điều phối tự động cho mọi định dạng; resolver chưa được triển khai.

## 4. Tệp thêm/sửa

- Thêm `src/avm/administrative_names.py`, `src/avm/administrative_temporal.py`, `src/avm/administrative_reference.py`, `src/avm/hanoi_administrative_adapter.py`, `scripts/build_administrative_temporal_reference.py`, `tests/test_administrative_temporal.py`; sửa `administrative_crosswalk.py` để tái xuất hàm tên cũ.
- Thêm `reference/administrative/historical_province_scope_names_v1.json` (danh mục **tên**, chưa có mã), `reference/administrative/temporal_v1/sources/registry_v1.json` và bản scope index trong `sources/`, ba tệp `units/`, một tệp `relations/`, `derived/coverage_v1.json`, `derived/manifest_v1.json`.
- Thêm `reference/administrative/overrides/hanoi_nq1656_target_names_v1.json`; sửa `src/avm/hanoi_administrative_sources.py` để dùng override có nguồn/hash thay cho nhánh `if khoản 63`.
- Các tệp Hà Nội v0.1/v0.2 cũ không đổi; generator cũ `--check` vẫn phải cho ra đúng byte.

## 5–9. Hợp đồng unit, relation, nguồn, epoch và phạm vi

`unit` có `id` nội bộ, `official_code` (chỉ khi `code_status=OFFICIAL_VERIFIED`), `code_claim` cho mã từ bản sao chưa xác minh, `name`, `name_key`, `level`, `parent_id`, `province_context`, `epoch_id`, `valid_from`, `valid_to`, `source_refs`, `verification_status`, `mapping_status`. ID nội bộ là hash xác định từ epoch/cấp/tỉnh/cấp cha và mã chính thức đã kiểm, hoặc tên chuẩn hóa + khóa dòng nguồn khi chưa kiểm mã. Nó **không** phải mã hành chính. Chưa có chứng cứ cấp cha ở v0.2 thì `parent_id=null`, không tự suy từ tên.

`relation` ghi hai ID/epoch, `relation_type` (`UNCHANGED`, `RENAME`, `ONE_TO_ONE`, `MERGE`, `SPLIT`, `BOUNDARY_TRANSFER`, `UNRESOLVED`), `area_transfer` (`FULL`, `PARTIAL`, `UNKNOWN`), ngày hiệu lực, nguồn/khoản, bằng chứng, trạng thái kiểm chứng và `origin=DIRECT`. `code_status` của unit và `verification_status` của relation **độc lập**. Quan hệ Hà Nội chuyển từ v0.2 vẫn là `CANDIDATE` dù tên xuất hiện trong nghị quyết: đối chiếu tên không xác minh mã cũ hay phần địa bàn. `candidate_target_ids` được kiểm với toàn bộ cạnh thực có để bắt lỗi mất nhánh tách.

`source registry` có document ID, tên, cơ quan ban hành, `kind` chính thức/bản sao cộng đồng, ngày hiệu lực nếu biết, `geographic_scope`, cấp bị ảnh hưởng, URL, đường dẫn raw cục bộ, SHA-256, trạng thái trích và phiên bản parser. Nghị quyết Hà Nội mang scope `VN-01`; PDF Cục Thống kê, Quyết định 19 và các workbook phạm vi cả nước mang scope `VN`, dù adapter hiện chỉ lấy dòng Hà Nội. Tệp Excel Cục Thống kê chưa tải được ghi `UNAVAILABLE`, `local_raw_path`/hash để `null`; bản sao cộng đồng không được gắn nhãn chính thức. Registry **không tự xác minh nội dung pháp lý**; hash kiểm đúng byte đầu vào đã lưu.

Epoch là nút riêng có ID, mốc ngày, scope và `validity_basis`. ID phải duy nhất trong một graph; khi ghép nhiều địa phương nên dùng dạng `VN-<mã>@<ngày>` để tránh cùng ngày trùng ID. Hà Nội giữ ID ngày ngắn cho adapter v0.2. Mốc `2024-09-01` chỉ là **niên bản danh mục ứng viên**, không phải ngày hiệu lực pháp lý được xác minh; `valid_to=null` để không bịa ngày kết thúc. Mốc `2025-01-01` và `2025-07-01` là hai chặng riêng; graph không tự tạo cạnh 579→526 chỉ vì mã giống nhau. Scope được ghi ở epoch, unit, source và tên tệp. Cấu trúc này cho phép địa phương có A→C hay A→B→C→D mà không ép chung một chuỗi.

## 10–11. Composition (ghép chặng) và ambiguity (mơ hồ)

`compose_paths` đi theo cạnh trực tiếp tăng thời gian; trả **toàn bộ đích và từng đường đi**, gồm danh sách ID cạnh và `source_refs` của từng chặng. Đường nhiều cạnh mang `origin=COMPOSED` và, nếu tất cả cạnh đã được kiểm chính thức, trạng thái `DERIVED_FROM_VERIFIED_EDGES`/`DERIVED_UNIQUE`, **không** mang nhãn quan hệ trực tiếp chính thức. Nếu một chặng ứng viên hoặc chưa xác minh thì đường gián tiếp vẫn ở mức ứng viên. Nếu tách nhánh hoặc cạnh `PARTIAL`, kết quả `AMBIGUOUS`, kể cả khi mới thấy một đích nhưng tập ứng viên được đánh dấu chưa đầy đủ. Không có đường thì `UNRESOLVED`. Đây là tra cứu graph theo ID, **không** phải bộ phân giải địa chỉ căn hộ; chưa dùng tên phường, ngày listing, tọa độ hay polygon để chọn nhánh.

Fixture tổng hợp `VN-79` trong test chứng minh hai bước A→B→C, 1→n, n→1, mã đã kiểm độc lập với quan hệ và đầu ra không chứa tên/mã Hà Nội. Fixture này **không khẳng định sự kiện hành chính thật tại TP.HCM**.

## 12–14. Độ phủ Hà Nội và toàn quốc

| Phạm vi/epoch cấp xã | Danh mục ứng viên/đơn vị trích | Mã xác minh nguồn chính thức | Đơn vị có cạnh ra | Cạnh đã kiểm chính thức | Chưa nối/mơ hồ |
| --- | ---: | ---: | ---: | ---: | --- |
| Hà Nội 09/2024 | 579/579 | 0 | 0 | 0 | 579 chưa có cạnh sang 01/2025 |
| Hà Nội 01/2025 | 526/526 | 0 | 526 | 0 | 199 ca tách/thiếu nhánh; 794 cạnh ứng viên |
| Hà Nội 07/2025 | 126/126 | 126 | không yêu cầu cạnh ra | 0 | danh mục mã có nguồn; quan hệ đến chưa được kiểm cấp mã |
| TP.HCM 07/2025 | 0 | 0 | 0 | 0 | minh họa scope chưa nạp, `NO_DATA` |

Số `579/526` chỉ là **độ phủ danh mục ứng viên từ bản sao cộng đồng**, không phải số unit/mã đã xác minh chính thức. Nguồn Hà Nội giữ một dòng xung đột trong quarantine. Cửa Nam vẫn có bốn đích ứng viên; không chọn một đích. Chưa thể compose 09/2024→07/2025 vì thiếu chặng đầu.

Đích lịch sử là **63 tỉnh/thành trước sắp xếp cấp tỉnh năm 2025**; hiện graph có unit của **1/63** (Hà Nội), **62/63 chưa có unit/quan hệ**. Đây là số scope ở cấp tỉnh, không phải tỷ lệ phủ phường/xã toàn quốc. Cổng Chính phủ liệt kê 11 địa phương không sắp xếp cấp tỉnh và 52 địa phương có sắp xếp trong kế hoạch năm 2025; sau khi bỏ Hà Nội, các phạm vi chưa nạp là:

- 10 địa phương trong nhóm không sắp xếp cấp tỉnh: Huế, Lai Châu, Điện Biên, Sơn La, Lạng Sơn, Quảng Ninh, Thanh Hóa, Nghệ An, Hà Tĩnh, Cao Bằng.
- 4 thành phố trong nhóm sắp xếp: Hải Phòng, TP.HCM, Đà Nẵng, Cần Thơ.
- 48 tỉnh trong nhóm sắp xếp: Hà Nam, Hưng Yên, Vĩnh Phúc, Bắc Ninh, Thái Bình, Hải Dương, Nam Định, Ninh Bình, Bắc Kạn, Thái Nguyên, Phú Thọ, Bắc Giang, Hòa Bình, Tuyên Quang, Lào Cai, Yên Bái, Hà Giang, Ninh Thuận, Quảng Trị, Phú Yên, Quảng Bình, Quảng Ngãi, Khánh Hòa, Đắk Nông, Tây Ninh, Bình Dương, Bình Thuận, Bình Phước, Bà Rịa–Vũng Tàu, Bến Tre, Bạc Liêu, Vĩnh Long, Hậu Giang, Trà Vinh, Tiền Giang, Sóc Trăng, Đồng Tháp, An Giang, Long An, Cà Mau, Quảng Nam, Bình Định, Đắk Lắk, Đồng Nai, Gia Lai, Kon Tum, Lâm Đồng, Kiên Giang.

Danh sách tên trên chỉ dùng **báo cáo khoảng trống**, không phải bảng mã/quan hệ đã nạp vào registry. Cần ghim danh mục mã chính thức đúng niên bản trước khi gắn code cho nó. Nguồn tên và mốc 11+52: [Cổng thông tin Chính phủ, thông báo về 63 địa phương năm 2025](https://xaydungchinhsach.chinhphu.vn/khan-truong-hoan-thien-de-an-sap-xep-don-vi-hanh-chinh-gui-ve-bo-noi-vu-11925042415415859.htm). Báo cáo máy hiện có ba hàng epoch Hà Nội và **62 hàng `NO_DATA` theo tên**, mã `province_context=null`, không giả vờ đã có danh mục mã chuẩn hoặc dữ liệu phường/xã. Scope index là chép tên thủ công từ trang chính thức, chưa ghim byte/hash của trang và chưa phải catalog mã chính thức.

## 15–16. Chạy lại và kiểm tra

```powershell
.\.venv\Scripts\python.exe scripts/build_administrative_temporal_reference.py --check
.\.venv\Scripts\python.exe scripts/build_hanoi_administrative_crosswalk.py --check
.\.venv\Scripts\python.exe -m pytest tests/test_administrative_temporal.py tests/test_administrative_crosswalk.py tests/test_hanoi_administrative_sources.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src/avm/administrative_names.py src/avm/administrative_crosswalk.py src/avm/administrative_temporal.py src/avm/administrative_reference.py src/avm/hanoi_administrative_adapter.py src/avm/hanoi_administrative_sources.py scripts/build_administrative_temporal_reference.py tests/test_administrative_temporal.py
```

Lệnh không có `--check` chỉ sinh lại artifact tham chiếu mới trong `reference/administrative/temporal_v1/`. Với graph khác Hà Nội, truyền đủ `--graph`, `--source-registry`, `--expectations`, `--output`; đầu vào phải theo schema chung. `derived/manifest_v1.json` lưu SHA-256 byte của từng artifact mới; `normalized_input_sha256` là hash của payload v0.2 sau khi chuẩn hóa thứ tự khóa JSON, **không** phải hash byte tệp v0.2. Override khoản 63 ở tệp riêng, ghi SHA-256 nguồn Nghị quyết 1656 và thông tin review; SHA-256 hiện tại của chính tệp override là `c3d86569bcdf94621273811fb7bb126c8093182aa079cbfe86f74379d4a26559`. Nếu tệp override hoặc nguồn thay đổi, chạy `--check` phải phát hiện lệch.

Đã chạy: `pytest` toàn repo **331 passed**; Ruff trên toàn bộ file Python mới/sửa **pass**; mypy trên 7 file nguồn/lệnh mới/sửa **pass** (`--follow-imports=silent --ignore-missing-imports`); `compileall` **pass**; build mới `--check` và build Hà Nội v0.2 cũ `--check` **pass**. `ruff check .` vẫn có **52 lỗi sẵn có ngoài phạm vi** (phần lớn trong `experiments/`, hai script GEO cũ và `.agents/skills/`); không sửa lan sang đó. Khi kiểm tra raw `.xls` cũ, thư viện vẫn phát cảnh báo kích thước vùng lưu trữ, nhưng byte đầu ra v0.2 không đổi.

## 17–18. Chưa sẵn sàng production và lộ trình

Chưa có bảng mã lịch sử chính thức cho 579/526 đơn vị; chưa trích/kiểm 579→526 từ Nghị quyết 1286; 794 cạnh 526→126 vẫn là ứng viên bản sao cộng đồng; chưa giải địa bàn cho 198 ca tách và dòng Đặng Xá xung đột; chưa có parent/district đáng tin cậy; chưa có parser/kiểm nguồn tỉnh khác, catalog scope 63 mã chính thức hay resolver địa chỉ. Quyền tái phân phối các dẫn xuất từ workbook cộng đồng cũng phải được rà trước khi công bố. Vì vậy **không dùng graph mới để ghi đè địa chỉ hoặc làm feature model**.

Các bước nhỏ tiếp theo: (1) ghim và kiểm catalog mã cấp tỉnh/cấp xã chính thức theo niên bản; (2) hoàn thiện hai chặng Hà Nội và rà thủ công mẫu quan hệ; (3) thử 2–3 tỉnh có kiểu merge/split/đổi tên/chuyển địa giới khác Hà Nội; (4) viết adapter nguồn theo định dạng tài liệu và ingest từng tỉnh/nghị quyết; (5) mở coverage từ scope catalog đã xác minh; (6) chỉ sau khi đủ chứng cứ mới thiết kế resolver địa chỉ và nối vào listing như sidecar có version. Mỗi bước tạo artifact mới, không sửa raw/listing/GEO; rollback bằng cách trở về phiên bản reference cũ.
