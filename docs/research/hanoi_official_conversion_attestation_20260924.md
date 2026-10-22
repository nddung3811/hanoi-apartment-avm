# Xác nhận bảng chuyển đổi chính thức Hà Nội — 24/09/2026

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

## Kết luận

Đã tải tệp Excel qua liên kết **“Chuyển đổi ĐVHC mới-cũ” trên [trang Cục
Thống kê](https://danhmuchanhchinh.nso.gov.vn/Doi_Chieu_Moi.aspx)** và so SHA-256.
Tệp tải trực tiếp và bản sao cộng đồng dùng ở v0.2 **giống từng byte**. Nhờ đó,
bản `temporal_v2` có thể gắn nguồn trực tiếp của Cục Thống kê cho quan hệ
01/2025 → 07/2025 mà không ghi đè v0.1, v0.2 hoặc `temporal_v1`.

Đây vẫn là **dữ liệu tham chiếu, chưa phải bộ đổi địa chỉ căn hộ tự động**.
Không sửa listing, canonical dataset, tọa độ, GEO v4, OSM hay GEO cache.

## Nguồn và kiểm tra

| Nguồn | Vai trò | Kiểm tra |
| --- | --- | --- |
| [Excel chuyển đổi của Cục Thống kê](https://danhmuchanhchinh.nso.gov.vn/TAPTIN/BangChuyendoi%C4%90VHCmoi_cu_final.xlsx) | Mã cũ/mới, tên và ghi chú chuyển toàn bộ/một phần từ 01/07/2025 | HTTP 200; 1.146.952 byte; SHA-256 `213966723785859dedd7c88965d6f12f8c3c508c91796e003804cf60a1054fc2`; trùng bản sao đã ghim ở v0.2. |
| [Nghị quyết 1656/NQ-UBTVQH15](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm) | Đối chiếu tên trong 126 khoản và ngày hiệu lực | Chỉ chứng minh quan hệ được nêu trong văn bản, không chứng minh một địa điểm cụ thể thuộc phần địa bàn nào. |
| [Công văn 1027/CTK-CSCL, Phụ lục I](https://www.nso.gov.vn/wp-content/uploads/2025/06/Danh-sach-va-ma-so-cac-don-vi-hanh-chinh-cap-xa.pdf) | Danh mục 126 mã hiện hành | Đã được ghim từ v0.2, không thay đổi. |
| [Nghị quyết 1286/NQ-UBTVQH15](https://vanban.chinhphu.vn/?classid=0&docid=211788&pageid=27160) | Mốc chuyển tiếp 01/01/2025 | Chưa trích quan hệ từng đơn vị 09/2024 → 01/2025. |

Raw chính thức được lưu cục bộ tại
`data/external/hanoi_administrative/nso_conversion_official_20260924.xlsx` và bị
Git ignore; chưa đánh giá quyền tái phân phối tệp. Metadata URL, kích thước,
hash và phiên bản ở
`reference/administrative/hanoi_2025_official_conversion_source_v1.json`.
Lệnh build kiểm hash, đọc lại 795 dòng nguồn và đối chiếu từng dòng với v0.2;
nếu có khác biệt thì dừng, không tự nâng trạng thái.

## Độ phủ và mức kiểm chứng

| Mốc / chỉ tiêu | Kết quả |
| --- | ---: |
| Danh mục 09/2024 | 579 đơn vị ứng viên; **0 mã đã xác minh trực tiếp**; chưa có cạnh sang 01/2025. |
| Danh mục 01/2025 | 526 đơn vị; **524 mã có chứng cứ từ Excel chính thức**, 2 mã `00553`/`00556` còn xung đột. |
| Danh mục 07/2025 | 126 mã hiện hành đã ghim từ Phụ lục I chính thức. |
| Dòng Hà Nội trong Excel | 795. |
| Quan hệ được giữ trong graph | 794; 790 `OFFICIAL_TEXT_VERIFIED`, 4 `CANDIDATE`. |
| Dòng cách ly | 1, dòng 426. |
| Quan hệ 1→1 / nhiều→1 / 1→nhiều | 0 / 328 / 466 cạnh theo phép đếm loại trừ nhau của v0.2. |
| Đơn vị 01/2025 mơ hồ | 199: 198 có nhiều đích, 1 thiếu nhánh do dòng xung đột. |
| Quan hệ `OFFICIAL_VERIFIED` đầy đủ theo tiêu chí chặt của coverage | 0. |
| Phạm vi ngoài Hà Nội đã nạp unit/quan hệ | 0/62 tỉnh/thành lịch sử còn lại. |

Excel chính thức **cũng chứa mâu thuẫn**: dòng 426 gắn “Xã Đặng Xá” với mã
`00553`, trong khi các dòng khác dùng mã này cho “Xã Cổ Bi”; dòng 424 dùng
`00556` cho Đặng Xá. Không tự sửa dòng 426 hay coi một cạnh còn lại của Đặng Xá
là kết quả duy nhất. Bốn cạnh liên quan hai mã này vẫn là ứng viên. Chi tiết ở
`reference/administrative/temporal_v2/derived/official_conversion_audit_v1.json`.

Cửa Nam cũ vẫn có bốn đích: Ba Đình `00004`, Hoàn Kiếm `00070`, Cửa Nam mới
`00082`, Văn Miếu – Quốc Tử Giám `00226`. Đây là chuyển **một phần địa bàn**;
tên phường cũ không đủ để quyết định tòa nhà ở đích nào.

`OFFICIAL_TEXT_VERIFIED` nghĩa là quan hệ có dòng trong tệp tải từ cơ quan nhà
nước và tên được đối chiếu với nghị quyết. Nó **không** có nghĩa ranh giới, tọa
độ dự án hay địa chỉ listing đã được xác minh. Vì thế coverage vẫn báo
`verified_relations=0` theo tiêu chí `OFFICIAL_VERIFIED` chặt hơn.

## File và cách tái tạo

- Thêm `src/avm/hanoi_official_conversion.py`: kiểm hash, từng dòng, xung đột,
  rồi nâng chứng cứ cho graph mới; giữ code và relation verification độc lập.
- Thêm `scripts/build_hanoi_official_conversion_reference.py`: sinh hoặc kiểm
  byte của các artifact phiên bản mới.
- Thêm `reference/administrative/hanoi_2025_official_conversion_source_v1.json`
  và `reference/administrative/temporal_v2/` (registry, units, relations,
  coverage, audit, manifest).
- Thêm `tests/test_hanoi_official_conversion.py`.
- Không sửa các tệp v0.1/v0.2, `temporal_v1` hoặc pipeline downstream.

Trên máy mới, tải đúng URL Excel về đường dẫn raw nói trên, kiểm hash rồi chạy:

```powershell
.\.venv\Scripts\python.exe scripts/build_hanoi_official_conversion_reference.py --check
.\.venv\Scripts\python.exe -m pytest tests/test_hanoi_official_conversion.py
```

Không có `--check` mới sinh lại artifact `temporal_v2`. Trước khi dùng trong
production còn phải giải quyết chặng 09/2024 → 01/2025, kiểm dòng Đặng Xá,
và có chứng cứ địa điểm/ranh giới cho các trường hợp chuyển một phần. Chưa
triển khai resolver địa chỉ hay migration listing.

## Kiểm tra đã chạy

- Test hành chính liên quan: `39 passed`.
- Toàn bộ test repo: `335 passed`.
- `ruff check` trên module, script và test mới: pass.
- `compileall` cho ba file Python mới: pass.
- Build v0.2, `temporal_v1` và `temporal_v2` với `--check`: pass; bản cũ
  không đổi byte. Trình đọc `.xls` 09/2024 vẫn phát cảnh báo kích thước file
  đã ghi nhận từ trước.
- `mypy` đã cài vào nhóm `dev`; chạy với `--explicit-package-bases` trên ba
  file Python mới: pass (`Success: no issues found in 3 source files`).
