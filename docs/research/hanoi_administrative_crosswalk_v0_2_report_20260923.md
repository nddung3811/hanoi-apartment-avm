# Đối chiếu hành chính Hà Nội v0.2: danh mục đủ, quan hệ chưa đủ chứng cứ

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

Ngày 23/09/2026. Phạm vi chỉ gồm dữ liệu tham chiếu ngoại tuyến, mã sinh dữ liệu và kiểm tra. **Không nối vào listing, canonical dataset, enrichment hoặc GEO `geo-v4`; không migration, không sửa cache.** Không dùng v0.2 để tự đổi địa chỉ căn hộ.

## Kết luận và điểm khác v0.1

V0.1 vẫn là mẫu 16 phường cũ/4 phường mới với 20 quan hệ được người đọc đối chiếu ở cấp tên và địa bàn; 16 mã cũ của mẫu vẫn `null`. V0.2 **không ghi đè** v0.1. V0.2 mở rộng danh mục ứng viên và công cụ kiểm tra, nhưng **chưa phải bảng mapping Hà Nội hoàn chỉnh**.

Yêu cầu “579 cũ → 126 mới” đi qua **hai lần sắp xếp**:

```text
579 đơn vị tại mốc 09/2024
  -- Nghị quyết 1286, hiệu lực 01/01/2025; quan hệ chưa được trích/kiểm từng cạnh -->
526 đơn vị ngay trước 01/07/2025
  -- Nghị quyết 1656, hiệu lực 01/07/2025; có bảng 794 cạnh ứng viên -->
126 đơn vị hiện hành
```

Nghị quyết 1286 và thông tin Chính phủ công bố Hà Nội giảm 53 đơn vị, còn 526 từ 01/01/2025. Vì thế **không được gắn trực tiếp mã 09/2024 vào quan hệ 07/2025 chỉ vì hai mã có cùng chữ số**. [Nghị quyết 1286](https://vanban.chinhphu.vn/?classid=0&docid=211788&pageid=27160), [thông tin về 526 đơn vị](https://thanglong.chinhphu.vn/ha-noi-hoan-thanh-nhieu-nhiem-vu-quan-trong-cho-phat-trien-thu-do-103250121092415527.htm).

## Nguồn đã dùng và mức tin cậy

| Nguồn | Dùng để làm gì | Trạng thái |
| --- | --- | --- |
| [Nghị quyết 1656/NQ-UBTVQH15](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm) | Trích đủ 126 khoản Điều 1, tên đơn vị mới và đối chiếu sự xuất hiện của tên cũ trong khoản đích. | Chính thức; **khớp tên không tự chứng minh mã và loại cạnh**. |
| [Công văn 1027/CTK-CSCL, Phụ lục I](https://www.nso.gov.vn/wp-content/uploads/2025/06/Danh-sach-va-ma-so-cac-don-vi-hanh-chinh-cap-xa.pdf) | Trích 126 tên/mã cấp xã Hà Nội hiện hành. | Chính thức; 126 mã hiện hành có nguồn PDF/trang/STT. |
| [Nghị quyết 1286/NQ-UBTVQH15](https://vanban.chinhphu.vn/?classid=0&docid=211788&pageid=27160) | Xác nhận có bước chuyển tiếp hiệu lực 01/01/2025. | Chính thức; **chưa trích 579→526 ở cấp từng đơn vị**. |
| [Quyết định 19/2025/QĐ-TTg](https://vanban.chinhphu.vn/?docid=214409&pageid=27160) | Tải PDF ký số và đối chiếu niên bản pháp lý. | Chính thức, nhưng PDF ký số là ảnh quét; chưa đối chiếu tự động toàn bộ 126 mã. Mã v0.2 lấy từ Công văn 1027. |
| Hai tệp `conversion-table.xlsx` và `doi-chieu-2024-09-01.xls` trong [vietnam-address-kit](https://github.com/zindont/vietnam-address-kit/blob/main/docs/explanation/data-sources.md) | Tạo **ứng viên** danh mục 579/526 mã cũ và 795 dòng quan hệ. | Bản sao do cộng đồng lưu; **không coi là tệp chính thức chỉ vì tên tệp hoặc tác giả nói vậy**. Không phân phối lại raw trong Git. |

Liên kết [Excel chuyển đổi trên máy chủ Cục Thống kê](https://danhmuchanhchinh.nso.gov.vn/TAPTIN/BangChuyendoi%C4%90VHCmoi_cu_final.xlsx) đã được thử `HEAD` và `GET` có timeout/retry giới hạn; TCP đến máy chủ bị timeout, nên **không có byte/hash chính thức để so với bản sao cộng đồng**. Trình duyệt khả dụng trong phiên làm việc cũng không có. Dừng thử tại đây. Các tệp đã tải khác được kiểm tra kích thước, chữ ký định dạng và SHA-256; chi tiết URL/path/hash ở [source manifest](../../reference/administrative/hanoi_2025_source_manifest_v0_2.json). Raw nằm trong `data/external/hanoi_administrative/`, bị Git ignore; muốn sinh lại trên máy khác phải tải đúng tệp và xác nhận hash trước.

## Số liệu v0.2

| Chỉ tiêu | Kết quả | Cách hiểu |
| --- | ---: | --- |
| Đơn vị cũ 09/2024 đã đưa vào danh mục | 579/579 | Tên/mã **ứng viên từ bản sao cộng đồng**; không phải 579 mã được xác minh chính thức. |
| Đơn vị trung gian 01/2025 | 526/526 | Tên/mã ứng viên trong bảng chuyển đổi 2025. |
| Đơn vị hiện hành 07/2025 | 126/126 | Tên/mã trích từ PDF chính thức của Cục Thống kê. |
| Đơn vị 09/2024 không có ứng viên cùng mã trong 526 | 53 | Cần giải bằng Nghị quyết 1286; [danh sách đầy đủ](../../reference/administrative/hanoi_2024_transition_pending_v0_2.json). |
| Mã cũ 09/2024 được xác minh trực tiếp từ nguồn nhà nước | 0/579 | Không có mã nào được nâng từ bản sao thành `OFFICIAL_VERIFIED`. |
| Mã trung gian được xác minh trực tiếp từ nguồn nhà nước | 0/526 | Tương tự. |
| Mã hiện hành từ nguồn nhà nước | 126/126 | Công văn 1027, Phụ lục I. |
| Dòng quan hệ ứng viên trong bản sao Excel | 795 | Một dòng xung đột bị cách ly. |
| Quan hệ ứng viên giữ trong v0.2 | 794 | Cả 794 tên cũ xuất hiện ở khoản đích của Nghị quyết 1656; **đây mới là đối chiếu tên**. |
| Quan hệ 1→1 / nhiều→1 / 1→nhiều | 0 / 328 / 466 cạnh ứng viên | Ba nhóm cạnh loại trừ nhau; xếp 1→n trước, rồi n→1. V0.1 vẫn có ví dụ 1→1 cấp tỉnh. |
| Đơn vị trung gian có nhiều đích | 198 | Không được chọn một đích chỉ từ tên. |
| Đơn vị trung gian chỉ còn một cạnh `PARTIAL` do xung đột | 1 | Đặng Xá; trạng thái `AMBIGUOUS_INCOMPLETE`, không phải “khớp duy nhất”. |
| Quan hệ **đã xác minh đầy đủ ở cấp mã cũ → mã mới** | 0 | 794 cạnh chưa được nâng lên chính thức. |
| Quan hệ chưa đủ bằng chứng ở cấp mã | 795 dòng nguồn | Gồm 794 ứng viên và 1 dòng cách ly. |
| Tên chuẩn hóa trùng mã khác nhau | 41 ở lớp 579; 38 ở lớp 526 | Được cảnh báo, không gộp theo tên. |

Tệp [toàn bộ 199 ca mơ hồ/chưa đủ nhánh](../../reference/administrative/hanoi_2025_split_candidates_v0_2.json) liệt kê đơn vị nguồn, mọi đích hiện có, mã, nguồn/khoản và nhu cầu chứng cứ bổ sung. Trong đó có 198 trường hợp 1→nhiều và một trường hợp thiếu nhánh. Ví dụ Cửa Nam cũ vẫn có bốn ứng viên: Ba Đình `00004`, Hoàn Kiếm `00070`, Cửa Nam mới `00082`, Văn Miếu – Quốc Tử Giám `00226`. **Không trường hợp nào ở tệp này được giải chỉ bằng tên phường cũ**; cần mã lịch sử đúng niên bản và, để xác định địa điểm cụ thể, dữ liệu ranh giới/tọa độ đáng tin cậy. [Nghị quyết 1656, Điều 1 khoản 1–3 và 11](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm).

## Hai sai lệch nguồn cần giữ nguyên để kiểm

1. Bản sao Excel, dòng 426, khai `Xã Đặng Xá` với mã cũ `00553`, trong khi ba dòng khác dùng `00553` cho `Xã Cổ Bi` và dòng 424 dùng `00556` cho `Xã Đặng Xá`. **Không tự sửa `00553` thành `00556`**. Dòng 426 được lưu ở `quarantined_candidate_edges`; Đặng Xá không được đánh dấu duy nhất.
2. HTML toàn văn Nghị quyết 1656 tại khoản 63 ghi `Đại Xuyê n`; PDF Cục Thống kê ghi `Xã Đại Xuyên`, mã `10342`. Generator có đúng một quy tắc đối chiếu tên đích cho khoản 63, giữ lại văn bản gốc và ghi `source_name_discrepancy`. Quy tắc này **không suy mã cũ hoặc cạnh mới**.

## File và cách chạy lại

- [Bảng v0.2](../../reference/administrative/hanoi_2025_crosswalk_v0_2.json): ba danh mục niên bản, cạnh ứng viên, nguồn/khoản, trạng thái và dòng cách ly.
- [Dữ liệu trích trung gian](../../reference/administrative/hanoi_2025_extraction_v0_2.json): 126 khoản, danh mục và 795 dòng nguồn để so lại.
- [Danh sách ca tách](../../reference/administrative/hanoi_2025_split_candidates_v0_2.json) và [53 mã chờ nối niên bản](../../reference/administrative/hanoi_2024_transition_pending_v0_2.json).
- [Manifest nguồn](../../reference/administrative/hanoi_2025_source_manifest_v0_2.json): địa chỉ, hash, phân loại chính thức/bản sao; raw chỉ lưu cục bộ dưới `data/external/`.
- [Mã trích/sinh](../../src/avm/hanoi_administrative_sources.py), [lệnh build](../../scripts/build_hanoi_administrative_crosswalk.py), [validator](../../src/avm/administrative_crosswalk.py), [test](../../tests/test_hanoi_administrative_sources.py), và nhóm dependency `admin-reference` trong `pyproject.toml`.

```powershell
python -m pip install -e ".[dev,admin-reference]"
python scripts/build_hanoi_administrative_crosswalk.py --check
python scripts/validate_hanoi_administrative_crosswalk.py --input reference/administrative/hanoi_2025_crosswalk_v0_2.json
```

Lệnh `--check` đọc raw cục bộ, kiểm SHA-256 trong manifest rồi so nội dung sinh ra với các tệp v0.2, **không ghi file**. Lệnh build không có `--check` mới ghi lại các tệp v0.2; không sửa v0.1. Nếu thiếu raw sẽ báo lỗi thay vì dùng dữ liệu khác.

## Kiểm thử và điều kiện chưa đạt

Kiểm tra v0.2 phát hiện số lượng, mã trùng/sai định dạng, đích mồ côi, thiếu nguồn, nguồn cộng đồng bị gắn nhãn chính thức, mất nhánh tách, trạng thái `PARTIAL` bị coi là duy nhất, tên chuẩn hóa trùng và hash đầu vào thay đổi. Generator được chạy rồi so lại bằng `--check`; test dựng lại hai lần từ dữ liệu trung gian và so chính xác kết quả.

Đã chạy: `pytest` toàn repo **318 passed**; bộ kiểm tra hành chính tập trung **22 passed**; `ruff check` trên các file Python mới/sửa **pass**; `mypy` trên ba file nguồn/lệnh build **pass** với `--follow-imports=silent --ignore-missing-imports`; `compileall` **pass**; chạy build rồi `--check` cho kết quả giống hệt. `ruff check .` còn **52 lỗi có sẵn ngoài phạm vi** (44 `E501`, 7 `I001`, 1 `F401`); không sửa các file crawler/GEO/modeling để dọn lỗi đó.

Không đưa v0.2 vào production vì: (1) chưa tải/đối chiếu trực tiếp Excel chính thức; (2) chưa xác minh mã cũ và 579→526 theo Nghị quyết 1286; (3) chưa kiểm độc lập loại `FULL/PARTIAL` của 794 cạnh; (4) thiếu chứng cứ địa giới để giải 198 ca tách; (5) dòng 426 xung đột; (6) bản `.xls` cộng đồng phát cảnh báo kích thước vùng lưu trữ khi đọc, dù 579 dòng vẫn giải mã được; (7) chưa rà quyền tái phân phối dữ liệu dẫn xuất cho commit công khai. Một lượt rà thủ công độc lập và nguồn nhà nước cùng niên bản là điều kiện trước khi nâng trạng thái.

Rollback: không tham chiếu v0.2; v0.1, raw listing, dữ liệu modeling và GEO vẫn nguyên trạng.
