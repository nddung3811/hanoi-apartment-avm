# Kết quả lớp đối chiếu hành chính Hà Nội, bản thử v0.1

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

Ngày: 23/09/2026. Phạm vi thực hiện: **bảng tham chiếu ngoại tuyến và bộ kiểm tra riêng**; không nối vào parser, quality, canonical dataset, GEO `geo-v4`, cache hay dữ liệu listing đã crawl. Đây là **mẫu có kiểm chứng theo điều khoản**, không phải mapping hoàn chỉnh của Hà Nội và chưa dùng cho production.

## Nguồn thực sự được dùng

| Nguồn | Công dụng | Dấu vết |
| --- | --- | --- |
| [Nghị quyết 1656/NQ-UBTVQH15](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm), Điều 1 khoản 1, 2, 3 và 11 | Xác nhận tên đơn vị cũ, tên đích và quan hệ chuyển **toàn bộ** hay **một phần**. | [PDF ký số](https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/6/1656-nq.signed.pdf), SHA-256 `4cca6fde6488c505246df1bcef91fb0d4c2834ffde582102007ef6003a48fade`. |
| [Quyết định 19/2025/QĐ-TTg](https://vanban.chinhphu.vn/?docid=214409&pageid=27160) | Niên bản/mã cấp tỉnh hiện hành và mốc hiệu lực 01/07/2025. | [PDF ký số](https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/7/19ttg.signed.pdf), SHA-256 `2fd391335947affbfb86fa2b9438f0fdca90694e80887e205266542c3236aea1`. |
| [Danh mục địa bàn của Cục Thống kê](https://danhmuchanhchinh.nso.gov.vn/DiaBan1.aspx) | Đối chiếu **bốn** mã phường hiện hành trong mẫu: `00070`, `00082`, `00004`, `00226`. | Truy cập 23/09/2026; tên/mã đã chép vào tệp tham chiếu. Trang trực tuyến chưa được lưu bản chụp/hash. |
| [Thống kê số lượng của Cục Thống kê](https://danhmuchanhchinh.nso.gov.vn/Tinh_tk_new.aspx) | Đối chiếu mã tỉnh Hà Nội `01` và quy mô tham chiếu 579 đơn vị cấp xã năm 2024, 126 năm 2025. | Truy cập 23/09/2026. |

**Không dùng** `vietnam-address-kit`, `dvhcvn/20250701`, package chuyển địa chỉ hay API ngoài để quyết định quan hệ. Cổng Cục Thống kê có [liên kết tới bảng Excel chuyển đổi mới–cũ](https://danhmuchanhchinh.nso.gov.vn/TAPTIN/BangChuyendoi%C4%90VHCmoi_cu_final.xlsx), nhưng lần tải trực tiếp để kiểm tra mã cũ bị timeout; vì chưa đọc và xác nhận được file, **không đưa mã cũ từ đó hoặc từ cộng đồng vào dataset**. Hai PDF ký số được tải vào bộ nhớ để tính hash; không lưu PDF vào repo.

## Bảng dữ liệu và cách đọc

Tệp [hanoi_2025_crosswalk_v0_1.json](../../reference/administrative/hanoi_2025_crosswalk_v0_1.json) chứa danh mục `old_units`, `current_units`, `relations`, `completeness_assertions` và sổ nguồn. SHA-256 của tệp là `d41b93b53d5deb1c0a8ed8b6262757d5c557f50b1f15621faae98d126fb1ade3`. Mỗi relation tham chiếu hai unit bằng ID nội bộ; thông qua các ID này có thể đọc tên, cấp và mã cũ/mới (nếu đã xác minh). Relation còn có `relation_type`, `effective_from`, nguồn kèm khoản cụ thể và `verification_status`; `dataset_version` được kế thừa từ tệp chứa nó. Mã đơn vị được lưu dạng chuỗi để giữ số 0 đầu. ID `old-ward-*` là **khóa cục bộ của mẫu**, không phải mã nhà nước. `candidate_target_ids` và `completeness_assertions` buộc giữ đủ bốn đích của Cửa Nam cũ.

`FULL` nghĩa là **toàn bộ đơn vị cũ** nhập vào một đơn vị hiện hành, không nói đơn vị hiện hành chỉ gồm đúng một đơn vị cũ. `PARTIAL` nghĩa là chỉ một phần địa bàn cũ nhập vào đích đó; tên phường cũ **không** xác định được một đích duy nhất. `UNCHANGED` trong mẫu chỉ áp dụng cho thành phố Hà Nội ở cấp tỉnh. Bảng không chứa đa giác hoặc suy luận vị trí căn hộ.

## Kết quả kiểm tra và số lượng

| Chỉ tiêu | Kết quả |
| --- | ---: |
| Đơn vị cũ trong mẫu | 17: 16 phường + Hà Nội cấp tỉnh |
| Đơn vị hiện hành trong mẫu | 5: 4 phường + Hà Nội cấp tỉnh |
| Quan hệ tất cả | 20 |
| 1→1 | 1 cạnh: Hà Nội cấp tỉnh |
| Nhiều→1 | 15 cạnh `FULL` của 15 phường cũ, vào 4 phường hiện hành |
| 1→nhiều | 4 cạnh `PARTIAL` của Cửa Nam cũ, tới 4 phường hiện hành |
| Quan hệ đã đối chiếu văn bản chính thức ở cấp **tên/địa bàn** | 20/20 |
| Quan hệ chỉ suy ra từ cộng đồng hoặc chưa xác minh văn bản | 0 trong **mẫu này** |
| Đơn vị cũ mơ hồ khi tra một phường đích | 1/17: Cửa Nam cũ |
| Mã phường cũ chưa xác minh | 16/16; đang để `null`, có cảnh báo |
| Lỗi cấu trúc do validation phát hiện trên tệp hiện tại | 0 |

Các nhóm đếm cạnh trên **không chồng nhau**: ưu tiên xếp 1→n trước, rồi n→1, sau cùng 1→1. Đếm n→1 chỉ phản ánh phần quan hệ có mặt trong mẫu, **không** xác nhận đã liệt kê đầy đủ mọi đơn vị cũ góp vào bốn phường mới. So với số lượng công bố của Cục Thống kê, mẫu mới có 16/579 đơn vị cấp xã cũ và 4/126 đơn vị cấp xã hiện hành của Hà Nội; không thể tuyên bố “đã xong mapping Hà Nội”.

Trường hợp quan trọng: Cửa Nam cũ có bốn cạnh tới Hoàn Kiếm `00070`, Cửa Nam mới `00082`, Ba Đình `00004` và Văn Miếu – Quốc Tử Giám `00226` theo các khoản 1, 2, 3, 11. Việc trùng **tên** “Cửa Nam” giữa phường cũ và mới không tạo ra quan hệ 1→1; mã của Cửa Nam cũ chưa được xác minh nên để trống. [Điều khoản gốc](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm).

## Validation và test

[administrative_crosswalk.py](../../src/avm/administrative_crosswalk.py) kiểm: trùng ID/mã/tên trong ngữ cảnh, trùng cạnh, nguồn và vị trí điều khoản bị thiếu, mã thiếu khi nguồn tham chiếu có mã, mã đích không tồn tại, sai tỉnh Hà Nội, ngày/loại quan hệ tự mâu thuẫn, chuẩn hóa tên sai, quan hệ một→nhiều mất ứng viên hoặc không ghi `AMBIGUOUS_SPLIT`. Trạng thái `OFFICIAL_TEXT_VERIFIED` chỉ được trỏ tới nguồn khai là chính thức; validator **không thể tự chứng minh nội dung văn bản đúng**, việc đối chiếu người đọc vẫn bắt buộc. Bộ kiểm tra chỉ làm việc với JSON đã pin, không gọi mạng.

Chạy lại:

```powershell
.\.venv\Scripts\python.exe scripts/validate_hanoi_administrative_crosswalk.py
.\.venv\Scripts\python.exe -m pytest tests/test_administrative_crosswalk.py tests/test_administrative.py
.\.venv\Scripts\python.exe -m ruff check src/avm/administrative_crosswalk.py scripts/validate_hanoi_administrative_crosswalk.py tests/test_administrative_crosswalk.py
```

Bộ [fixture Hà Nội](../../tests/fixtures/hanoi_administrative_cases.json) có Hàng Bạc, Hàng Bài, Quán Thánh, Khâm Thiên, Cửa Nam và Hà Nội cấp tỉnh. Unit test còn cố ý làm hỏng dữ liệu để xác nhận validator phát hiện duplicate, thiếu nguồn, thiếu mã, đích lạ, mất một nhánh Cửa Nam, quan hệ `FULL` mâu thuẫn, tên chuẩn hóa sai và lọt ngoài Hà Nội. Kết quả lượt cuối: CLI `valid: true`, 0 lỗi, 16 cảnh báo mã cũ; `pytest` toàn repo **308 passed**; Ruff trên các file mới `All checks passed!`.

## File được thêm; phần không thay đổi

- `reference/administrative/hanoi_2025_crosswalk_v0_1.json`: dữ liệu mẫu và provenance.
- `src/avm/administrative_crosswalk.py`: kiểm tra và tra tập ứng viên theo tên trong **mẫu**.
- `scripts/validate_hanoi_administrative_crosswalk.py`: lệnh kiểm tra offline.
- `tests/fixtures/hanoi_administrative_cases.json`, `tests/test_administrative_crosswalk.py`: fixture và kiểm thử.
- Báo cáo này.

Không sửa `src/avm/administrative.py` v1, parser, GEO `geo-v4`, cache, quality, builder, raw/checkpoint hay kết quả enrichment. Không migration listing, không commit/push.

## Chưa được đưa vào production

1. Thiếu danh mục **mã phường cũ** và cấp quận/huyện cũ đã xác minh từ bản lịch sử chính thức; chưa thể dùng bảng này làm khóa chuẩn cho mọi listing. Việc có 20 cạnh đúng theo tên không chứng minh mã cũ đã đúng.
2. Phạm vi chỉ là **mẫu 16 phường**, không phải toàn bộ Hà Nội. Cần kiểm đủ 579 đơn vị cũ, 126 đơn vị mới và các cạnh tương ứng trước khi mở rộng lời hứa bao phủ.
3. Cửa Nam cũ và các trường hợp chia tách khác chưa được giải theo tọa độ/đa giác; không được chọn đích từ tên hoặc vị trí project đại diện.
4. Trang Cục Thống kê đang sống, chưa pin hash của bảng Excel chính thức; cần tải được, xác minh niên bản, mã và quyền sử dụng trước khi mở rộng hàng loạt.
5. Chưa có lượt kiểm định độc lập thứ hai và chưa kiểm thử trên dữ liệu listing thật. Không đưa các trường này vào mô hình, tìm kiếm sản phẩm hoặc chất lượng dữ liệu chính cho tới khi các điều kiện trên được giải quyết.

Rollback đơn giản: bỏ tệp tham chiếu/validator mới; mọi artifact listing và GEO trước đó vẫn nguyên vẹn.
