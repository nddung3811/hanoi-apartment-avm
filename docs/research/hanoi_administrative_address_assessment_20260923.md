# Đánh giá chuẩn hóa địa chỉ hành chính cũ ↔ mới cho AVM Hà Nội

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

Ngày khảo sát: 23/09/2026. Phạm vi: đọc code và tài liệu hiện có, đối chiếu nguồn công khai; **chưa triển khai, chưa tải hoặc nhập bộ mapping vào pipeline, chưa sửa dữ liệu đã crawl**. Các nhận định về chất lượng của repository bên thứ ba là đánh giá nguồn, không phải kết quả kiểm định từng dòng dữ liệu.

## Kết luận ngắn

Nên thêm **lớp đối chiếu hành chính Hà Nội chạy offline, có phiên bản và không ghi đè dữ liệu gốc** vào lúc dựng bộ dữ liệu chuẩn. Lấy mã đơn vị hiện hành từ [Quyết định 19/2025/QĐ-TTg](https://vanban.chinhphu.vn/?docid=214409&pageid=27160), quan hệ sắp xếp của Hà Nội từ [Nghị quyết 1656/NQ-UBTVQH15](https://vanban.chinhphu.vn/?classid=2&docid=214008&pageid=27160), mã/danh sách cũ từ nguồn nhà nước tương ứng với mốc lịch sử cần hỗ trợ. Dùng các repository cộng đồng để tạo **ứng viên và đối chiếu**, không mặc nhiên coi chúng là văn bản chính thức. Chỉ tự gán phường mới nếu có một kết quả duy nhất, quan hệ bao trọn đơn vị cũ và chứng cứ không mâu thuẫn. Trường hợp chia một phường cũ thành nhiều phường mới phải để mơ hồ, trừ khi có chứng cứ vị trí đủ chính xác và địa giới chính thức đã kiểm chứng.

## 1. Kiến trúc địa chỉ và GEO hiện tại

Luồng chính là `raw snapshot → parser → quality snapshot → national_dataset → GEO join/modeling`. [Parser listing](../../src/avm/parsing/batdongsan.py) giữ `full_location`, tách `district`, `ward`, project và tọa độ từ HTML, kèm `source_fields`. Việc tách quận/phường hiện dựa vào biểu thức tên có tiền tố `Quận/Huyện/Thị xã` và `Phường/Xã/Thị trấn`; chưa hiểu đầy đủ cách ghi cũ/mới, chữ viết tắt hoặc hai địa chỉ cùng xuất hiện. [Parser project](../../src/avm/parsing/batdongsan_project.py) giữ `location` và chứng cứ từng trường; đây là lời khai của nguồn, không phải mã hành chính chuẩn.

[Quality](../../src/avm/quality.py) đánh giá tọa độ bằng khung tọa độ hợp lý theo thành phố và phát hiện tọa độ mặc định/lặp, **không** kiểm tra phường bằng đa giác địa giới. [Bước freeze](../../scripts/build_batdongsan_national_quality.py) tạo snapshot có phiên bản; [builder](../../src/avm/national_dataset.py) lấy `district`, `ward`, project, `geo_point_id` vào observation chuẩn và giữ danh sách địa bàn xung đột ở project registry. `district` đang là đặc trưng đầu vào của [modeling](../../src/avm/modeling/offline_experiment.py), nên không được lặng lẽ thay quận cũ bằng phường mới.

Điểm cần chỉnh lại so với câu hỏi: `geo-v2` chỉ còn dấu vết trong comment/runner cũ. [Cache GEO đang dùng](../../src/avm/geo/cache.py) có `GEO_FEATURE_SCHEMA_VERSION = "geo-v4"`, khóa `(geo_point_id, osm_snapshot, geo_schema_version)`. `geo_point_id` được làm tròn từ lat/lon; cache chỉ chứa đặc trưng không gian tính từ điểm và OSM, **không chứa địa chỉ hành chính**. [Hợp đồng GEO](../architecture/geo_v1_contract.md) và [tài liệu GEO toàn quốc](../architecture/national_geo_enrichment.md) cũng mô tả `geo-v4`. Không nên tạo bản GEO mới chỉ để đổi tên phường.

## 2. Hệ thống đã làm được gì

- Giữ raw HTML/snapshot và giá trị địa chỉ do nguồn công bố để có thể đọc lại; parser ghi xuất xứ trường.
- Có lớp kiểm soát chất lượng tọa độ trước khi dùng GEO; đặc trưng GEO tái sử dụng theo điểm/OSM/phiên bản.
- Có khung [administrative.py](../../src/avm/administrative.py) `vn-administrative-mapping-v1`: một lời khai gồm tên gốc, tên chuẩn, phiên bản, thời gian hiệu lực, phương pháp, độ tin cậy, nguồn, trạng thái review. Nếu cùng tên gốc/phiên bản cho nhiều tên chuẩn, code đặt `REVIEW` thay vì tự chọn.
- Có hàng đợi xung đột project-location và bộ dữ liệu dựng từ snapshot bất biến; có thể mở rộng tại đây mà không đụng crawler hoặc cache GEO.

## 3. Còn thiếu gì

`administrative.py` hiện chỉ kiểm tra **tên**, chưa có mã tỉnh/quận/phường theo từng niên bản, quan hệ nhiều–nhiều có kiểu `toàn bộ/một phần`, tập ứng viên, cấp cha, chứng cứ điều khoản, lựa chọn theo ngày, hay tích hợp vào builder. Không có bảng địa giới chính thức đã kiểm chứng để giải quyết trường hợp chia một phường cũ. Parser chưa phân biệt rõ “địa chỉ được người đăng viết theo hệ cũ” với “địa chỉ địa lý chuẩn hiện hành”; thời điểm đăng/crawl cũng chưa đủ tin cậy cho mọi observation. Vì thế hiện chưa thể truy vấn an toàn theo cả hai hệ.

## 4. So sánh bốn repository được nêu

| Nguồn | Điểm hữu ích | Giới hạn cần kiểm tra | Vai trò đề xuất |
| --- | --- | --- | --- |
| [dvhcvn/20250701](https://github.com/dvhcvn/20250701) | Có tệp cũ→mới và mới→cũ, giấy phép MIT; tác giả ghi rõ nguồn nghị quyết/công văn và quy trình đối chiếu. | README cho biết bước trích quan hệ dùng Gemini, có sửa thủ công; citation/confidence của máy không thay thế xác nhận điều khoản, đặc biệt với “một phần”. | Nguồn ứng viên/kiểm tra chéo; không nạp trực tiếp làm chân lý. |
| [trng28/address-converter](https://github.com/trng28/address-converter) | Python, Apache-2.0, phân tích chuỗi tự do, xử lý CSV hàng loạt, có cache. | README nêu bộ dữ liệu đầu vào từ Hugging Face; nguồn pháp lý và chất lượng từng quan hệ chưa chứng minh ở đây. Đầu ra thiên về một địa chỉ mới; cần thử riêng ca một→nhiều. | Tham khảo cách parser/batch, không làm nguồn mã chuẩn. |
| [hoatepdev/vietnam_administrative_address](https://github.com/hoatepdev/vietnam_administrative_address) | Chạy offline, hiểu chuỗi có/không dấu, giữ ứng viên khi `multiple: 'all'`. | JavaScript/npm; chế độ `multiple: 'first'` vẫn chọn một kết quả khi mơ hồ nên không phù hợp mặc định. Mapping JSON sinh từ Excel nhưng nguồn gốc/giấy phép dữ liệu cần kiểm tra tiếp trước khi đưa vào repo. | Tham khảo xử lý mơ hồ và chuẩn hóa chữ; không thêm phụ thuộc runtime. |
| [zindont/vietnam-address-kit](https://github.com/zindont/vietnam-address-kit) | MIT, offline, [mô tả đường đi từ bảng Excel → JSON và kiểm tra số lượng/mã](https://github.com/zindont/vietnam-address-kit/blob/main/docs/explanation/data-sources.md); có đơn vị cũ/mới và nhiều cạnh mapping. | TypeScript; “dữ liệu chính thức” là **tuyên bố của tác giả repo**, không phải xác nhận của cơ quan nhà nước. Cần kiểm file nguồn, ngày, mã, điều khoản, giấy phép tái phân phối trước khi dùng. | Nguồn dẫn xuất ưu tiên để đối chiếu và tạo dữ liệu nền Python **sau kiểm chứng**. |

Không chọn package nào làm bộ chuyển đổi chạy trực tiếp cho mọi listing: yêu cầu của AVM là bảo toàn lịch sử, giải quyết mơ hồ theo chứng cứ và khóa phiên bản nguồn; các thư viện trên không thay việc kiểm chứng địa giới Hà Nội.

## 5. Nguồn dữ liệu đề xuất

Thứ tự ưu tiên: **(1)** văn bản/danh mục của cơ quan nhà nước, **(2)** bản chuyển đổi cộng đồng có thể tái tạo và đối chiếu với (1), **(3)** parser cộng đồng như nguồn ý tưởng. [Quyết định 19/2025/QĐ-TTg](https://vanban.chinhphu.vn/?docid=214409&pageid=27160) có hiệu lực 01/07/2025 và quy định mã đơn vị hiện hành. [Nghị quyết 1656/NQ-UBTVQH15](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm) nêu quan hệ toàn bộ/một phần của Hà Nội. [Cổng danh mục hành chính của Cục Thống kê](https://danhmuchanhchinh.nso.gov.vn/) là điểm đối chiếu mã và phiên bản; phải xác định đúng niên bản cũ cho cohort thực tế. Có thể dùng bảng của `zindont` để tiết kiệm nhập liệu, nhưng trước khi chấp nhận cần lưu URL gốc, số/ký hiệu văn bản, hash của tệp tải về, ngày lấy, giấy phép và kết quả so khớp Hà Nội. Không phụ thuộc API khi chạy pipeline.

## 6. Schema đề xuất

Giữ nguyên các trường hiện có để tương thích; thêm một **bản ghi kết quả đối chiếu trên mỗi observation** hoặc sidecar join bằng `observation_id + mapping_run_version`. Ví dụ (mã là chuỗi để không mất số 0 đầu):

```json
{
  "address_raw": "Phường Hàng Bạc, Quận Hoàn Kiếm, Hà Nội",
  "address_source_fields": {"full_location": "primary_dom"},
  "source_address_vintage": "OLD_LABEL",
  "source_observed_at": "2025-06-20T09:00:00+07:00",
  "historical": {
    "admin_version": "pre-2025-07-01",
    "province_code": "...", "province_name": "Hà Nội",
    "district_code": "...", "district_name": "Hoàn Kiếm",
    "ward_code": "...", "ward_name": "Hàng Bạc"
  },
  "current": {
    "admin_version": "2025-07-01", "province_code": "01",
    "province_name": "Hà Nội", "ward_code": "...", "ward_name": "Hoàn Kiếm"
  },
  "mapping_status": "MATCHED_UNIQUE_FULL",
  "candidate_current_ward_codes": [],
  "mapping_confidence": null,
  "mapping_evidence_level": "VERIFIED_RULE",
  "mapping_source": ["1656/NQ-UBTVQH15:Điều 1:khoản 1", "19/2025/QĐ-TTg"],
  "mapping_dataset_version": "hanoi-admin-2025-07-01+sha256:...",
  "mapping_effective_from": "2025-07-01",
  "mapping_method": "HIERARCHY_EXACT_AND_FULL_AREA"
}
```

Đây là minh họa schema, **không phải một mã phường cũ/mới đã xác nhận**. Các trường không xác định để `null`, không tự lấp từ tên dự án. Nên có bảng quan hệ riêng `old_admin_version + old_ward_code → new_admin_version + new_ward_code`, kèm `FULL/PARTIAL/RENAME/MERGE`, ngày hiệu lực và điều khoản chứng cứ. Một đơn vị cũ có thể có nhiều cạnh; một đơn vị mới có thể nhận nhiều đơn vị cũ. `historical` là địa chỉ theo niên bản phù hợp với lời khai và thời gian; `current` là cách tra cứu hiện hành. Với listing sau 01/07/2025 vẫn viết địa chỉ cũ, `source_address_vintage` vẫn là `OLD_LABEL`: **ngày đăng không tự biến tên cũ thành lỗi**. Phân biệt ngày nguồn công bố, ngày hệ thống quan sát, ngày hiệu lực đơn vị và ngày chạy mapping; không dùng `published_at` chưa tin cậy làm chứng cứ duy nhất.

## 7. Thuật toán đề xuất

1. Lấy địa chỉ có cấu trúc trước; giữ nguyên chuỗi gốc và vị trí trong HTML. Tách rõ phần được ghi “cũ/mới” nếu nguồn công bố cả hai.
2. Tạo khóa tìm kiếm riêng bằng chuẩn Unicode/khoảng trắng, loại tiền tố `P.`, `Q.`, `TP.` có kiểm soát; bản không dấu chỉ dùng để **tìm ứng viên**, không ghi đè cách viết gốc. Lỗi chính tả gần đúng chỉ đưa vào hàng đợi xem lại.
3. Khớp mã hoặc tên theo đủ thứ bậc tỉnh→quận cũ→phường cũ và niên bản. Tên trùng chỉ giải được nếu cấp cha/chứng cứ khác phân biệt; thiếu cấp cha thì trả ứng viên.
4. Theo các cạnh đã xác minh: quan hệ nhiều cũ→một mới có thể khớp tự động nếu **mỗi đơn vị cũ được chuyển toàn bộ**; quan hệ một cũ→nhiều mới hoặc “một phần” giữ `AMBIGUOUS_SPLIT`.
5. Đối chiếu tọa độ hoặc dự án **chỉ như chứng cứ phụ**. Chỉ dùng kiểm tra trong đa giác nếu có ranh giới hành chính chính thức, cùng phiên bản, chất lượng tọa độ đủ cao. Tọa độ project/centroid hay GEO-OSM không đủ để khẳng định căn hộ nằm trong phường nào.
6. Xuất cả kết quả, ứng viên, chứng cứ, lý do chưa giải quyết; chạy lại quyết định được khi cùng input và version. Không suy quận lịch sử từ phường mới.

## 8. Quy tắc mơ hồ và dữ liệu thiếu

Trạng thái tối thiểu: `MATCHED_UNIQUE_FULL`, `AMBIGUOUS_SPLIT`, `AMBIGUOUS_NAME`, `INSUFFICIENT_DETAIL`, `CONFLICT`, `UNRESOLVED`, `OUT_OF_SCOPE`. `mapping_confidence` nên là bậc chứng cứ rõ nghĩa; nếu dùng số 0–1, phải hiệu chỉnh trên mẫu gán nhãn, không coi 0,98 do thư viện trả là xác suất đúng. Trường hợp chỉ có quận cũ: giữ quận cũ và danh sách phường mới có thể thuộc quận ấy, `current.ward_code = null`. Chỉ có tên dự án: tra registry dự án đã kiểm duyệt, nhưng không suy vị trí căn hộ từ tên dự án trùng. Địa chỉ có dấu/không dấu, viết tắt, lỗi nhỏ: sinh ứng viên có cấp cha và kiểm tra thủ công nếu không duy nhất. Hai lời khai/địa chỉ mâu thuẫn: `CONFLICT`, không chọn theo độ “có vẻ đúng”. Tra ngược mới→cũ luôn có thể là **tập nhiều đơn vị**, không phải một chuỗi địa chỉ lịch sử duy nhất.

## 9. Tích hợp với `geo-v4` và cache

Đặt mapping **sau parser/quality, trước khi xuất canonical dataset**, dùng cùng snapshot đã freeze. Không gắn trường hành chính vào bảng `geo_point_features`, không đổi khóa cache hoặc tăng `geo-v4` chỉ vì địa chỉ thay đổi. Nếu cần cache riêng, khóa theo chuỗi đã tách + ngữ cảnh cấp cha + phiên bản parser/quy tắc + phiên bản/sha256 dữ liệu hành chính + niên bản được hỏi; không dùng `geo_point_id` làm khóa định danh địa chỉ. Dataset cuối ghi thêm phiên bản mapping trong manifest/hash. GEO giữ nguyên nếu tọa độ và OSM không đổi. Chỉ khi kiểm tra địa giới làm thay đổi **quyết định chất lượng tọa độ** thì audit và build lại các observation bị ảnh hưởng; không xóa cache GEO hàng loạt.

## 10. Ảnh hưởng tới dữ liệu cũ

Raw snapshot, checkpoint, giá/diện tích, tọa độ nguồn và các kết quả `geo-v4` hiện có **không cần sửa**. Dataset phiên bản cũ vẫn đọc được; bản mới là dataset dẫn xuất mới có trường hành chính bổ sung. Số lượng `Clean/Proxy/Quarantine` nên giữ nguyên trong lần đầu thêm mapping chỉ để tra cứu, trừ khi được phê duyệt riêng một thay đổi quality gate. Mô hình/báo cáo đang dùng `district` tiếp tục dùng quận lịch sử, không lấy tên phường mới thay thế; nếu về sau muốn dùng phường hiện hành làm đặc trưng, cần thử tách biệt và ghi niên bản để tránh sai lệch kiểm định lịch sử. Những record không có phường không được tự nâng thành “đã chuẩn hóa”.

## 11. Chuyển đổi dữ liệu (nếu được duyệt triển khai)

Không cần migration phá hủy cơ sở dữ liệu. Thêm tệp/bảng phụ và trường tùy chọn; dựng lại từ snapshot Hà Nội đã freeze vào thư mục phiên bản mới. Ghi báo cáo trước/sau: số record có địa chỉ, khớp duy nhất, mơ hồ chia tách, thiếu cấp, xung đột, sai mã/cấp cha và thay đổi phân phối quận/phường. Đối chiếu một mẫu thủ công trước khi cho các trường mới vào model hoặc bộ lọc tìm kiếm. Có cờ chọn dataset cũ/mới; rollback bằng cách trỏ lại phiên bản cũ, không sửa raw hoặc cache. Nếu một bộ nguồn mới ra đời, chạy bản mapping mới song song và so chênh lệch, không ghi đè kết quả đã freeze.

## 12. Bộ kiểm thử cần có

- Mẫu **thực ở Hà Nội theo Nghị quyết 1656**: `Phường Hàng Bạc, Quận Hoàn Kiếm, Hà Nội` → phường Hoàn Kiếm mới do chuyển **toàn bộ**; `Phường Cửa Nam, Quận Hoàn Kiếm, Hà Nội` → **mơ hồ**, vì diện tích phường cũ đi vào ít nhất Hoàn Kiếm, Cửa Nam và Ba Đình theo các khoản 1–3. Không chọn một đích chỉ từ tên phường cũ. [Nguồn điều khoản](https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-quyet-so-1656-nq-ubtvqh15-sap-xep-cac-dvhc-cap-xa-cua-thanh-pho-ha-noi-nam-2025-119250616192433872.htm).
- Cùng địa chỉ Hàng Bạc viết `P. Hàng Bạc, Q. Hoàn Kiếm, HN` và `Hang Bac, Hoan Kiem, Ha Noi`; chuẩn hóa khóa tìm kiếm nhưng bảo toàn chuỗi gốc.
- Tên phường trùng ở hai quận khác nhau, lỗi chính tả một ký tự, thiếu Hà Nội/quận, chỉ quận, chỉ tên chung cư; không tự tạo mã phường nếu không có duy nhất một ứng viên.
- Listing trước và sau 01/07/2025 vẫn viết tên cũ; listing có cả `(cũ)` và `(mới)`; `published_at` thiếu hoặc provisional; ngày hiệu lực 30/06 so với 01/07. Dữ liệu trước một đợt sắp xếp **khác** năm 2025 không được ép qua niên bản 2025 như thể chỉ có một lần thay đổi.
- Nhiều cũ→một mới, một cũ→nhiều mới, tra ngược mới→nhiều cũ; kiểm mã tỉnh/quận/phường và quan hệ cấp cha, phát hiện mã không tồn tại/đổi tên.
- Kiểm thử hồi quy: cùng một frozen snapshot thì kết quả/hash giống nhau; raw và trường `district` tương thích không đổi; cache GEO hit không đổi khi chỉ thay phiên bản hành chính; không có gọi mạng trong lúc chạy.

## 13. Rủi ro chất lượng

Rủi ro lớn nhất là nhầm quan hệ **“một phần” thành “toàn bộ”**. Văn bản nêu phần địa bàn nhưng không nhất thiết cung cấp đa giác đủ chính xác để suy vị trí căn hộ; số nhà/đường hoặc tọa độ nguồn có thể sai/đại diện dự án. Nguồn cộng đồng có thể sai do OCR, mô hình ngôn ngữ, phiên bản khác nhau hoặc mã bị đổi; số lượng bản ghi khớp tổng quốc gia không chứng minh từng cạnh đúng. Tên trùng, ký tự không dấu, quận cũ vẫn có giá trị lịch sử; tên phường mới không phải khóa duy nhất. Một địa chỉ nguồn có thể là lời quảng cáo hoặc vị trí project chứ không phải vị trí căn; `crawl_time`, `published_at` và ngày hiệu lực là ba thứ khác nhau. Điều kiện sử dụng/tái phân phối tệp dữ liệu dẫn xuất phải được kiểm trước khi đưa vào repo. Cuối cùng, dùng địa chỉ hiện hành trong backtest quá khứ có thể đưa thông tin “tương lai” vào mô hình; nên gắn `available_at`/`current-only` cho đặc trưng đó.

## 14. Kế hoạch triển khai nhỏ, kiểm chứng và rollback

1. **Chốt nguồn Hà Nội:** tải/pin văn bản chính thức và bảng mã đúng mốc, kiểm giấy phép và hash; đối chiếu các cạnh Hà Nội của `zindont`/`dvhcvn` với điều khoản. Kết quả là bảng đơn vị và cạnh `FULL/PARTIAL` có citation, chưa đổi dataset.
2. **Mở rộng module đang có:** thêm mã/niên bản/quan hệ nhiều–nhiều và trạng thái ứng viên trong `administrative.py`; unit test ví dụ Hàng Bạc/Cửa Nam. Không xây lại GEO engine.
3. **Parser/lookup bảo thủ:** giữ raw, hiểu viết tắt/không dấu/nhãn cũ–mới; fuzzy chỉ đề xuất. Kiểm bộ ca gán nhãn Hà Nội do người xem lại; báo độ phủ và số gán sai, không tự nâng mơ hồ lên `MATCHED`.
4. **Chạy thử trên snapshot Hà Nội đã freeze:** tạo sidecar, xuất hàng đợi review và báo cáo chênh lệch. Không sửa raw/checkpoint, không mở crawler, không thay quality gate.
5. **Join vào dataset phiên bản mới:** trường hành chính là tùy chọn, ghi source hash/phiên bản; chạy test hồi quy parser/quality/GEO/builder. Chỉ sau khi mẫu thủ công đạt ngưỡng đã thống nhất mới dùng cho truy vấn/modeling.
6. **Rollback:** bỏ sidecar hoặc trỏ lại manifest/dataset trước đó; vì không sửa GEO cache và raw, không cần tái crawl/tái tính toàn bộ GEO.

### Phương án tối thiểu đề nghị phê duyệt

Làm **Hà Nội + chuyển tiếp 01/07/2025** trước: hai bảng danh mục cũ/mới, một bảng cạnh có điều khoản, một bộ phân giải bảo thủ, một sidecar trên observation và bộ test thực tế. Chưa làm địa giới đa giác, geocoder, cài package Node, API ngoài hoặc chuyển đổi toàn quốc. Thiết kế niên bản vẫn cho phép bổ sung đợt sắp xếp trước 2025 khi cohort lịch sử đòi hỏi. Tiêu chí chốt: không mất `address_raw`/quận cũ; không có ca chia tách bị tự gán; nguồn/phiên bản truy vết được; kết quả có thể tái lập; cache GEO và dataset cũ không đổi.
