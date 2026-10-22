# Đánh giá ngữ nghĩa tin rao Batdongsan — 30/09/2026

> **Loại:** bằng chứng lịch sử, phạm vi/ngày đo cố định theo báo cáo. Giữ nguồn, quyết định và giới hạn để đối chiếu; các đề xuất hoặc số liệu lúc viết không phải tiến độ hiện hành. Xem [CURRENT_STATUS.md](../CURRENT_STATUS.md) và [PLAN.md](../PLAN.md) trước khi triển khai.

## Phạm vi

- Cohort đóng băng có 11.228 mã tin; HTML đã replay đủ 11.228/11.228.
- Hàng đánh giá chuyên biệt có 2.302 tin từng chưa xác nhận được là một căn, nhiều căn hay kho căn.
- Mục tiêu của bước này là xác định grain của tin. Giá, diện tích, vị trí, định danh và thời gian được kiểm tra ở các cổng sau.
- Artifact quyết định cuối: `data/quality/batdongsan_listing_semantics_classification_2302_20260930_v2.json`.
- Quality áp dụng quyết định: `data/quality/national_quality/snapshot-3386c69342a2/`.

## Quy trình đánh giá

1. Quy tắc v17 xử lý 162 tin có bằng chứng cấu trúc rõ.
2. Quy tắc v18 xử lý thêm 67 tin trong hàng đánh giá.
3. LLM đọc 2.140 tin còn lại theo năm nhóm nguyên nhân: nhiều diện tích, nhiều giá, nhiều cấu hình phòng ngủ, dấu hiệu kho căn và bằng chứng hỗn hợp.
4. Sau lượt đầu còn 52 tin thiếu bằng chứng. Ba subagent đọc ba batch 18/17/17 tin và gắn nhãn phân xử.
5. Script hợp nhất kiểm tra đủ 2.302 mã, không trùng mã và chỉ cho phép lượt phân xử ghi đè nhóm thiếu bằng chứng.

Nguồn quyết định cuối:

| Nguồn | Số tin |
| --- | ---: |
| Quy tắc v17 | 162 |
| Quy tắc v18 | 67 |
| Lượt đọc LLM chính | 2.021 |
| Lượt phân xử 52 tin | 52 |
| **Tổng** | **2.302** |

## Kết quả cuối

| Nhãn | Số tin | Hành động trong pipeline |
| --- | ---: | --- |
| Một căn cụ thể | 1.540 | Tạo một observation ngay |
| Danh mục/kho căn | 695 | Tìm các tuple căn rõ để tách |
| Nhiều căn | 67 | Tìm các tuple căn rõ để tách |
| Thiếu bằng chứng | 0 | Không còn hàng chờ trong cohort này |
| **Tổng** | **2.302** | **Đã có quyết định 100%** |

Kết quả phân xử riêng 52 tin là 39 tin một căn, 11 tin kho căn và 2 tin nhiều căn. Nhãn cuối, nguồn quyết định, độ tin cậy và mã bằng chứng được truyền xuống observation bằng các trường `semantic_review_label`, `semantic_review_source`, `semantic_review_confidence` và `semantic_review_evidence_codes`.

## Tạo observation từ quyết định ngữ nghĩa

Tin một căn được tạo thành một observation ngay cả khi còn thiếu giá, phòng hoặc vị trí. Các trường thiếu được xử lý sau; chúng không làm thay đổi kết luận về grain.

Với tin nhiều căn/kho căn, bộ trích xuất chỉ nhận diện tích và giá nằm trong cùng ngữ cảnh ngắn. Bộ trích xuất không:

- ghép vị trí tương ứng của hai danh sách diện tích và giá độc lập;
- coi giá vay, tiền cọc, tiền trả trước hoặc tiến độ thanh toán là giá toàn căn;
- coi số tầng như giá tỷ;
- chia khoảng diện tích hoặc khoảng giá thành các căn riêng.

Trong 762 tin nhiều căn/kho căn của hàng đã duyệt, 43 tin tạo được 58 observation căn hộ. Còn 719 tin chưa có tuple đủ chắc và được giữ thành bản tin đại diện. Trên toàn bộ cohort, pipeline tạo 162 observation căn tách từ 100 tin và giữ 1.292 bản tin đại diện chưa tách được.

## Ảnh hưởng tới dữ liệu thống nhất

So với bản trước khi áp dụng đầy đủ quyết định, trạng thái sử dụng thay đổi như sau:

| Trạng thái | Bản v1.10 trước tích hợp | Bản v1.12 hiện tại |
| --- | ---: | ---: |
| Dòng quan sát | 11.284 | 11.290 |
| Sạch | 4.906 | 6.039 |
| Dùng có điều kiện | 2.886 | 3.828 |
| Cách ly | 3.492 | 1.423 |

Mức tăng không có nghĩa toàn bộ 6.039 dòng sạch đã đủ đặc trưng huấn luyện. Sau khi yêu cầu giá, diện tích, phòng ngủ, phòng tắm và quận/huyện, còn 5.194 dòng đủ trường cơ bản; 5.061 dòng trong số đó có thời gian crawl trực tiếp.

## Kiểm tra đã thực hiện

- 2.302/2.302 mã tin có đúng một quyết định; không có mã lạ hoặc trùng.
- 52/52 mã cần phân xử được bao phủ đúng một lần trong ba batch.
- Regex giá không còn đọc chuỗi `20th floor` thành 20 tỷ.
- Căn được tách lấy số phòng ngủ từ cấu hình của chính tuple; không sao chép số phòng chung của tin. Phòng tắm để trống nếu tuple không nêu rõ.
- Artifact hợp nhất giữ provenance nhãn đến `modeling_dataset.json`.
- 42 kiểm thử tập trung đạt; Ruff đạt trên các file liên quan.

## Giới hạn và bước tiếp theo

LLM là lớp gắn nhãn ngữ nghĩa, không chứng minh từng trường số đã chính xác. Rủi ro lớn nhất còn lại là 719 tin đã biết có nhiều căn nhưng chưa gắn được diện tích và giá cho từng căn. Việc mở rộng extractor cần làm theo từng mẫu câu/bảng và đánh giá trên một tập mù không dùng để viết quy tắc.

Các cổng giá, vị trí, định danh và thời gian hiện hành được ghi tại [trạng thái repo](../CURRENT_STATUS.md). Tài liệu này chỉ mô tả quyết định ngữ nghĩa của cohort ngày 30/09/2026.
