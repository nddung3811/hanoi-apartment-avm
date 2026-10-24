# Đối chiếu nguồn nhóm giá từ 20 tỷ VND

Ngày thực hiện 30/11/2026. Audit toàn bộ **226 observations từ 20 tỷ trở lên** trong cohort 9.071 mẫu, theo giá gốc, trước khi xem residual riêng từng mẫu. Phạm vi gồm 174 train, 22 validation và 30 test. Đối chiếu snapshot HTML đã lưu cùng corpus gốc, không gọi dịch vụ trả phí hoặc sửa tin nguồn.

**Kết quả có 30 mẫu chưa xác định được một cặp giá–diện tích duy nhất từ nguồn. Chưa có giá trị thay thế đủ bằng chứng, nên không sửa nhãn, diện tích hay loại mẫu nào.** Đây là bằng chứng về độ mơ hồ của dữ liệu, chưa đủ để quy toàn bộ sai số của mô hình cho dữ liệu.

## Phương pháp và bằng chứng

`scripts/audit_high_value_sources.py` xác minh manifest và hash dữ liệu trước khi audit. Mỗi observation được nối với corpus qua `observation_id` và snapshot gốc có SHA-256. Với `confirmed_unit` và proxy, so giá/diện tích với form của tin. Với `extracted_unit`, so với tuple riêng của căn và kiểm tra evidence xuất hiện trong nội dung HTML đã parse. Form của một tin giỏ hàng có thể mô tả căn khác nên không được dùng để ghi đè tuple.

Tiếp theo rà giá/diện tích trong tiêu đề, tin nhiều căn, proxy và khoảng giá bị lấy đầu mút. Các cờ chỉ yêu cầu review. Chúng không tự cho phép sửa, xóa hoặc xác nhận giá giao dịch. Đã đọc các đoạn nguồn liên quan của toàn bộ mẫu bị gắn cờ, kể cả giá thanh toán ban đầu, chiết khấu, giá thuê, tim tường và thông thủy.

| Kết quả | Số observations |
| --- | ---: |
| Form/tuple khớp dữ liệu và không có cờ bổ sung | 168 |
| Có cờ nhưng nguồn hỗ trợ việc giữ cặp hiện tại | 28 |
| Còn mơ hồ hoặc nguồn tự mâu thuẫn | 30 |
| Sửa giá/diện tích hoặc loại khỏi cohort | 0 |

168 mẫu đầu chỉ qua kiểm tra nhất quán trường dữ liệu, không được hiểu là đã xác minh giá thị trường. 30 mẫu chưa giải quyết gồm 27 train, 0 validation và 3 test. Các nhóm cờ chồng lấp gồm 27 proxy, 14 tin nhiều căn chưa có tuple riêng, 22 khác giá tiêu đề, 15 khác diện tích tiêu đề và 4 tuple lấy đầu mút khoảng giá.

Một số quyết định tiêu biểu, với ID và snapshot hash đầy đủ giữ tại máy trong ledger

| Dữ liệu / nguồn | Quyết định |
| --- | --- |
| Form 90 m², 48,4 tỷ; body nói 48,4 tỷ cho căn 4PN nhưng không nối diện tích | Chưa xác định được diện tích đúng; giữ nguyên và đánh dấu chưa giải quyết |
| Form 187 m², 32 tỷ; giỏ hàng ghi 188 m², giá từ 32 tỷ | Không suy ra một căn cụ thể hoặc diện tích thay thế |
| Form 319 m², 20,74 tỷ; body ghi 278,7 m² thông thủy và 20,375 tỷ khi thanh toán sớm | Có hai cơ sở diện tích và chính sách giá; không đồng nhất chúng bằng phỏng đoán |
| Căn ghi 155 m² trong tuple, nhưng tiêu đề/form và đoạn khác nói 164 m², cùng giá 51 tỷ | Nguồn tự mâu thuẫn; không tự kết luận là tim tường/thông thủy |
| Bảng hàng ghi “28–29 tỷ”, tuple hiện lưu 29 tỷ | Điểm yếu của trích xuất nhãn đơn; gắn cờ khoảng giá, chưa có giá chính xác để thay |
| Tiêu đề 5,4 tỷ vốn ban đầu, body ghi giá bán 25 tỷ / 125 m² | Giữ tổng giá bán 25 tỷ, không thay bằng khoản thanh toán ban đầu |
| Tuple 117 m² / 54 tỷ; form tin giỏ hàng là 150 m² / 59 tỷ | Nội dung có cặp riêng 117 / 54; giữ tuple |
| Các penthouse 292 m² / 130 tỷ và 450 m² / 180 tỷ | Nội dung có cặp riêng; giá cao không đủ để kết luận ghép sai |

Bốn nhãn đầu mút khoảng giá cần được xử lý khi xây phiên bản dataset kế tiếp, với schema giá dạng khoảng hoặc thông tin căn cụ thể được xác minh. Audit này chỉ gắn cờ, chưa sửa dữ liệu nghiên cứu lịch sử. Tương tự, chưa có bằng chứng để thay giá penthouse rất cao bằng giá mô hình dự đoán.

## Split và kiểm tra kết quả

Giữ nguyên manifest SHA-256 `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`, toàn bộ ID và membership **6.350 / 1.361 / 1.360**. Không quarantine theo residual, không di chuyển các căn đắt tiền khỏi test. Ledger được đóng băng trước bước chấm lại test.

Vì không có thay đổi số nào, không fit lại mô hình giống hệt. `scripts/replay_u1_source_review.py` xác minh hash cohort, corpus, snapshot, ID, nhãn và phép nhân đơn giá × diện tích của prediction artifacts đã lưu. Bước `validate` tính lại MAE validation cho U1 gốc và tổ hợp đã chọn ở nghiên cứu trước, ghi selection; bước `evaluate` mới đọc dự báo test, chấm lựa chọn và baseline đối chứng. Cấu hình và trọng số không được điều chỉnh sau test.

| Mô hình | MAE validation, triệu VND | MAE test, triệu VND | MAPE test | MdAPE test |
| --- | ---: | ---: | ---: | ---: |
| U1 gốc | 486,744 | 723,642 | 9,6273% | 6,2454% |
| 75% U1 + 25% CatBoost tổng giá | **484,354** | 746,338 | 9,5796% | 5,8999% |

Lựa chọn theo validation vẫn là tổ hợp. Với 30 mẫu test từ 20 tỷ trở lên, MAE U1 khoảng **13,425 tỷ** và tổ hợp khoảng **14,419 tỷ**. Việc audit chưa tạo ra cải thiện MAE; nhãn không đổi nên kết quả được tái xác nhận như lần trước. Không chọn lại mô hình bằng kết quả test này.

Đây là replay dự báo trên holdout đã dùng, không phải kết quả của lần huấn luyện mới hoặc test độc lập. Audit cũng đã xem nguồn ở cả ba partition theo phạm vi yêu cầu; không tuyên bố test chưa từng được xem. Snapshot chứng minh nội dung tin tại thời điểm thu thập, không chứng minh giá giao dịch hay mức giá thị trường hợp lý.

## Tái lập và kiểm thử

Chạy từ root repo với environment ML hiện có. Các file audit, ledger, prediction và dữ liệu nguồn lưu ngoài Git; repo chỉ chứa code, test và báo cáo tổng hợp.

```powershell
python -m scripts.audit_high_value_sources `
  --data-root $DataRoot --split-manifest $Manifest --output $AuditDir
```

Sau review, tạo `review_decisions.json` gồm `audit_sha256`, `corrections: []` và `decisions` cho mọi ID có cờ. Mỗi decision có `observation_id`, `decision` (`retain_supported_pair` hoặc `retain_unresolved`) và `reason`. Không dùng runner replay này nếu đã sửa dữ liệu; trường hợp đó cần một nghiên cứu train/validation mới với overlay được kiểm chứng.

```powershell
python -m scripts.replay_u1_source_review --stage validate `
  --data-root $DataRoot --split-manifest $Manifest `
  --audit "$AuditDir/source_audit.json" --review "$AuditDir/review_decisions.json" `
  --baseline-run $BaselineRun --blend-run $BlendRun --output $ReplayDir
# Chạy lại cùng tham số với --stage evaluate sau khi selection đã được ghi.
```

30 test liên quan đã qua, gồm audit tuple riêng, evidence có trong snapshot, khoảng giá, mã căn cạnh diện tích, proxy, thiếu snapshot, ID/nhãn/diện tích dự báo không khớp, split cố định, chọn validation và mô hình tổ hợp. Ruff E9/F và `git diff --check` đã qua.
