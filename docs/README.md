# Tài liệu

## Trạng thái và vận hành

- [Trạng thái hiện tại](CURRENT_STATUS.md): mẫu số, artifact, cổng chất lượng, thứ tự công việc và lệnh tái lập. Đây là **nguồn trạng thái duy nhất**; cập nhật khi có bản đóng băng mới.
- [Kiểm tra tác động địa chỉ Hà Nội sau crawl](hanoi_address_impact_audit_after_crawl.md): đặc tả việc cần làm, **chưa phải kết quả đã chạy**.

## Kiến trúc và hợp đồng dữ liệu

- [Mục lục kiến trúc](architecture/README.md) dẫn tới ranh giới module, định danh, parser dự án, chuẩn hóa tin, GEO và mô hình.
- Tài liệu kiến trúc mô tả **cách code hoạt động**; số lượng bản ghi trong ví dụ cũ không thay thế số liệu ở trang trạng thái.

## Nghiên cứu nguồn

- [Mục lục nghiên cứu](research/README.md) phân biệt điều kiện truy cập hiện dùng với báo cáo nghiên cứu theo ngày.
- [Điều kiện truy cập Batdongsan](research/source_access_batdongsan.md) và [Mogi](research/source_access_mogi.md): điều kiện sử dụng nguồn khi chạy acquisition.
- [Bằng chứng chuyển đổi hành chính Hà Nội](research/hanoi_official_conversion_attestation_20260924.md): nguồn và giới hạn xác minh.
- Các báo cáo nghiên cứu có ngày trong `research/` lưu căn cứ và giả thuyết tại thời điểm viết; không dùng làm dashboard tiến độ.

## Quy tắc cập nhật

1. Khi pipeline tạo phiên bản mới, sửa `CURRENT_STATUS.md` từ manifest/report trước khi sửa số liệu ở README.
2. Trong tài liệu kiến trúc, ưu tiên mô tả hợp đồng, grain và lệnh; ví dụ số liệu phải ghi rõ phiên bản.
3. Báo cáo thử nghiệm cần dẫn artifact và trạng thái `CODED`/`REPLAYED`/`FROZEN`/`VALIDATED` theo [quy ước](CURRENT_STATUS.md#1-cách-hiểu-trạng-thái).
4. Không tạo thêm bản kế hoạch tiến độ theo ngày nếu nội dung thuộc trang trạng thái hiện tại.
