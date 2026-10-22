# Kế hoạch hiện hành

Cập nhật: 22/10/2026.

Nghiên cứu và slide hiện hành được dẫn ở [CURRENT_STATUS](CURRENT_STATUS.md). Không có lệnh chạy thêm mô hình, đổi dữ liệu hoặc mở lại QA.

## Đợt dọn và bàn giao

1. Giữ slide v13, kịch bản v13, gói Overleaf và các tệp LaTeX đang được sử dụng.
2. Xóa phiên bản slide cũ, bản xuất trùng, thư mục dựng tạm và tài liệu điều phối đã hết vai trò.
3. Giữ code, cấu hình, kiểm thử và bằng chứng kết quả; dữ liệu thô/mô hình không đưa lên Git.
4. Kiểm tra hash bản giữ lại, cấu trúc PPTX/ZIP, phụ thuộc LaTeX, liên kết tài liệu, `git diff --check` và danh sách file chuẩn bị commit.
5. Commit và push nhánh hiện tại theo yêu cầu người dùng. Ghi rõ nếu quyền truy cập hoặc kết nối ngăn hoàn tất.

Tiêu chí hoàn thành: bản bàn giao không đổi nội dung, không mất phụ thuộc báo cáo, không có secret/dữ liệu thô trong phần commit và xác nhận được kết quả push. Chi tiết thao tác ở [inventory](../repo_cleanup_inventory.md).

Kế hoạch điều phối cũ được giữ riêng trong `reports/repository_cleanup_20261022/historical_docs/docs/PLAN.md`.

## Kết quả đợt dọn

Đã dọn khoảng 8,16 GB; hash bản giao không đổi, 152 hash của gói kết quả khớp, đủ phụ thuộc LaTeX và kiểm tra liên kết/diff đạt. Chưa biên dịch PDF hoặc chạy lại kiểm thử mô hình.

**Commit/push chưa thực hiện được:** `git add` không tạo được `.git/index.lock` vì `Permission denied` trong môi trường hiện tại. Chưa tạo commit mới; cần chạy Git từ terminal có quyền ghi repository. Không sửa ACL hoặc thay đổi quyền của `.git`.
