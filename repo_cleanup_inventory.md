# Dọn repository và bản bàn giao

Ngày: 22/10/2026. Thực hiện theo yêu cầu xóa bản cũ, giữ tài liệu cần thiết rồi commit/push.

Đây là inventory lịch sử của lần bàn giao private. Khi xuất bản public, gói Overleaf chứa bảng từng dòng được giữ riêng và loại khỏi lịch sử Git public; xem [phạm vi xuất bản](docs/PUBLICATION.md). Các hash bên dưới tiếp tục mô tả bản bàn giao private, không khẳng định mọi artifact đều được phân phối công khai.

## Bản được giữ

| Bản giao | SHA-256 |
|---|---|
| `output/slides/NguyenDuyDung_AVM_mentor_review_v13.pptx` | `f9fec0ba9dac9d3e82e34ceb0ddff099e9eb7a97dc4414b4339ba523a97d0c96` |
| `output/slides/NguyenDuyDung_AVM_kich_ban_thuyet_trinh_v13.md` | `b947dc89f8782d1154589acd163dbbcde7fd7bce9c4a7ce6974452d1955d0548` |
| `output/AVM_bao_cao_ca_nhan_final_v5_layout_fix_Overleaf.zip` | `a2a51c9ba3f4bf0b667fd968fe101fa4aba99d0e49da6570e4f29d621a09def5` |

Slide v13 được giữ nguyên byte, bao gồm các chỉnh sửa trực tiếp của người dùng. Nguồn LaTeX giữ đủ 61 tệp phụ thuộc, gồm chương, phụ lục, bảng, hình và thư mục tài liệu tham khảo cần biên dịch.

Code, cấu hình, kiểm thử và bảng tham chiếu được giữ. Script lịch sử còn cần để hiểu hoặc tái lập nghiên cứu không bị xóa chỉ vì có số phiên bản trong tên.

## Đã dọn

- Các phiên bản slide/PDF cũ, bản xem trước, gói slide và bản dựng thử.
- Các gói nộp bài trùng tại thư mục gốc, `AVM_submission_final/`, `Nguyen_Duy_Dung_Submission/`, `Nguyen_Duy_Dung_Submission_Light/`, `mentor_submission/`.
- `tmp/`, `temp/`, `candidate_attempt_003/` và các thư mục biểu đồ/dựng tạm đã xác định.
- Hình/bảng LaTeX không còn được nguồn báo cáo sử dụng; ghi chú review và tài liệu điều phối đã hết vai trò.
- README, mục lục, trạng thái và kế hoạch được rút gọn. Các kế hoạch cũ có bằng chứng riêng được chuyển khỏi tài liệu hiện hành, lưu tại máy trong `reports/repository_cleanup_20261022/historical_docs/`.

Khoảng **8,16 GB**, hơn **28.900 tệp** đã được xóa. Danh sách từng đường dẫn và kiểm tra nằm trong `reports/repository_cleanup_20261022/cleanup_plan.json` và `verification.json` tại máy.

## Phần không xóa được

Windows từ chối quyền truy cập thư mục `output/slides/avm_slide_v3_report_v2_20261014/`. Một số tệp khóa PowerPoint tên `~$...` và cache `.pytest_cache/`, `.ruff_cache/` còn tại máy. Các mục này được Git bỏ qua; không sửa quyền truy cập để xóa cưỡng bức.

## Phạm vi Git

Chỉ đưa code, cấu hình, kiểm thử, tài liệu, nguồn báo cáo và ba bản giao nêu trên lên Git. `data/`, `reports/`, dữ liệu từng dòng trong `report/data/`, SHAP matrix, mô hình, cache và file tạm không được đưa lên Git. Dữ liệu/mô hình gốc tại máy được giữ nguyên.

## Kiểm tra

- Ba hash bản giữ lại khớp trước/sau dọn.
- PPTX đọc được như ZIP, XML hợp lệ; đủ 33 slide và 33 phần ghi chú. Đây là kiểm tra cấu trúc, không phải render lại PowerPoint.
- Gói Overleaf qua kiểm tra ZIP/CRC; đủ tệp phụ thuộc của nguồn LaTeX hiện hành.
- Kiểm tra liên kết tài liệu, danh sách tệp chuẩn bị commit, kích thước và chữ ký secret phổ biến. Không đọc `.env` hoặc nội dung credential.
- Chạy `git diff --check`; không chạy lại huấn luyện, kiểm thử mô hình hoặc biên dịch PDF trong đợt này.

Không đồng nhất kết quả slide đơn giá ExtraTrees/U1 với kết quả báo cáo tổng giá ExtraTrees-34. Mỗi nhánh vẫn dẫn về bộ bằng chứng gốc riêng.

## Trạng thái Git

`git add` bị chặn: `fatal: Unable to create 'D:/Vin/hanoi-apartment-avm/.git/index.lock': Permission denied`. Chưa staging, chưa tạo commit và chưa push trong đợt này. Cần thực hiện các lệnh Git từ terminal có quyền ghi repository; không thay đổi quyền `.git` để vượt giới hạn môi trường.
