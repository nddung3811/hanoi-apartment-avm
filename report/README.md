# Nguồn báo cáo LaTeX

Báo cáo cá nhân của Nguyễn Duy Dũng. `main.tex`, `chapters/`, `appendices/`, `tables/` và `figures/` chứa nguồn hiện hành. Chỉ giữ hình và bảng đang được LaTeX sử dụng; các inventory CSV mô tả tiền xử lý và đặc trưng vẫn đi kèm.

## Biên dịch

Trên Overleaf: mở `main.tex`, chọn **XeLaTeX**, chạy **Recompile from scratch**. Trên Windows có LaTeX, chạy `./build_report.ps1`. Không cần Biber.

Gói Overleaf đầy đủ được giữ trong lưu trữ private vì có các bảng nghiên cứu từng dòng. Gói đó không nằm trong lịch sử Git public. Checkout này giữ nguồn LaTeX, hình và bảng đã chọn; xem [phạm vi xuất bản](../docs/PUBLICATION.md). Chưa biên dịch lại PDF trong đợt rà soát xuất bản này.

## Phạm vi kết quả

Báo cáo này trình bày nhánh tổng giá, với ExtraTrees-34 và kết quả test MAPE 9,1320%. Slide hiện hành dùng nhánh nghiên cứu đơn giá ExtraTrees/U1, test MAPE 8,7427%. Đây là hai nghiên cứu khác nhau; không đổi số riêng lẻ để ghép hai nhánh.

Dữ liệu chi tiết và SHAP matrix trong `report/data/` được giữ tại máy, không đưa lên Git. Nguồn LaTeX không cần các matrix này để biên dịch. Chưa biên dịch lại PDF trong đợt dọn repository; chỉ kiểm tra đầy đủ các phụ thuộc nguồn.
