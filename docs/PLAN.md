# Trạng thái bảo trì và bàn giao

Cập nhật: 30/11/2026.

Vòng nghiên cứu AVM đã kết thúc theo yêu cầu của chủ repo. Không còn task tuning, làm sạch dữ liệu hoặc train thêm trên bộ dữ liệu thật đang được giao. Các runner và báo cáo được giữ để đối chiếu và tái lập khi có yêu cầu mới.

## Phạm vi đã chốt

- README giới thiệu pipeline, tách rõ kết quả split cố định và nghiên cứu lịch sử.
- Kết quả hiện hành ở [CURRENT_STATUS](CURRENT_STATUS.md); từng ablation và audit ở [mục lục nghiên cứu](research/README.md).
- Code, feature contract, kiểm thử và bản bàn giao hiện hành được giữ nguyên phạm vi. Dữ liệu nguồn, dự báo từng dòng và model binary vẫn ở máy.
- Quick start dùng dữ liệu mô phỏng; không yêu cầu crawl, API key hoặc mở lại benchmark.

## Khi bảo trì tiếp

Đọc hướng dẫn áp dụng và contract liên quan, giữ provenance/manifest của artifact gốc, chạy kiểm tra phù hợp với thay đổi. Mọi nghiên cứu mới phải nêu riêng phạm vi dữ liệu, cách chọn cấu hình và việc đã sử dụng holdout. Không coi kế hoạch hoặc metric lịch sử là kết quả mới.

Đợt dọn 22/10 được lưu trong [inventory](../repo_cleanup_inventory.md); tài liệu điều phối cũ ở `reports/repository_cleanup_20261022/historical_docs/`.
