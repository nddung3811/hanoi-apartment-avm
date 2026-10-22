# M0 v1: hợp đồng đầu vào không dùng reference

## Mục đích và trạng thái

M0 là một biến thể ablation covariate-only được chuẩn bị từ ma trận raw T00 đã lưu.
Tài liệu này chốt phép chiếu đầu vào và kiểm tra tính bất biến trước khi có bất kỳ
quyết định fit nào. Đây chưa phải protocol fit, kết quả mô hình hay lựa chọn MR.

## Phép chiếu đặc trưng

M0 lấy đúng 30 cột từ ma trận raw T00 gồm 34 cột, theo tên và thứ tự gốc, sau khi
bỏ đúng bốn trường:

- `reference_ppsqm_log`
- `reference_support_clusters_log1p`
- `reference_fallback_level`
- `area_times_reference_price_log`

`project_cluster_count_log1p`, `project_id`, GEO, diện tích, phòng ngủ/phòng tắm,
city/district và các covariate khác vẫn giữ nguyên. Phần chuẩn bị không tái tạo
reference, không đọc nhãn, và không thay đổi tập ID hay fold.

## Tiền xử lý

M0 dùng cùng builder tiền xử lý lịch sử trên hợp đồng 30 cột: median imputation và
scaling cho cột số; missing indicator cho từng cột số; giữ `district_missing` riêng;
constant `UNKNOWN` imputation và one-hot encoding cho cột phân loại. Các chỉ số
cột được tính lại từ hợp đồng M0: 19 cột số, `district_missing` tại index 19, và
10 cột phân loại tại index 20–29.

## Kiểm tra bất biến

Unit test dùng fixture tổng hợp để thay toàn bộ bốn cột bị loại bằng chuỗi và số
cực trị. Sau phép chiếu, ma trận M0 phải giữ nguyên, và phép transform inference
phải giữ nguyên. Test fixture được phép fit transformer tổng hợp để kiểm tra layout;
nó không fit trên dữ liệu DEV.

## Ranh giới hiện tại

Chưa tạo protocol hoặc preflight M0, chưa đọc/fit preprocessor trên ma trận DEV M0,
chưa fit estimator, chưa tính dự đoán hay metric, và chưa chọn treatment cho MR.
Việc tiếp tục chỉ được thực hiện khi trình tự so sánh comparable cho phép và có
protocol/gate riêng bind đúng cohort, fold, ma trận, source snapshot và runtime.
