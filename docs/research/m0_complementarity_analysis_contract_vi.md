# Hợp đồng phân tích complementarity M0

## Trạng thái

Đây là hợp đồng phân tích hậu OOF, chưa phải kết quả hay quyết định treatment.
Không tạo blend/gate và không cấp quyền fit. M0 chỉ được fit sau paired comparable
decision, reviewer gate và root authorization riêng bind đúng artifact.

## Tập so sánh

- Chỉ dùng OOF DEV của cohort hiện hành `data_v2_quality_flag_exclusion_v1`.
- Khóa chính là `observation_id`; yêu cầu đúng 8.035 ID duy nhất và cùng
  `fold_id` giữa T00, comparable treatment đã được chọn, và M0.
- Không thêm, bỏ, hoặc đổi fold/ID để tăng độ phủ. Nếu một nhánh thiếu hoặc trùng
  ID, dừng paired report và ghi rõ mismatch.
- Không mở validation/test, không dùng label/text heldout, không tạo holdout mới.
- Population group chỉ lấy từ manifest cohort đã pin; giữ riêng `new_clean`,
  `new_proxy`, `old_overlap` khi báo phân tầng.

## Sai số và complementarity

Với cùng `asking_price_vnd`, định nghĩa residual là `prediction - target` và APE
là `abs(prediction - target) / target`. Báo theo cặp T00/MR/M0:

- tương quan Pearson của signed residual;
- tương quan Pearson của absolute error;
- tổng thể và từng population group: MAPE, MDAPE, P90/P95 APE, signed percentage
  bias, cùng số dòng có APE nhỏ hơn/tie/lớn hơn giữa hai treatment;
- lượng OOF identity, fold và prediction coverage cho từng nhánh.

Tương quan và win counts là mô tả complementarity, không phải ngưỡng tự động để
promote treatment. Không diễn giải tương quan thành nguyên nhân.

## Paired uncertainty

Dùng paired cluster bootstrap theo `property_cluster_id`, giữ toàn bộ các dòng
cùng cluster trong mỗi lần lấy mẫu và dùng cùng mẫu cho mọi mô hình. Khóa
`n_resamples=2000`, `seed=42`. Báo chênh lệch theo hướng `candidate - T00` cho
MAPE, MDAPE, P95 APE và signed percentage bias, cùng percentile 95% interval.
Đơn vị bootstrap là cluster; không lấy mẫu độc lập từng listing.

Nếu thiếu cluster ID, phép tính không hữu hạn, hoặc hai nhánh không có đúng cùng
ID/fold thì báo `INCONCLUSIVE`, không tự chuyển sang bootstrap theo dòng.

## Ranh giới diễn giải

Không đặt business margin hay ngưỡng chọn bằng cách nhìn kết quả. Không thử thêm
weights/meta-model/blend/gate, không tối ưu theo subgroup, và không dùng SHAP để
promote. Kết luận treatment chỉ `PROMISING`, `NEUTRAL`, `REGRESSIVE` hoặc
`INCONCLUSIVE` theo paired intervals, tail/subgroup, coverage và độ phức tạp;
quyết định cuối thuộc root sau independent review.
