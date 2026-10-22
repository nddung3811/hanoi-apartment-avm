# Phát hiện từ audit pipeline và EDA

## Pipeline đã kiểm chứng

- Bộ 34 có 22 biến số, 1 báo thiếu district, 11 biến phân loại. Bộ 52 thêm 17 số +1 phạm vi.
- Median imputation, keep_empty_features=True; StandardScaler; indicator cho mọi biến số; one-hot ignore unseen.
- Bảy thuộc tính bị khóa thiếu trước model. UNKNOWN toàn cột không chứng minh nguồn thiếu toàn bộ.
- Dự án <5 cluster fit được gộp RARE_PROJECT ở biến phân loại. ReferenceIndex không áp ngưỡng 5 để nhận project reference.
- V6 có chi phí phạm vi mềm 0/0,5/1; không ép same-project top5. Giá dùng weighted median và shrinkage N_eff/(N_eff+2).
- GEO nằm trước CV và độc lập giá; tham chiếu/profile được tạo trước numeric/categorical preprocessing.
- Ma trận cuối 7972 khác ma trận triển khai 7023 trong hợp đồng lịch sử: full-fit ExtraTrees642, XGBoost679 encoded columns.

## EDA

- 1087 dự án, 321 có một bản ghi, 312 có2–4. Mức hỗ trợ phải ghi rõ theo bản ghi hay cluster.
- 7723 cluster, 7616 singleton; 58 cluster nhiều listing. Không coi nhiều unit/listing tự chứng minh repost.
- Spearman diện tích–log giá0,741; diện tích–ppsqm0,336. Cần phân biệt giá tổng và đơn giá.
- Hà Nội median81,94; TP.HCM75; Đà Nẵng67,17; Bình Dương42,68 triệu/m² trong các nhóm trình bày.
- Reference ngoài fold MAPE11,347%; project9,079%, district34,430%, city54,274%. Không phải model MAPE.
- Support≥30 không tự đảm bảo ít sai số; các cấp dự phòng có khác biệt thành phần.
- 7939/7972 query chọn đủ5 căn; effective N median4,998. Chọn đủ5 chưa chứng minh tương đồng cao.

## Giới hạn bằng chứng

Producer-level trace của lỗi trích giá lịch sử chưa có; không quy helper hiện tại thành nguyên nhân đã chứng minh. Chưa reparse toàn bộ raw hoặc replay GEO ở lượt này. Không suy trạng thái not-applicable khi nguồn/contract không mã hóa nó. Missing nguồn chỉ đối chiếu7023 rows, missing logical đủ7972. Test descriptive chỉ sau freeze; không dùng để chọn lại model.
