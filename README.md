# Dự đoán giá căn hộ Việt Nam

Repo xây dựng bộ dữ liệu căn hộ từ tin rao Batdongsan, nối hồ sơ dự án và đặc trưng vị trí, sau đó kiểm tra chất lượng và thử nghiệm mô hình dự đoán giá. Phần crawl đang tạm dừng để chuẩn hóa dữ liệu đã lưu. Đọc [trạng thái hiện tại](docs/CURRENT_STATUS.md) trước khi dùng số liệu hoặc chạy tiếp pipeline.

## Dữ liệu hiện có

Bản đóng băng `batdongsan-national-avm-v1.6-b47ddfba278e` gồm **10.507 tin riêng**, tạo thành **10.558 dòng căn hộ/ứng viên căn hộ**: 4.345 sạch, 1.307 dùng có điều kiện, 4.906 cách ly. Trong đó 10.091 dòng nối được metadata dự án; 7.925/7.925 dòng có tọa độ hợp lệ đã được bổ sung GEO từ OSM `vietnam-260916`. Parser dự án `v0.3.3` đã chạy trên 1.094 HTML; còn 69 mã dự án trong tập ứng viên chưa có hồ sơ. Những con số này chỉ áp dụng cho đúng bản đóng băng trên, không cộng thêm các lượt crawl chưa có manifest hợp nhất.

Kết quả mô hình hiện là **thử nghiệm chẩn đoán**, chưa phải kết quả đánh giá cuối. Cổng đánh giá theo thời gian còn bị chặn bởi 528 dòng thiếu bằng chứng thời điểm crawl trực tiếp; danh tính căn hộ và xung đột vị trí cũng cần review. Mẫu số, artifact, mức hoàn thành và thứ tự xử lý nằm trong [trạng thái hiện tại](docs/CURRENT_STATUS.md).

## Cấu trúc repo

| Đường dẫn | Vai trò |
| --- | --- |
| `src/avm/acquisition/` | Thu thập và checkpoint nguồn |
| `src/avm/parsing/` | Parse HTML tin rao và dự án |
| `src/avm/quality/` | Kiểm tra, phân loại và review dữ liệu |
| `src/avm/geo/` | Bổ sung đặc trưng vị trí |
| `src/avm/modeling/` | EDA, chia tập và mô hình |
| `scripts/` | Lệnh chạy từng bước |
| `data/` | Snapshot, dữ liệu xử lý và báo cáo chất lượng |
| `reports/` | Kết quả EDA và thử nghiệm mô hình |
| `docs/` | [Mục lục tài liệu](docs/README.md) |
| `tests/` | Kiểm thử code |

## Bắt đầu

Yêu cầu Python và dependency khai báo trong [`pyproject.toml`](pyproject.toml). Sau khi cài môi trường phù hợp, kiểm tra code:

```powershell
python -m pytest -q
ruff check src scripts tests
```

Không chạy crawl hoặc dựng lại artifact chỉ để đọc repo. Quy trình tái lập bản đóng băng, thứ tự chạy và điều kiện qua cổng được ghi trong [trạng thái hiện tại](docs/CURRENT_STATUS.md#8-lệnh-tái-lập-bản-đóng-băng-này). Nếu cần hiểu ranh giới dữ liệu và định danh, đọc [kiến trúc repo](docs/architecture/repo_architecture.md); nếu làm việc với HTML dự án, đọc [hợp đồng ingestion dự án](docs/architecture/batdongsan_project_ingestion.md).

## Quy ước số liệu

- **Tin riêng** là mã tin duy nhất; **dòng căn hộ** là đơn vị sau bước tách/chuẩn hóa và có thể nhiều hơn số tin.
- **Sạch**, **dùng có điều kiện**, **cách ly** là phân loại chất lượng; không suy ra tất cả dòng sạch đã đủ đặc trưng để huấn luyện.
- **Đã viết code**, **đã replay**, **đã đóng băng** và **đã kiểm định** là bốn mức khác nhau. Chỉ báo cáo số liệu khi dẫn được manifest/report đúng phiên bản.
- OSM `vietnam-260916` mô tả bản đồ tại thời điểm snapshot, không phải vị trí công trình trong lịch sử.

## Tài liệu

[docs/README.md](docs/README.md) là mục lục theo ba nhóm: trạng thái và vận hành, hợp đồng kiến trúc, nghiên cứu nguồn. Tài liệu nghiên cứu theo ngày là bằng chứng lịch sử; số liệu hiện hành lấy từ [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md) và artifact được dẫn trong đó.
