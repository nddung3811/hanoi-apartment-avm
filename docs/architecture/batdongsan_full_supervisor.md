# Full-collection supervisor

The nationwide worker is still the source of truth for acquisition and its
checkpoint. The supervisor only starts one worker at a time, watches checkpoint
writes, and rotates the browser after one accepted category page. It does not
change fetch settings, parser semantics, or access decisions.

Offline state check:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments/scraping/supervise_batdongsan_full_collection.py --dry-run
```

Start/resume only when the access gate remains valid and at least one partition
is `PENDING`, `RUNNING`, or `SAFE_STOPPED`:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments/scraping/supervise_batdongsan_full_collection.py
```

The controller writes `data/quality/batdongsan_full_supervisor.json` and
per-worker logs under `data/quality/batdongsan_full_worker_logs/`. It owns a
separate lock and refuses to start when the existing worker lock has a live
owner. The worker keeps its existing lock and immutable raw snapshots.

Default limits: one category page per browser session, 300 seconds without a
checkpoint write before a worker-tree stop, 60 seconds for a terminal-phase
shutdown, and at most two recovery restarts. Normal batch turnover is not a
recovery. A second worker is never started until the previous worker and its
browser descendants have exited. Existing duplicate counts are retained; any
change to that history stops the supervisor.

`BLOCKED_PENDING_RETRY` and `FAILED` partitions are not requeued automatically.
If no runnable partitions remain, the supervisor exits with
`paused_no_runnable_partitions` and makes no network requests. An operator must
inspect access evidence before explicitly requeuing a blocked partition.
The final raw/listing/observation/report artifacts are materialized only when
every partition is exhausted. The checkpoint remains authoritative during
batch turnover and a partial run with blocked partitions; derived artifacts
may be older until an explicit offline materialization or final completion.

## Tối ưu ghi checkpoint (29/09/2026)

Worker listing vẫn ghi toàn bộ checkpoint theo cách nguyên tử sau mỗi lần thử
tải tin, nên khi tiến trình dừng đột ngột sẽ không âm thầm bỏ qua ID đã xử lý.
JSON của checkpoint được ghi gọn hơn. Kết quả lọc thông tin liên hệ khỏi URL
được tái sử dụng trong cùng worker; mỗi lần ghi vẫn kiểm tra metadata. Khi DOM
đang chuyển trang, crawler đọc lại trên cùng tab tối đa hai lần, không gửi thêm
request danh mục. Bộ kiểm tra trang hợp lệ vẫn quyết định có dùng DOM đó hay
không.

Đo offline trên checkpoint 10.700 ID: thời gian lọc metadata lặp giảm từ
khoảng 3,6 giây xuống 0,37 giây; kích thước JSON giảm từ 46,7 MB xuống
39,3 MB. Đây là số đo xử lý local, chưa phải tốc độ tải trang thực tế hoặc
bằng chứng đã thu thêm listing.

Listing URLs are normalized before navigation or persistence: contact-like
phone/email values are removed from the path, and query/fragment data is
discarded while the `-pr<ID>` listing identifier is retained. Existing URL and
diagnostic fields are scrubbed whenever the checkpoint is next written. The
primary HTML snapshot removes contact elements and redacts contact text; worker
logs are scrubbed after each worker exits. These safeguards do not change
listing IDs, parsed feature values, or the category crawl cursor.

## Bổ sung đường dẫn TP.HCM (24/09/2026)

Kế hoạch cũ chỉ có URL toàn thành phố. Planner hiện bổ sung 24 URL danh mục
quận/huyện/TP Thủ Đức cũ của TP.HCM, có trang nguồn xác nhận (ví dụ
[Quận 2](https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-2),
[Quận 7](https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-7),
[Quận 9](https://batdongsan.com.vn/ban-can-ho-chung-cu-quan-9)). Đây là nhánh
tìm tin, **không phải** kết luận đơn vị hành chính hiện hành. Mọi nhánh mới có
`market = "Ho Chi Minh City"`; ID tin đã tải được loại trùng toàn cục.

Code không sửa checkpoint hiện có khi import hoặc chạy `--dry-run`. Khi worker
được chạy sau này, nó mới thêm các nhánh chưa có dưới trạng thái `PENDING`; 40
partition cũ, raw snapshot và ID đã attempt được giữ nguyên. Kiểm tra trước:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments/scraping/supervise_batdongsan_full_collection.py --dry-run
```

Trên checkpoint `full-20260920T164611Z` trước khi chạy lại, kết quả dự kiến là
`planned_new_partitions` gồm 24 nhánh và `network_requests = 0`. Nếu cổng truy
cập vẫn bị chặn, **không chạy live**. Khi đã có bằng chứng truy cập hợp lệ và
không có worker khác, thử đúng **một lần mở worker/một trang danh mục**:

```powershell
.\.venv\Scripts\python.exe -X utf8 experiments/scraping/supervise_batdongsan_full_collection.py --max-launches 1 --max-pages-per-worker 1
```

Giới hạn một trang áp dụng cả khi trang trả block/lỗi, nên lần thử không tự
chuyển qua đủ 24 URL. Đọc log và checkpoint trước khi quyết định chạy tiếp.
Trang hợp lệ nhưng hai trang liên tiếp lặp toàn ID trong cùng URL nay dừng ở
`PAGINATION_STALLED`, không còn bị gọi là `EXHAUSTED`. Nó cần người xem lại
phân trang/độ phủ; không tự requeue. Trạng thái `EXHAUSTED` đã ghi trước khi
sửa (ví dụ `market_hcm`) vẫn là dữ liệu lịch sử của run cũ, **không chứng minh
đã thu đủ TP.HCM**. Không cộng số lượng trang nguồn hiển thị hoặc số nhánh quận
để suy ra số tin duy nhất; một tin có thể hiện ở nhiều nhánh.
