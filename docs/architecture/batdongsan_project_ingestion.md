# Batdongsan project ingestion

> **Hợp đồng kỹ thuật.** Tiến độ collection/replay mới nhất nằm tại
> [CURRENT_STATUS.md](../CURRENT_STATUS.md); các mốc số liệu theo ngày bên dưới
> được giữ làm lịch sử.

**Cập nhật hợp đồng:** 02/10/2026. Review parser/replay ở [báo cáo parser](../research/batdongsan_project_parser_review.md); thứ tự triển khai ở [PLAN.md](../PLAN.md). Các chẩn đoán có ngày ở cuối tài liệu là bằng chứng cũ, không phải trạng thái collection hiện hành.

Tài liệu này định nghĩa một luồng riêng để xây **project registry** từ dữ liệu
project của Batdongsan và từ project evidence đã có trong listing/detail
snapshot. Luồng này phục vụ canonicalization, project metadata và enrichment;
nó không thay đổi listing crawler, listing/observation layer hay GEO v4.

## Trạng thái access hiện tại

Access review trong
[`docs/research/source_access_batdongsan.md`](../research/source_access_batdongsan.md)
đang ở trạng thái **GO_WITH_CONSTRAINTS**. Chủ website đã cho phép thu thập
thông tin bất động sản công khai cho mục đích nghiên cứu phi thương mại và
phát triển machine-learning, bao gồm cả project page. Quyền này chỉ áp dụng
trong scope đã ghi ở source-access review và không miễn các giới hạn về tốc độ,
concurrency, retry, dữ liệu nhạy cảm hay xử lý access-control.

Các review **NO-GO** trước đây được giữ lại như bằng chứng lịch sử: khi đó đã
gặp HTTP 403/challenge nhưng chưa có authorization được ghi nhận. Kết luận
lịch sử không còn là quyết định hiện tại, nhưng các tín hiệu 403/challenge vẫn
phải được dùng để pacing, health classification và safe-stop.

Trạng thái `GO_WITH_CONSTRAINTS` cho phép thiết kế/vận hành một project stream
riêng có giới hạn; nó không có nghĩa repo đã crawl đủ danh sách project và
không tự khởi động live crawl trong tài liệu này. Phần live acquisition bên
dưới chỉ mô tả contract vận hành, chưa phải bằng chứng đã thu thập hay validate
toàn quốc.

Phần có thể làm ngay là xử lý offline các HTML/JSON đã lưu và manifest của
chúng. Nếu snapshot listing/detail có chứa project link, project ID hoặc vùng
metadata project, các evidence đó được đưa vào registry với provenance tương
ứng. Nếu chưa có project page snapshot thì project registry chỉ là registry
ứng viên, không tự bịa phần còn thiếu. Khi cần lấy project page chưa có
snapshot, việc đó phải đi qua project stream live được ủy quyền và các guardrail
ở dưới, không được ngầm coi là một phần của offline replay.

## Ranh giới với listing crawler

Project ingestion là một stream dữ liệu độc lập:

```text
stored HTML/JSON + acquisition manifest
        -> project evidence observations
        -> source project registry
        -> canonical project registry
        -> listing-project match
        -> project/GEO enrichment input
```

Listing crawler tiếp tục sở hữu discovery, raw snapshot, parser listing,
checkpoint và observation history. Project stream chỉ đọc artifact đã lưu hoặc
được cấp quyền riêng; nó không sửa checkpoint, không sửa raw payload, không
khởi động/dừng crawler và không ghi ngược vào listing observation layer.

Một project page có thể được quan sát nhiều lần. Do đó cần tách:

- **Project evidence observation:** một lần thấy một trường trên một snapshot,
  giữ nguyên giá trị raw và thời điểm quan sát.
- **Source project record:** gom các observation cùng một project ID của nguồn,
  nhưng vẫn giữ lịch sử và các giá trị xung đột.
- **Canonical project record:** thực thể nội bộ sau khi canonicalization; chỉ
  dùng các giá trị có evidence và confidence phù hợp.

## Hai lớp định danh

### `source_project_id`

`source_project_id` là khóa do Batdongsan công bố hoặc suy ra trực tiếp từ URL
project đã lưu. Phải giữ nguyên token raw và URL đầy đủ; không coi một pattern
URL là bằng chứng rằng hai source ID khác nhau là cùng một dự án. Các dạng ID
khác nhau (ví dụ `pj...` hoặc `prj...` nếu thực tế xuất hiện) không được tự
đổi tên để làm mất provenance.

Khóa này chỉ có ý nghĩa trong cặp `source + source_project_id`. Nó không phải
`property_cluster_id` và không đại diện cho một căn hộ.

### `project_id`

`project_id` là khóa nội bộ ổn định cho một project canonical. Nó được tạo sau
khi xem xét tên, địa chỉ, tọa độ, source ID, alias và evidence liên quan. Một
source project ID chỉ được map vào một `project_id` khi có quy tắc/evidence đủ
mạnh; mapping phải versioned và có confidence.

Không gộp tự động chỉ vì tên gần giống. Hai project cùng tên ở hai địa phương,
hai phase/tòa có pháp nhân hoặc địa chỉ khác nhau, và project có tên thương mại
trùng nhau phải bắt đầu ở các entity khác nhau hoặc trạng thái `unresolved`.

## Schema evidence và registry

Tên field dưới đây là contract logic; định dạng vật lý (JSON, Parquet hoặc
DuckDB) có thể được chọn ở implementation stage. Mỗi field chuẩn hóa phải có
evidence đi kèm, không chỉ một giá trị cuối cùng.

### Project evidence observation

Tối thiểu gồm:

| Nhóm | Trường | Ý nghĩa |
| --- | --- | --- |
| Identity | `source`, `source_project_id`, `project_url_raw`, `project_name_raw` | Giá trị nguyên bản từ nguồn |
| Acquisition | `snapshot_id`, `body_storage_path`/`body_hash`, `observed_at`, `retrieved_at`, `final_url`, `http_status` | Có thể replay và truy ngược về payload |
| Parser | `parser_name`, `parser_version`, `extraction_status` | Biết parser nào tạo evidence |
| Location | `address_raw`, `province_raw`, `city_raw`, `district_raw`, `ward_raw`, `latitude_raw`, `longitude_raw` | Không tự sửa mất raw value |
| Project facts | `developer_legal_raw`, `developer_brand_raw`, `handover_year_raw`, `number_towers_raw`, `number_floors_raw`, `number_units_raw`, `land_area_raw`, `amenities_raw` | Candidate facts và text gốc |
| Evidence | `field_evidence`, `evidence_selector`, `evidence_excerpt_hash` | Vị trí/đoạn bằng chứng trong snapshot; không cần sao chép dài nội dung page |

`field_evidence` nên là map theo field, ví dụ mỗi entry có `raw_value`,
`normalized_value`, `status`, `confidence` và tham chiếu vị trí trong snapshot.
Không ghi đè observation cũ khi một page thay đổi.

### Canonical project registry

Một record canonical có thể gồm:

```text
project_id
project_name_normalized
project_aliases[]
source_ids[]                  # source + source_project_id
province / city / district / ward
address_normalized
latitude / longitude
developer_legal_name
developer_brand_name
developer_role
handover_date / handover_year
number_towers / number_floors / number_units
project_land_area_m2
segment
amenities_normalized[]
registry_status               # verified | candidate | conflicting | unresolved
confidence
registry_version
first_observed_at / last_observed_at
```

Các giá trị có thể thay đổi theo thời gian cần thêm `valid_from`, `valid_to`
hoặc một bảng fact history tương đương. Registry hiện tại không được trình bày
như sự thật lịch sử nếu chỉ có một trang hiện tại.

## Chủ đầu tư: pháp nhân và thương hiệu

Không gộp mọi cách gọi vào một cột `developer` duy nhất. Tối thiểu tách:

- `developer_legal_name`: tên pháp nhân/chủ đầu tư được ghi trong trường
  chính thức của trang;
- `developer_brand_name`: thương hiệu, tập đoàn, đơn vị phát triển hoặc tên
  marketing xuất hiện trong mô tả;
- `developer_role`: vai trò được nêu (chủ đầu tư, đơn vị phát triển, phân phối,
  quản lý vận hành, hoặc `unknown`);
- `developer_source_evidence` và `developer_confidence`.

Nếu trang ghi nhiều pháp nhân, giữ các candidate riêng và gắn `conflicting`
hoặc `multi_party`; không chọn một bên chỉ dựa vào tên thương hiệu. Alias của
doanh nghiệp được quản lý riêng với alias của project, vì một developer có thể
có nhiều project và một project có thể có nhiều vai trò/pháp nhân.

## Canonicalization và conflict handling

Quy trình đề xuất:

1. Lưu raw value và normalize nhẹ để tìm candidate: Unicode, khoảng trắng, viết
   hoa/thường, dấu câu và cách viết địa chỉ.
2. Ưu tiên source project ID/link rõ ràng, sau đó xét địa chỉ, tỉnh/quận/phường,
   tọa độ, tên project và các alias đã review.
3. Tạo match candidate với lý do/evidence, không merge ngay các match yếu.
4. Với match đủ mạnh, ghi mapping `source + source_project_id -> project_id`
   cùng `mapping_version`, `confidence`, `decision_reason`.
5. Với match mơ hồ, để `unresolved`/`candidate` và đưa vào review queue.

Các trạng thái field và entity:

- `verified`: có evidence đủ rõ và không có conflict chưa giải quyết;
- `candidate`: có một nguồn hợp lý nhưng support còn mỏng;
- `conflicting`: hai hoặc nhiều evidence không thống nhất;
- `unknown`: không có evidence usable;
- `unresolved`: chưa quyết định entity hoặc alias.

Missing/unknown được giữ là missing, không thay bằng giá trị trung bình, quận
centroid hay suy đoán từ tên. Conflict không bị che bằng `last write wins`.
Mọi quyết định merge/split phải replay được từ các observation và version của
registry.

## Match listing với project

Match từ listing sang project cần lưu một bảng riêng, chẳng hạn:

```text
source
source_listing_id
project_id
source_project_id
match_method              # explicit_link | explicit_id | reviewed_alias | candidate
match_confidence
match_reason
evidence_snapshot_id
registry_version
```

`explicit_link`/`explicit_id` từ detail snapshot có thể là match mạnh nhưng vẫn
phải giữ source evidence. Tên project nằm trong title/description chỉ tạo
candidate nếu không có link/ID. Không dùng project match để suy ra
`property_cluster_id`; hai listing cùng project vẫn có thể là hàng nghìn căn
khác nhau.

## Quy tắc leakage và thời gian

Giá hiện tại, khoảng giá rao hiện tại, `price_per_m2` hiện tại, số listing đang
bán, ranking/độ phổ biến hiện tại và mọi aggregate lấy từ trang project không
được đưa làm feature giá của listing. Các trường này có thể được giữ trong raw
evidence để audit nhưng bị loại khỏi modeling contract.

Với mọi prediction time `as_of`, chỉ dùng project fact có:

```text
available_at <= as_of
```

Nếu không chứng minh được thời điểm fact trở nên available, gắn
`availability_status = current_only` và loại khỏi backtest lịch sử (hoặc chỉ
dùng trong một scenario hiện tại được ghi rõ). `project_age_at_listing` phải
tính từ `listing_date` và handover date/year có evidence, không tính theo năm
hiện tại.

## Luồng offline có thể chạy song song

Khi listing crawler còn chạy, project stream có thể xử lý các payload đã lưu:

1. Đọc manifest và kiểm tra body hash/path, snapshot status và `observed_at`.
2. Replay parser trên các HTML snapshot có project section/link.
3. Xuất project evidence append-only và report field completeness theo source,
   tỉnh và parser version.
4. Cập nhật alias/match candidate và review queue; không sửa raw hay checkpoint.
5. Xuất registry version mới và match table version tương ứng.

Những bước này là offline và idempotent. Project page chưa từng được lưu không
được tải bổ sung bởi stream offline; nếu cần thu mới thì dùng project stream
live riêng theo access gate hiện tại, với snapshot/checkpoint và giới hạn vận
hành tương ứng.

### Offline discovery từ listing HTML

Repo hiện đã có bước discovery riêng
[`scripts/discover_batdongsan_projects_offline.py`](../../scripts/discover_batdongsan_projects_offline.py).
Bước này replay các file `*.html` đã lưu trong thư mục snapshot để tìm anchor
project hợp lệ, chỉ ghi nhận candidate và bằng chứng; nó **không** mở URL và
không thu metadata chi tiết của project. Cách chạy:

```text
python scripts/discover_batdongsan_projects_offline.py \
  --snapshot-dir data/raw/detail_html \
  --output data/processed/batdongsan_project_candidates.json \
  [--limit N]
```

`--limit N` chỉ giới hạn số file HTML đã sort được inspect, phù hợp cho smoke
run offline; không được diễn giải là full scan nếu không có báo cáo counts
tương ứng. Artifact có schema `batdongsan-project-candidates-offline-v1`,
`artifact_type = batdongsan_project_candidates` và bao gồm:

- `source_project_id`/`source_project_key` và URL canonical ưu tiên;
- `canonical_urls`, `url_aliases`, `anchor_texts`;
- `status = candidate`;
- `evidence` theo từng anchor, gồm `snapshot_path`, `snapshot_sha256`,
  `anchor_ordinal`, `href` và `anchor_text`;
- `counts`, `read_failures`, `snapshot_dir`, `limit` và `mode` để audit phạm vi.

Artifact này chỉ có source ID, alias/link và evidence/hash. Nó chưa có
developer, handover, số tòa/tầng, tiện ích, tọa độ hay metadata project khác;
chưa canonicalize thành `project_id` nội bộ và chưa match vào listing.

Bước discovery này khác với
[`scripts/replay_batdongsan_projects.py`](../../scripts/replay_batdongsan_projects.py):
discovery đọc project link nằm trong listing HTML đã lưu, còn replay cần một
manifest riêng của **project page snapshots** đã lưu (`directory`/`detail`) và
chạy parser project page trên các file đó. Discovery không thay thế việc phải
có project detail snapshot nếu muốn lấy metadata chi tiết.

### Runner replay hiện có

Repo hiện đã có runner offline
[`scripts/replay_batdongsan_projects.py`](../../scripts/replay_batdongsan_projects.py)
và module parser/replay tương ứng. Runner chỉ đọc manifest và HTML local; hàm
replay không mở network connection. Lệnh chạy là:

```text
python scripts/replay_batdongsan_projects.py \
  --manifest <path-to-project-manifest.json> \
  --snapshot-root <path-to-stored-html-root> \
  [--output <project-source-records.json>] \
  [--report <project-replay-report.json>]
```

`--manifest` và `--snapshot-root` là bắt buộc. Nếu không truyền output/report,
runner dùng lần lượt:

```text
data/processed/batdongsan_project_source_records.json
data/quality/batdongsan_project_replay_report.json
```

Manifest là một JSON object có `schema_version` bằng
`batdongsan-project-snapshot-manifest-v1` và `snapshots` là list. Mỗi phần tử
tối thiểu có:

```json
{
  "schema_version": "batdongsan-project-snapshot-manifest-v1",
  "snapshots": [
    {
      "kind": "directory",
      "source_url": "https://batdongsan.com.vn/du-an-bat-dong-san",
      "snapshot_path": "directory/page-001.html",
      "fetched_at_utc": "2026-09-22T10:00:00+00:00"
    }
  ]
}
```

`kind` là `directory` hoặc `detail`; `snapshot_path` phải là file `.html`
trong `snapshot-root` và được hiểu tương đối với thư mục đó; `fetched_at_utc`
phải có timezone. URL phải là HTTPS trên host Batdongsan và thuộc project
path. Detail URL phải chứa source project ID; runner kiểm tra ID trong URL khớp
ID parser trả về. Manifest được hash, từng snapshot được hash, và output giữ
provenance cùng parser version.

Runner xuất `directory_records`, `detail_records` và `snapshots` trong source
artifact; report ghi số lượng theo kind, distinct/duplicate detail project ID
và các giới hạn replay. Artifact này là **source records**, chưa phải
canonical `project_id`, chưa resolve alias/conflict, và chưa join vào listing
hay modeling dataset. Runner không phát hành current project price thành model
feature.

## Live acquisition theo access gate hiện tại (được phép có điều kiện; chạy thủ công)

Source-access review hiện đã ghi nhận explicit owner authorization cho scope
nghiên cứu. Vì vậy project page live acquisition là **được phép có điều kiện**,
nhưng phải chạy như một stream riêng, có request budget và safe-stop. Không suy
ra rằng đã crawl đủ vài nghìn project chỉ vì source có danh mục lớn. Runner hiện
có chỉ được kích hoạt thủ công; không có automatic startup và `--live` là cờ
opt-in bắt buộc cho network fetch. Việc có runner không đồng nghĩa live smoke
đã chạy thành công.

Các stage dự kiến là:

1. Discovery category/project index và pagination, lưu URL/ID raw.
2. Detail acquisition với snapshot bất biến, manifest, status và replay path.
3. Parser project metadata theo schema ở trên.
4. Quality/provenance audit và conflict queue.
5. Canonicalization rồi mới join vào listing/GEO.

### Guardrail bắt buộc cho live project stream

- Dùng concurrency thấp, delay bảo thủ và bounded retries; có thể auto-throttle
  khi latency/error rate tăng. Không lặp lại request cho project đã có snapshot
  thành công nếu không có lý do refresh rõ ràng.
- Lưu raw snapshot bất biến, manifest, hash, `observed_at`/`retrieved_at`,
  parser version và checkpoint để resume. Giữ diagnostic của các request lỗi.
- Tôn trọng robots/access policy khi quan sát được; không coi authorization là
  lý do bỏ qua tín hiệu kỹ thuật hoặc tạo tải bất hợp lý.
- Phân loại health dựa trên nội dung cuối cùng. Theo policy vận hành hiện tại,
  mọi HTTP 403 của project detail đều ghi `BLOCKED`, kể cả khi rendered DOM có
  vẻ giống project page; lịch sử attempt và diagnostic vẫn được giữ để audit.
- Khi gặp challenge/block hoặc lỗi hệ thống kéo dài: persist checkpoint, ghi
  bằng chứng, safe-stop partition bị ảnh hưởng và không retry vô hạn. Chỉ tiếp
  tục partition độc lập nếu vẫn an toàn.
- Không dùng uncontrolled CAPTCHA solving, không né authentication/paywall,
  không dùng proxy/cookie/session hay kỹ thuật vượt rào để làm mất ý nghĩa của
  access-control signal.

Các guardrail này bổ sung cho authorization; chúng không biến project stream
thành listing crawler và không cho phép sửa checkpoint/raw payload của listing.

### Runner bounded hiện có

Runner dùng candidate artifact tại
`data/processed/batdongsan_project_candidates.json`. Mặc định mỗi lần chỉ xem
hoặc thu tối đa **1** project (`--max-details 1`) và delay live mặc định là
**8 giây** (`--delay-seconds 8`). `--live` không được bật mặc định.

Các lệnh dưới giả định virtual environment đã được activate và repo đã được
install ở editable mode (`python -m pip install -e .`).

Dry-run là read-only, không mở browser và không tạo request mạng:

```text
python scripts/collect_batdongsan_projects.py \
  --candidates data/processed/batdongsan_project_candidates.json \
  --max-details 1 \
  --delay-seconds 8
```

Output dry-run gồm `candidate_count`, `successful_count`, `pending_count`,
`blocked_pending_review`, `next_project_ids` và `live_fetches=0`. Khi checkpoint
ghi nhận attempt cuối là `BLOCKED`, runner trả `blocked_pending_review=True`,
để `next_project_ids` rỗng và in `live_fetches=0 (blocked; access review
required)`. Có thể bỏ toàn bộ tham số vì các giá trị budget trên là default.

Với checkpoint chưa bị `BLOCKED`, bounded live run chỉ được gọi rõ ràng bằng
`--live`:

```text
python scripts/collect_batdongsan_projects.py \
  --candidates data/processed/batdongsan_project_candidates.json \
  --max-details 1 \
  --delay-seconds 8 \
  --live
```

Sau một `BLOCKED` attempt, checkpoint giữ trạng thái đó trong `attempts`; plain
`--live` sẽ từ chối trước khi mở session hoặc gửi request mới. Sau operational
access review, recheck chỉ được giới hạn ở một project duy nhất bằng `--live`
cùng `--recheck-blocked --max-details 1`. Bounded recheck ngày 2026-09-22 đã
được thực hiện đúng giới hạn này và vẫn gặp challenge; không được chạy lại
hoặc chuyển sang bulk collection nếu chưa có review vận hành mới.

Runner kiểm tra access gate hiện tại trước khi fetch, dùng session với
`real_chrome=True`, `solve_cloudflare=True` và không có uncontrolled
Cloudflare/CAPTCHA solver. Đây là cùng session posture với listing runner,
nhưng project stream vẫn giữ session, lock, checkpoint và raw boundary riêng.
Trước detail fetch, runner warm-up category bằng rendered DOM; nếu warm-up còn
visible challenge/access denial thì không gửi detail request. Mỗi run bị giới
hạn bởi `--max-details` (tối đa 20 theo code), delay không được nhỏ hơn 5 giây,
và mỗi lần điều hướng project có timeout 60 giây. `FETCH_ERROR` được ghi vào
checkpoint rồi hoãn để các project chưa thử tiếp tục trước; sau khi hết lượt
chính, runner thử lại mỗi ID lỗi tối đa một lần. ID vẫn lỗi được giữ pending
cho lần chạy sau, không retry lặp trong cùng lần chạy. Ba lỗi fetch liên tiếp,
classifier error, response không hợp lệ hoặc challenge mới sẽ safe-stop.
Khi chạy với `--skip-reviewed-blocked`, một URL trả `BLOCKED` được quarantine
khỏi pending queue và batch tiếp tục URL kế tiếp; không retry vô hạn URL đó.
Checkpoint được ghi trước khi dừng; manifest, replay output và collection
report vẫn được tái tạo từ các snapshot thành công.

Các output mặc định của live runner là:

| Artifact | Path |
| --- | --- |
| Raw immutable project HTML | `data/raw/project_html` |
| Collection checkpoint | `data/quality/batdongsan_project_collection_checkpoint.json` |
| Snapshot manifest | `data/quality/batdongsan_project_snapshot_manifest.json` |
| Parsed source records | `data/processed/batdongsan_project_source_records.json` |
| Replay report | `data/quality/batdongsan_project_replay_report.json` |
| Collection report | `data/quality/batdongsan_project_collection_report.json` |
| Bounded access diagnostics | `data/quality/batdongsan_project_access_diagnostics.json` |
| Warm-up diagnostics | `data/quality/batdongsan_project_warmup_diagnostics.json` |
| Access review report | `data/quality/batdongsan_project_access_review.json` |
| Single-instance lock | `data/metadata/batdongsan_project_collection.lock` |

Candidate artifact có thể được cập nhật khi discovery tìm thấy project mới.
Checkpoint ghi `candidate_sha256` hiện tại và lịch sử hash, nhưng danh sách đã
thành công được nhận diện theo `source_project_id`; do đó các ID đã có snapshot
thành công không bị tải lại chỉ vì candidate file đổi hash. Chỉ candidate mới
hoặc ID chưa thành công đi vào `pending`; các lần thử lỗi vẫn được giữ trong
`attempts` để audit. Candidate hash mới không tự xóa trạng thái `BLOCKED`; cần
operational access review trước khi xem xét recheck. Không sửa candidate artifact
trong lúc live run.

### Operational smoke note — 2026-09-22

Phạm vi smoke được giới hạn ở một project detail: `source_project_id = 6639`
(`pj6639`). Trong quá trình chuẩn bị có một lỗi cấu hình trước khi mở network
và một crash ở classifier; cả hai đã được sửa trước khi ghi nhận kết quả bounded
dưới đây.

Kết quả request cuối cùng:

- final HTTP status: `403`;
- final rendered content có visible challenge;
- runner classification: `BLOCKED`;
- `stop_reason=blocked`;
- `successful_total=0`;
- raw project snapshots: `0`;
- không gửi thêm project request nào sau khi bị block.

Đây là trạng thái kỹ thuật của lần smoke một project, không phải kết luận rằng
toàn bộ Batdongsan bị block và không phải thu hồi authorization. Access/compliance
gate vẫn là **GO_WITH_CONSTRAINTS** theo source-access review; kết quả trên chỉ
buộc project runner safe-stop/defer partition bị ảnh hưởng và giữ lại diagnostic.

Discovery offline tại thời điểm này đã replay **6.999 listing snapshots** và
tạo candidate cho **780 source project IDs**. Đây là số liệu point-in-time trong
khi listing crawler vẫn tiếp tục tiến triển; candidate artifact có thể tăng và
phải được xem lại bằng dry-run. Với checkpoint của smoke này, dry-run phải thể
hiện `blocked_pending_review=True` và `next_project_ids` rỗng; không có live
request tiếp theo nếu chưa có operational access review.

## Output và tiêu chí hoàn thành

Một phiên bản registry dùng được cần có:

- manifest đầu vào và hash/version của từng snapshot;
- project evidence raw/normalized, parser version và field-level provenance;
- mapping `source_project_id` với `project_id`, alias và confidence;
- tách developer legal/brand/role;
- conflict/unknown/review queue, không silent merge;
- match listing-project có method và evidence;
- leakage report chứng minh không sử dụng giá/aggregate hiện tại làm feature;
- coverage report theo source, tỉnh, status và parser version;
- registry version bất biến sau khi freeze.

Project registry chỉ được join vào canonical/modeling dataset sau quality gate.
Các record `candidate`, `conflicting` hoặc `unresolved` vẫn được giữ trong
artifacts riêng để review, không bị xóa khỏi raw hoặc biến thành giá trị chuẩn
không có provenance.

## Giới hạn của hợp đồng

Repo có project snapshot, parser/evidence, discovery và runner replay; phiên bản,
corpus đã kiểm toán và trạng thái collection nằm trong CURRENT_STATUS và báo cáo
parser. Bounded runner có dry-run và live opt-in theo source-access policy.
Không suy ra coverage toàn bộ dự án của nguồn từ coverage của corpus đã lưu.
Source records vẫn phải qua conflict/scope review và audit tích hợp trước khi
chọn candidate AVM; availability theo từng fact chưa được chứng minh chỉ bằng
fetch time. Các lần BLOCKED/pilot dưới đây là lịch sử vận hành ngày 22/09/2026.

## Bounded access diagnosis - 2026-09-22

The offline audit found 6,999 listing snapshots, 780 unique project IDs, and
0 source-href/ID mismatches, duplicate IDs, or duplicate canonical URLs. For
`pj6639`, the preferred URL is the exact project href observed in the listing
snapshots; it is not a synthesized URL.

The initial direct-detail recheck made exactly one project request after the
access review. It received a `307` followed by a final `403`. The final
response had:

- final URL equal to the requested `-pj6639` URL;
- title `Just a moment...`;
- a 5,451-byte final DOM, with zero visible body text and no `h1`;
- `cf-mitigated: challenge` and `server: cloudflare` headers;
- no expected project selectors and no parsed project metadata;
- no redirect away from the project URL (the `307` is retained as the
  transport redirect chain).

The health result `BLOCKED / visible_challenge_or_interstitial` is therefore a
true external access challenge, not a wrong URL or a project-health false
positive.

The acquisition implementation has now been aligned with the listing runner's
session posture: real Chrome, controlled `solve_cloudflare=True`, warm category
navigation, rendered-DOM state capture, and the same locale/timezone/retry
settings. The aligned bounded recheck made one category warm-up request. It
again received a `307` followed by a final `403` challenge (`Just a moment...`)
with zero listing URLs, so it safe-stopped before sending any project-detail
request. This rules out the earlier direct-navigation divergence as the sole
cause; the current failure remains an external challenge at category warm-up.
The listing crawler was not changed, restarted, or stopped.

Diagnostic evidence is stored as bounded metadata only at
`data/quality/batdongsan_project_access_diagnostics.json` and
`data/quality/batdongsan_project_warmup_diagnostics.json`; challenge HTML and
browser state are not retained. The aligned preflight made one warm-up request,
sent no project-detail request, did not start bulk collection, and created no
raw project snapshot. Verdict at that point: **EXTERNAL_BLOCK_REMAINS**.

## Bounded project crawl recovery - 2026-09-22

The category warm-up now follows the listing crawler's direct page-navigation
path and checks the final rendered DOM. In a one-project manual recheck, the
initial document responses included 307/403, but the final rendered category
DOM contained 30 listing links and was classified `VALID_WITH_HTTP_WARNING`.
The same isolated session fetched `pj6639` with HTTP 200. Its 421,576-byte
HTML snapshot was stored under `data/raw/project_html/` with a manifest and
checkpoint; offline replay produced one project source record. This is a
successful bounded pilot, **not** evidence that all 780 projects can be crawled.

The real snapshot also exposed a parser bug: the first table cell (label) was
selected as the value for developer and tower count. The parser now prefers
explicit value cells. Replayed `pj6639` has developer `Tập đoàn Sun Group`,
`number_of_units = 1.281 căn`, and structured `number_of_towers = 3 tòa`.
Its narrative scale says 4 towers; both raw claims remain in the source record
for conflict review. Location, status, and amenities remain missing rather
than inferred. Continue using a one-project manual batch and inspect quality
before increasing volume; the challenge safe-stop remains active.
