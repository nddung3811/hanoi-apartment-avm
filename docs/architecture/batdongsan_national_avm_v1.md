# Hợp đồng bộ dữ liệu Batdongsan national AVM

**Loại:** hợp đồng kỹ thuật cập nhật tại chỗ. **Cập nhật:** 02/10/2026. Artifact/số liệu ở [CURRENT_STATUS.md](../CURRENT_STATUS.md); công việc và cổng duyệt ở [PLAN.md](../PLAN.md). Tên file là tên hợp đồng có sẵn, không biểu thị phiên bản dataset hiện hành.

## Grain và đầu vào

`src/avm/national_dataset.py` dựng dataset ngoại tuyến từ artifact đã chốt. Một listing có thể sinh một căn xác nhận, nhiều tuple căn đã ghép rõ, hoặc listing proxy. `source_listing_id` và `observation_id` không cùng grain; cluster là giả thuyết định danh có review, không phải chứng nhận pháp lý một căn.

Đầu vào phải được truyền tường minh và ghi hash:

| Đầu vào CLI | Vai trò |
| --- | --- |
| `--raw` | Frozen listing revisions và tham chiếu HTML nguồn. |
| `--quality-listing`, `--quality-observation` | Quyết định chất lượng/ngữ nghĩa và observation từ đúng raw cohort. |
| `--project-candidates` | Project ID/href có evidence từ listing của cohort đó. |
| `--project-records` | Replay hồ sơ dự án đã chọn, có parser version và field evidence. |
| `--identity-review` | Quyết định cạnh định danh, đúng listing/raw của cohort. |
| `--geo-cache` | Cache điểm có OSM snapshot/schema và tọa độ đã gate. |
| `--timestamp-evidence` | Bằng chứng thời gian từng listing, path/hash HTML và nguồn metadata độc lập. |
| `--output-dir` | Thư mục đầu ra riêng cho lượt candidate/release. |

Không chọn input theo mtime hoặc checkpoint đang thay đổi. Nếu sửa parser/quality, phải tạo lại quality từ frozen raw đã chọn trước khi build AVM; chỉ thay replay dự án không áp các sửa quality mới.

## Đường chạy

`scripts/build_batdongsan_national_avm_dataset.py` là CLI mỏng gọi `build_dataset`. Ví dụ tham số; các placeholder phải thay bằng artifact được chốt trong A1:

```powershell
python scripts/build_batdongsan_national_avm_dataset.py `
  --raw <frozen_raw.json> `
  --quality-listing <quality_listing.json> `
  --quality-observation <quality_observation.json> `
  --project-candidates <project_candidates.json> `
  --project-records <project_replay.json> `
  --identity-review <identity_review.json> `
  --geo-cache <geo_point_cache.sqlite> `
  --timestamp-evidence <timestamp_evidence.json> `
  --output-dir <candidate_output_root>
```

Các default của CLI gồm artifact cũ; ví dụ gọi script không tham số không đủ để tái lập bản hiện hành. `scripts/build_batdongsan_avm_pipeline.py` điều phối quality/project/GEO và có đường output national AVM cố định. `scripts/run_frozen_batdongsan_pipeline.py` xác minh manifest frozen rồi điều phối replay; cần kiểm tra đường output trước khi dùng cho candidate riêng. Chi tiết chuẩn bị nằm ở A1 trong PLAN.

## Output và tính bất biến

Build xuất thư mục có version/fingerprint, gồm `frozen_raw.json`, `manifest.json`, `report.json`, `modeling_dataset.json`, `clean.json`, `proxy.json`, `quarantine.json`, `project_alias_registry.json` và `identity_review_queue.json`. Manifest/report ghi inputs, hashes, grain/count, chất lượng và phiên bản.

Không ghi đè raw/checkpoint của crawler. Đầu vào thay đổi phải tạo phiên bản khác; tái lập so hash nội dung chuẩn hóa và phân biệt metadata thời gian chạy. Dataset giữ cả proxy/quarantine để audit và nghiên cứu coverage; cohort train được tạo riêng từ policy.

## Project và identity

Project ID lấy từ href/ID tường minh; tên giống nhau không tự merge. Registry giữ alias, location candidates và conflict. Metadata đã parse vẫn là claim nguồn; join không biến nó thành feature lịch sử đã xác minh.

Identity candidate dùng project/area/bedrooms và text/tower/floor để đưa vào review; giá không là khóa merge. `MATCH`, `DISTINCT`, `POSSIBLE` và pending phải có quyết định/phiên bản. `property_cluster_id` của singleton hoặc nhóm review vẫn có giới hạn chứng cứ. Các listing POSSIBLE/pending không được vào cohort supervised.

## Tọa độ, GEO và thời gian

GEO chỉ nhận tọa độ tin qua gate hoặc điểm bản đồ dự án có hash/evidence, explicit join, city phù hợp và không tái dùng chéo city. Điểm dự án là đại diện project, giữ provenance/proxy; không tự biến tọa độ listing gốc thành valid. Cache theo point/OSM/schema, không theo project name hay giá.

`observed_at` từ crawler khi có chứng cứ; fallback snapshot mtime là provisional. CLI `--observed-at` đã deprecated và bị từ chối cho national dataset, không dùng một ngày chung để bù mọi listing. Temporal cần thời gian đáng tin; baseline snapshot lưu ngày truy vết nhưng không dùng ngày làm feature/split.

Project/GEO facts chưa chứng minh available_at thuộc scenario nguồn hiện tại; không đưa vào backtest lịch sử. Hợp đồng feature tại [model_feature_contract.md](model_feature_contract.md), GEO tại [geo_v1_contract.md](geo_v1_contract.md).

## Kiểm toán và baseline

Chạy `scripts/audit_batdongsan_unified.py --dataset-dir <dataset_dir> --output <audit.json>` cho đối soát integration; chạy lại audit giá/diện tích đúng manifest sau mọi rebuild. Row counts/IDs/hash phải đối soát, không mất observation âm thầm.

Cohort chính sách duy nhất ở [snapshot_modeling_cohort.md](snapshot_modeling_cohort.md). Workbench temporal cũ tại [offline_modeling_workbench.md](offline_modeling_workbench.md) chỉ dùng để tái lập đúng thí nghiệm đó. Kết quả nguồn/model lịch sử nằm trong [EDA snapshot](../research/avm_snapshot_eda.md); không dùng ví dụ cohort cũ làm trạng thái hiện hành.

Live project collection là luồng riêng theo [ingestion dự án](batdongsan_project_ingestion.md) và [source-access policy](../research/source_access_batdongsan.md), không phải bước ngầm trong build offline.
