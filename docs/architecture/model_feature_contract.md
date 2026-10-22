# Hợp đồng đặc trưng mô hình

**Loại:** hợp đồng kỹ thuật cập nhật tại chỗ. **Cập nhật:** 07/10/2026. **Phạm vi áp dụng:** core snapshot chuẩn bị cho v1.15.

Tài liệu này quy định **khả năng dùng cho mô hình**, không thay đổi bản ghi nguồn. Baseline snapshot đầu tiên chỉ dùng các trường trong `core_v1` dưới đây. Mọi phép biến đổi được fit trên train của manifest [snapshot](snapshot_modeling_cohort.md), rồi áp dụng nguyên trạng cho validation/test. Giá chào là mục tiêu, không phải đặc trưng.

| Trường | Vai trò và nguồn hiện tại | Thiếu / điều kiện dùng |
|---|---|---|
| `asking_price_vnd` | Tổng giá mục tiêu từ tin; đối chiếu `price_quality`, `target_quality`, HTML trong `provenance.raw_snapshot_path` | Không nội suy. Phải audit đầy đủ observation của đúng manifest; giữ `manual_review`/`quarantine` ngoài cohort cho tới khi phân xử và chạy lại trên candidate sau sửa parser. |
| `area_m2` | Diện tích căn từ tin hoặc `unit_tuple` đã ghép rõ | Bắt buộc dương và đúng ngữ nghĩa căn. Dùng `log(area_m2)` cho mô hình tuyến tính/cây; không lấy diện tích đất dự án thay thế. |
| `bedrooms`, `bathrooms` | Tin hoặc cấu hình `unit_tuple` | A yêu cầu đủ; B giữ thiếu, điền trung vị fit riêng trên train và thêm cờ thiếu. Không lấy số phòng điển hình của dự án để bù. |
| `district`, `city` | Địa chỉ tin / quyết định vị trí | A yêu cầu quận; B dùng `UNKNOWN` nếu thiếu. Cả hai có thành phố. Chỉ bù quận từ GEO khi trạng thái vị trí và bằng chứng được duyệt. |
| `property_cluster_id` | Review định danh | Chỉ để split và audit, không làm feature. Loại `review_possible`/`review_pending` và cụm trải nhiều thành phố. |
| `listing_floor`, `listing_building_tower` | HTML tin, parser chi tiết | Chưa dùng trong `core_v1`; giữ missing, không nội suy từ số tầng/tòa dự án. Cần kiểm tra tầng thực với tầng quảng cáo. |
| `listing_furniture`, `listing_legal_status`, orientation | HTML tin | Chưa dùng trong `core_v1`; khi mở rộng dùng danh mục `UNKNOWN` và nguồn HTML, kiểm tra cách parser chuẩn hóa. |
| `project_num_towers`, `project_num_floors`, `project_total_units`, `project_land_area`, các mốc năm | `project_metadata.field_evidence`, `field_extraction_status`, `provenance.snapshot_sha256` | **Chưa dùng** trong core. Replay/audit DOM và review mẫu v0.4.34 đã có; candidate v0.4.34 đã tích hợp; phạm vi duyệt parser còn pending. Không điền giá trị thiếu. Nhánh mở rộng chỉ nhận giá trị `parsed` có bằng chứng đúng phạm vi, phiên bản parser đã duyệt và nguồn/thời điểm khả dụng được kiểm tra. |
| GEO distances/POI | `geo_provenance.osm_snapshot`, `geo_point_id`, `coordinate_resolution_status` | **Chưa dùng** trong baseline đầu. Chỉ dùng khi tọa độ hợp lệ và nguồn điểm/cách giải quyết rõ; không lấp giá trị GEO cách ly bằng trung bình. |
| `observed_at` | Bằng chứng crawler | Lưu truy vết; không dùng làm feature hoặc split trong baseline snapshot theo quyết định hiện tại. |

Với mọi giá trị bù từ dự án hoặc GEO, bản dữ liệu tương lai phải cho phép truy đủ `value`, `source`, `confidence`, `resolution_status` và ID/hash bằng chứng. Candidate hiện có một phần của hợp đồng: các giá trị dự án đã parse có `field_evidence` và `field_extraction_status`, nhưng chưa có `confidence`/`available_at` **theo từng giá trị**. GEO có `geo_provenance` và trạng thái tọa độ ở mức dòng. Vì thế không đưa hai nhóm vào `core_v1` chỉ vì cột đã có giá trị.

Sau khi audit nguồn kết thúc, đánh giá riêng các nhánh mở rộng project/GEO trên **cùng split và test**; báo thêm tỷ lệ giá trị có bằng chứng, missing và sai số theo trạng thái nguồn. Trong core_v1 không dùng project identity. Nhánh F1b/F2 chẩn đoán có project category và train cluster support theo contract riêng; listing ID, cluster ID, URL, văn bản giá và giá/m² của chính tin không làm feature.

Số phòng ngoài 0–10 được gate giữ để review, không tự sửa. Phạm vi căn hộ phải xác nhận từ nguồn; cue officetel/shophouse/khách sạn/đất trong title không tự là nhãn. Các ca nguồn, coverage và metadata đã audit nằm trong [báo cáo EDA](../research/avm_snapshot_eda.md#scope-review); tiêu chí mở feature/gate nằm trong [PLAN.md](../PLAN.md).

## Protocol v3 đã thực thi — baseline chẩn đoán

Run ghim: `reports/avm/coordination_v115/model_protocol_v3/run_20261007T000513Z/`, cohort `agent4/run_20261006_leader_core_policy_v4`. Đây là mở rộng F0/F1a/F1b/F2 có phiên bản, không thay định nghĩa core_v1 hoặc duyệt field quy mô dự án.

- F1a dùng thuộc tính listing có provenance; F1b thêm project identity và support từ train. Vocabulary/preprocessing fit train tương ứng.
- F2 reference project → city/district → city → global dùng unique property clusters. Train reference OOF theo cluster (5 folds, seed 42); một đại diện/cluster theo thứ tự ID cố định, không chọn theo giá. Validation chỉ dùng train; test dùng train+validation sau lock. Target của query không làm feature.
- F2 GEO-location/POI chỉ nhận listing_valid, giữ missing indicators; 829 observation thiếu GEO vẫn thuộc cohort. Không dùng project-map proxy hoặc remap city nguồn.
- Chọn mean A/B common-validation MAPE, tie-break mean A/B MAE rồi registry order. Không chọn lại theo test; test đã xem nên kết quả chẩn đoán.
- Contract JSON/adapter, code fingerprint, inputs và selection lock trong manifest của run là bằng chứng chính xác tại thời điểm chạy. Cập nhật tài liệu này không thay hash contract lịch sử trong lock.

829 core-only exceptions chỉ bỏ yêu cầu tọa độ cho core khi coordinate_not_valid là nguyên nhân duy nhất cần bypass; nhãn nguồn/gate giá, diện tích, identity và source holds được giữ nguyên. Xem [cohort contract](snapshot_modeling_cohort.md) và [trạng thái hiện hành](../CURRENT_STATUS.md).
