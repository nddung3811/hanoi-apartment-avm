# Round 2 extension — kiểm tra parity GEO trên validation/test

Ngày 12/10/2026. Phạm vi là khôi phục coverage GEO theo đúng nguồn covariate đã materialize cho DEV attempt 004, đối chiếu identity và lineage; không fit/scoring model và không sửa cohort, DEV rows, folds hay baseline đã pin.

## Kết luận

- `GEO_MATERIALIZATION_PARITY=YES`: 8.035 DEV rows được đối chiếu chính xác với GEO/project covariate trên các source rows đã pin. Toàn bộ 2.191 identity validation/test được ghép đúng cả `observation_id`, `source_listing_id`, `property_cluster_id` và materialize từ cùng các source group/covariate fields. Tọa độ listing hợp lệ được giữ; `project_map_proxy` được giữ theo `project_id`, `project_match_method`, coordinate status và provenance hiện có. Không áp lại quy tắc chỉ nhận `listing_valid` lên project proxy.
- `FEATURE_PIPELINE_PARITY=YES` cho cách materialize source covariates và xây dựng **raw 34-slot T00 query matrix** bằng đúng `_feature_rows`, `build_query_matrix`, feature contract và anchor đã pin. DEV, validation và test dùng cùng mapping `area/bed/bath/city/district/project_id`, 15 GEO values, 7 trường locked `UNKNOWN`, cùng logical order. Validation/test raw matrix được dựng target-free, không fit preprocessor/estimator và không score.
- Reference-derived slots dùng permitted target labels từ current DEV làm donor/reference pool cho kiểm tra cấu trúc; đây không phải thống kê tham chiếu của historical fit scope (train hoặc train+validation), không phải replay benchmark historical, và không khẳng định giá trị reference sẽ bằng historical split-specific features. Không có query target được truy cập.
- Validation/test giữ nguyên toàn bộ 949/1.242 IDs. Các hàng chưa có GEO vẫn nằm trong sidecar với GEO null; không áp quality, giá, target hay eligibility filter.
- Không tạo tọa độ tower/building từ tên. Trong heldout có 237 hàng `project_map_proxy`, thuộc 108 `project_id`; proxy có project ID và project match method. Không có bundle tọa độ tower riêng được xác minh nên không gán tower-level point.

## Coverage theo split

Mỗi trường trong 15 trường bên dưới có cùng số giá trị hữu hạn. “Trước” là strict listing GEO chỉ nhận `coordinate_quality=valid`, `coordinate_resolution_status=listing_valid`, `geo_coordinate_source=listing_valid` và tọa độ hữu hạn. “Sau” là giá trị GEO đã materialize trên source covariate theo point policy đóng băng; hàng project proxy chỉ được nhận khi source đã gán `project_map_proxy`.

| Split | N | Trước: mỗi trường GEO hữu hạn | Sau: mỗi trường GEO hữu hạn | Listing hợp lệ | Project proxy | Bị giữ thiếu GEO |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 949 | 825 | 931 | 825 | 106 | 18 |
| Test | 1.242 | 1.082 | 1.213 | 1.082 | 131 | 29 |
| DEV current control | 8.035 | — | 7.731 | 5.767 | 1.964 | 304 |

Các 18 validation còn thiếu GEO gồm 7 `project_city_mismatch`, 2 `project_map_point_cross_city`, 9 `unresolved`. Các 29 test còn thiếu gồm 12, 4, và 13 theo cùng thứ tự. Những điểm này không được tính usable; tọa độ hợp lệ hoặc project proxy usable đều qua kiểm tra sơ bộ trong miền VN 8–24°N, 102–110°E. Đây là kiểm tra phạm vi cơ bản, không xác nhận sự thật địa chỉ.

15 trường có cùng coverage: `distance_primary_center_m`, `distance_major_road_m`, `distance_airport_m`, `distance_coast_m`, `distance_lake_m`, `distance_river_m`, `poi_density_1km`, `poi_diversity_1km`, `road_density_1km`, `parks_1km`, `schools_1km`, `hospitals_2km`, `malls_3km`, `urban_rail_stations_2km`, `cultural_pois_3km`.

## Ranh giới đọc và lineage

Heldout identity được lấy từ `mentor_submission/avm_research_v1/data/contracts/partitions.json` (SHA-256 `88faca9dee6af36d5e0e9b1f0be7e3a25c4103096a5ac07dd70d1c9af89ffd8c`). Với từng source group, code gọi `index_records` để index/so khớp identity trước. GEO sidecar chỉ JSON-decode allowlist identity, project ID/match metadata, coordinate status/provenance, tọa độ và 15 GEO values; `area_m2` và các row feature khác không được đọc ở lượt này. Supplement T00 sau đó dùng allowlist riêng, đọc trực tiếp `area_m2`, `bedrooms`, `bathrooms`, `city`, `district`, `project_id` cùng GEO values để gọi `_feature_rows`. Cả hai lượt đều bỏ qua `asking_price_vnd`, area/price text, mô tả/raw text và mọi trường ngoài allowlist theo byte span; không JSON-decode record heldout đầy đủ.

Source group hashes được ràng buộc với `reports/avm/data_v2/run_20261012/source_scan_v1/safe_scan_manifest.json`: clean `ada33f84ea34b71b26555320f6c8643140be27d48ad5fa680c1a138b2e7b3710`, proxy `4fc93519ef79a84c675e1bef4f863bf00ecd04d0dc5971c4f0cf56d75b2c7b97`, quarantine `625b3588e63dcac400a4ae02fcbc548e81a10c6b65214adc448c1b24230ec818`. Các giá trị trong heldout sidecar được so sánh chính xác với source; cùng kiểm tra đó xác nhận 8.035 DEV rows khớp GEO/project covariates từ chính source rows. Mọi project proxy dùng mapping/project identity đã có trong source; không geocode lại hay nội suy theo tên.

Checkpoint root review và sáu current-control pins được kiểm tra trước khi ghi kết quả: cohort attempt 004, DEV 8.035, folds, fit manifest, OOF và scored OOF. Historical validation/test membership và các artifact sealed không đổi. Các GEO export cũ không được dùng làm đầu vào heldout ở đây; source code của chúng có preservation comparison `asking_price_vnd`. Sidecar mới dùng selective field parser để bảo đảm ranh giới đọc cho lượt này.

## Artifacts và xác minh

Artifacts append-only nằm tại `reports/avm/round2_extension/run_20261012/geo_parity_attempt_001/`:

- `heldout_geo_sidecar.jsonl`: 2.191 hàng, đúng partition IDs; SHA-256 `eb506974d3839b0a1a1c7ad67b492a7ef93f1875c2b05684acb7994562a8fd15`.
- `manifest.json`: control/source pins, coverage theo field/split, phạm vi parity; SHA-256 `416a0f246cb12edcecf3f724331da6a73b5ad680d479527f5a9e61f3cd357d61`.
- `validation_receipt.json`: identity/covariate exact match, ranh giới decode, project ID/method và tọa độ qua spot-check; status `PASS`.
- `baseline_feature_rows.jsonl` và `feature_row_validation_receipt.json`: raw `_feature_rows` cho 2.191 heldout IDs. Sáu covariate trực tiếp area/bed/bath/city/district/project_id có exact source lineage; bảy trường khóa giữ `UNKNOWN`.
- `t00_matrix_parity_receipt.json`: hai raw query matrices rộng 34 theo đúng anchor/contract. 949 validation và 1.242 test có đúng query reference IDs; group isolation 0 listing/cluster overlap. Hash chỉ để xác minh nội dung; không công bố giá query.
- `parity_gate_receipt.json`: tổng hợp các pin, test receipts, full mapping flag `PASS`, 34 logical slot order/matrix hashes và năm saved baseline fold matrix hashes làm bằng chứng tham chiếu.
- `artifact_pin_verification.json`: status `PASS`, xác nhận gate/source/receipt hashes và live hashes của feature builder/contract/matrix builder sau lint-format.

Builders/verifiers: `scripts/build_round2_extension_geo_parity.py`, `scripts/verify_round2_extension_geo_parity.py`, `scripts/build_round2_extension_feature_row_parity.py`, `scripts/verify_round2_extension_t00_feature_matrix.py`, `scripts/finalize_round2_extension_parity_gate.py`, `scripts/verify_round2_extension_artifact_pins.py`. `parity_gate_receipt.json` SHA-256 `359cf6bee0f4d140fe5e47f6719c600eef2278dcdee0231b477325a3858d06a5`; nó pin cohort `a26754e3c46bb6f0c2ff60826ca83890019851a92675e714e2899efd6a380910` và baseline fit manifest `bd7ab347028b9ac197accad4492290b76a66c871561ba4f023791721c14871b6`. `artifact_pin_verification.json` PASS với 14/14 hash/schema/status checks. Receipts xác nhận DEV/source khớp 8.035, heldout/source 2.191; `heldout_targets_or_source_text_decoded=false`; không preprocessor fit, estimator fit, prediction hay scoring. DEV matrix/OOF không đổi. Reference values trong raw query matrix dùng current DEV donor pool theo receipt, nên kết luận parity áp dụng cho pipeline rules/schema/mapping hiện tại, không tái lập historical split-specific donor statistics.
