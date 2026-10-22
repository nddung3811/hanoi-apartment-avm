# Rà soát parser hồ sơ dự án Batdongsan

**Loại:** báo cáo theo chủ đề, cập nhật tại chỗ.  
**Cập nhật:** 07/10/2026  
**Corpus:** 1.162 trang HTML dự án trong manifest `frozen_20260930_dc9217d1dd96`  
**Parser đã replay:** `batdongsan-project-v0.4.34`  
**Phạm vi:** tận dụng HTML đã lưu, kiểm tra những gì parser lấy được và phân biệt dữ liệu chưa thấy trong snapshot với bằng chứng chưa chuẩn hóa được.

## Kết luận

Coverage thấp không đồng nghĩa trang HTML thiếu thông tin. Sau khi replay parser v0.4.34 và chạy kiểm toán DOM ngoại tuyến trên toàn bộ 1.162 trang, nhiều trường có bằng chứng trong HTML nhưng đang được giữ để review do nhiều giá trị, khác phạm vi hoặc chưa rõ ngữ cảnh. Nhóm thiếu bằng chứng sau quét và nhóm có bằng chứng nhưng chưa parse được cần được xử lý khác nhau.

Ba trường cần ưu tiên review tiếp là `total_units`, `num_floors` và `num_towers`: lần lượt có 604, 438 và 389 hồ sơ còn bằng chứng HTML chưa thành giá trị chuẩn. Với năm khởi công, hoàn thành, bàn giao và diện tích đất, phần thiếu nguồn trong snapshot lớn hơn phần chưa parse. Địa chỉ gần như đã tận dụng hết: 1.161/1.162 trang có địa chỉ đã parse.

Replay và audit không gọi mạng. Hash manifest khớp nguồn replay; đủ 1.162 hash HTML được xác minh, không có project ID trùng hay lệch. Đây là bản cập nhật parser và báo cáo nghiên cứu; chưa thay thế AVM v1.14, chưa tạo candidate AVM mới.

## Phạm vi và artifact

| Hạng mục | Artifact |
|---|---|
| Manifest đã đóng băng | `data/quality/batdongsan_project_snapshot_manifest_frozen_20260930_dc9217d1dd96.json` |
| Replay v0.4.34 | `data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json` |
| Báo cáo replay | `data/quality/batdongsan_project_replay_report_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json` |
| Kiểm toán DOM toàn corpus | `data/quality/batdongsan_project_parser_audit_v0.4.34_1162.json` |
| Snapshot HTML | `data/raw/project_html/` |

Manifest SHA-256: `dc9217d1dd9699d9b1c5f8565f366c29df9496ad95f9850e8d56780dd3f5e898`. Báo cáo audit ghi `network_used=false`, `snapshot_hashes_verified=1162`, `unique_project_ids=1162`, `duplicate_project_id_count=0` và `project_id_mismatches=0`.

## Coverage và bằng chứng theo trường

“Có bằng chứng nhưng chưa parse” gộp ba trạng thái audit `present_ambiguous`, `present_text_candidate` và `present_structured_not_parsed`. Chúng cho biết snapshot có giá trị/câu/nhãn liên quan nhưng parser chưa thể chọn một giá trị chuẩn an toàn. Số này **không** đồng nghĩa toàn bộ claim đó chắc chắn là thuộc tính cấp dự án.

| Trường | Đã parse | Có bằng chứng, chưa chuẩn hóa | Không thấy bằng chứng sau quét |
|---|---:|---:|---:|
| `address` | 1.161 | 1 | 0 |
| `construction_start_year` | 61 | 237 | 864 |
| `completion_year` | 64 | 227 | 871 |
| `handover_year` | 119 | 235 | 808 |
| `num_towers` | 527 | 389 | 246 |
| `num_floors` | 554 | 438 | 170 |
| `total_units` | 368 | 604 | 190 |
| `land_area` | 139 | 368 | 655 |

Mỗi hàng cộng lại bằng 1.162. Không có trường hợp nào trong tám trường bị gắn `source_placeholder` hoặc `filtered` trong bảng audit này.

Chi tiết trạng thái bằng chứng chưa chuẩn hóa:

| Trường | Mơ hồ / xung đột | Câu ứng viên trong text | Có cấu trúc nhưng chưa parse |
|---|---:|---:|---:|
| `address` | 0 | 0 | 1 |
| `construction_start_year` | 50 | 187 | 0 |
| `completion_year` | 60 | 167 | 0 |
| `handover_year` | 69 | 166 | 0 |
| `num_towers` | 306 | 83 | 0 |
| `num_floors` | 267 | 168 | 3 |
| `total_units` | 497 | 92 | 15 |
| `land_area` | 196 | 172 | 0 |

### Cách hiểu “không thấy trong nguồn”

- `parsed`: parser đã chuẩn hóa được giá trị cho trường đó.
- “Có bằng chứng, chưa chuẩn hóa”: audit thấy nhãn có cấu trúc hoặc câu/claim liên quan, nhưng giá trị còn mơ hồ, xung đột hay chưa thỏa quy tắc chọn giá trị.
- “Không thấy bằng chứng sau quét”: trong HTML snapshot hiện có, lượt quét DOM không tìm thấy nhãn hoặc candidate cho trường đó. Đây là thiếu bằng chứng **trong snapshot và phạm vi quét**, không chứng minh thông tin không tồn tại ở nguồn gốc, phần tải động không được lưu, hay nguồn khác.
- Các candidate cần giữ nguyên văn bản và nguồn gốc để review; không nâng hàng loạt chỉ vì có số phù hợp regex.

## Những gì đã được cải thiện trong parser

Parser v0.4.34 bổ sung các chốt ngữ cảnh để giữ độ chính xác khi nhận claim từ quy mô và mô tả:

- Không đọc số tầng trong nhiều dòng mặt bằng như số tòa; ví dụ New Galaxy có tầng 10/18 và tên block trong nội dung mặt bằng.
- Giữ review với số tòa trong dự án đa công năng khi HTML không gán công năng cho từng tòa; vẫn parse khi nguồn ghi rõ “2 tòa chung cư”.
- Nhận diện trường hợp Branded Residence có đơn vị khách sạn quản lý để không mặc định mọi tháp là tháp căn hộ.
- Giữ các con số khi phần mở đầu mô tả nêu tên dự án khác với hồ sơ/trang, như trường hợp Mỹ Phúc và Heaven Riverview.
- Chấp nhận số diện tích chính xác đi cùng con số xấp xỉ được làm tròn nếu chênh lệch dưới 1%, như 1,8 ha và 18.146,7 m² ở Monrei Saigon.
- Giữ claim xung đột quy mô để review thay vì tùy tiện chọn một con số; ví dụ Grand View có số block chi tiết khác số “tòa” trong trường quy mô, trong khi tổng 313 căn vẫn đối soát được từ phân bố sản phẩm.

Những rule này xử lý false positive đã phát hiện trong review, đồng thời tránh chặn quá rộng các dự án hỗn hợp: một tòa chung cư đa công năng vẫn được đếm nếu vai trò căn hộ rõ; số tòa được nhận khi câu nêu cụ thể số tòa chung cư.

## Kiểm tra mẫu mù

**Đối soát leader 02/10/2026:** tiêu đề mục này là mô tả review được báo cáo trước đó, chưa có provenance để xác nhận review mù. Agent3 không tìm thấy IDs/seed/frame và phiên bản áp dụng của mẫu cũ trong artifact. Mẫu source-first mới gồm 50 claim đã phát ra mỗi trường cho điểm bảo thủ 47/50 towers, 47/50 units, 48/50 land, chưa đạt 48/50, 48/50, 49/50. Artifact ở `reports/avm/coordination_v115/agent3/`. Hai kết luận pj2904 (C51 Bắc Hà/6th Element) và pj4134 (2 block/4 cụm tháp) còn cần xác minh alias/grain; leader chưa duyệt chúng thành lỗi sai chắc chắn hoặc giá trị thay thế. Candidate vẫn có thể dựng để kiểm toán, nhưng fields chưa được duyệt. Quyết định và prompt sửa tại [PLAN.md](../PLAN.md).

Đã đối chiếu 50 hồ sơ cho từng nhóm `num_towers`, `total_units` và `land_area` với HTML gốc. Tất cả giá trị mà reviewer xác nhận có thể hỗ trợ đều trùng với giá trị parser giữ:

| Trường | Số mẫu có thể xác nhận giá trị | Giá trị parser khớp | Xử lý mẫu còn lại |
|---|---:|---:|---|
| `num_towers` | 42/50 | 42/42 | 8 mẫu được giữ để review hoặc không nâng |
| `total_units` | 41/50 | 41/41 | 9 mẫu còn mơ hồ/sai phạm vi được giữ để review |
| `land_area` | 46/50 | 46/46 | 4 mẫu không đủ cơ sở để nâng |

Kết quả này xác nhận các giá trị được nâng trong những mẫu đã duyệt, không phải ước lượng độ chính xác trên toàn corpus. Những ca được giữ lại chủ yếu là phạm vi phase/tòa, danh sách nhiều loại sản phẩm không gán vai trò, claim tổng mâu thuẫn, hoặc nội dung nhận nhầm dự án.

## Tín hiệu chất lượng khác trong cùng lượt audit

- Địa chỉ: 9 hồ sơ có claim địa chỉ xung đột; 1 hồ sơ có nhãn/selector địa chỉ mà parser chưa lấy được.
- Trạng thái dự án: 931 hồ sơ có trạng thái chuẩn; 221 trạng thái nguồn là placeholder; 7 trạng thái mơ hồ; 9 có claim xung đột. Không có hồ sơ còn claim trạng thái mà thiếu lý do review.
- Quy mô: 1.028 hồ sơ có quy mô đã parse; 134 hồ sơ được đưa vào review do thiếu hoặc không đủ căn cứ cho quy mô.
- Chủ đầu tư/pháp nhân: 854 đã parse; 308 không có bằng chứng trong vùng nguồn được nhận diện.
- Tiện ích: 766 đã parse; audit ghi 379 hồ sơ không tìm thấy nguồn tiện ích, 17 nhãn tiện ích chưa parse và 2 xung đột nguồn.
- Kiểm tra văn bản nhạy cảm: quét 14.826 giá trị mô tả/tiện ích, không có match ở hai trường này. Có một mẫu tiền trong tiêu đề cần kiểm tra riêng; không có bản ghi tính năng nào bị gắn match.

Các cờ là hàng đợi kiểm tra, không tự động chứng minh parser sai hoặc nguồn sai. Số lượng từ các loại cờ khác nhau có thể chồng lấp.

## Tích hợp AVM và giới hạn

Replay v0.4.34 đã tích hợp vào candidate 32bad1199895; build manifest tại `data/quality/candidate_builds/v0434/20261005T035332Z/candidate_build_manifest.json`. Candidate v0.4.0 là bản lịch sử. AVM v1.14 vẫn là bản đóng băng; không có dữ liệu/model nào của v1.14 bị ghi đè bởi lượt replay này.

Candidate v0.4.34, audit tích hợp, audit giá đủ observation và diff theo ID với v1.14/v0.4.0 đã được tạo; không dựng trùng. Gate parser/release vẫn pending. Cần giữ provenance/claim gốc và không đưa claim theo phase, tòa hoặc dự kiến vào baseline nếu thời điểm hiệu lực của thuộc tính chưa xác minh.

## Công việc tiếp theo

Task A5/B1–B5 trong [PLAN.md](../PLAN.md) quy định cổng duyệt parser, candidate riêng, so sánh phiên bản và audit tích hợp. Các claim còn evidence nhưng chưa chuẩn hóa tiếp tục review theo nguyên nhân; không tăng coverage bằng cách chọn giá trị mơ hồ.

## Tái lập kiểm toán DOM

Chạy tại thư mục gốc repo bằng Python trong `.venv`; lệnh chỉ đọc manifest, replay và HTML snapshot:

```powershell
& .venv/Scripts/python.exe scripts/audit_batdongsan_project_parser_offline.py `
  --manifest data/quality/batdongsan_project_snapshot_manifest_frozen_20260930_dc9217d1dd96.json `
  --records data/processed/batdongsan_project_source_records_batdongsan-project-v0.4.34__20260930_dc9217d1dd96.json `
  --snapshot-root data/raw/project_html `
  --output data/quality/batdongsan_project_parser_audit_v0.4.34_1162.json
```

## Review bổ sung run_002 và trạng thái phê duyệt

Artifact `reports/avm/coordination_v115/agent3/run_002/evidence_ready_manifest.json` và `reviewed_sample_150.json` giữ 150 claim IDs, hash HTML và verdict trước/sau. Kết quả bổ sung: towers 47/50 (3 source_conflict), units 47/50 (3 source_conflict), land_area 49/50 (1 unverifiable).

- pj2904: context trang cùng nhắc 6th Element/C51 Bắc Hà, hỗ trợ claim 12.876 m²; không chứng minh wrong-project từ khác tên. Alias pháp lý độc lập vẫn unverified.
- pj4134: 2 block A/B chia 4 cụm tháp; grain chưa chốt, không tự thay 2 thành 4.
- 16 land_area losses: 8 claim cũ được nguồn hỗ trợ, 8 pending; replay vẫn null ở cả 16, không phục hồi bằng proposal.

Mẫu này đã dùng trong phát triển parser, `precision_pass_claim_allowed=false`. Land area đạt điểm 49/50 trên mẫu không phải sign-off field/corpus; towers/units chưa đạt ngưỡng 48/50. Gate gốc `parser_gate_review.json` là lịch sử trước đối soát alias/grain; đọc cùng run_002, không ghi đè artifact. Cần review độc lập và quyết định phạm vi trước B5. Replay gốc thiếu source-code hash tại thời điểm replay; code hash hiện tại chỉ chứng minh trạng thái hiện tại.

## Disposition field trong lượt xử lý P0

`reports/avm/coordination_v115/p0_resolution/run_20261007T090706Z/review_complete/project_field_use_policy.json` giữ hold 7 claim chưa đủ nguồn: num_towers pj1250/2092/4134, total_units pj128/2502/5354, land_area pj6044. Không sửa số parser hoặc nâng precision bằng cách bỏ ca khó khỏi mẫu số.

34 raw feature columns của F2 hiện tại không dùng các field quy mô/năm dự án; audit đối chiếu export với saved preprocessing manifest và 11 model code hashes. Đây là kiểm chứng phạm vi consumer hiện tại; source field precision/release vẫn pending và sidecar chưa tự sửa consumer tương lai.
