# Phase 2D Data EDA v2 — tổng hợp và quyết định

## Kết luận điều hành

Đây là kiểm toán mô tả, không phải huấn luyện hay chọn mô hình. Corrected T00 có
6.263 dòng: 4.072 train, 949 validation, 1.242 test. Target chỉ được giải mã cho
4.072 train ID đã ghim; validation/test labels không được mở. Không có fit, candidate,
feature enablement, data fix hay parser mutation trong Phase 2D.

Các kết quả numeric/GEO, structural quality, target distribution và covariate shift
được trình bày trong [báo cáo phân phối và chất lượng](phase2d_data_distributions_quality_vi.md).
V1 artifacts riêng có inventory/hạn chế tại [kiểm toán EDA v1](phase2d_eda_v1_audit_vi.md).
Field inventory, provenance, missingness, seven-field, categorical support và
backlogs chi tiết ở [báo cáo field audit](phase2d_missing_and_field_audit_vi.md).

### Kiểm toán EDA lịch sử

V1 review nội dung sâu chỉ áp dụng cho run `eda_core_v4/run_20261006T085744Z`: 36
files (8 PNG, 25 CSV, 3 metadata/code files). Riêng census của `reports/avm` có 5.280
file; 558 đường dẫn có keyword EDA/missingness/covariate/plot/figure được hash và
triage về path/top-level metadata, nhưng nội dung không được review sâu và không
được tái sử dụng làm evidence corrected T00. Xem
[`eda_v1/inventory.json`](../../reports/avm/phase2d_data_eda/run_20261011/eda_v1/inventory.json)
và
[`eda_v1/broad_triage.json`](../../reports/avm/phase2d_data_eda/run_20261011/eda_v1/broad_triage.json).

## Sáu kết quả tổng hợp

| Chủ đề | Quan sát đã đo | Diễn giải và giới hạn |
|---|---|---|
| Cohort và target gate | 6.263 corrected rows; 4.072 train targets; 949 val targets bỏ qua; test source không mở. Train ID SHA-256 `ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3`. | Không có target leakage từ validation/test trong các bảng này. U0 chỉ có train+validation 5.021, không so với corrected full cohort. |
| Field inventory | 256 inventory fields/metadata; 236 có stage coverage; anchor có 34 logical feature slots. | Bảy logical columns là constant `UNKNOWN`, thông tin nguồn không được tiêu thụ; 27 field còn lại chỉ biết contract presence, booster split usage unresolved từ pinned evidence. Không gọi cả 34 là “được model sử dụng”. |
| Stage trace | 5 artifact stages có 100% ID overlap với corrected cohort. Corrected→TASK25: mỗi giá trị không-null của 7 trường được adapter chuyển thành `None`; null upstream vẫn unresolved. | Transition count có mẫu số theo partition trong seven-field artifact, evidence là cohort join + adapter rule, không phải parser-failure trace. Không giải thích nguyên nhân raw→canonical cho null. Raw HTML chưa replay. |
| Missingness và target | Các so sánh known/missing dùng 4.072 train labels; city/district/project strata được xuất kèm n. | Association mô tả, có thể confound bởi source, city, project, semantic coverage và cohort selection; không chứng minh MCAR/MAR/MNAR hoặc nhân quả. Val/test chỉ là covariate diagnostics. |
| Seven fields | Full/fit counts cùng target known/missing counts xem field-audit report. Furniture/legal có subset quan sát rộng; area basis chỉ 355/6.263; floor/tower/orientation có coverage hạn chế. | Nhóm quan sát cho phép review exploratory; không chứng minh tính đại diện, semantics hay lợi ích dự báo. Không bật trường nào. |
| Numeric/GEO và chất lượng | Train median asking price 3,95 tỷ VND; 2 giá trên 100 tỷ; 145 row nằm trong exploratory quality queue. GEO có cặp tọa độ hữu hạn ở 5.434/6.263 rows. | Queue là cờ rà soát, không xác nhận data error. `area_m2` chưa xác minh basis; GEO availability không chứng minh tọa độ chính xác. Chi tiết bins, distributions, structural and shift tables ở báo cáo numeric. |

## Decision matrix findings chính

| Câu hỏi | Evidence/observation | Hành động đề xuất | Future experiment để đăng ký sau review | Metric và leakage guard | Chưa thể kết luận |
|---|---|---|---|---|---|
| Giá trị bảy trường mất ở đâu? | Stage coverage 100%; TASK25 mapping bảy field sang `None`; corrected values vẫn có ở một phần cohort. | Ưu tiên hoàn thành row-level provenance cho adapter input, parser outcome và policy trace. | Nếu provenance đủ: một field/một cách xử lý mỗi lần; giữ frozen corrected-T00 outer Group-OOF và fit mọi preprocessing trong outer-train; so sánh với nguyên baseline. Chưa chạy, protocol cần phê duyệt trước. | Paired log-error loss, raw-price MAE, coverage và subgroup guardrails; query labels chỉ mở sau prediction/parity theo protocol. | Không quy null upstream thành parser failure, nguồn thiếu hay policy filter nếu không có row trace. |
| Known subset có đại diện không? | Counts, support theo cluster/category/city/project và novelty theo split đã xuất. | Review các nhóm hiếm và source concentration; không đặt universal minimum-N. | Nếu chọn sau review, kiểm tra coverage/performance trên strata được định nghĩa trước, cùng group split; không dùng test để chọn. | Report n rows, distinct cluster union (nếu tính được), category tail, city/project coverage; train-only labels. | Category cluster counts có thể overlap; không kết luận tính đại diện từ counts đơn thuần. |
| Missingness có target association không? | Train-only target summaries có n, median/IQR theo observed/missing và location strata. | Giữ giải thích là mô tả; kiểm tra source/city/project confounding qua dữ liệu được phép. | Nếu cần, predeclare một handling intervention và paired outer Group-OOF; không dùng validation/test targets để chọn. | Paired log loss + raw MAE; subgroup/coverage guards; labels giới hạn train/outer-fit theo protocol. | Không suy cơ chế missingness hay tác động nhân quả từ bảng mô tả. |
| Category semantics có ổn định không? | Full category counts, rare `<5` marker, cluster support và split novelty. | Adjudicate source mapping/aliases trước normalization; giữ raw value trace. | Một normalization rule duy nhất, nếu được duyệt; đánh giá OOF và coverage vs unchanged values. | Paired log loss, MAE, novel-category/error coverage; fit category mapping outer-train only. | Không gộp categories chỉ vì ít mẫu; listing claims không phải facts đã xác minh. |
| Tail/structural/GEO flags có phải lỗi không? | Train thresholds tạo review queue; GEO coordinate pair coverage 5.434/6.263; không có row audit xác nhận lỗi. | Đối chiếu source listing và unit/GEO provenance trước khi sửa. | Chỉ sau adjudication: đánh giá một correction rule riêng biệt trên records có bằng chứng, giữ immutable source snapshot và audit trail. | Error counts against verified source evidence; model metric chỉ secondary và dùng group-safe protocol. | Không loại, winsorize hay sửa listing chỉ dựa trên outlier/queue. |

Ma trận 13 finding chính có `possible_explanations` và `what_not_conclude` cho từng
item, cùng metric/leakage/future protocol chi tiết tại
[`decisions/focused_finding_matrix.json`](../../reports/avm/phase2d_data_eda/run_20261011/decisions/focused_finding_matrix.json).
`decisions/decision_matrix.json` là field-question ledger theo inventory (256 dòng),
không thay cho ma trận focused này.

Các mục future experiment là protocol khung để review, không phải candidate đã được
chọn. Cần chốt một treatment cụ thể, guardrail và approval trước khi thực hiện. Không
có số δ/τ hoặc ngưỡng cluster support được suy ra từ EDA này.

## Backlog ưu tiên (proposal only)

| Rank | Giả thuyết/câu hỏi | Bằng chứng và information gain kỳ vọng | Độ phức tạp / rủi ro | Hành động cụ thể |
|---:|---|---|---|---|
| 1 | Seven-field values bị drop tại adapter, trong khi null upstream có nhiều nguyên nhân. | Chứng minh ở adapter transition; provenance source/parser/policy theo row còn thiếu. Hoàn thiện trace có thể phân biệt sửa dữ liệu với giữ missing. | Medium; rủi ro gán sai semantics hoặc policy nếu thiếu evidence. | Lấy ID-linked parser/policy decision trace từ artifact mới được phép hoặc owner nguồn; không replay HTML giả định. |
| 2 | Furniture/legal categories có coverage rộng nhưng semantics có thể là claim/alias. | Known train: 3.285 furniture và 3.602 legal rows; semantic adjudication có thể giảm nhiễu/nhầm category. | Medium; semantic collapse và source/city proxy. | Domain-review alias table, giữ nguyên raw strings và provenance; chưa normalization. |
| 3 | Floor/tower/orientation coverage hạn chế và tail hỗ trợ yếu. | Train-known: floor 488, tower 512, house 2.095, balcony 2.185; support chi tiết ở category table. Có thể xác định nhóm nào đủ cho review riêng. | Medium; selection bias, duplicate clusters, meaning không thống nhất. | Rà category × source/city/project/cluster và uncertainty; không đặt minimum-N tổng quát. |
| 4 | Missingness khác nhau theo source/location/project và liên hệ với target train. | Train-only stratified summaries có denominator; kiểm tra thêm có thể tách composition confounding. | Low–medium; association không phải causal, không quan sát nguồn HTML đầy đủ. | Xin nguồn lineage/status field có consent/coverage rõ; không dùng validation/test target. |
| 5 | Một số tail, duplicate listing ID và GEO/quality flags cần semantic review. | Exploratory quality queue có 145 row; 42 repeated source-listing-ID groups và finite-coordinate coverage được ghi ở báo cáo numeric. | Medium–high; dễ nhầm repost hợp lệ, listing history, geocode sai. | Review theo pinned source snapshot trước khi gắn nhãn error hoặc sửa. |

### Top five hành động tiếp theo (đề xuất)

1. Lấy parser/policy reason ledger theo observation cho upstream null, rồi adjudicate
   semantics của bảy field; cohort ID joins đã có, không cần tạo lại.
2. Adjudicate claim semantics/alias của furniture, legal và orientation với nguồn
   listing; giữ trace giá trị gốc.
3. Rà soát rare-category support và source/city/project concentration bằng
   denominator và cluster overlap rõ ràng.
4. Đối chiếu các quality/GEO flags với source record, không tự loại hay sửa queue rows.
5. Sau khi có kết quả review và được mở phase tiếp, đăng ký tối đa một thay đổi cùng
   exact treatment, Group-OOF protocol, metric/guardrails và leakage boundary.

Mọi hành động trên ở trạng thái đề xuất. Không có feature tạo mới, sửa dữ liệu, fit
mô hình hoặc candidate experiment nào được chạy trong Phase 2D.

## 15 machine-readable outputs

Manifest và SHA-256 từng file nằm trong
[`reports/avm/phase2d_data_eda/run_20261011/manifest.json`](../../reports/avm/phase2d_data_eda/run_20261011/manifest.json).

1. `inventory/field_inventory.json` — fields, roles, availability, consumption.
2. `inventory/target_role_field.json` — target và derived target roles.
3. `inventory/stage_coverage.json` — source paths, pins, ID overlap, scope.
4. `inventory/field_stage_coverage.json` — stage field counts/transitions/reasons.
5. `missingness/full_missingness.json` — field/split and train-target summaries.
6. `missingness/co_missing_patterns.json` — row-denominator patterns.
7. `seven_fields/seven_field_audit.json` — source/stage/support audit.
8. `categorical/categorical_support.json` — split categories/support/novelty.
9. `feature_gap/feature_gap.json` — availability, loss, hypotheses and risks.
10. `decisions/decision_matrix.json` — field-question ledger for all inventoried fields.
11. `decisions/preprocessing_backlog.json` — ranked proposals.
12. `decisions/feature_engineering_backlog.json` — ranked proposals.
13. `decisions/data_fixes.json` — proposed fixes, none applied.
14. `decisions/open_questions.json` — unresolved questions.
15. `decisions/top5_next_actions.json` — proposal-only action list.

Supplemental focused matrix (13 cross-domain findings linking A and B evidence) is
`decisions/focused_finding_matrix.json`; it is included in the run manifest. It is the
main decision matrix for substantive EDA findings; the 15 core output list remains
intact.

## Kiểm tra và giới hạn

- `ruff check` trên diagnostics, runner, tests và artifact refresher: PASS sau thay đổi.
- Targeted command
  `\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_phase2d_stages.py tests/test_phase2d_missing.py tests/test_phase2d_data.py`:
  23 passed.
- Full suite
  `\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`: 973 passed
  (42m11s) tại code snapshot trước các chỉnh sửa cuối về target-role metadata và
  artifact matrix. Sau đó chạy lại Ruff và targeted suite, không fit mô hình.
- EDA v1 36-file content review chỉ áp dụng cho run đã nêu; 558 candidate paths chỉ
  được hash/path/top-level metadata triage. Không suy kết quả từ các file đó sang
  corrected T00.
- Raw HTML chưa replay; row-level upstream parser/policy reasons cho null chưa đầy
  đủ. Phân tích missing-vs-target chỉ dùng train. Mọi category, quality, GEO và
  target associations là mô tả, không causal; không sửa dữ liệu hay bật feature.
