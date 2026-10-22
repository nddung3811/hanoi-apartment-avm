# Phase 2A — truy vết lỗi kích thước EDA/cohort

## Kết luận

Phân loại: **STALE TEST** theo fixture và API hiện có. Assertion `80` trong
`tests/test_snapshot_eda.py` không khớp với fixture dùng chung hiện sinh 120
dòng. Không có manifest hay hợp đồng nào định nghĩa tập 80 observation hoặc
80 ID lịch sử. Đã sửa test để kiểm tra kích thước đầu vào động và phân biệt
toàn bộ dòng EDA với tập đủ điều kiện được chia cohort. Không thay đổi cohort
production logic và không ép kết quả về 80.

## Trace fixture → manifest → cohort/filter → IDs

1. `tests/test_snapshot_eda.py` gọi `_rows()` từ
   `tests/test_snapshot_ab.py`.
2. `_rows()` hiện tạo ID `obs-0` đến `obs-119` bằng `range(120)`, chia hai
   thành phố, và gán các trường quality/eligibility hợp lệ cho mọi dòng.
   Fixture này không có input manifest, dataset version, hoặc danh sách expected
   IDs.
3. `build_snapshot_cohort()` dùng schema `avm-snapshot-cohort-v1`; 120/120 dòng
   đủ điều kiện, không có exclusion hay exclusion reason. Cohort B chia thành
   78 train, 18 validation, 24 test. Cohort A đủ trường chia thành 48/12/15.
4. `snapshot_eda()` dùng schema `avm-snapshot-eda-v1`; trường `rows` đến trực
   tiếp từ `audit(rows)` nên đếm toàn bộ 120 dòng truyền vào. Drift tables riêng
   dùng ID trong cohort. Đây là hai phạm vi khác nhau.
5. Test cũ so sánh `result["rows"] == 80`, nhưng không ghi expected IDs hoặc
   manifest để truy ra 80 dòng.

## Chênh lệch 40 dòng

Chênh lệch cardinality chắc chắn là `120 - 80 = 40`. Danh sách
`obs-80`…`obs-119` trong [cohort_trace.json](../../reports/avm/phase2_research_basis/run_20261011/2a_cohort/cohort_trace.json)
là **cardinality-compatible prefix reconstruction**: nó minh họa 40 ID cuối
nếu giả định 80 ID kỳ vọng từng là prefix `obs-0`…`obs-79`. Test cũ chỉ lưu số
80 nên không có bằng chứng để khẳng định đó là 40 ID lịch sử thực tế; expected
historical ID set được ghi là UNKNOWN.

Trong phép dựng lại prefix nói trên, cả 40 ID được sinh bởi cùng vòng lặp
fixture `range(120)`, thuộc Da Nang, có quality hợp lệ, không bị loại khỏi
cohort; hiện chia vào train/validation/test lần lượt 25/6/9. Không có nhóm nào
bị thêm do một rule eligibility mới.

## Contract, version và lịch sử

- Cohort schema hiện tại: `avm-snapshot-cohort-v1`.
- EDA schema hiện tại: `avm-snapshot-eda-v1`.
- Fixture: hàm Python tổng hợp trong test; không có version/manifest riêng.
- `git log` và `git ls-files` không có revision tracked cho test, fixture,
  cohort builder hoặc EDA script trong working tree. Vì vậy không thể chứng
  minh 80 từng là fixture contract hay xác định lúc nào fixture có 120 dòng.
- Phase 1 không sửa các đường dẫn này; tuy nhiên lịch sử trước Phase 1 cũng
  không thể xác nhận từ Git hiện có.
- Intended semantics hiện tại: trường tổng `rows` của EDA đếm mọi input row;
  split drift dùng cohort B đủ điều kiện, còn A là tập con đầy đủ các feature.

## Sửa và kiểm tra

`tests/test_snapshot_eda.py` nay kiểm tra `result["rows"] == len(rows)`, tập ID
trong các partition B khớp tập input đủ điều kiện ở fixture này, và tổng kích
thước partition B bằng `cohort["eligible_rows"]`. Các assertion drift hiện có
được giữ nguyên. Targeted test sau sửa: `tests/test_snapshot_eda.py` — 1 passed.

Artifact `cohort_trace.json` lưu ID input hiện tại, phép dựng lại 40-ID có gắn
nhãn giả định, exclusion/partition reasons, schema versions và SHA-256 các file
liên quan để có thể đối soát.
