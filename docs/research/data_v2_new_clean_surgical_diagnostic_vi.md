# Data v2 — diagnostic nhanh cho `new_clean_1031`

**Trạng thái:** `NO_PIPELINE_BLOCKER — BASELINE_FROZEN — COMPARABLE_RESEARCH_UNBLOCKED`  
Phạm vi chỉ là OOF train của Data v2: old overlap 4.072, new clean 1.031 và new proxy 2.972 dòng. Không đổi cohort, folds, labels hay baseline; không mở target validation/test và không dùng residual để sửa hoặc loại dòng.

## Kết quả so sánh

| Nhóm | N / clusters | Reference-only MAPE | T00 OOF MAPE | Reference cùng project | Reference support median (P10–P90) |
|---|---:|---:|---:|---:|---:|
| Old overlap | 4.072 / 3.921 | 11,42% | 10,83% | 91,92% | 11 (2–52) |
| New clean | 1.031 / 954 | 174,48% | 149,30% | 87,10% | 11 (2–62) |
| New proxy | 2.972 / 2.922 | 12,00% | 11,27% | 93,71% | 16 (3–60) |

“Reference cùng project” là tỷ lệ OOF queries có fallback `project`. Support là số cluster trong cell tham chiếu đã chọn; đây không phải số comparable tương tự về mặt cấu trúc. Feature `project_cluster_count_log1p` là project support covariate riêng.

### Feature coverage / missingness

Tỷ lệ available trên các input của T00:

| Nhóm | Area | Bedrooms | Bathrooms | Project ID | District | GEO có ít nhất một trường | GEO 15/15 đầy đủ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old overlap | 100% | 90,35% | 85,85% | 96,91% | 97,03% | 97,37% | 97,37% |
| New clean | 100% | 88,46% | 79,63% | 94,08% | 97,09% | 100% | 100% |
| New proxy | 100% | 91,22% | 85,94% | 97,64% | 80,45% | 93,27% | 93,27% |

Mỗi query có đủ bốn biến reference trong ma trận T00; 34/34 logical slots có cùng schema. New clean có support project outer-fit bins `0: 133`, `1–2: 116`, `3–5: 156`, `6+: 626`; old overlap lần lượt `329, 450, 626, 2.667`; new proxy `187, 251, 358, 2.176`. Vì vậy new clean có coverage project/support thấp hơn nhẹ old overlap, nhưng không cho thấy thiếu reference hoặc GEO diện rộng.

### Composition và phần đuôi lỗi

- Cả ba nhóm đều chỉ có source `batdongsan`; không thể ước lượng chênh lệch giữa nguồn.
- New clean có 7 city, 406 project có ID; city lớn nhất là Hanoi 324/1.031 (31,43%). Old overlap có 25 city/818 project; new proxy 38 city/616 project. New clean tập trung địa bàn hơn, nhưng không bị chi phối bởi một project (project lớn nhất 2,04% rows).
- Median `area_m2`: new clean 70,0; old overlap 67,2; new proxy 62,0. Median asking-price: 4,05; 3,95; 2,725 tỷ VND. Median asking-price/recorded-area: 58,67; 61,76; 47,90 triệu VND trên mỗi đơn vị diện tích ghi nhận. P99 price của new clean là 47,1 tỷ so với 36,41 tỷ ở old overlap; tỷ lệ này không xác minh area basis.

| Nhóm | Model MdAPE | P90 / P95 APE | Model APE >50% / >100% | Reference APE >50% / >100% |
|---|---:|---:|---:|---:|
| Old overlap | 6,78% | 23,71% / 33,62% | 75 / 15 | 115 / 33 |
| New clean | 12,12% | 34,93% / 43,89% | 40 / 11 | 62 / 16 |
| New proxy | 6,91% | 25,11% / 35,77% | 61 / 10 | 82 / 22 |

## Kết luận và next step

Missingness và reference coverage không giải thích được một mình mức lỗi ở `new_clean_1031`: diện tích và cả 15 GEO inputs đều có, project reference áp dụng cho 87,10%, support median ngang old overlap, nhưng MAPE và phần đuôi vẫn lớn hơn rõ. Đây là dấu hiệu population mới khó hơn cho baseline/reference hoặc có một số case cực khó; diagnostic này không phân biệt được hai nguyên nhân và không phải bằng chứng dữ liệu sai.

Không có pipeline blocker. Data v2 cohort/folds và T00 baseline được giữ nguyên làm control. Không dòng nào bị loại hoặc sửa theo lỗi dự báo. Tiếp tục ngay adaptive subject–donor comparable preflight; không dùng nhóm này để tune hay đặt promotion threshold.

## Reproducibility pins

- Diagnostic code: [script](../../scripts/analyze_data_v2_new_clean_surgical.py).
- Machine-readable result: [JSON](../../reports/avm/data_v2/run_20261012/baseline_attempt_001/surgical_diagnostic_attempt_001/new_clean_surgical_diagnostic_v1.json), SHA-256 `fe3fd515cbe52c830241e686058f6d6ae545cdcb10022fdd2df8a615dc1d4869`.
- Data v2 cohort manifest SHA-256 `5ade98877b4e98d673c338771e159a2a5cb6f6fa62a71d936ce15c26d2754086`; development rows `14fe3fa2aa9eafc1d209819e51943865d72033a0a73a24db437ccb464cc51c2d`; folds `f94a4c3ae7bce86ad261a602a95627d1a25fc3cb21e89870da820f2208a9eb16`.
- Baseline fit manifest SHA-256 `7e5b30898ce0bc64844f17cac847ce08825fa9a6e7de496088fc2b60d432d2a4`; train-only scored OOF `03cd7cf01b6836630be53422cc67e3b2595d8448fc110785829dda475edd4cae`; post-fit replay review `87fb160a7041ff584ef947bbaf8c0c261242dea7fcd36a55e986f40b398ee9f1`.
- Ruff passed for the diagnostic script. The script verified all pinned hashes, exact group IDs/counts, reference-to-query alignment across five saved fold states, and the existing independent post-fit replay PASS.
