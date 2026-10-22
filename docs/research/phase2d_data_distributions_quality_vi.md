# Phase 2D — phân phối dữ liệu và chất lượng

## Phạm vi và bảo vệ target

Anchor corrected T00 lấy từ `reports/avm/coordination_v115/luna_delivery/24_full_feature_version/run_task24_full_feature_v1_luna/observations.json`, SHA-256 `b401776128e2be450705ed758f3c870c5adf172aa2feb806c17ca5697f85a5a4`. Cohort là 6.263 dòng: train 4.072, validation 949, test 1.242. Train-ID SHA-256 canonical là `ef5d6ac912c3f6d51d57bfd72c9fd94a712859404efbdcf734373131250fd7a3`; fold manifest file SHA-256 là `549c3f8818277c2eede23d5dd9a7a2fb99fd8f68ea584f53c49c1cd49b213856`.

Target asking-price chỉ đọc từ source labels được protocol ghim, lọc đúng 4.072 train IDs trước khi giải mã target. Loader giải mã 4.072 target train, bỏ qua 949 target validation và không mở query/test label source. Target semantics là asking-price proxy, không phải transaction price. Tất cả bảng máy đọc được ở `reports/avm/phase2d_data_eda/run_20261011/`.

U0 covariates có 5.021 dòng train+validation (4.072/949); U0 không có test partition đã ghim nên không ghép U0 vào mẫu số 6.263 của corrected T00.

## Target và giá trên diện tích ghi nhận

| Thống kê train | Giá hỏi, VND |
|---|---:|
| P01 / P05 | 0,924 tỷ / 1,41 tỷ |
| Median / P75 | 3,95 tỷ / 6,70 tỷ |
| P95 / P99 | 17,0 tỷ / 36,415 tỷ |
| Min / Max | 206 triệu / 180 tỷ |

Phân phối giá gốc có moment skew 7,436; log giá có mean 22,183, SD 0,753 và moment skew 0,553. Theo các khoảng mô tả: dưới 1 tỷ 63; 1–3 tỷ 1.312; 3–5 tỷ 1.137; 5–10 tỷ 1.042; 10–20 tỷ 377; từ 20 tỷ 141. Hai quan sát vượt 100 tỷ; 41 quan sát thấp hơn P01 và 41 cao hơn P99. Đây là cờ rà soát theo ngưỡng, không phải lỗi đã xác nhận.

City có phân bố rất khác nhau về cỡ mẫu và giá. Train có Hanoi 1.099, Da Nang 684, Binh Duong 657, Ho Chi Minh City 558. Median giá tương ứng lần lượt là 7,20; 4,09; 2,45; 5,85 tỷ VND. Median tỷ lệ giá hỏi chia cho `area_m2` ghi nhận là khoảng 83,59; 68,00; 42,57; 75,60 triệu VND trên mỗi đơn vị diện tích ghi nhận. Chỉ số sau không xác minh `area_m2` là diện tích thông thủy, tim tường hay diện tích đất; vì vậy cần gọi là tỷ lệ dẫn xuất, không phải định giá chuẩn theo m².

## Quan hệ số học, cấu trúc và GEO

Pearson giữa log giá train và `area_m2` là 0,746 (n=4.072), với bedrooms 0,615 (n=3.679) và bathrooms 0,547 (n=3.496). Tương quan Spearman lần lượt 0,766, 0,585 và 0,502. Tương quan city-centered Pearson vẫn gần tương tự cho cấu trúc: 0,745, 0,589 và 0,562. Đây là quan hệ mô tả; không kiểm soát project, nguồn tin, các thuộc tính còn thiếu hoặc selection nên không diễn giải là tác động.

Bedrooms–area có Pearson 0,768 (n=3.679); bathrooms–area 0,718 (n=3.496). Log area–log asking-price tương quan 0,792. Log area–log(asking-price/recorded area) tương quan 0,385, có phần cơ học do area nằm ở mẫu số.

Phân binned theo quantile area không hoàn toàn đơn điệu: median asking price tăng từ 1,80 tỷ ở bin 24–43,8 lên 2,80 tỷ ở 44–50,7, rồi giảm nhẹ về 2,59 tỷ ở 51–56,8 trước khi tăng ở các bin lớn hơn. Median log tỷ lệ giá/area cũng thay đổi không đơn điệu. Vì vậy không xem tương quan đơn hoặc một xu thế tổng thể là quan hệ ổn định trong mọi vùng. Decile/categorical bins cho toàn bộ numeric feature được lưu trong `quality/record_review_queue.json`.

Các tương quan GEO pooled với log giá gồm malls 0,485, cultural POIs 0,465, schools 0,438 và hospitals 0,403. Sau khi trừ trung bình trong từng city, hệ số tương ứng là 0,330, 0,336, 0,253 và 0,246. Với `distance_coast_m`, pooled tương quan với longitude là -0,909; city-centered giảm còn -0,736. Các ví dụ này cho thấy quan hệ pooled có thể chứa khác biệt địa lý/city; chúng không xác nhận giá trị feature là nguyên nhân hay độc lập với city. Bảng đủ trường và n được lưu ở `quality/record_review_queue.json`.

Trong train, area có đủ 4.072 dòng, median 67,2, P95 139,45, P99 250,29 và max 500. Bedrooms hiện ở 3.679/4.072 dòng, median 2; có 4 giá trị bằng 0 và 2 trên 5. Bathrooms hiện ở 3.496/4.072, median 2; có 3 giá trị trên 5. Diện tích trên 300 có 21 dòng. Đây là đếm theo ngưỡng khám phá, không tuyên bố các listing đó sai.

Trong toàn cohort corrected T00, area hiện đủ 6.263; bedrooms 5.643; bathrooms 5.367. GEO strict overlay có 5.434 cặp tọa độ hữu hạn/6.263: train 3.527/4.072, validation 825/949, test 1.082/1.242. Đây là availability của cặp finite trong overlay; không chứng minh geocode hợp lệ theo nguồn hoặc tọa độ đúng cho listing. Tọa độ quan sát có latitude 10,38192–21,12502 và longitude 105,50578–109,23901. Các trường GEO số học được lập thống kê riêng theo các đường dẫn `geo.geo_features.*.value`; không coi ID, timestamp, trường provenance hoặc con số trong bằng chứng nguồn là biến số đo.

Trong các field GEO được ghim, số 0 có thể là giá trị hợp lệ của số tiện ích trong bán kính: urban rail stations 3.738/5.434 bằng 0; malls 1.179; parks 679; hospitals 603; schools 540; cultural POIs 575; road density 581. Distance-to-lake bằng 0 ở 50 dòng có tọa độ; cần xem nguồn/geometry nếu đánh giá từng dòng. Area không có giá trị 0; bedrooms có 4 giá trị 0 và bathrooms không có giá trị 0 trong train. Null/không có cặp tọa độ là trạng thái khác với số 0. Báo cáo không suy ra nguyên nhân mất tọa độ từ null. GEO source/provenance và stage coverage được Luna A lập bảng riêng.

Trong 20 trường số được kiểm tra trên train (3 cấu trúc + 17 coordinate/GEO), không thấy giá trị âm hoặc trường hằng; bedrooms có 8 giá trị rời rạc (0–7), bathrooms 6 (1–6). Số tiện ích có nhiều số 0 nhưng khác nhau về số mức duy nhất (ví dụ malls 18 mức, hospitals 43, cultural POIs 97); không coi zero/low variance là lỗi nếu không có quy ước nguồn cho trường đó. Tương quan số có |Pearson|≥0,8 xuất hiện ở cặp `distance_coast_m`–longitude (n=3.527): -0,909 pooled, -0,736 sau city-centering. Đây là redundancy địa lý có thể do cấu trúc vị trí/city; cần tính đến khi diễn giải tương quan.

### Project và city-district support (train only)

Trong 3.958 dòng train có project ID, có 818 project ID duy nhất: support 1 ở 262 project, support 2–4 ở 283, support ≥5 ở 273. Median độ lệch chuẩn nội-project của log(tỷ lệ giá hỏi/diện tích ghi nhận) là 0,0618 ở các project có từ hai dòng. Trong 4.050 dòng có district, có 88 tổ hợp city–district: support 1 ở 10, 2–4 ở 16, ≥5 ở 62; median độ lệch chuẩn nội-city-district của log tỷ lệ là 0,2147. Đây là mô tả train; những dòng trong cùng nhóm không phải các quan sát thị trường độc lập, không phải donor-quality score và không chứng minh đơn vị/định nghĩa nhóm đúng.

Trong 273 project có support train ≥5 (2.907 dòng), tương quan sau khi demean theo project giữa log area và log asking-price là 0,931; giữa log area và log tỷ lệ giá/area là 0,028. Đây là within-project association trên các dòng lặp nhóm, không phải hiệu ứng độc lập. Nó gợi ý rằng diện tích có quan hệ với tổng giá trong cùng project, còn giá trên diện tích ghi nhận thay đổi ít tuyến tính theo area trong mẫu nhóm này; vẫn chịu ảnh hưởng chất lượng dữ liệu và không xác nhận area basis.

## Chất lượng dữ liệu và cờ rà soát

Anchor có 6.263 observation ID duy nhất. Có 6.263 source-listing-ID entries nhưng 6.105 ID khác nhau; có 42 listing ID lặp (một ID lặp nhiều nhất 36 lần). Có 6.263 dòng property cluster ID nhưng 6.034 cluster khác nhau. Trong 42 nhóm listing-ID lặp, các giá trị city, district, project ID và property cluster nhất quán bên trong từng nhóm; không thấy nhóm lặp nào có khác biệt ở các trường này. Điều đó làm giảm bằng chứng cho mismatch district/project trong nhóm này, nhưng không phân biệt repost với observation history và không chứng minh bản tin đúng. Các nhóm source-listing lặp và các dòng vượt percentile/structural cutoffs có danh sách ID trong `quality/record_review_queue.json`/`.csv`; status của chúng là chưa rà soát source. Không có kết luận loại bỏ hay sửa.

Metadata `quality_reason` gồm 669 dòng `coordinate_not_valid` và 5.594 `UNKNOWN`; `price_quality` là `valid` cho 5.021 dòng và `UNKNOWN` cho 1.242 dòng test. GEO overlay không có cặp tọa độ ở 829 dòng, nhiều hơn số `coordinate_not_valid`; hai tổng này chưa được đối chiếu theo ID nên chênh 160 không được gán nguyên nhân. `UNKNOWN` không được diễn giải là đạt hay không đạt quality. Quality queue dùng train P01/P99 của asking price (923,55 triệu và 36,415 tỷ VND) và tỷ lệ giá/diện tích ghi nhận (18,52 triệu và 225,30 triệu VND trên một đơn vị diện tích chưa được xác minh) để gắn cờ 145 dòng train/anchor. Ngưỡng này là màn lọc khám phá; không tương đương semantic audit. Các ID chưa đối chiếu listing/source, nên giá trên 100 tỷ, tail, diện tích trên 300, phòng ngủ bằng 0/>5, phòng tắm >5 và listing ID lặp đều để trạng thái “chưa rõ”; không loại bỏ, winsorize hoặc sửa số liệu.

Các tỷ lệ `area_m2`, bedrooms, bathrooms, project ID và GEO theo train/validation/test có trong `structural/summary.json`, `numeric_geo/summary.json`, `shift/summary.json`. Project ID có mặt ở 3.958/4.072 train, 901/949 validation và 1.165/1.242 test; đây là count có ID, không phải phép đo project novelty. Phân bố city được liệt kê theo split; đây là khác biệt composition train/validation/test trong cùng một nguồn T00, không phải thay đổi giữa các nguồn thị trường hay đánh giá temporal generalization. U0 chỉ có train+validation (5.021) và không có test; vì vậy không so sánh U0 với corrected T00 trên denominator 6.263. Tất cả summary shift là covariate-only, không sử dụng target validation/test. Stage-linked reason inventory và novelty/category coverage được Luna A lập riêng.

## EDA v1 và giới hạn

Kiểm kê EDA v1 đầy đủ trong phạm vi run ghim có 36 file (8 hình, 25 CSV, 3 metadata/code files), xem [bản kiểm toán](phase2d_eda_v1_audit_vi.md) và `eda_v1/inventory.json`. EDA cũ mô tả core-v4/candidate; cỡ B trùng corrected T00 nhưng không được coi là ID parity. Một số phép tính ở đây tương tự các câu hỏi v1 nhưng chạy trên corrected T00 và dùng nguồn labels train đã ghim.

Không tính residual, không phân loại lỗi bằng residual, không thay đổi nguồn, không loại dòng, không sửa parser/adapter/model. Queue chứa ID và covariate/target train phù hợp để rà soát; nó chưa cung cấp row-level source proof cho tail, duplicate/repost hay GEO issue. Cần đối chiếu snapshot/listing và unit semantics trước khi gắn nhãn `DATA_ERROR`.
