# Kiểm kê và rà soát EDA v1

## Phạm vi

Rà soát toàn bộ thư mục run đã ghim `reports/avm/coordination_v115/eda_core_v4/run_20261006T085744Z`: 36/36 tệp được lập chỉ mục, gồm 8 hình PNG, 25 bảng CSV và 3 tệp khác (manifest, summary, mã nguồn). Chi tiết tên cột, số dòng, kích thước và SHA-256 nằm trong [inventory.json](../../reports/avm/phase2d_data_eda/run_20261011/eda_v1/inventory.json). Census rộng hơn của `reports/avm` đếm 5.291 tệp: 585 PNG, 366 SVG, 317 CSV và 2.899 JSON; 121 tên tệp chứa `EDA`, còn 569 đường dẫn khớp từ khóa EDA/drift/missingness/covariate/plot/figure. Mỗi 569 đường dẫn được lập chỉ mục metadata; 36 tệp trong run ghim được kiểm toán nội dung/metadata, 533 còn lại chỉ có metadata đường dẫn và được ghi `UNKNOWN_UNREVIEWED_PATH_ONLY`. Census này không được tính là kiểm toán nội dung các tệp chưa đọc.

Các nhóm ngoài phạm vi được ghi cùng số lượng trong inventory: 61 intermediate `offline_avm_*_eda.json`; 18 artifact dưới `eda_error_f0_v1` là phân tích model-error/residual; 133 artifact `TASK_04*_eda` là task cũ/OOF/error với scope khác; 27 tệp city/regional snapshot v1.13/v1.14; 11 hình EDA sinh cho deck TASK27. Những artifact này được loại khỏi EDA thuần dữ liệu vì lặp/intermediate, model error, regional/old snapshot hoặc slide output; không khẳng định đã đọc nội dung từng artifact. Phase 2B và Phase 2C cũng được tách khỏi đây.

Run gốc tự mô tả là EDA mô tả trên pinned v1.14 candidate và core cohort, `EDA_READY_FOR_LEADER_REVIEW`, không phải bản phát hành chính thức v1.15. Kích thước candidate là 11.495 dòng; cohort B có 6.263 dòng với train/validation/test 4.072/949/1.242. Các số đếm trùng kích thước cohort corrected T00, nhưng kiểm kê này không khẳng định hai cohort có cùng toàn bộ ID.

## Ma trận rà soát A–G

| Nhóm | Tài sản chính | Kết quả trong run lịch sử | Cách dùng và khoảng trống |
|---|---|---|---|
| A. Phạm vi, lineage | `manifest.json`, `eda_summary.json`, `eda_core.py`, kiểm tra A/B và cluster | Cohort B 6.263; candidate 11.495; joins và partitions được summary báo đã reconcile | Giữ làm chứng cứ lịch sử có hash. Không chứng minh pipeline hiện tại chạy lại hoặc trùng ID với corrected T00. |
| B. Giá | Hình 01–03, `train_b_price_by_city.csv`, `train_b_price_by_city_district.csv` | Median asking price train B 3,95 tỷ VND; median theo city khác nhau; Hanoi cao nhất trong nhóm city có n≥30, Binh Dinh thấp nhất | Chỉ là asking price, không phải giao dịch. Derived VND / recorded `area_m2` không xác nhận area basis. City khác nhau về thành phần, project và diện tích; không suy ra hiệu ứng nhân quả của city. |
| C. Cấu trúc và phân phối | Hình 04; area bins; covariate quantiles; categorical distributions; city-area subset | Train B có area cho 4.072 dòng; bedrooms thiếu 393, bathrooms thiếu 576 | Giữ mô tả phân phối; không xác nhận từng giá trị đúng. Bins dùng train A, cần giữ chú thích này. |
| D. Thiếu và ngoại lệ phạm vi | Hình 06; missingness theo city/partition; train-B-only patterns; district withheld; exception labels | District thiếu 130/4.072 train B; B có các dòng mà A loại do district/bedrooms/bathrooms thiếu | Missingness không đồng nghĩa lỗi. Nguyên nhân parser/policy chỉ kết luận bằng trace gắn ID ở audit stage Phase 2D. |
| E. Dịch chuyển covariate | Hình 05 và 07; drift city, quantiles, discrete, missingness | Summary báo không kích hoạt các cảnh báo theo ngưỡng city share, area median ratio và missingness của run | Giữ là mô tả các split cố định. Các ngưỡng là kiểm tra chẩn đoán, không chứng minh ổn định theo thời gian. Không dùng target validation/test. |
| F. Project và support | Hình 08; project distribution/concentration/support/join; cluster listing counts | Run lưu coverage join và phân bố support theo partition | Đây là thống kê cohort lịch sử, không phải donor pool T00 hiện tại. Lặp listing/cluster chưa tự chứng minh dữ liệu sai. |
| G. Chất lượng nguồn/candidate | Quality class, source-quality class, crosswalk, exception tables | Summary giữ 829 core-only exceptions cùng nhãn chất lượng nguồn ban đầu | Giữ làm hàng đợi rà soát, không gán lại nhãn hoặc loại dòng nếu thiếu chứng cứ nguồn theo từng bản tin. |

Target scope được summary gốc ghi rõ: chỉ giải mã 4.072 target train B; validation 949 và test 1.242 không giải mã target; candidate target không giải mã; không winsorize hay loại outlier. Phần này được giữ nguyên khi diễn giải các bảng cũ.

## Cách nối với Phase 2D

Các hình và bảng v1 hữu ích để biết câu hỏi nào đã được khảo sát và tránh vẽ lại cùng biểu đồ. Tuy nhiên, chúng thuộc snapshot core-v4/candidate cũ. Phase 2D hiện tại tính thống kê covariate trên corrected T00 đã ghim riêng, chỉ dùng target train 4.072 dòng. Không dùng lại số liệu cũ như kết quả corrected T00; nơi cohort size trùng nhau, coi đó là khớp kích thước cho đến khi ID hashes xác nhận.

Không kết luận “giá bất thường” chỉ từ percentile hoặc tỷ lệ giá/diện tích. Tail có thể là hợp lệ; cần chứng cứ listing/source, unit và area basis để phân loại lỗi. Không dùng residual hoặc quality label cũ để sửa dữ liệu.


## Triaged l?ch s? ngo?i run ghim

?? tr?nh g?i c? c?y report l? ??? audit s?u?, inventory broad-scope lo?i ch?nh th? m?c Phase 2D hi?n t?i v? ghi nh?n 558 ???ng d?n l?ch s? c? t? kh?a EDA/drift/missingness/covariate/plot/figure. Metadata/hash triage ph?n lo?i: 44 file c?a `04_eda` g?c; 45 file refresh `TASK_04_eda`; 90 file c?a ba version `24_eda_figures`; 66 summary offline/regional/v040; 37 file d??i c?y pinned core-v4; 1 summary TASK24 target-safe; 99 file error/OOF/presentation; 52 b?n submission; 11 prompt/handoff; 2 cleanup; 2 ghi ch? mentor; 3 model-SHAP; 1 ch?a ph?n lo?i. ??y l? s? file, kh?ng ph?i s? ph?n t?ch ??c l?p.

Trong 558 file, SHA-256 fresh c? 356 payload kh?c nhau; 98 nh?m hash tr?ng ch?a 202 b?n sao d?. C? 283 ???ng d?n thu?c c?c h? data-EDA l?ch s? k? c? b?n sao; con s? n?y ??m file, kh?ng ph?i 283 ph?p ph?n t?ch ??c l?p. Ph?n l?n b?n sao l? chart core-v4 ???c ch?p v?o ba g?i TASK26 v? b?ng/h?nh chuy?n sang slide; inventory li?n k?t t?ng ???ng d?n trong `eda_v1/broad_triage.json`. M?i candidate c? lo?i file, schema/header khi ??c ???c, hash, run/scope keys c? s?n v? quy?t ??nh s? d?ng. H?ng thi?u ngu?n metadata kh?ng ???c g?n purpose/finding gi? ??nh.

?? r? metadata/summary c?a hai run EDA l?ch s?, ba figure index 24-EDA v? schema/scope c?a c?c offline/regional summary. 60/61 file `offline_avm_*_eda.json` ??c ???c: 49 khai b?o `evaluation_scope=diagnostic_current_crawl_not_deployment_validation` v? `trusted_time_only`; 11 schema r?t g?n kh?ng c? hai kh?a n?y. M?t file (`reports/avm/offline_avm_20260923T062948476927Z_eda.json`) ch? ch?a whitespace n?n kh?ng parse ???c; v?n gi? file/hash trong triage v?i tr?ng th?i l?i. Nh?ng snapshot crawl/city n?y kh?ng c?ng cohort v?i corrected T00. C?c k?t qu? v? target-derived t?m t?t c? ch? ???c tr?ch theo `evaluation_scope`, input v? cohort ghi ngay trong artifact; kh?ng d?ng ch?ng nh? k?t qu? hi?n t?i.

Run core-v4 36 h?nh/b?ng ? tr?n l? ph?n duy nh?t ???c r? n?i dung t?i s?n A?G theo t?ng file trong task n?y. Broad triage kh?ng ??c t?ng h?nh ho?c t?i ph?n t?ch m?i b?ng ? 558 ???ng d?n. C?c nh?m c?n l?i c? th? xem ???c metadata/hash ho?c ???c ph?n lo?i theo th? m?c, nh?ng ch?a c? content review ??c l?p t?ng bi?u ??/b?ng; kh?ng l?y ?triaged? l?m ??ng ngh?a ?validated?.
