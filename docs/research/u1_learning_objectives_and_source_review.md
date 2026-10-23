# Rà nguồn và thử mục tiêu học phù hợp MAE

Lần thử ngày 30/11/2026 giữ manifest `f281694edc981eb64c8945e99cb9dee133312b01114a4f651d5492dc6561d1fa`, gồm 6.350 train, 1.361 validation và 1.360 test. Mọi lựa chọn dựa trên validation MAE tổng giá.

## Kiểm tra giá bất thường trong train

Đã chọn năm observations có đơn giá thấp nhất và năm có đơn giá cao nhất trong phần train, đối chiếu với snapshot nguồn hoặc evidence của unit được tách. Audit được thực hiện bằng nguồn local; không crawl và không lấy residual test làm tiêu chí chọn mẫu.

- Năm mẫu đơn giá thấp đều khớp giá và diện tích của snapshot. Ví dụ 240 triệu/31 m² xuất hiện đồng nhất ở tiêu đề, header và nội dung. Nguồn cũng ghi riêng thu nhập cho thuê 2 triệu/tháng.
- Ba mẫu đơn giá cao khác có bằng chứng khớp: một căn 35,7 tỷ/77 m² và hai unit được tách có evidence riêng 54 tỷ/117 m², 58 tỷ/121 m².
- Mẫu 250 tỷ/376,43 m² được tiêu đề và mô tả ghi rõ là penthouse với giá 250 tỷ all-in.
- Một observation loại `listing_form_proxy` có header 48,4 tỷ/90 m², trong khi nội dung quảng cáo nhiều căn và nêu căn 4 phòng ngủ. Nguồn chưa đủ để xác lập diện tích đúng của căn được báo giá; mẫu được đánh dấu cần kiểm tra lại quan hệ giá–diện tích.

Trong mười mẫu đã xem, chín có evidence tương ứng và một còn mơ hồ. Lần thử giữ nguyên nhãn và membership của các tập. Giá cao hoặc thấp tự nó chưa xác lập lỗi parse. Audit local `work/avm-u1-train-source-audit.json` giữ định danh và checksum snapshot để đối chiếu, không đưa dữ liệu tin rao lên Git.

## Review feature và mục tiêu học

U1 có vị trí, dự án, GEO, tham chiếu giá train-only và các đặc trưng phòng/diện tích. Cả bốn candidate giữ cùng feature này để đo tác động của mục tiêu học. Bộ feature hiện chưa có biểu diễn đáng tin cậy cho loại bất động sản cao cấp như penthouse hoặc quyền sở hữu đặc thù. Việc thêm chúng cần nguồn đủ độ phủ và quy tắc trích xuất được kiểm chứng.

Mục tiêu gốc là bình phương sai số log đơn giá. Nó khác với tối thiểu hóa sai số tuyệt đối tổng giá bằng VND. Chốt trước bốn candidate:

| Candidate | Mục tiêu và cách học |
| --- | --- |
| `log_ppsqm` | ExtraTrees/U1 gốc, target log(VND/m²) |
| `total_price` | ExtraTrees, target tổng giá theo tỷ VND |
| `area_weighted_ppsqm` | ExtraTrees, target triệu VND/m², trọng số diện tích chuẩn hóa bằng trung bình train |
| `absolute_total_price` | HistGradientBoosting, target tổng giá tỷ VND, loss `absolute_error`, 200 vòng, 15 leaf, L2 bằng 1 |

Các ExtraTrees giữ 320 cây, min leaf 3, max features 0.8 và seed 42. Trọng số diện tích của candidate thứ ba là một thử nghiệm weighted squared error; nó không đồng nhất toán học với loss MAE tổng giá. Candidate cuối tối ưu absolute loss trực tiếp trên tổng giá.

Reference và preprocessing được fit lại trong đúng phần train của mỗi giai đoạn. Runner tách hai lệnh `validate` và `evaluate`; lựa chọn và checksum code/nguồn được khóa trước lệnh evaluate. Các artifact dữ liệu, model và prediction được giữ local.

## Kết quả validation và bước hiệu chỉnh

| Candidate | MAE validation, triệu VND | MAPE | MdAPE |
| --- | ---: | ---: | ---: |
| Log đơn giá U1 gốc | 486,744 | 9,18742% | 5,93098% |
| ExtraTrees tổng giá | 533,404 | 9,79732% | 5,96362% |
| Đơn giá với trọng số diện tích | 504,418 | 9,56056% | 5,95094% |
| HGB absolute loss tổng giá | 540,551 | 10,17584% | 6,42988% |

Bốn candidate không tìm được cách học vượt baseline theo MAE validation. Trước khi chấm test, tiếp tục thử một tham số hiệu chỉnh đầu ra trong khoảng `[0.95, 1.05]`. Nghiệm MAE là weighted median của tỷ lệ giá thật/giá dự báo trên validation với trọng số bằng giá dự báo, rồi chiếu vào khoảng đã chọn.

Hệ số được chọn là `0.9981088458464884`. Validation MAE đạt 486,503 triệu VND, MAPE 9,16362%, MdAPE 5,95889%. Mức giảm MAE chỉ khoảng 0,05%, đồng thời MdAPE tăng nhẹ. Bước này là lựa chọn tham số từ validation, chưa có bằng chứng cải thiện đáng kể ngoài cohort.

Lựa chọn hiệu chỉnh được lưu trước lần fit cuối, sử dụng checksum manifest, các nguồn đầu vào, dự báo validation và code. Chỉ candidate đã hiệu chỉnh được chấm test; bốn candidate ban đầu dừng ở validation.

## Test sau khi khóa lựa chọn

| Metric | U1 trên cùng split trước hiệu chỉnh | U1 với hệ số chọn từ validation |
| --- | ---: | ---: |
| MAE tổng giá | 723.641.563 VND | 723.938.662 VND |
| MAPE | 9,627300% | 9,599079% |
| MdAPE | 6,245391% | 6,093111% |

MAE tăng 297.099 VND, khoảng 0,041%. Hiệu chỉnh cải thiện hai metric phần trăm nhưng chưa giảm metric chính MAE trên test. Lần thử không chứng minh được lợi ích MAE ngoài validation. Kết quả được giữ nguyên sau đánh giá, không chọn lại hệ số bằng test.

Selection SHA-256 `f15701d26feec04ff6919f12af83befc204ebf19826c7f9cb79a0d6cbcc3ce62` được xác minh nguyên vẹn sau đánh giá. Đã tính lại MAPE, MdAPE và MAE trực tiếp từ 1.360 predictions; các metric khớp runner và tập ID khớp manifest. Không có mẫu test bị loại. Các thử nghiệm này chưa thay thế mô hình U1 lịch sử trong báo cáo hoặc slide.

## Tái lập

```bash
python -m scripts.run_u1_learning_review validate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --output "$RUN_DIR"
```

Lệnh evaluate kiểm tra selection và protocol, nhận đúng manifest đã dùng ở validate. Mỗi output directory chỉ được bắt đầu một lần evaluate. Test vẫn là holdout lịch sử đã từng được xem ở các nghiên cứu trước, không phải dữ liệu giai đoạn tương lai.

Để tái lập bước hiệu chỉnh sau khi hoàn tất validation của bốn candidate:

```bash
python -m scripts.refine_u1_validation validate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --original-run "$RUN_DIR" --output "$REFINED_RUN_DIR"
python -m scripts.refine_u1_validation evaluate --data-root "$DATA_ROOT" --split-manifest "$SPLIT_MANIFEST" --original-run "$RUN_DIR" --output "$REFINED_RUN_DIR"
```

Bộ test reference, U1, manifest, selection, quy đổi target và hiệu chỉnh MAE đạt 29 test pass. Artifacts lần này ở các thư mục local `work/avm-u1-alternative-learning/`, `work/avm-u1-output-refinement/`.
