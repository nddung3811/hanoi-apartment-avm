# Đánh giá chẩn đoán theo thời gian thu thập

Thực hiện ngày 30/11/2026 bằng dữ liệu thật đã lưu tại máy, với seed 42 và các cấu hình mô hình cố định. Mục tiêu là kiểm tra giao thức chia tập, chọn mô hình bằng validation và đánh giá một lần trên test của cùng đợt thu thập.

## Nguồn dữ liệu và phạm vi

Nguồn là `batdongsan-national-avm-v1.14-7d7d647d6e59/modeling_dataset.json`, có 11.495 observations toàn quốc. Lọc `city=Hanoi` và `observed_at_provenance=crawler_acquisition_time` còn 2.468 observations. Điều kiện `clean` cho eligibility/target, nhóm tài sản có định danh, giá và diện tích dương cùng core features đầy đủ tạo 1.671 observations đủ điều kiện mô hình hóa.

Tập này dùng target **tổng giá chào bán VND**. Features gồm diện tích, số phòng ngủ, số phòng tắm và quận. Median theo quận được tính từ train; bộ mã hóa và preprocessing của mô hình học được fit trong pipeline trên train.

| Định danh | SHA-256 |
| --- | --- |
| File nguồn | `77fa3a0388ad2fe33fb09b0f4e1988dd667f93fb3bee52c6a4cb7e4454a7ac35` |
| Cohort đủ điều kiện | `c8eb92d9c120ed0b32de312352af30c97d1450afaa84fc6e3a091da20694a7db` |
| File manifest khóa trước fit | `7426a307f79c48ab1a2f401aa1008392c95b90b51b2087f33cb5e71420991229` |

## Chia tập cố định

Chọn tỷ lệ yêu cầu 70/15/15 theo thời gian thu thập. Nhóm tài sản xuất hiện ở tập muộn hơn bị purge khỏi tập sớm hơn. Manifest được tạo trước khi chạy bất kỳ mô hình nào, rồi được đọc lại và đối chiếu fingerprint khi training.

| Phần | Observations sau purge | Nhóm tài sản |
| --- | ---: | ---: |
| Train | 1.159 | 1.154 |
| Validation | 251 | 251 |
| Test | 251 | 250 |

Có 10 observations bị purge khỏi train và 0 khỏi validation. Cả ba cặp tập đều có 0 nhóm tài sản giao nhau và 0 khóa `(source, source_listing_id)` giao nhau. Validation bắt đầu `2026-09-20T20:44:04.834056+00:00`; test bắt đầu `2026-09-20T21:27:24.701811+00:00`.

## Chọn mô hình bằng validation

Các hyperparameter dùng đúng cấu hình hiện hành trong `model_adapters.py`. Không chạy tuning sau khi xem test.

| Mô hình | Validation MAE, tỷ VND | Validation MdAPE |
| --- | ---: | ---: |
| Median đơn giá toàn train | 2,2212 | 20,3010% |
| Median đơn giá theo quận | 1,5334 | 14,2462% |
| Ridge trên log tổng giá | 2,0870 | 16,1383% |
| HistGradientBoosting trên log tổng giá | **1,5118** | **12,1076%** |
| RandomForest trên log tổng giá | 1,5909 | 13,7215% |

HistGradientBoosting được chọn bằng validation MAE, sau đó fit lại trên 1.410 observations train + validation. Chỉ mô hình được chọn được tính metric trên 251 observations test.

| Metric test của mô hình được chọn | Kết quả |
| --- | ---: |
| MAE | 2.117.589.807 VND |
| RMSE | 5.954.816.605 VND |
| MdAPE | 12,0877% |
| RMSLE | 0,23031 |
| R² | 0,69769 |

MdAPE là median absolute percentage error. Các metric này không cung cấp MAPE của lần chạy.

## Tái lập

Môi trường chạy gồm Python 3.12.10, scikit-learn 1.9.1, NumPy 2.5.3 và DuckDB 1.5.5. Với đúng file nguồn, đặt `DATASET` và `RUN_DIR` tới dữ liệu local và thư mục kết quả mới rồi chạy từ repo root.

```bash
python -m scripts.run_offline_avm_experiment --input "$DATASET" --city Hanoi --trusted-time-only --validation-share 0.15 --test-share 0.15 --split-manifest "$RUN_DIR/split.json" --freeze-only
python -m scripts.run_offline_avm_experiment --input "$DATASET" --city Hanoi --trusted-time-only --validation-share 0.15 --test-share 0.15 --split-manifest "$RUN_DIR/split.json" --models B0_global_median_unit_price B1_district_median_unit_price B2_ridge_log_price B3_hist_gradient_boosting B4_random_forest --seed 42 --reports-dir "$RUN_DIR"
```

Manifest đầy đủ và báo cáo máy tạo được giữ trong thư mục chạy local. Bản ghi, định danh nguồn và nội dung tin rao không được kèm báo cáo tổng hợp này.

## Giới hạn diễn giải

Cohort đủ điều kiện có timestamp từ `2026-09-20T16:46:32.950639+00:00` đến `2026-09-21T16:09:44.918505+00:00`, dưới 24 giờ. Kết quả là chẩn đoán theo thứ tự crawl; cần dữ liệu giai đoạn sau để đánh giá khả năng dự báo thị trường tương lai. Property-cluster separation phụ thuộc chất lượng identity của dataset nguồn.

Nghiên cứu ExtraTrees/U1 trước đó dùng log đơn giá, bộ feature rộng hơn và cohort khác; MAPE 8,742734% trong tài liệu lịch sử thuộc giao thức đó. Không so trực tiếp MAPE lịch sử với MdAPE của lần chạy này. Việc đánh giá mới giữ riêng scope, target, features và manifest để truy vết được kết quả.
