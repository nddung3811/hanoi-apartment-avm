# Dự đoán giá căn hộ Việt Nam

Dự án cá nhân của Nguyễn Duy Dũng: thu thập tin rao căn hộ, chuẩn hóa giá–diện tích, nối thông tin dự án và bản đồ OpenStreetMap, kiểm soát chất lượng và dự đoán giá chào bán.

[Evaluation](docs/CURRENT_STATUS.md) · [Architecture](docs/architecture/repo_architecture.md) · [Quick checks](#quick-checks)

[Đánh giá lại ExtraTrees/U1](docs/research/u1_grouped_resplit_review.md) giữ đúng 39 trường logic và cohort 9.071 observations, với split nhóm định danh 70/15/15 cố định. Test mới đạt **MAPE 9,63%, MdAPE 6,25%, MAE 723,6 triệu VND**. Báo cáo đối chiếu đầy đủ với kết quả lịch sử trong bảng bên dưới và mô tả giới hạn của việc đổi phân hoạch.

[Chẩn đoán MAE và tuning validation](docs/research/u1_mae_diagnostics_and_validation_tuning.md) phân rã ảnh hưởng của nhóm giá cao và so sánh tám cấu hình trên cùng manifest. Cấu hình U1 gốc vẫn đạt MAE validation thấp nhất trong lưới đã thử.

[Rà nguồn và mục tiêu học](docs/research/u1_learning_objectives_and_source_review.md) đối chiếu mười mẫu train cực trị, thử học tổng giá và loss absolute error. Hiệu chỉnh đầu ra được chọn từ validation đạt test MAPE 9,599%, MdAPE 6,093%, MAE 723,939 triệu VND; lần thử chưa giảm MAE test so với U1 cùng split.

[Review feature và phân khúc giá](docs/research/u1_structural_feature_review.md) bổ sung native categories, reference residual, donor profiles và tổ hợp hai mô hình. Tổ hợp chọn trên validation đạt test MdAPE 5,900% nhưng MAE 746,338 triệu VND, nên đợt này chưa đạt mục tiêu giảm MAE holdout. Báo cáo có bảng sai số riêng từng khoảng giá.

[Chuyên gia phân khúc từ 20 tỷ](docs/research/u1_high_value_specialists.md) dùng routing từ feature/dự báo, chọn trên validation. MAE test chưa cải thiện; phân rã cho thấy train chỉ có một mẫu từ 80 tỷ và validation không có mẫu nào ở khoảng này. [Hedonic Ridge ngoại suy](docs/research/u1_hedonic_extrapolation.md) bổ sung kiểm tra theo nhóm trong train, nhưng cũng chưa giảm MAE test so nền.

## Project overview

[Audit nguồn nhóm từ 20 tỷ](docs/research/u1_high_value_source_review.md) đối chiếu 226 observations với snapshot gốc. Có 30 mẫu còn mơ hồ, chưa đủ bằng chứng thay giá hoặc diện tích; giữ nguyên cohort/split và xác minh lại kết quả validation–test từ dự báo đã lưu. [Ablation bỏ tạm 27 mẫu train](docs/research/u1_train_exclusion_ablation.md) làm MAE validation tăng ở cả U1 và tổ hợp cố định, nên tiếp tục giữ train đầy đủ.

An offline automated valuation pipeline for Vietnamese apartment asking prices. It turns listing snapshots into apartment-level observations, enriches them with project and OpenStreetMap features, groups possible reposts of the same property, and trains an ExtraTrees model on log price per square meter.

| Reported evaluation | Result |
| --- | ---: |
| Training records | 7,842 |
| Test records | 1,229 |
| Test MAPE | 8.74% |
| Test median absolute percentage error | 5.94% |
| Test MAE, total asking price | VND 504.35 million |

The reported holdout groups observations by property. Train and test share neither listing IDs nor property clusters. The model estimates advertised asking prices from an offline dataset. The test partition was used in earlier work, so the numbers describe that partition. A new out-of-time evaluation is pending. [Evaluation details](docs/CURRENT_STATUS.md#nghiên-cứu-dùng-cho-slide) · [Pipeline architecture](docs/architecture/repo_architecture.md)

### Quick checks

Run a self-contained experiment from the repository root with synthetic apartments:

```bash
uv run --locked --extra ml python -m scripts.demo_synthetic_avm
```

The demo runs a time-based split with property-cluster purging, selects a model using validation MAE, and reports its metrics on synthetic test rows.

Run the baseline and leakage tests from the repository root:

```bash
uv run --extra dev --extra ml-boost python -m pytest tests/test_baselines.py tests/test_avm_eda_leakage.py -q
```

### Fixed train/validation/test protocol

The offline runner defaults to chronological 70/15/15 boundaries before purging property clusters that reappear in later partitions. Actual partition sizes can shrink after purging. Freeze the cohort and split once, then reuse the manifest for each model comparison:

```bash
uv run python -m scripts.run_offline_avm_experiment --input observations.json --city Hanoi --trusted-time-only --validation-share 0.15 --test-share 0.15 --split-manifest reports/avm/split.json --freeze-only
uv run --extra ml python -m scripts.run_offline_avm_experiment --input observations.json --city Hanoi --trusted-time-only --split-manifest reports/avm/split.json --models B0_global_median_unit_price B1_district_median_unit_price B4_random_forest
```

`observations.json` must follow the gated observation contract accepted by the offline loader. The manifest pins observation IDs, chronological boundaries, requested shares, purge counts and a SHA-256 of the eligible cohort including target values and property identity. Reuse rejects edited cohorts and protocol changes before fitting. Freezing refuses to overwrite an existing manifest. Model selection uses validation MAE, then refits the chosen model on train plus validation and scores test once. Repeated test-driven tuning requires a fresh external holdout. The historical MAPE above belongs to its original evaluation partition. The synthetic demo validates pipeline mechanics and has separate metrics.


## Xem kết quả

- [Slide hiện hành](output/slides/NguyenDuyDung_AVM_mentor_review_v13.pptx).
- [Kịch bản thuyết trình](output/slides/NguyenDuyDung_AVM_kich_ban_thuyet_trinh_v13.md); slide có ghi chú thuyết trình trong PowerPoint.
- [Nguồn báo cáo LaTeX](report/README.md) và [gói Overleaf](output/AVM_bao_cao_ca_nhan_final_v5_layout_fix_Overleaf.zip).
- [Trạng thái, kết quả và nguồn bằng chứng](docs/CURRENT_STATUS.md).

Slide hiện hành dùng nghiên cứu đơn giá tháng 10/2026. Báo cáo LaTeX thuộc nhánh dự báo tổng giá trước đó; không ghép số liệu của hai nhánh thành một thí nghiệm.

## Quy trình

Tin rao → tách từng căn và ghép giá–diện tích → chuẩn hóa vị trí → nối dự án/GEO → liên kết tài sản → kiểm soát chất lượng → chia tập theo nhóm tài sản → tạo giá tham chiếu từ phần huấn luyện → huấn luyện và đánh giá.

Mô hình trình bày trong slide là **ExtraTrees/U1**. Mô hình dự đoán log đơn giá; giá tổng được tính bằng đơn giá dự đoán nhân diện tích. Chi tiết mẫu số và kết quả ở [CURRENT_STATUS](docs/CURRENT_STATUS.md).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/avm/` | Thu thập, phân tích tin, chuẩn hóa, GEO, chất lượng và mô hình |
| `scripts/` | Lệnh chạy và tái lập các nghiên cứu |
| `configs/` | Cấu hình và giao thức thí nghiệm |
| `tests/` | Kiểm thử |
| `reference/` | Bảng đối chiếu địa chỉ và nguồn tham chiếu |
| `docs/` | [Tài liệu kiến trúc và nghiên cứu](docs/README.md) |
| `report/` | LaTeX, bảng và hình đang dùng trong báo cáo |
| `output/` | Bản giao cuối của slide và gói Overleaf |
| `data/`, `reports/` | Dữ liệu, mô hình, dự báo và bằng chứng tại máy; không đưa lên Git |

## Môi trường và tái lập

Python 3.12; dependency và các nhóm tùy chọn ở [pyproject.toml](pyproject.toml), phiên bản khóa ở [uv.lock](uv.lock).

```powershell
uv sync --extra dev --extra ml-boost
```

Đọc [kiến trúc](docs/architecture/README.md) và [trạng thái](docs/CURRENT_STATUS.md#kiểm-tra-và-tái-lập) trước khi chạy. Dữ liệu nguồn và mô hình không đi kèm checkout Git; cần cung cấp đúng các đầu vào đã ghim trong manifest. Không chạy lại crawl hoặc huấn luyện chỉ để xem kết quả.

## Quy chuẩn tạo và cập nhật tài liệu

- Trạng thái hiện hành ở `docs/CURRENT_STATUS.md`; công việc tiếp theo ở `docs/PLAN.md`.
- Hợp đồng kỹ thuật ở `docs/architecture/`; bằng chứng nghiên cứu theo chủ đề ở `docs/research/`.
- Kết quả máy tạo theo lần chạy ở `reports/`, giữ manifest và hash gốc.
- Cập nhật tài liệu đang có, tránh tạo thêm bản theo phiên hoặc bản sao `final`.
- Không đưa dữ liệu thô, thông tin liên hệ, secret hay mô hình dung lượng lớn lên Git.

[Lịch dọn repository và bản giữ lại](repo_cleanup_inventory.md).
