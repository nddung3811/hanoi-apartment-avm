# Dự đoán giá căn hộ Việt Nam

Dự án cá nhân của Nguyễn Duy Dũng: thu thập tin rao căn hộ, chuẩn hóa giá–diện tích, nối thông tin dự án và bản đồ OpenStreetMap, kiểm soát chất lượng và dự đoán giá chào bán.

[Evaluation](docs/CURRENT_STATUS.md) · [Architecture](docs/architecture/repo_architecture.md) · [Quick checks](#quick-checks)

[Đánh giá chẩn đoán mới theo thời gian crawl](docs/research/current_crawl_temporal_review.md) đã chạy với manifest 70/15/15 khóa trước fit trên 1.671 observations Hà Nội. HistGradientBoosting được chọn bằng validation MAE; test có MAE 2,118 tỷ VND và **MdAPE 12,09%**. Phạm vi timestamp dưới 24 giờ nên kết quả mô tả đợt crawl hiện có. Bảng bên dưới giữ kết quả nghiên cứu ExtraTrees/U1 trước đó với cohort và target khác.

## Project overview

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
