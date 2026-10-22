# Kiến trúc

Quy chuẩn cập nhật ở [README gốc](../../README.md#quy-chuẩn-tạo-và-cập-nhật-tài-liệu). Các file ở đây sở hữu hợp đồng kỹ thuật, không giữ bảng tiến độ hoặc kết quả của mỗi phiên. Công việc và tiêu chí nghiệm thu ở [PLAN.md](../PLAN.md).

## Pipeline Batdongsan hiện hành

| Tài liệu | Nội dung |
| --- | --- |
| [Kiến trúc repo](repo_architecture.md) | Grain, định danh, các module và cổng chất lượng |
| [Thu thập listing](batdongsan_full_supervisor.md) | Supervisor, checkpoint và partition |
| [Ingestion dự án](batdongsan_project_ingestion.md) | Discovery, HTML, parser, replay và registry |
| [Bộ dữ liệu national AVM](batdongsan_national_avm_v1.md) | Quality, canonical dataset và versioning |
| [GEO toàn quốc](national_geo_enrichment.md) | Enrichment từ OSM |
| [Hợp đồng GEO](geo_v1_contract.md) | Cổng tọa độ và review thủ công |
| [EDA và mô hình offline](offline_modeling_workbench.md) | Chia tập, baseline và đầu ra |
| [Cohort snapshot A/B](snapshot_modeling_cohort.md) | Gate, split theo cụm căn và so mô hình thiếu thuộc tính |
| [Hợp đồng đặc trưng](model_feature_contract.md) | Nguồn, missing và điều kiện dùng từng nhóm đặc trưng; phiên bản áp dụng ghi trong nội dung |

## Nhánh Mogi và thiết kế trước đây

Các tài liệu [acquisition](acquisition.md), [audit acquisition](acquisition_audit.md), [semantic parsing](semantic_parsing.md), [detail features](detail_features.md), [canonical baseline](canonical_baseline.md) và [project spatial enrichment](project_spatial_enrichment.md) mô tả nhánh Mogi hoặc thiết kế ban đầu. Giữ chúng để tra cứu code tương ứng; **không dùng số liệu hoặc lộ trình trong đó để báo cáo trạng thái Batdongsan**.

Số liệu và bước tiếp theo của repo nằm ở [trạng thái hiện tại](../CURRENT_STATUS.md).
