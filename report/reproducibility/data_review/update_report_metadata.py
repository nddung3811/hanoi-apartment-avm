"""Connect new review assets to report registries without altering source data."""
from pathlib import Path
import re,json,csv,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'report';D=R/'data/deep_eda_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def expand(p):
    t=p.read_text(encoding='utf8')
    def nested(m):
        q=R/m.group(1);q=q if q.suffix else q.with_suffix('.tex');return expand(q)
    return re.sub(r'\\(?:input|include)\{([^}]+)\}',nested,t)
flat=expand(R/'main.tex');labels=set(re.findall(r'\\label\{([^}]+)\}',flat));graphics=set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',flat))
p=R/'tables/figure_registry.tex';t=p.read_text(encoding='utf8')
t=re.sub(r'\\ref\{([^}]+)\}',lambda m:m.group() if m.group(1) in labels else 'Lưu tệp',t)
note=r'\multicolumn{4}{p{0.9\textwidth}}{“Lưu tệp” là hình lịch sử giữ trong gói nhưng không in lại. Hình EDA mới và nguồn có trong data/deep\_eda\_v1/figure\_manifest.csv.}\\'+'\n'
t=t.replace(note,'').replace(r'\bottomrule',note+r'\bottomrule');p.write_text(t,encoding='utf8')
f=pd.read_csv(R/'data/figure_manifest.csv');f['pdf_placement']=['PRINTED' if x in graphics else 'ARCHIVED_NOT_PRINTED' for x in f.report_file];f.to_csv(R/'data/figure_manifest.csv',index=False,encoding='utf-8-sig')
deep=pd.read_csv(D/'figure_manifest.csv');deep['pdf_placement']=['PRINTED' if x in graphics else 'NOT_PRINTED' for x in deep.report_file];deep.to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
tm=pd.read_csv(R/'data/table_manifest.csv').fillna('');pairs={
'data_preprocessing_summary':'preprocessing_contract.csv','data_quality_actions':'data/deep_eda_v1/table_quality_actions.csv','data_numeric_summary':'data/deep_eda_v1/table_numeric_summary.csv','data_multi_unit_example':'data/deep_eda_v1/multi_unit_source_example.csv','data_missing_treatment':'data/deep_eda_v1/table_missing_treatment.csv','data_record_grain':'data/deep_eda_v1/observation_subtype_composition.csv',
'deep_base_feature_inventory':'base_feature_inventory.csv','deep_comparable_feature_inventory':'comparable_feature_inventory.csv','deep_data_pipeline_inventory':'data_pipeline_inventory.csv','deep_preprocessing_contract':'preprocessing_contract.csv','deep_preprocessing_missing_contract':'preprocessing_missing_contract.csv','deep_quantiles':'eda_summary_statistics.csv'}
for name,data in pairs.items():
    render=R/'tables'/(name+'.tex');match=re.search(r'\\caption\{([^}]+)\}',render.read_text(encoding='utf8'));record={'table_id':name,'rendered_table_artifact':'tables/'+name+'.tex','rendered_table_sha256':sha(render),'population':'frozen DEV_A7972; scoped historical evidence when specified','N':'7972 (or exact scope stated in caption/data)','source_artifacts':json.dumps([{'path':'report/data/deep_eda_v1/evidence_manifest.json','sha256':sha(D/'evidence_manifest.json')}]),'source_primary_sha256':sha(D/'evidence_manifest.json'),'generated_data_artifact':data,'generated_data_sha256':sha(R/data),'metric_field_definitions':'Verified code contract/descriptive statistics; source scope and formulas in CSV; no new fits or policy changes','caption_vi':match.group(1) if match else name,'takeaway_vi':'Dữ liệu và hành vi tiền xử lý được truy nguyên bằng code/artifact.'}
    tm=tm[tm.table_id!=name];tm=pd.concat([tm,pd.DataFrame([record])],ignore_index=True)
for i,row in tm.iterrows():
    tm.loc[i,'rendered_table_sha256']=sha(R/row.rendered_table_artifact)
    if row.table_id=='figure_registry':tm.loc[i,'generated_data_sha256']=sha(R/'data/figure_manifest.csv');tm.loc[i,'source_primary_sha256']=sha(R/'data/figure_manifest.csv');tm.loc[i,'source_artifacts']=json.dumps([{'path':'report/data/figure_manifest.csv','sha256':sha(R/'data/figure_manifest.csv')}])
tm.to_csv(R/'data/table_manifest.csv',index=False,encoding='utf-8-sig')
README=R/'README.md';t=README.read_text(encoding='utf8').split('## Data reconstruction')[0];t+='''
## Data reconstruction

Chương 2–5 đã được dựng lại từ code, contract, ma trận ngoài fold và mô hình đã lưu. Xem report_review_data_rebuild.md, data_review_validation_receipt.json và eda_findings.md.

Inventory/lineage/hợp đồng xử lý thiếu nằm ở các CSV tại thư mục gốc report. Dữ liệu tạo hình và hình EDA mới ở data/deep_eda_v1 và figures/deep_eda_v1. Không có fit, predict, tuning hoặc đổi cohort trong lượt này.

Lệnh tái tạo tài liệu (chỉ đọc frozen inputs):
```
.venv/Scripts/python.exe temp/report_data_review/build_data_assets.py
.venv/Scripts/python.exe temp/report_data_review/write_data_chapters.py
.venv/Scripts/python.exe temp/report_data_review/update_report_metadata.py
.venv/Scripts/python.exe temp/report_data_review/validate_data_review.py
```

ZIP hiện hành: report_overleaf_project_data_rebuild.zip. Chọn XeLaTeX trên Overleaf. Chưa có PDF biên dịch tại máy; cần kiểm tra tràn lề/bố cục sau Recompile.
''';README.write_text(t,encoding='utf8')
print('Registries connected; historical figures preserved as files.')
