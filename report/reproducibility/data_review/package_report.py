"""Freeze the report pack after validation; source/model artifacts stay intact."""
from pathlib import Path
import hashlib,json,zipfile,csv,re,shutil
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'report';D=R/'data/deep_eda_v1'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
review=json.loads((R/'data_review_validation_receipt.json').read_text(encoding='utf8'));assert review['status']=='PASS'
previous=D/'previous_report_validation_receipt.json'
if not previous.exists():shutil.copy2(R/'report_validation_receipt.json',previous)
old_review=json.loads(previous.read_text(encoding='utf8'))
current_review={'schema_version':'avm.final-report.validation.data-rebuild.v1','status':'STATIC_PASS','current_checks':{'path':'data_review_validation_receipt.json','sha256':sha(R/'data_review_validation_receipt.json')},'historical_editorial_receipt':{'path':'data/deep_eda_v1/previous_report_validation_receipt.json','sha256':sha(previous)},'available_tex_tools':old_review.get('available_tex_tools',{}),'pdf_compiled':False,'model_or_data_change':False}
(R/'report_validation_receipt.json').write_text(json.dumps(current_review,ensure_ascii=False,indent=2),encoding='utf8')
# Preserve reproducibility code inside the delivered archive, independent of repository temp paths.
code=R/'reproducibility/data_review';code.mkdir(parents=True,exist_ok=True)
for name in ['build_data_assets.py','write_data_chapters.py','update_report_metadata.py','validate_data_review.py','package_report.py']:
    src=ROOT/'temp/report_data_review'/name;shutil.copy2(src,code/name)
(code/'README.md').write_text('These are exact snapshots of the scripts executed in the repository. They expect the repository root with frozen source/model inputs. Run original temp/report_data_review paths from the runbook; standalone Overleaf compilation needs only main.tex and report assets. No model fitting or predictions occur in these scripts.\n',encoding='utf8')
readme=R/'README.md';t=readme.read_text(encoding='utf8');t=t.replace('Gói gồm 38 hình có plot-data CSV/JSON;','Gói giữ 38 hình lịch sử và bổ sung 36 hình EDA có dữ liệu CSV/JSON;').replace('Bản biên tập cuối: 24 hình trong các chương, 14 hình bổ sung trong phụ lục; bảng tóm tắt ở phần kết quả và bảng đủ chỉ số ở phụ lục. File ZIP gửi đi: report_overleaf_project_final.zip.','Bản hiện hành in 56 hình; 18 hình lịch sử khác giữ tệp để truy nguyên. Phần Data chính có 17 hình và 6 bảng. File ZIP gửi đi: report_overleaf_project_data_rebuild.zip.');readme.write_text(t,encoding='utf8')
pack={'schema':'avm.report-pack.data-rebuild.v1','status':'STATIC_REVIEW_PASS','development_n':7972,'historical_test_n':1242,'no_model_change':True,'no_post_test_tuning':True,'validation_receipt':{'path':'data_review_validation_receipt.json','sha256':sha(R/'data_review_validation_receipt.json')},'source_evidence':{'path':'data/deep_eda_v1/evidence_manifest.json','sha256':sha(D/'evidence_manifest.json')},'base_feature_inventory':{'path':'base_feature_inventory.csv','sha256':sha(R/'base_feature_inventory.csv'),'N':34},'comparable_feature_inventory':{'path':'comparable_feature_inventory.csv','sha256':sha(R/'comparable_feature_inventory.csv'),'N':18},'figures':{'path':'data/deep_eda_v1/figure_manifest.csv','sha256':sha(D/'figure_manifest.csv'),'new_figures_n':36},'questions':{'path':'eda_question_manifest.csv','sha256':sha(R/'eda_question_manifest.csv'),'N':37},'pdf_compiled':False,'report_review':'report_review_data_rebuild.md','NOT_VERIFIED':review['not_verified']}
generated=[p for p in R.rglob('*') if p.is_file() and (p.is_relative_to(D) or p.is_relative_to(R/'figures/deep_eda_v1') or p.name in ['data_pipeline_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','base_feature_inventory.csv','comparable_feature_inventory.csv','feature_lineage.csv','eda_question_manifest.csv','eda_summary_statistics.csv','raw_listing_schema.csv','eda_findings.md'])]
pack['asset_pins']=[{'path':str(p.relative_to(R)).replace('\\','/'),'sha256':sha(p),'bytes':p.stat().st_size} for p in generated]
(R/'REPORT_PACK_DATA_REBUILD.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf8')
old=json.loads((R/'report_manifest.json').read_text(encoding='utf8'));old.update(status='STATIC_DATA_REBUILD_VALIDATION_PASS_PDF_NOT_COMPILED',editorial_review='report_review_data_rebuild.md',report_validation_receipt_sha256=sha(R/'report_validation_receipt.json'),data_review_validation_receipt_sha256=sha(R/'data_review_validation_receipt.json'),data_rebuild_pack_sha256=sha(R/'REPORT_PACK_DATA_REBUILD.json'))
old['files']=[{'path':str(p.relative_to(R)).replace('\\','/'),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(R.rglob('*')) if p.is_file() and p.name!='report_manifest.json']
(R/'report_manifest.json').write_text(json.dumps(old,ensure_ascii=False,indent=2),encoding='utf8')
archive=ROOT/'report_overleaf_project_data_rebuild.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(R.rglob('*')):
        if p.is_file():z.write(p,str(p.relative_to(R)).replace('\\','/'))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and 'main.tex' in z.namelist()
    for rec in old['files']:assert hashlib.sha256(z.read(rec['path'])).hexdigest()==rec['sha256']
print(json.dumps({'status':'PASS','archive':str(archive),'zip_sha256':sha(archive),'bytes':archive.stat().st_size,'model_change':False,'pdf_compiled':False}))
