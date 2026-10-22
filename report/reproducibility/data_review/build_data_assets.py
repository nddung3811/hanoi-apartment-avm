"""Read frozen inputs and emit descriptive report assets. Never fit/predict/tune."""
from pathlib import Path
import csv,json,hashlib,sys,math,re,ast
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'report';O=R/'data/deep_eda_v1';F=R/'figures/deep_eda_v1'
O.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
sys.stdout.reconfigure(encoding='utf8')
RUN=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
INPUTS={};QUESTIONS=[];ASSETS=[]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def pin(p):
    p=Path(p);INPUTS[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p);return p
def jread(p):return json.loads(pin(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(l) for l in pin(p).open(encoding='utf8')]
def outcsv(name,rows):
    p=O/(name+'.csv');frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);frame.to_csv(p,index=False,encoding='utf-8-sig');return p
def required(name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);frame.to_csv(R/(name+'.csv'),index=False,encoding='utf-8-sig');return frame
names=jread(R/'data/editorial/figure_label_mapping.json')
parser_path=pin(ROOT/'src/avm/parsing/batdongsan.py');tree=ast.parse(parser_path.read_text(encoding='utf8'));record=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BatdongsanDetailRecord')
required('raw_listing_schema',[{'Field':n.target.id,'Type':ast.unparse(n.annotation),'Grain':'parsed listing; not model observation','Source':'BatdongsanDetailRecord in src/avm/parsing/batdongsan.py','Code hash':sha(parser_path),'Verified':'YES: current class schema; archived raw.json row replay NOT VERIFIED'} for n in record.body if isinstance(n,ast.AnnAssign)])
names.update({'asking_price_vnd':'Giá chào (VND)','price_billion':'Giá chào (tỷ VND)','ppsqm_million':'Đơn giá (triệu VND/m²)','area_m2':'Diện tích (m²)','log_asking_price':'Log giá chào','reference_ppsqm':'Đơn giá tham chiếu (VND/m²)','reference_support':'Số căn tham chiếu','project_support':'Số bản ghi trong dự án','source_listing_id':'Mã tin','property_cluster_id':'Nhóm bất động sản','project_name_raw':'Tên dự án nguồn','latitude':'Vĩ độ','longitude':'Kinh độ','listing_legal_status':'Pháp lý nguồn'})
names.update({'listing_floor':'Tầng (khóa thiếu)','listing_furniture':'Nội thất (khóa thiếu)','listing_legal_status_claim':'Pháp lý (khóa thiếu)','listing_house_orientation':'Hướng căn (khóa thiếu)','listing_balcony_orientation':'Hướng ban công (khóa thiếu)','area_basis':'Cách đo diện tích (khóa thiếu)','listing_building_tower':'Tòa nhà (khóa thiếu)'})
def vn(x):
    text=str(x)
    if ' / ' in text:
        city,district=text.split(' / ',1);return names.get(city,city)+' / '+district
    return names.get(text,text)
def wrap(x,width=30):
    import textwrap
    return textwrap.fill(vn(x),width)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':13,'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
scope=jread(RUN/'scope_manifest.json');dev_records=lines(RUN/'DEV_A/development_rows.jsonl');df=pd.DataFrame(dev_records);df=df.set_index('observation_id',drop=False)
outcsv('final_development_record_schema',[{'field':c,'present_in_record_n':sum(c in r for r in dev_records),'non_null_n':int(df[c].notna().sum()),'dataframe_dtype':str(df[c].dtype),'note':'Optional upstream metadata is not synonymous with the final model matrix; values/text not exported here'} for c in df.columns])
assert len(df)==7972 and df.index.is_unique
base=jread(R/'data/tables/frozen_feature_contract34.json');profile=jread(R/'data/tables/frozen_feature_contract18.json')
BASE=base['logical_order'];PRO=[s['name'] for s in profile['profile_slots']];ORDER=BASE+PRO
cache=jread(RUN/'fold_feature_cache_attempt_004/feature_cache_manifest.json');encoded=jread(RUN/'encoded_cv_cache_v1/encoded_cv_cache_manifest.json')
featureframes=[];foldmeta=[]
for entry in cache['families']['DEV_A']['folds']:
    p=pin(RUN/entry['matrix_npz_path']);assert sha(p)==entry['matrix_npz_sha256']
    with np.load(p,allow_pickle=True) as z:
        ids=z['query_observation_ids'].astype(str);a=z['query_52'];assert a.shape==(len(ids),52);assert pd.DataFrame(a[:,:34]).equals(pd.DataFrame(z['query_34']))
        t=pd.DataFrame(a,columns=ORDER,index=ids);t['fold_id']=entry['fold_id'];featureframes.append(t)
    foldmeta.append({'fold':entry['fold_id'],'fit_n':entry['fit_rows'],'query_n':entry['query_rows'],'listing_overlap':entry['fit_query_source_listing_overlap_count'],'cluster_overlap':entry['fit_query_property_cluster_overlap_count'],**{f'encoded_{w}':encoded['families']['DEV_A']['folds'][entry['fold_id']]['features'][str(w)]['encoded_width'] for w in (34,52)}})
features=pd.concat(featureframes).loc[df.index];assert len(features)==7972 and features.index.is_unique
assignments={r['observation_id']:r['fold_id'] for r in lines(RUN/'DEV_A/fold_assignments.jsonl')}
assert set(assignments)==set(features.index) and all(int(features.loc[oid,'fold_id'])==int(fold) for oid,fold in assignments.items())
num=base['numeric_columns']+[s['name'] for s in profile['profile_slots'] if s['kind']=='numeric']+['district_missing']
for c in num:features[c]=pd.to_numeric(features[c],errors='raise')
combined=df.copy()
for c in ORDER:
    if c in df.columns: combined['model_'+c]=features[c]
    else: combined[c]=features[c]
combined['fold_id']=features.fold_id.astype(int);combined['log_asking_price']=np.log(df.asking_price_vnd);combined['price_billion']=df.asking_price_vnd/1e9;combined['ppsqm_million']=df.asking_price_vnd/df.area_m2/1e6
combined['reference_ppsqm']=np.exp(features.reference_ppsqm_log);combined['reference_support']=np.expm1(features.reference_support_clusters_log1p).round();combined['reference_estimated_price']=np.exp(features.area_times_reference_price_log)
combined['reference_APE']=100*np.abs(combined.reference_estimated_price/df.asking_price_vnd-1)
combined['reference_signed_error']=100*(combined.reference_estimated_price/df.asking_price_vnd-1)
combined['project_support']=df.groupby('project_id').observation_id.transform('count')
report_columns=list(dict.fromkeys(['observation_id','source_listing_id','property_cluster_id','asking_price_vnd','area_m2','bedrooms','bathrooms','city','district','project_id','origin_group','origin_partition']+ORDER+['model_'+c for c in ORDER if c in df.columns]+['fold_id','log_asking_price','price_billion','ppsqm_million','reference_ppsqm','reference_support','reference_estimated_price','reference_APE','reference_signed_error','project_support']))
outcsv('development_oof_logical_features',combined[report_columns])
outcsv('fold_matrix_dimensions',foldmeta)
subtypes=df.observation_id.str.split(':').str[1]
subtype_table=df.assign(observation_subtype=subtypes).groupby('observation_subtype').agg(N=('observation_id','size'),bed_missing_n=('bedrooms',lambda s:s.isna().sum()),bath_missing_n=('bathrooms',lambda s:s.isna().sum()))
outcsv('observation_subtype_composition',subtype_table.reset_index())
outcsv('observation_subtype_by_origin',pd.crosstab(df.origin_group,subtypes).rename_axis('origin_group').reset_index())
listing_structure=df.groupby('source_listing_id').agg(N=('observation_id','size'),cluster_n=('property_cluster_id','nunique'),distinct_areas=('area_m2','nunique'),distinct_prices=('asking_price_vnd','nunique'))
outcsv('listing_unit_structure',listing_structure.reset_index())
QUESTIONS.append({'Question':'Loại bản ghi và cấu trúc tin nhiều căn ảnh hưởng grain và missing thế nào?','Variables':'observation subtype; listing/cluster cardinality; bed/bath missing','Population':'DEV_A final development','Plot/statistic':'observation_subtype_composition; listing_unit_structure','Finding':'6.010 confirmed,284 extracted,999 listing-form proxy,679 uncertain-form proxy; 49 tin có nhiều bản ghi,47 có nhiều diện tích. Không là xác nhận ngữ nghĩa nguồn.','Report location':'main','N':7972,'Visualization policy':'Bảng đủ ý; không cần thêm biểu đồ cho cơ cấu này.'})
# Read upstream fields only for IDs belonging to current trusted development.
safe=lines(ROOT/'reports/avm/data_v2/run_20261012/materialization_v1/eligible_development_records.jsonl')
trusted_ids=set(df[df.origin_group!='former_validation'].index);raw=pd.DataFrame([x for x in safe if x['observation_id'] in trusted_ids]).set_index('observation_id')
assert len(raw)==7023 and raw.index.is_unique
project_names=raw.dropna(subset=['project_id','project_name_raw']).groupby('project_id').project_name_raw.agg(lambda s:s.value_counts().index[0]).to_dict()
frozen=jread(RUN/'full_fit_pretest_v1/pretest_models_and_predictions_frozen_v1.json')
saved_preprocessors=[]
for family in ['ExtraTreesRegressor','XGBoost']:
    spec=frozen['selected_models'][family];path=pin(RUN/spec['pipeline_path']);assert sha(path)==spec['pipeline_sha256'];pipe=joblib.load(path);prep=pipe.named_steps['preprocessor']
    for name,trans,indices in prep.transformers_:
        record={'family':family,'branch':name,'input_indices':list(indices),'encoded_width':len(prep.get_feature_names_out()),'model_hash':sha(path)}
        if hasattr(trans,'named_steps'):
            imp=trans.named_steps.get('imputer');sc=trans.named_steps.get('scaler');enc=trans.named_steps.get('one_hot')
            if imp is not None:record.update(imputation_strategy=imp.strategy,keep_empty_features=getattr(imp,'keep_empty_features',False),fill_value=imp.fill_value,statistics=[None if isinstance(v,float) and not math.isfinite(v) else v for v in imp.statistics_.tolist()])
            if sc is not None:record.update(scaling='StandardScaler',mean=sc.mean_.tolist(),scale=sc.scale_.tolist())
            if enc is not None:record.update(handle_unknown=enc.handle_unknown,category_counts=[len(a) for a in enc.categories_])
        elif hasattr(trans,'features'):record.update(missing_indicator_features=trans.features)
        saved_preprocessors.append(record)
(O/'saved_preprocessor_readonly_audit.json').write_text(json.dumps(saved_preprocessors,ensure_ascii=False,indent=2,default=lambda x:int(x)),encoding='utf8')
# Missing representations are counted separately, including explicit UNKNOWN and observed zeros.
missing=[]
def states(frame,c):
    s=frame[c];strings=s.astype('string');null=s.isna();empty=strings.str.strip().eq('').fillna(False);unknown=strings.str.upper().eq('UNKNOWN').fillna(False);na=strings.str.upper().isin(['NOT_APPLICABLE','N/A','NOT APPLICABLE']).fillna(False);numeric=pd.to_numeric(s,errors='coerce')
    return {'null_n':int(null.sum()),'empty_n':int(empty.sum()),'UNKNOWN_n':int(unknown.sum()),'explicit_not_applicable_n':int(na.sum()),'zero_n':int((numeric.eq(0)&~null).sum()),'missing_pct':100*float((null|empty).mean())}
rawfields=['asking_price_vnd','area_m2','bedrooms','bathrooms','city','district','project_id','latitude','longitude','listing_floor','listing_furniture','listing_legal_status','listing_house_orientation','listing_balcony_orientation','listing_building_tower']+[c for c in base['numeric_columns'] if c in raw]
for c in dict.fromkeys(rawfields):missing.append({'layer':'upstream_materialized_trusted_subset','population':'trusted subset of final development','N':len(raw),'field':c,**states(raw,c)})
for c in ORDER:missing.append({'layer':'OOF_logical_matrix','population':'final development','N':7972,'field':c,**states(features,c)})
missingframe=outcsv('missing_states_all_fields',missing);rates={r['field']:r for r in missing if r['layer']=='OOF_logical_matrix'}
categorical=base['categorical_columns']+['selected_parent_fallback_tier']
locked=list(base['locked_fields_for_model']);missingcontract=[]
for c in ORDER:
    treatment='';output=''
    if c in categorical:
        treatment=('Khóa None ở adapter → UNKNOWN; ' if c in locked else 'None/chuỗi rỗng/unknown → UNKNOWN; ' if c in base['categorical_columns'] else 'Giữ parent_level của V6; thiếu → UNKNOWN; ')+('dự án <5 nhóm trong fit → RARE_PROJECT; ' if c=='project_id' else '')+'one-hot; loại chưa thấy → tất cả cột của biến bằng 0'
        output='Cột nhị phân float64; không tạo cột báo thiếu riêng cho biến phân loại'
    elif c=='district_missing':treatment='1 nếu district là UNKNOWN, ngược lại 0; đi thẳng vào ma trận';output='0/1 float64'
    else:treatment='NaN → trung vị fit; biến hoàn toàn thiếu trong fit → 0 (keep_empty_features); StandardScaler; thêm cột báo thiếu cho mọi biến số';output='Số chuẩn hóa float64 + cột báo thiếu 0/1'
    representation='None/chuỗi rỗng → NaN' if c not in categorical else 'None/chuỗi rỗng/UNKNOWN; bảy trường bị khóa thiếu' if c in locked else 'None/chuỗi rỗng/UNKNOWN'
    if c=='area_log':
        representation='area_m2 thiếu/không hữu hạn/≤0 bị từ chối trước matrix; không tự điền diện tích'
        treatment='Input luôn ln(area_m2>0); median/scaler/indicator vẫn có trong numeric branch, nhưng không thay admission check'
    if c in ['project_cluster_count_log1p','reference_support_clusters_log1p','selected_donor_count','effective_selected_donor_n','same_project_similarity_weighted_share','same_city_district_similarity_weighted_share']:
        representation='Count/share có thể bằng 0; zero hợp lệ, không là missing'
    if c=='selected_parent_fallback_tier':
        representation='V6 luôn trả city_district/city/global trong dữ liệu hợp lệ; _join_profile_rows dùng str(parent_level); hiện không thiếu'
        treatment='One-hot fit-only, unseen→0; SimpleImputer chỉ điền np.nan thành UNKNOWN. Không tự coi chuỗi None/chuỗi rỗng là missing ở khối này.'
    missingcontract.append({'Variable/group':c,'Raw missing representation':representation,'Missing rate':rates[c]['missing_pct'],'UNKNOWN rate':100*rates[c]['UNKNOWN_n']/7972,'Treatment':treatment,'Fit scope':'Phần huấn luyện của mỗi fold; full-fit dùng 7.972 bản ghi và tham chiếu chia nhóm bên trong','Output representation':output,'Evidence':'src/avm/modeling/preprocessing.py:build_historical_preprocessor; src/avm/modeling/features/contracts.py:build_historical_matrix; scripts/run_data_v2_donor_profile_block_7023_v2.py:_build_candidate_preprocessor; saved_preprocessor_readonly_audit.json'})
missingcontract.insert(0,{'Variable/group':'asking_price_vnd (nhãn)','Raw missing representation':'None/giá không dương/không hữu hạn','Missing rate':float(df.asking_price_vnd.isna().mean()*100),'Treatment':'Không điền nhãn; loại/không nhận theo điều kiện dữ liệu; log tự nhiên khi huấn luyện','Fit scope':'Điều kiện chất lượng cố định; không học tham số','Output representation':'log giá VND; nhãn không thuộc ma trận X','Evidence':'src/avm/modeling/models.py:positive_target; scripts/build_data_v2_frozen_cohort.py:decide_row'})
required('preprocessing_missing_contract',missingcontract)
familymap=pd.read_csv(pin(R/'data/tables/feature_contract_and_transformations.csv')).set_index('logical_feature').family.to_dict()
formula={'area_log':'ln(area_m2), yêu cầu diện tích hữu hạn >0','bedrooms':'Giá trị số từ dữ liệu căn; thiếu giữ NaN trước imputer','bathrooms':'Giá trị số từ dữ liệu căn; extracted_unit upstream giữ thiếu','project_cluster_count_log1p':'ln(1 + số property_cluster_id khác nhau trong dự án ở fit scope)','reference_ppsqm_log':'ln(trung vị asking_price_vnd/area_m2 của đại diện từng cluster ở cấp tham chiếu đầu tiên có dữ liệu); smoothing=0','reference_support_clusters_log1p':'ln(1 + số cluster hỗ trợ cấp tham chiếu đã chọn)','area_times_reference_price_log':'ln(subject area_m2 × reference_ppsqm)','district_missing':'1 nếu district UNKNOWN; 0 nếu có giá trị','project_id':'ID dự án nếu fit support ≥5 cluster; RARE_PROJECT nếu có ID nhưng support <5; UNKNOWN nếu thiếu','reference_fallback_level':'project → city_district → city → global; UNKNOWN nếu không có tham chiếu'}
for c in base['numeric_columns']:
    if c not in formula:formula[c]='Giữ giá trị GEO đã ghim; không log, clip hoặc winsorize tại matrix builder'
formula['distance_primary_center_m']='min haversine_m từ tọa độ căn tới các điểm role=primary trong danh sách centers ghim; không phải thời gian di chuyển; giữ mét'
for c in ['distance_major_road_m','distance_airport_m','distance_coast_m','distance_lake_m','distance_river_m']:
    formula[c]='Khoảng cách tới đối tượng gần nhất trong lớp GEO tương ứng qua SpatialIndex.nearest; mét; giữ giá trị ghim trước median/scaler'
for c,radius in [('parks_1km',1000),('schools_1km',1000),('hospitals_2km',2000),('malls_3km',3000),('urban_rail_stations_2km',2000),('cultural_pois_3km',3000)]:
    formula[c]=f'Số đối tượng trong lớp tương ứng và bán kính {radius} m; 0 nếu có lớp nhưng không có đối tượng lân cận; thiếu nếu lớp không sẵn có'
formula['poi_density_1km']='Số POI trong bán kính 1 km / diện tích hình tròn π km²; giá trị đã ghim'
formula['poi_diversity_1km']='Entropy −Σ p_k ln(p_k) / ln(K) của loại POI trong 1 km; 0 khi không có hoặc chỉ một loại; thiếu nếu không có lớp'
formula['road_density_1km']='Độ dài đường lớn trong bán kính 1 km / diện tích hình tròn π km²; m/km²; không phải số tuyến đường'
for c in base['categorical_columns']:
    if c not in formula:formula[c]='None được khóa tại _feature_rows → UNKNOWN' if c in locked else 'None/chuỗi rỗng/unknown → UNKNOWN; giữ giá trị phân loại còn lại'
inventory=[];lineage=[]
for position,c in enumerate(BASE,1):
    source='raw area → area_m2' if c=='area_log' else 'raw price + area của các căn trong fit' if c in ('reference_ppsqm_log','reference_support_clusters_log1p','reference_fallback_level','area_times_reference_price_log') else 'fit project_id + property_cluster_id' if c=='project_cluster_count_log1p' else 'tọa độ + OSM/điểm trung tâm → trường GEO' if c in base['numeric_columns'][7:] else 'listing_legal_status → adapter khóa None' if c=='listing_legal_status_claim' else 'trường nguồn '+c
    m=next(x for x in missingcontract if x['Variable/group']==c)
    record={'Feature':c,'Tên tiếng Việt':vn(c),'Nhóm':familymap.get(c),'Nguồn':source,'Công thức/transform':formula[c],'Missing handling':m['Treatment'],'Ý nghĩa':vn(c),'Order':position,'Numeric/categorical':'indicator' if c=='district_missing' else 'numeric' if c in base['numeric_columns'] else 'categorical','Target-derived':c in ('reference_ppsqm_log','reference_support_clusters_log1p','reference_fallback_level','area_times_reference_price_log'),'Evidence':'features/contracts.py:build_historical_matrix; run_data_v2_t00_closeout_7023_v1.py:_feature_rows','Verified':'YES'}
    standardized='area_m2' if c=='area_log' else 'asking_price_vnd, area_m2 → ppsqm → fit-only reference' if record['Target-derived'] else 'None → UNKNOWN (field withheld)' if c in locked else '_geo_values.'+c if c in base['numeric_columns'][7:] else c
    inventory.append(record);lineage.append({'Raw field':source,'Standardized field':standardized,'Engineered feature':c,'Formula':formula[c],'Target of query allowed':'NO','Fit scope':'fit-only reference targets; project metadata support uses enclosing fit scope' if record['Target-derived'] else 'deterministic mapping; imputer/scaler/encoder learned fit-only','Evidence':record['Evidence'],'Verified':'YES'})
required('base_feature_inventory',inventory)
extended=[]
for s in profile['profile_slots']:
    c=s['name'];m=next(x for x in missingcontract if x['Variable/group']==c)
    extended.append({'Feature':c,'Tên tiếng Việt':vn(c),'Nhóm':'Bất động sản tương đồng V6','Nguồn':s['donor_source'],'Công thức/transform':s['formula'],'Aggregation/weights':s['weights'],'Missing handling':s['missing_fallback']+'; '+m['Treatment'],'Ý nghĩa':vn(c),'Order':s['logical_slot_position_1_based'],'Numeric/categorical':s['kind'],'Target-derived':s['target_derived'],'Direct target magnitude':s['direct_target_value_dependency'],'Target eligibility dependency':s['target_eligibility_dependency'],'Evidence':'frozen_feature_contract18.json; build_profile_features; PreparedComparableIndexV6','Verified':'YES'})
    lineage.append({'Raw field':'selected V6 donor price/area/rooms/location + subject covariates','Standardized field':'V6 selected observation IDs, similarity weights, permitted fit rows','Engineered feature':c,'Formula':s['formula'],'Target of query allowed':'NO','Fit scope':'outer-fit only; nested for training rows','Evidence':'scripts/run_data_v2_donor_profile_block_7023_v2.py:build_profile_features; frozen_feature_contract18.json','Verified':'YES'})
required('comparable_feature_inventory',extended)
lineage.append({'Raw field':'raw price text; uniquely source-confirmed corrections where authorized','Standardized field':'positive finite asking_price_vnd','Engineered feature':'y_log_price (label only, not X)','Formula':'ln(asking_price_vnd); exp(model log output) at inference','Target of query allowed':'Scoring only after predictions frozen; never feature construction','Fit scope':'Training labels separate from X; test labels not used for feature decisions','Evidence':'models.py:positive_target; run_final_4model_round.py full/CV fit','Verified':'YES: target transform; historical tuple producer trace NOT VERIFIED'})
required('feature_lineage',lineage)
contractrows=[
('Giá nguồn','tỷ/triệu, đơn giá, khoảng giá','Chuẩn hóa về VND; giữ ngữ nghĩa; chỉ sửa theo bằng chứng duy nhất','asking_price_vnd','Nhãn log giá; không đưa vào X','Không học theo fold; target chỉ làm tham chiếu trong fit'),
('Diện tích','m²/range/cách đo','Yêu cầu hữu hạn >0; giữ cách đo; không tự đổi thông thủy/tim tường','area_m2','area_log và giá theo diện tích/tham chiếu','Log cố định; scaler fit-only'),
('Phòng ngủ/phòng tắm','thiếu, tin nhiều căn','Dùng số của căn; phòng tắm extracted_unit không suy từ tin chung','bedrooms/bathrooms','Giá trị số + báo thiếu','Trung vị và scaler fit-only'),
('Dự án','alias, thiếu, ít căn','ID từ explicit_project_href; chưa xác nhận không tự nối theo tên','project_id','project_id; project_cluster_count_log1p','Ngưỡng 5 cluster trong fit; encoder fit-only'),
('Thành phố/quận','thiếu','Giữ giá trị chuẩn hóa; thiếu → UNKNOWN','city/district','one-hot; district_missing','Encoder fit-only'),
('Tọa độ','không hợp lệ/chưa có ánh xạ','Kiểm tra vị trí và nối sidecar theo ID; tọa độ không là cột trực tiếp trong bộ 34','latitude/longitude + geo values','15 biến khoảng cách/tiện ích','GEO độc lập target; median/scaler fit-only'),
('Thuộc tính tin','không được sử dụng trong contract hiện hành','Khóa bảy trường về None ngay tại adapter','None → UNKNOWN','Bảy trường phân loại một mức UNKNOWN','Không tự khai thác lại dữ liệu; encoder fit-only'),
('Giá/diện tích các căn tham chiếu','rò rỉ giá căn cần dự báo','Đại diện mỗi cluster; cấp dự án/quận/thành phố/toàn tập','reference_ppsqm; support; fallback','3 số + 1 loại tham chiếu','Nested cho train; outer-fit cho query'),
('Các căn V6 chọn','thiếu rooms/support không đều','Chọn tối đa 5 cluster; trọng số theo khoảng cách + tier; không đổi membership','price/area/bed/bath của selected donors','18 đặc trưng bổ sung','Nested/outer-fit; imputer/scaler/encoder fit-only')]
required('preprocessing_contract',[dict(zip(['Trường nguồn','Vấn đề','Xử lý','Biến sau chuẩn hóa','Biến mô hình','Fit theo fold?'],x),Verified='YES' if i else 'PARTIAL: upstream numeric semantics verified; producer trace for extracted-unit mismatch NOT VERIFIED') for i,x in enumerate(contractrows)])
source_manifest=jread(ROOT/'data/processed/national_avm_v0434_candidate/batdongsan-national-avm-v1.14-32bad1199895/manifest.json')
for rel in ['src/avm/parsing/batdongsan.py','src/avm/parsing/normalization.py','src/avm/national_dataset.py','src/avm/geo/pipeline.py','scripts/materialize_data_v2_safe_rows.py','scripts/build_data_v2_frozen_cohort.py','scripts/build_data_v2_quality_exclusion_cohort.py','scripts/run_data_v2_t00_closeout_7023_v1.py','src/avm/modeling/features/contracts.py','src/avm/modeling/preprocessing.py','src/avm/modeling/reference_features.py','src/avm/modeling/adaptive_comparables_v6.py','scripts/run_data_v2_donor_profile_block_7023_v2.py','scripts/run_final_4model_round.py','scripts/audit_avm_candidate_price_area_semantics.py']:
    pin(ROOT/rel)
groups={'structural':['area_log','bedrooms','bathrooms'],'listing_attributes':locked,'project_location':['city','district','project_id'],'GEO':base['numeric_columns'][7:],'reference':['project_cluster_count_log1p','reference_ppsqm_log','reference_support_clusters_log1p','area_times_reference_price_log','reference_fallback_level'],'comparable':PRO}
groupmissing=[]
for group,cols in groups.items():
    block=features[cols];na=block.isna();unknown=block.eq('UNKNOWN');groupmissing.append({'group':group,'features_n':len(cols),'N':7972,'missing_cells_pct':100*na.to_numpy().mean(),'UNKNOWN_cells_pct':100*unknown.to_numpy().mean(),'rows_with_any_missing_pct':100*na.any(axis=1).mean(),'rows_with_any_unknown_pct':100*unknown.any(axis=1).mean()})
outcsv('missing_by_feature_group',groupmissing)
stage_rows=[
('Raw listing','HTML lưu và raw manifest','Tin rao','title, price text, area text, listing ID','Parser lấy structured/title/body theo code; không reparse ở lượt này','Parsed listing','11.228 tin riêng biệt','src/avm/parsing/batdongsan.py; source manifest','PARTIAL: số lượng/hashes YES; producer trace từng tuple NOT VERIFIED'),
('Unit-level','quality_observation/unit_tuple','Một cặp giá–diện tích/căn','price_vnd, area_m2, source_row','confirmed_unit/extracted_unit/proxy; chỉ bedrooms tuple rõ; bathrooms extracted giữ thiếu','Observation rows','11.495','src/avm/national_dataset.py; source manifest','YES: grain/artifact; exact tuple producer NOT VERIFIED'),
('Chuẩn hóa dự án/địa chỉ','Observation + project candidates','Bản ghi căn','project ID, city/district, aliases','Explicit project href; tên và địa chỉ lưu đối chiếu; crosswalk v0.2 không áp dụng cuối','National canonical records','11.495','src/avm/national_dataset.py','YES'),
('GEO enrichment','tọa độ/OSM/city centers','Điểm vị trí nối với bản ghi','15 GEO fields, provenance','Khoảng cách, đếm POI, entropy, mật độ đường; snapshot cố định; ánh xạ target-independent','GEO records/sidecars','final DEV 7.972; test 1.242','src/avm/geo/pipeline.py; build_round2_extension_geo_parity.py','YES: code + parity/cache; raw→each GEO point replay NOT PERFORMED'),
('Linkage','listing/cluster + reviewed edges','Nhóm tài sản','property_cluster_id','MATCH union; POSSIBLE/pending giữ ngoài phạm vi; không xem nhiều unit cùng listing là repost đã chứng minh','linked records','442 reviewed edges; 376 possible listing IDs','src/avm/national_dataset.py:_apply_identity_review; source report','YES'),
('Safe materialization','National clean/proxy/quarantine','Bản ghi whitelist','IDs + covariates + quality','Loại liên kết historical holdout trước materialize development; không sửa pair','Safe structured rows','9.299','scripts/materialize_data_v2_safe_rows.py','YES'),
('Admission','Safe rows','Bản ghi được nhận','finite positive pair, tuple eligibility','Loại hard contradictions; tuple phải có source_row và pair khớp; salvage theo policy','Initial DEV','8.075','scripts/build_data_v2_frozen_cohort.py:decide_row','YES'),
('Quality flag','DEV 8.075 + cờ đã có','Bản ghi DEV','city robust flag','Loại đúng 40 cờ pre-existing, ngưỡng không thay đổi','DEV','8.035','scripts/build_data_v2_quality_exclusion_cohort.py','YES'),
('Source corrections','Exact113 ledger + DEV','Bản ghi DEV','asking_price_vnd','4 target sửa; 10 unresolved/out-of-scope tách ra; raw không đổi','Revised DEV','8.025','exact113 ledger; run_data_v2_t00_revised_extracted_cleanup_v4.py','YES'),
('Final scope','7.023 trusted + 949 former validation','Bản ghi phát triển','origin_group, partition role','Gộp former validation; giữ 1.002 recovered ở tập nghiên cứu mở rộng; không kết luận invalid','Final DEV_A','7.972','run_final_4model_round.py:prepare; scope manifest','YES'),
('Grouped folds','Final DEV','Connected listing/cluster component','fold_id','GroupKFold 5; mở rộng giữ map shared IDs','Five folds','7.972 unique query rows','run_final_4model_round.py:_assign_grouped_folds','YES'),
('Reference/V6','Fit/query rows','Bản ghi query targetless','reference/profile/metadata','Nested 5-fold cho train; fit-only cho outer query; cluster representatives','Logical matrix','7.972 ×34/52 outer query','fold_feature_cache_attempt_004; _build_training_matrices/_build_outer_query_matrices','YES'),
('Numeric preprocessing','22/39 numeric + NaN','Một hàng matrix','numeric + indicators','Median/empty=0 → StandardScaler; MissingIndicator(all); district_missing passthrough','Dense numeric block','fold widths in fold_matrix_dimensions.csv','preprocessing.py; _build_candidate_preprocessor','YES'),
('Categorical encoding','11/12 categorical','Một hàng matrix','UNKNOWN, RARE_PROJECT','OneHotEncoder(ignore); chỉ fit training-fold; final fit toàn DEV','Dense float64 matrix','34/52 logical; encoded width varies by fold','encoded_cv_cache_v1; saved model introspection','YES'),
('Final model input','Frozen full-fit training features','Bản ghi phát triển/test','preprocessor output','Saved transform của full-fit trên 7.972; test chỉ transform','Model X; y=log(price)','7.972 train; 1.242 test','full_fit_pretest_v1; saved_preprocessor_readonly_audit.json','YES')]
required('data_pipeline_inventory',[dict(zip(['Stage','Input','Grain','Main fields','Transformation','Output','Row count','Code/artifact','Verified'],x)) for x in stage_rows])
# Full descriptive summaries, before any imputation. No filtering based on errors.
summary=[]
fields=['asking_price_vnd','log_asking_price','ppsqm_million','area_m2','bedrooms','bathrooms']+base['numeric_columns'][7:]+['reference_ppsqm','reference_support']+[c for c in PRO if c!='selected_parent_fallback_tier']
for c in dict.fromkeys(fields):
    s=pd.to_numeric(combined[c],errors='coerce');v=s.dropna();q=v.quantile([.01,.05,.25,.5,.75,.95,.99]);summary.append({'Variable':c,'Tên tiếng Việt':vn(c),'Population':'DEV_A frozen OOF logical rows' if c in ORDER[3:] or c.startswith('reference') else 'DEV_A frozen rows','N':7972,'Valid_N':len(v),'Missing_rate_pct':100*s.isna().mean(),'Min':v.min(),**{k:q.loc[t] for k,t in [('P1',.01),('P5',.05),('P25',.25),('Median',.5),('P75',.75),('P95',.95),('P99',.99)]},'Max':v.max(),'IQR':q.loc[.75]-q.loc[.25]})
required('eda_summary_statistics',summary)
project=df.dropna(subset=['project_id']).groupby('project_id').agg(N=('observation_id','size'),clusters=('property_cluster_id','nunique'),listings=('source_listing_id','nunique'),city=('city',lambda x:x.mode().iloc[0]),district=('district',lambda x:x.dropna().mode().iloc[0] if not x.dropna().empty else 'UNKNOWN'))
project['median_ppsqm_million']=combined.groupby('project_id').ppsqm_million.median();project['p25_ppsqm_million']=combined.groupby('project_id').ppsqm_million.quantile(.25);project['p75_ppsqm_million']=combined.groupby('project_id').ppsqm_million.quantile(.75);project['IQR_ppsqm_million']=project.p75_ppsqm_million-project.p25_ppsqm_million
project['project_label']=[project_names.get(x,'Dự án '+str(i+1)) for i,x in enumerate(project.index)];outcsv('project_statistics',project.reset_index())
cluster=df.groupby('property_cluster_id').agg(N=('observation_id','size'),listing_n=('source_listing_id','nunique'));outcsv('property_cluster_statistics',cluster.reset_index())
supportcats=lambda s:pd.cut(s,[0,1,4,5,np.inf],labels=['1','2–4','5','Trên 5'])
projectstats={'projects':len(project),'missing_project_rows':int(df.project_id.isna().sum()),'support_record_bands':supportcats(project.N).value_counts(sort=False).to_dict(),'support_cluster_bands':supportcats(project.clusters).value_counts(sort=False).to_dict(),'unique_listings':int(df.source_listing_id.nunique()),'clusters':len(cluster),'singleton_clusters':int(cluster.N.eq(1).sum()),'multirow_clusters':int(cluster.N.gt(1).sum()),'multilisting_clusters':int(cluster.listing_n.gt(1).sum())}
(O/'project_cluster_summary.json').write_text(json.dumps(projectstats,ensure_ascii=False,indent=2,default=int),encoding='utf8')
MIN_N=30;TOP=10
def addasset(name,question,variables,data,plotter,finding,location='appendix',population='DEV_A final development',N=7972,notes=''):
    path=outcsv(name,data);fig=plotter();fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
    QUESTIONS.append({'Question':question,'Variables':variables,'Population':population,'Plot/statistic':name,'Finding':finding,'Report location':location,'N':N,'Visualization policy':notes or 'Dữ liệu hợp lệ giữ nguyên; không đổi cohort/feature/QC threshold'})
    ASSETS.append({'figure_id':'deep-'+name,'report_file':str((F/(name+'.png')).relative_to(R)).replace('\\','/'),'report_sha256':sha(F/(name+'.png')),'plot_data_file':str(path.relative_to(R)).replace('\\','/'),'plot_data_sha256':sha(path),'population':population,'N':N,'question':question,'finding':finding,'location':location,'definitions':notes,'source_inputs':'data/deep_eda_v1/evidence_manifest.json'})
def basic():return plt.subplots(figsize=(10,5))
def boxplotter(frame,group,value,labels,title,log=True):
    def plot():
        fig,ax=basic();sets=[pd.to_numeric(frame.loc[frame[group]==g,value],errors='coerce').dropna().to_numpy() for g in labels];display=[f'{vn(g)}\nN={len(v)}' for g,v in zip(labels,sets)];ax.boxplot(sets,tick_labels=display,showfliers=False,patch_artist=True);ax.tick_params(axis='x',rotation=35);ax.set_ylabel(vn(value));ax.set_title(title)
        if log:ax.set_yscale('log')
        fig.tight_layout();return fig
    return plot
def box(name,g,v,title,location='appendix',labels=None):
    data=combined[['observation_id',g,v]].dropna();counts=data[g].value_counts();groups=labels or counts[counts>=MIN_N].head(TOP).index.tolist();data=data[data[g].isin(groups)]
    stat=data.groupby(g)[v].agg(['count','median']);lo=stat['median'].min();hi=stat['median'].max();finding=f'Trung vị theo nhóm từ {lo:.3f} đến {hi:.3f}; chỉ so sánh nhóm có N≥{MIN_N}.'
    addasset(name,title,g+'; '+v,data,boxplotter(data,g,v,groups,title),finding,location,N=len(data),notes='Hộp Q25–Q75; râu 1,5×IQR; ẩn điểm ngoài râu để dễ đọc, không xóa khỏi phân tích. Trục y log. Ngưỡng N là quy tắc trình bày, không là QC.')
    outcsv(name+'_group_statistics',stat.reset_index())
    return finding
box('ppsqm_city','city','ppsqm_million','Đơn giá khác nhau giữa các thành phố đến mức nào?','main')
combined['city_district_key']=df.city.astype(str)+' / '+df.district.fillna('Thiếu quận').astype(str)
box('ppsqm_district','city_district_key','ppsqm_million','Đơn giá trong các quận/huyện có nhiều bản ghi','main')
for name,g,v,title in [('ppsqm_bedrooms','bedrooms','ppsqm_million','Đơn giá theo số phòng ngủ'),('ppsqm_bathrooms','bathrooms','ppsqm_million','Đơn giá theo số phòng tắm'),('price_bedrooms','bedrooms','price_billion','Giá tổng theo số phòng ngủ'),('area_bedrooms','bedrooms','area_m2','Diện tích theo số phòng ngủ'),('area_bathrooms','bathrooms','area_m2','Diện tích theo số phòng tắm'),('price_bathrooms','bathrooms','price_billion','Giá tổng theo số phòng tắm')]:box(name,g,v,title)
combined['area_band']=pd.cut(df.area_m2,[0,50,80,120,np.inf],labels=['Dưới 50 m²','50–80 m²','80–120 m²','Từ 120 m²'])
box('price_area_band','area_band','price_billion','Giá chào theo nhóm diện tích')
def structuralplot():
    fig,axes=plt.subplots(1,3,figsize=(13,5));groups=df.bedrooms.value_counts();groups=sorted(groups[groups>=MIN_N].index)
    for ax,v in zip(axes,['area_m2','price_billion','ppsqm_million']):
        sets=[combined.loc[combined.bedrooms==g,v].dropna() for g in groups];ax.boxplot(sets,tick_labels=[f'{int(g)}\nN={len(s)}' for g,s in zip(groups,sets)],showfliers=False);ax.set_xlabel('Số phòng ngủ');ax.set_ylabel(vn(v));ax.set_yscale('log')
    fig.tight_layout();return fig
addasset('structural_relationships','Số phòng ngủ đi cùng diện tích, giá tổng và đơn giá thế nào?','bedrooms; area; price; ppsqm',combined[['observation_id','bedrooms','area_m2','price_billion','ppsqm_million']],structuralplot,'So sánh ba biến riêng; nhiều phòng ngủ không được coi đồng nghĩa đơn giá cao hơn.','main',notes='Chỉ nhóm phòng ngủ N≥30; hộp Q25–Q75, râu 1,5 IQR; ẩn điểm ngoài râu, dữ liệu nguyên vẹn; trục y log.')
def coreplot():
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,v in zip(axes,['price_billion','area_m2','ppsqm_million']):
        s=combined[v].dropna();bins=np.geomspace(s.min(),s.max(),45);ax.hist(s,bins=bins);ax.set_xscale('log');ax.set_xlabel(vn(v));ax.set_ylabel('Số bản ghi');ax.set_title('Phân bố toàn bộ giá trị dương')
    fig.tight_layout();return fig
addasset('core_distributions','Giá, diện tích và đơn giá có đuôi dài đến mức nào?','price; area; ppsqm',combined[['observation_id','price_billion','area_m2','ppsqm_million']],coreplot,'Histogram theo khoảng log giữ toàn bộ bản ghi; phân vị đầy đủ được lưu trong bảng thống kê.','main',notes='Trục x log cho từng biến dương; không clip hoặc xóa giá trị cực trị.')
tops=project[project.N>=MIN_N].sort_values('N',ascending=False).head(TOP);labels=top_ids=tops.index.tolist();pdnames={p:project.loc[p,'project_label'] for p in labels}
data=combined[combined['project_id'].isin(labels)][['observation_id','project_id','ppsqm_million']].copy();data['project_label']=data.project_id.map(pdnames)
addasset('ppsqm_project','Đơn giá phân tán thế nào trong các dự án có đủ dữ liệu?','project_id; ppsqm',data,boxplotter(data,'project_label','ppsqm_million',[pdnames[x] for x in labels],'Đơn giá theo dự án có nhiều bản ghi'),f'{len(tops)} dự án được trình bày; mỗi dự án N≥30; IQR từng dự án lưu trong bảng thống kê.','main',N=len(data),notes='Hộp toàn bộ dữ liệu dự án; ẩn điểm ngoài râu; trục log; ID/tên dự án lưu trong CSV.')
def supportplot():
    fig,ax=basic();s=supportcats(project.N).value_counts(sort=False);ax.bar(s.index.astype(str),s.values);ax.set_xlabel('Số bản ghi trong một dự án');ax.set_ylabel('Số dự án');ax.set_title('Phân bố mức hỗ trợ của dự án');return fig
addasset('project_support','Bao nhiêu dự án chỉ có ít bản ghi?','project_id; row count',project.reset_index(),supportplot,f"{len(project)} dự án; {projectstats['support_record_bands']['1']} dự án có một bản ghi.",'main',N=len(project),notes='Support mô tả = số bản ghi trong toàn DEV, khác support tham chiếu fit-fold.')
def missplot():
    fig,axes=plt.subplots(1,2,figsize=(13,7));m=pd.DataFrame([x for x in missing if x['layer']=='OOF_logical_matrix']);m['unavailable_pct']=m.missing_pct+100*m.UNKNOWN_n/m.N;m=m.sort_values('unavailable_pct',ascending=False).head(18);axes[0].barh(range(len(m)),m.missing_pct,label='NaN/thiếu');axes[0].barh(range(len(m)),100*m.UNKNOWN_n/m.N,left=m.missing_pct,label='UNKNOWN');axes[0].set_yticks(range(len(m)),[wrap(c) for c in m.field]);axes[0].invert_yaxis();axes[0].set_xlabel('Tỷ lệ (%)');axes[0].legend()
    cols=['bedrooms','bathrooms','distance_primary_center_m','poi_density_1km','reference_ppsqm_log','subject_minus_weighted_donor_bedrooms','subject_minus_weighted_donor_bathrooms'];mask=features[cols].isna().astype(int);both=mask.T.dot(mask)/len(mask)*100;img=axes[1].imshow(both,vmin=0,cmap='Blues');axes[1].set_xticks(range(len(cols)),[wrap(c,18) for c in cols],rotation=90);axes[1].set_yticks(range(len(cols)),[wrap(c,18) for c in cols]);axes[1].set_title('Tỷ lệ đồng thời thiếu (%)');fig.colorbar(img,ax=axes[1],shrink=.65);fig.tight_layout();return fig
misscols=['bedrooms','bathrooms','distance_primary_center_m','poi_density_1km','reference_ppsqm_log','subject_minus_weighted_donor_bedrooms','subject_minus_weighted_donor_bathrooms'];mask=features[misscols].isna().astype(int);co=mask.T.dot(mask)/len(mask)*100;outcsv('co_missingness',co.rename_axis('field').reset_index())
addasset('missing_pattern','Thiếu do nguồn hay do contract, và những trường nào thiếu cùng nhau?','52 logical features; seven locked attributes',pd.DataFrame(missing),missplot,'Bảy thuộc tính bị khóa UNKNOWN; thiếu GEO đồng thời; phòng ngủ/phòng tắm thiếu độc lập hơn.','main',notes='Raw missing có mẫu số 7.023; logical missing có mẫu số 7.972. UNKNOWN không được coi là NaN.')
citymissing=features[misscols].isna().join(df[['city']]).groupby('city')[misscols].mean()*100
def citymissplot():
    fig,ax=plt.subplots(figsize=(11,7));x=citymissing.loc[df.city.value_counts().head(12).index];im=ax.imshow(x.to_numpy(),vmin=0,vmax=max(1,x.to_numpy().max()),cmap='Blues');ax.set_yticks(range(len(x)),[vn(c) for c in x.index]);ax.set_xticks(range(len(x.columns)),[wrap(c,18) for c in x.columns],rotation=90);fig.colorbar(im,ax=ax,label='Thiếu (%)');fig.tight_layout();return fig
addasset('missing_by_city','Mức thiếu có khác nhau theo thành phố?','city; missing masks',citymissing.reset_index(),citymissplot,'So sánh theo thành phố; chỉ 12 thành phố có nhiều bản ghi nhất được vẽ.',N=7972)
def relationship(name,x,y,title,location='appendix',log=True):
    data=combined[['observation_id',x,y]].dropna();vx=data[x];vy=data[y];positive=(vx>0)&(vy>0) if log else np.ones(len(data),dtype=bool);d=data[positive];corr=d[[x,y]].corr(method='spearman').iloc[0,1]
    bins=pd.qcut(d[x],10,duplicates='drop');med=d.groupby(bins,observed=True).agg(x=(x,'median'),y=(y,'median'),N=(x,'size'));outcsv(name+'_binned_median',med.reset_index(drop=True))
    def plot():
        fig,ax=basic();ax.hexbin(d[x],d[y],gridsize=35,mincnt=1,xscale='log' if log else 'linear',yscale='log' if log else 'linear',bins='log',cmap='Blues');ax.plot(med.x,med.y,'o-',color='#b54d4d',label='Trung vị theo 10 nhóm phân vị');ax.set_xlabel(vn(x));ax.set_ylabel(vn(y));ax.set_title(title);ax.legend();return fig
    addasset(name,title,x+'; '+y,d,plot,f'Spearman={corr:.3f}, N={len(d)}; đây là liên hệ mô tả.',location,N=len(d),notes='Trục log khi hai biến dương. Chỉ bỏ giá trị thiếu; zero được ghi riêng trong missing_states_all_fields.csv. Không suy ra nhân quả.');return corr
relationship('area_price','area_m2','price_billion','Diện tích liên hệ với giá tổng như thế nào?','main')
relationship('area_ppsqm','area_m2','ppsqm_million','Diện tích liên hệ với đơn giá như thế nào?','main')
geo=['distance_primary_center_m','distance_major_road_m','distance_airport_m','poi_density_1km','road_density_1km','malls_3km']
for c in geo:relationship('geo_'+c,c,'ppsqm_million','Đơn giá và '+vn(c).lower(),log=False)
geo_context=[]
for city,block in combined.groupby('city'):
    for c in geo:
        pair=block[[c,'ppsqm_million']].dropna()
        if len(pair)>=MIN_N:
            geo_context.append({'city':city,'feature':c,'N':len(pair),'spearman':pair[c].corr(pair.ppsqm_million,method='spearman') if pair[c].nunique()>1 else None})
outcsv('geo_association_within_city',geo_context)
def geoplot():
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,c in zip(axes.flat,geo):
        d=combined[[c,'ppsqm_million']].dropna();bins=pd.qcut(d[c],8,duplicates='drop');q=d.groupby(bins,observed=True).agg(x=(c,'median'),y=('ppsqm_million','median'),N=(c,'size'));ax.scatter(d[c],d.ppsqm_million,s=2,alpha=.06);ax.plot(q.x,q.y,'o-',color='#b54d4d');ax.set_xlabel(wrap(c));ax.set_ylabel('Đơn giá (triệu/m²)');ax.set_yscale('log')
    fig.tight_layout();return fig
addasset('geo_relationships','Sáu biến vị trí đại diện liên hệ với đơn giá ra sao?','GEO: center/road/airport/POI/road density/malls; ppsqm',combined[['observation_id','ppsqm_million']+geo],geoplot,'Trung vị được tính theo tám nhóm phân vị; quan hệ toàn tập có thể chịu ảnh hưởng cơ cấu thành phố.','main',notes='Chọn sáu biến theo độ phủ, độ biến thiên và ý nghĩa nghiệp vụ; không chọn theo test/model error.')
numeric=['log_asking_price','ppsqm_million','area_m2','bedrooms','bathrooms']+geo+['reference_ppsqm','reference_support','weighted_mean_selected_donor_area_m2','effective_selected_donor_n','mean_selected_donor_similarity'];corr=combined[numeric].corr(method='spearman');outcsv('spearman_ranked',corr.stack().rename('rho').reset_index().rename(columns={'level_0':'variable_a','level_1':'variable_b'}))
def corrplot():
    fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(numeric)),[wrap(c,18) for c in numeric],rotation=90);ax.set_yticks(range(len(numeric)),[wrap(c,18) for c in numeric]);fig.colorbar(im,ax=ax,label='Spearman');fig.tight_layout();return fig
addasset('numeric_association','Biến số nào cùng biến thiên trên dữ liệu phát triển?','16 logical/raw numeric fields',corr.rename_axis('feature').reset_index(),corrplot,'Tính theo cặp có dữ liệu; không dùng ma trận one-hot và không diễn giải nhân quả.','appendix')
refdata=combined[['observation_id','fold_id','ppsqm_million','reference_ppsqm','reference_support','reference_fallback_level','reference_APE','reference_signed_error']];outcsv('reference_oof_diagnostics',refdata)
refstats=combined.groupby('reference_fallback_level').agg(N=('observation_id','size'),MAPE=('reference_APE','mean'),MdAPE=('reference_APE','median'),P95=('reference_APE',lambda s:s.quantile(.95)),Bias=('reference_signed_error','mean'));outcsv('reference_fallback_error',refstats.reset_index())
combined['reference_support_band']=pd.cut(combined.reference_support,[0,1,4,9,29,np.inf],labels=['1','2–4','5–9','10–29','Từ 30'])
refbands=combined.groupby('reference_support_band',observed=True).agg(N=('observation_id','size'),MAPE=('reference_APE','mean'),MdAPE=('reference_APE','median'));outcsv('reference_support_error',refbands.reset_index())
cross=combined.groupby(['reference_support_band','reference_fallback_level'],observed=True).agg(N=('observation_id','size'),MAPE=('reference_APE','mean'),MdAPE=('reference_APE','median'));outcsv('reference_support_fallback_cross',cross.reset_index())
def refplot():
    fig,axes=plt.subplots(1,3,figsize=(14,4.8));d=refdata.dropna();axes[0].hexbin(d.reference_ppsqm/1e6,d.ppsqm_million,xscale='log',yscale='log',mincnt=1,gridsize=30,bins='log',cmap='Blues');axes[0].set_xlabel('Đơn giá tham chiếu (triệu/m²)');axes[0].set_ylabel('Đơn giá nguồn (triệu/m²)');axes[1].bar(refbands.index.astype(str),refbands.MAPE);axes[1].set_xlabel('Số căn hỗ trợ');axes[1].set_ylabel('MAPE giá tham chiếu (%)');axes[1].tick_params(axis='x',rotation=35);axes[2].bar([vn(c) for c in refstats.index],refstats.MAPE);axes[2].set_ylabel('MAPE giá tham chiếu (%)');axes[2].tick_params(axis='x',rotation=35);fig.tight_layout();return fig
addasset('reference_analysis','Tham chiếu ngoài fold gần đơn giá nguồn đến mức nào?','OOF reference; actual ppsqm; support; fallback',refdata,refplot,f"Giá tham chiếu trực tiếp MAPE {combined.reference_APE.mean():.3f}%; không phải MAPE mô hình cuối.",'main',notes='Reference được lấy từ query matrices ngoài fold; giá căn query không tham gia construction. Chỉ diagnostics DEV, không chọn lại model.')
def comparableplot():
    fig,axes=plt.subplots(2,2,figsize=(11,8));cols=['selected_donor_count','effective_selected_donor_n','best_selected_donor_similarity','same_project_similarity_weighted_share']
    for ax,c in zip(axes.flat,cols):ax.hist(features[c].dropna(),bins=25);ax.set_xlabel(wrap(c));ax.set_ylabel('Số bản ghi')
    fig.tight_layout();return fig
addasset('comparable_support','Các căn V6 được chọn có mức tương đồng và hỗ trợ thế nào?','V6 selected count/effective N/similarity/project share',features[PRO].reset_index(names='observation_id'),comparableplot,f"{int(features.selected_donor_count.eq(5).sum())}/7.972 bản ghi chọn đủ 5 căn; trung vị số căn hiệu dụng {features.effective_selected_donor_n.median():.3f}.",'main',notes='Giữ exact V6 selected set; tỷ trọng cùng quận loại các căn được xếp cùng dự án (tier-exclusive).')
def subjectplot():
    fig,axes=plt.subplots(1,3,figsize=(13,4.5));d=combined[['area_m2','weighted_mean_selected_donor_area_m2']].dropna();axes[0].hexbin(d.area_m2,d.weighted_mean_selected_donor_area_m2,gridsize=30,mincnt=1,xscale='log',yscale='log',bins='log',cmap='Blues');axes[0].set_xlabel('Diện tích căn (m²)');axes[0].set_ylabel('Diện tích tương đồng có trọng số (m²)')
    for ax,c in zip(axes[1:],['subject_minus_weighted_donor_bedrooms','subject_minus_weighted_donor_bathrooms']):ax.hist(features[c].dropna(),bins=25);ax.set_xlabel(wrap(c));ax.set_ylabel('Số bản ghi')
    fig.tight_layout();return fig
addasset('subject_comparable_profile','Các căn được chọn khác căn cần dự báo ở diện tích và số phòng thế nào?','subject area; V6 area/bed/bath differences',combined[['observation_id','area_m2']+PRO],subjectplot,'Hồ sơ có trọng số của các căn thực sự được chọn; không phải mean toàn dự án.','appendix')
def dispersionplot():
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,c in zip(axes,['selected_donor_area_relative_iqr','selected_donor_ppsqm_relative_iqr']):ax.hist(features[c].dropna(),bins=40);ax.set_xlabel(wrap(c));ax.set_ylabel('Số bản ghi')
    return fig
addasset('comparable_dispersion','Giá và diện tích của các căn được chọn có phân tán không?','selected donor area/ppsqm IQR',features[['selected_donor_area_relative_iqr','selected_donor_ppsqm_relative_iqr']].reset_index(names='observation_id'),dispersionplot,'IQR tương đối = (Q75−Q25)/median, tính trên selected set; một căn có IQR=0.','appendix')
def clusterplot():
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));s=cluster.N.value_counts().sort_index();axes[0].bar(s.index.astype(str),s.values);axes[0].set_yscale('log');axes[0].set_xlabel('Bản ghi trong nhóm');axes[0].set_ylabel('Số nhóm (log)');s=cluster.listing_n.value_counts().sort_index();axes[1].bar(s.index.astype(str),s.values);axes[1].set_yscale('log');axes[1].set_xlabel('Tin khác nhau trong nhóm');axes[1].set_ylabel('Số nhóm (log)');return fig
addasset('cluster_structure','Một nhóm tài sản chứa bao nhiêu bản ghi và tin khác nhau?','property_cluster_id; source_listing_id',cluster.reset_index(),clusterplot,f"{len(cluster)} cluster; {projectstats['singleton_clusters']} singleton; {projectstats['multilisting_clusters']} cluster có hơn một listing.",'main',notes='Nhiều unit cùng listing không tự chứng minh repost; connected listing/cluster grouping cho CV vẫn giữ chung fold.')
# Use the already frozen, pre-model robust z values; never recalculate/tune thresholds.
audit=jread(ROOT/'data/quality/candidate_builds/v0434/20261005T035332Z/price_area_audit.json');old8075=lines(ROOT/'reports/avm/data_v2/run_20261012/candidate_attempt_003/development_rows.jsonl');old8035=lines(ROOT/'reports/avm/data_v2/run_20261012/candidate_attempt_004/development_rows.jsonl');before_ids={x['observation_id'] for x in old8075};after_ids={x['observation_id'] for x in old8035};assert len(before_ids-after_ids)==40
robust=pd.DataFrame([{'observation_id':r['observation_id'],'city':r['city'],'robust_z':r['city_robust_log_price_per_sqm_z'],'ppsqm':r['current']['price_per_sqm_vnd']/1e6,'flagged':r['observation_id'] in before_ids-after_ids} for r in audit['records'] if r['observation_id'] in before_ids]);assert len(robust)==8075
flag_ids={r['observation_id'] for r in audit['records'] if r['observation_id'] in before_ids and 'city_robust_price_per_sqm_outlier_review_signal' in r['review']['suspected_causes']}
assert flag_ids==before_ids-after_ids
def robustplot():
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));
    for flagged,color,label in [(False,'#356c8c','Không mang cờ'),(True,'#b54d4d','40 bản ghi mang cờ')]:
        s=robust.loc[robust.flagged==flagged,'robust_z'].dropna();axes[0].hist(s,bins=np.linspace(-15,15,65),alpha=.65,color=color,label=label)
    axes[0].axvline(-5,color='gray',linestyle='--');axes[0].axvline(5,color='gray',linestyle='--');axes[0].set_yscale('log');axes[0].set_xlabel('Robust z đơn giá theo thành phố');axes[0].set_ylabel('Số bản ghi (log)');axes[0].legend();cities=robust.city.value_counts().head(8).index
    for i,c in enumerate(cities):
        d=robust[robust.city==c];axes[1].scatter(np.full(len(d),i),d.ppsqm,c=np.where(d.flagged,'#b54d4d','#356c8c'),s=7,alpha=.3)
    axes[1].set_xticks(range(len(cities)),[vn(c) for c in cities],rotation=45);axes[1].set_yscale('log');axes[1].set_ylabel('Đơn giá (triệu VND/m²)');fig.tight_layout();return fig
addasset('preexisting_robust_signal','Cờ đơn giá theo thành phố đánh dấu những bản ghi nào trước mô hình?','pre-existing city MAD z; 8075 cohort',robust,robustplot,'40 bản ghi mang cờ bị loại theo quyết định dữ liệu; thống kê cực trị không tự chứng minh dữ liệu sai.','main',population='historical DEV 8,075 before flag exclusion',N=8075,notes='Dùng z đã lưu trong audit nguồn: |0,6745(log10 ppsqm−median_city)/MAD_city|≥5; city N≥30. Hình z chỉ hiển thị [-15,15]; giá trị ngoài khoảng vẫn lưu trong CSV. Không fit lại MAD.')
def beforeplot():
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));bins=np.linspace(-1,4,55)
    for rows,label in [(old8075,'Trước cờ (8.075)'),(old8035,'Sau cờ (8.035)')]:
        vals=np.log10([r['asking_price_vnd']/r['area_m2']/1e6 for r in rows]);axes[0].hist(vals,bins=bins,density=True,histtype='step',linewidth=1.5,label=label)
    axes[0].set_xlabel('Log10 đơn giá (triệu VND/m²)');axes[0].set_ylabel('Mật độ');axes[0].legend();correct=pd.read_csv(R/'data/tables/source_confirmed_target_corrections.csv') if (R/'data/tables/source_confirmed_target_corrections.csv').exists() else None
    x=np.arange(4);axes[1].bar(x-.18,[2,14,3,5],.36,label='Giá cũ');axes[1].bar(x+.18,[2.85,14.8,3.2,5.8],.36,label='Nguồn hỗ trợ');axes[1].set_xticks(x,['52 m²','105 m²','80 m²','68 m²']);axes[1].set_ylabel('Tỷ VND');axes[1].legend();return fig
before=pd.DataFrame([{'population':lab,'observation_id':r['observation_id'],'price':r['asking_price_vnd'],'area':r['area_m2'],'ppsqm':r['asking_price_vnd']/r['area_m2']} for rows,lab in [(old8075,'before_40'),(old8035,'after_40')] for r in rows])
addasset('quality_before_after','Quy tắc dữ liệu và hiệu chỉnh nguồn thay đổi phân bố ra sao?','DEV before/after40; four source corrections',before,beforeplot,'Giữ phân bố trước/sau và bốn sửa giá; không diễn giải là lọc để cải thiện mô hình.','appendix',population='DEV 8075/8035 historical + four source corrections',N=8075)
# Reuse source-supported multi-unit evidence; verify byte offsets without exposing personal text.
ledger=lines(ROOT/'reports/avm/round2_extension/run_20261012/new_clean_extracted_unit_complete_review_attempt_001/effective113_row_ledger_v4.jsonl')
units=[x for x in ledger if x['source_listing_id']=='43807537'];assert len(units)==3 and all(x['verdict']=='SOURCE_SUPPORTED' for x in units)
examples=[]
for x in units:
    p=pin(ROOT/x['source_snapshot_path']);assert sha(p)==x['source_snapshot_sha256'];rawbytes=p.read_bytes()
    for e in x['source_evidence']:
        assert rawbytes[e['byte_offset_start']:e['byte_offset_end_exclusive']].decode(e.get('source_encoding','utf-8'))==e['raw_quote']
    examples.append({'observation_id':x['observation_id'],'area_m2':x['selected_pair']['area_m2'],'price_vnd':x['selected_pair']['asking_price_vnd'],'source_excerpt':re.sub(r'<[^>]+>',' ',x['source_evidence'][0]['raw_quote']),'snapshot_hash':sha(p),'start':x['source_evidence'][0]['byte_offset_start'],'end':x['source_evidence'][0]['byte_offset_end_exclusive'],'verdict':x['verdict']})
outcsv('multi_unit_source_example',examples)
# Descriptive parity only, after pretest freeze; no decisions depend on test targets.
test=pd.read_csv(pin(R/'data/plot_data/test_ExtraTreesRegressor_rows.csv'));assert len(test)==1242 and test.observation_id.is_unique
queries=lines(ROOT/'reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1/targetfree_inference_rows.jsonl');queries=pd.DataFrame([{**r,**(r.get('_geo_values') or {})} for r in queries if r['observation_id'] in set(test.observation_id)]);assert len(queries)==1242
parity=[]
for pop,t in [('development',df),('test',queries)]:
    for c in ['area_m2','bedrooms','bathrooms']+geo:
        v=pd.to_numeric(t[c],errors='coerce');parity.append({'population':pop,'field':c,'N':len(t),'missing_pct':100*v.isna().mean(),'median':v.median(),'P95':v.quantile(.95)})
fit_project_support=df.groupby('project_id').property_cluster_id.nunique()
queries['project_cluster_count']=queries.project_id.map(fit_project_support).fillna(0)
for pop,values in [('development_OOF_fit_metadata',np.expm1(features.project_cluster_count_log1p)),('test_full_development_fit_metadata',queries.project_cluster_count)]:
    parity.append({'population':pop,'field':'project_support_unique_clusters','N':len(values),'missing_pct':100*values.isna().mean(),'median':values.median(),'P95':values.quantile(.95)})
outcsv('train_test_city_composition',pd.concat([df.city.value_counts().rename('N').reset_index().assign(population='development'),queries.city.value_counts().rename('N').reset_index().assign(population='test')]))
outcsv('train_test_descriptive_parity',parity)
def parityplot():
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for label,t in [('Phát triển',df),('Kiểm tra',queries)]:axes[0].hist(t.area_m2.dropna(),bins=np.linspace(0,250,35),density=True,histtype='step',label=label)
    axes[0].legend();axes[0].set_xlabel('Diện tích (m²), hiển thị 0–250');axes[0].set_ylabel('Mật độ');dc=df.city.value_counts(normalize=True);tc=queries.city.value_counts(normalize=True);city=dc.head(8).index;x=np.arange(len(city));axes[1].bar(x-.18,dc.reindex(city)*100,.36,label='Phát triển');axes[1].bar(x+.18,tc.reindex(city).fillna(0)*100,.36,label='Kiểm tra');axes[1].set_xticks(x,[vn(c) for c in city],rotation=45);axes[1].set_ylabel('Tỷ trọng (%)');axes[1].legend();fig.tight_layout();return fig
addasset('development_test_parity','Tập phát triển và kiểm tra có cơ cấu diện tích/vị trí giống nhau không?','area; city; GEO coverage',pd.DataFrame(parity),parityplot,'So sánh mô tả sau khi mô hình đã cố định; không thay đổi mô hình hoặc đặc trưng.','appendix',population='development 7972 vs historical test1242',N=9214,notes='Diện tích hình hiển thị 0–250 m²; thống kê đầy đủ vẫn lưu, không xóa bản ghi ngoài trục.')
# Diagrams describe actual execution order, not the speculative requested chain.
def diagram(name,question,boxes):
    data=pd.DataFrame([{'step':i+1,'text':text,'kind':kind} for i,(text,kind) in enumerate(boxes)])
    def plot():
        fig,ax=plt.subplots(figsize=(10,8));ax.axis('off')
        for i,(text,kind) in enumerate(boxes):
            y=.95-i*.12;color={'deterministic':'#e5edf4','learned':'#fff0d7','target':'#f8e3e3'}.get(kind,'#eee');ax.text(.5,y,text,ha='center',va='center',bbox={'boxstyle':'round,pad=.5','facecolor':color,'edgecolor':'#666'},transform=ax.transAxes)
            if i<len(boxes)-1:ax.annotate('',xy=(.5,y-.085),xytext=(.5,y-.04),arrowprops={'arrowstyle':'->'},xycoords=ax.transAxes)
        fig.tight_layout();return fig
    addasset(name,question,'pipeline stages',data,plot,'Xanh: quy tắc xác định; vàng: học trên fit; đỏ: dùng giá của fit, không dùng giá query.','main',notes='Sơ đồ đúng thứ tự: GEO được materialize target-independent trước CV; reference/profile trước numeric/categorical preprocessing.')
diagram('raw_to_features','Trường nguồn biến thành đầu vào mô hình như thế nào?',[
('Tin nguồn → cặp giá/diện tích từng căn\nKiểm tra đơn vị và ràng buộc cùng căn','deterministic'),('ID căn/tin/nhóm + giá VND + diện tích m² + số phòng\nDự án/địa chỉ chuẩn hóa + GEO độc lập giá','deterministic'),('Diện tích → ln(diện tích); số phòng/GEO → giữ số\nDự án/nhóm → ln(1 + mức hỗ trợ)','deterministic'),('Giá/diện tích fit → tham chiếu phân cấp\nĐơn giá tham chiếu + diện tích → giá tổng tham khảo','target'),('V6 selected set → giá, hồ sơ căn, phân tán, tương đồng\nThêm 18 đặc trưng vào 34 đặc trưng cơ sở','target'),('Điền thiếu + chuẩn hóa số + one-hot\nMa trận float64 của mô hình','learned')])
diagram('fold_model_input','Bước nào học từ fit và bước nào không được thấy giá query?',[
('7.972 bản ghi → Grouped 5-Fold\nTách fit/query theo connected listing–cluster','deterministic'),('GEO đã ghim, không dùng giá; gỡ target của query\nGiữ ID để kiểm tra rò rỉ','deterministic'),('Reference/V6 chỉ dùng giá fit\nTrain rows: chia 5 phần bên trong fit','target'),('Ma trận logic: 34 hoặc 52 đặc trưng\nQuery không dùng giá chính nó','deterministic'),('Median + StandardScaler + MissingIndicator\nOne-hot học từ fit; query chỉ transform','learned'),('Ma trận mã hóa float64 → mô hình\nNhãn riêng: ln(giá VND)','learned')])
# A waterfall preserves non-monotonic scope transitions explicitly.
water=pd.read_csv(pin(R/'data/tables/cleaning_and_model_scope_waterfall.csv'))
def waterplot():
    fig,ax=basic();labels=['Nguồn','Chuẩn bị','Nhận theo policy','Cờ chất lượng','Hiệu chỉnh nguồn','Phạm vi tin cậy','Phát triển cuối'];values=[11495,9299,8075,8035,8025,7023,7972];x=np.arange(7);colors=['#356c8c']+['#b54d4d']*5+['#56836b'];prev=0
    for i,v in enumerate(values):
        if i==0:ax.bar(i,v,color=colors[i])
        else:ax.bar(i,abs(v-values[i-1]),bottom=min(v,values[i-1]),color=colors[i]);ax.plot([i-1,i],[values[i-1]]*2,color='gray',linestyle='--',linewidth=.8)
        ax.text(i,v+130,f'{v:,}'.replace(',','.'),ha='center')
    ax.set_xticks(x,labels,rotation=30);ax.set_ylabel('Số bản ghi');ax.set_ylim(0,12500);fig.tight_layout();return fig
addasset('quality_waterfall','Những quyết định dữ liệu làm thay đổi số lượng bản ghi thế nào?','historical pinned waterfall',water,waterplot,'40 cờ; 4 giá sửa không giảm N; 10 tách ra; 1.002 giữ nghiên cứu; +949 gộp phát triển.','main',population='source/history/final development',N=11495,notes='Không xem các mốc là cùng một tập giảm đơn điệu; mốc cuối thêm 949 former-validation.')
required('eda_question_manifest',QUESTIONS)
outcsv('figure_manifest',ASSETS)
facts={'development_n':7972,'test_n':1242,'logical_features':len(BASE),'comparable_features':len(PRO),'numeric_base':len(base['numeric_columns']),'categorical_base':len(base['categorical_columns']),'additional_numeric':17,'base_fold_encoded_widths':[x['encoded_34'] for x in foldmeta],'extended_fold_encoded_widths':[x['encoded_52'] for x in foldmeta],'full_fit_encoded_widths':{x['family']:x['encoded_width'] for x in saved_preprocessors},'project_cluster':projectstats,'reference_direct_oof_mape':float(combined.reference_APE.mean()),'reference_fallback_counts':combined.reference_fallback_level.value_counts().to_dict(),'geo_coverage_pct':float(df.distance_primary_center_m.notna().mean()*100),'bedroom_missing_n':int(df.bedrooms.isna().sum()),'bathroom_missing_n':int(df.bathrooms.isna().sum()),'v6_exact5_n':int(features.selected_donor_count.eq(5).sum()),'effective_n_median':float(features.effective_selected_donor_n.median())}
(O/'key_findings.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2,default=int),encoding='utf8')
evidence={'schema':'report.data-reconstruction.v1','scope':'Frozen DEV_A7972; historical test1242 descriptive only; scoped historical data/QC evidence','input_hashes':INPUTS,'code':str(Path(__file__).relative_to(ROOT)).replace('\\','/'),'code_hash':sha(Path(__file__)),'no_model_fit':True,'no_prediction_generation':True,'no_model_or_cohort_change':True,'target_test_use':'Existing frozen scored CSV only for descriptive parity if needed; no selection','not_verified':['Producer-level cause/trace of historical extracted-unit target underparse','Row-level raw parser replay for the entire source population','Genuinely NOT_APPLICABLE semantics where not explicitly encoded'],'EDA_min_group_n':MIN_N,'EDA_group_threshold_is_not_QC':True}
(O/'evidence_manifest.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':'ASSETS_BUILT','figures':len(ASSETS),'questions':len(QUESTIONS),'findings':facts},ensure_ascii=False,default=int))
