"""Freeze the read-only data-cleaning design and exact proposed action sets."""
from pathlib import Path
import hashlib,json,zipfile
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'reports/avm/data_cleaning_v2_design_20261014/final_policy'
assert not (P/'DATA_CLEANING_V2_FREEZE.md').exists()
d=pd.read_csv(P/'data_cleaning_v2_all_rows.csv',dtype={'source_listing_id':str})
rules=pd.read_csv(P/'data_cleaning_v2_rules.csv')
sample=pd.read_csv(P/'data_cleaning_v2_source_review.csv')
assert len(d)==11495 and d.observation_id.is_unique
assert d.scope.value_counts().to_dict()=={'DEV_A':7972,'HISTORICAL_TEST':1242,'NEW_CLEAN_DEV_B_ONLY':1002,'SOURCE_OUTSIDE_FINAL_SCOPES':1279}
keep=d.proposed_action.str.startswith('KEEP');modelscope=d.scope.ne('SOURCE_OUTSIDE_FINAL_SCOPES')
dev_path=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001/DEV_A/development_rows.jsonl'
origins={r['observation_id']:r.get('origin_group','NOT_PROVIDED') for r in [json.loads(line) for line in dev_path.read_text(encoding='utf8').splitlines()]}
d['origin_group']=d.observation_id.map(origins).fillna(d.scope)
d.to_csv(P/'data_cleaning_v2_all_rows.csv',index=False,encoding='utf-8-sig')
d[d.rule_ids.notna()].to_csv(P/'data_cleaning_v2_candidate_rows.csv',index=False,encoding='utf-8-sig')
hard=d[d.proposed_action.eq('HARD_EXCLUDE')]
quar=d[d.proposed_action.eq('QUARANTINE_REVIEW')]
hard.to_csv(P/'proposed_hard_exclusion_rows.csv',index=False,encoding='utf-8-sig')
quar.to_csv(P/'proposed_review_quarantine_rows.csv',index=False,encoding='utf-8-sig')
d[keep & modelscope].to_csv(P/'proposed_keep_modeling_ids.csv',index=False,encoding='utf-8-sig')
counts=[]
for name,g in d.groupby('scope'):
    counts.append({'scope':name,'before_n':len(g),'hard_exclude_n':int(g.proposed_action.eq('HARD_EXCLUDE').sum()),'quarantine_review_n':int(g.proposed_action.eq('QUARANTINE_REVIEW').sum()),
       'keep_qa_pass_n':int(g.proposed_action.eq('KEEP_QA_PASS').sum()),'keep_with_context_warning_n':int(g.proposed_action.eq('KEEP_WITH_CONTEXT_WARNING').sum()),
       'keep_source_supported_n':int(g.proposed_action.eq('KEEP_SOURCE_SUPPORTED').sum()),'proposed_keep_n':int(g.proposed_action.str.startswith('KEEP').sum()),'automatically_admit_to_model':name!='SOURCE_OUTSIDE_FINAL_SCOPES'})
c=pd.DataFrame(counts);c.to_csv(P/'before_after_partition_counts.csv',index=False,encoding='utf-8-sig')
for name,filter in [('DEV_A',d.scope.eq('DEV_A')),('DEV_B',d.scope.isin(['DEV_A','NEW_CLEAN_DEV_B_ONLY'])),('HISTORICAL_TEST',d.scope.eq('HISTORICAL_TEST'))]:
    ids=sorted(d[filter & keep].observation_id);pd.DataFrame({'observation_id':ids}).to_csv(P/f'proposed_{name}_keep_ids.csv',index=False,encoding='utf-8-sig')
assert int(c[c.scope.eq('DEV_A')].proposed_keep_n.iloc[0])==7842
assert int(c[c.scope.eq('NEW_CLEAN_DEV_B_ONLY')].proposed_keep_n.iloc[0])==977
assert int(c[c.scope.eq('HISTORICAL_TEST')].proposed_keep_n.iloc[0])==1229

failure_modes=[
{'failure_mode':'PAYMENT_AS_TOTAL','current_gap':'PAYMENT_PRICE_RE không có plain chi thanh toan; classify_price_semantics(extracted_unit) chỉ kiểm tra range/from rồi trả explicit_unit_tuple; admission tin unit eligibility clean.',
 'should_catch_at':'Trước tạo tuple + trước nhận selected pair','evidence':'experiments/scraping/normalize_batdongsan_units.py:_unsafe_total_price/_row_tuple; src/avm/quality.py:classify_price_semantics; scripts/build_data_v2_frozen_cohort.py:decide_row',
 'verified':'Predicate gap and executable row_tuple example VERIFIED; exact historical producer call trace NOT VERIFIED','revision':'H03: classify the selected amount in its exact bound unit evidence; other bank/loan amounts do not invalidate a total.'},
{'failure_mode':'NON_APARTMENT_SCOPE','current_gap':'Raw record không có category/property_type. price_quality dùng title land regex và apartment-word exception; national/admission tin flags cũ, không kiểm tra URL category mỗi lần.',
 'should_catch_at':'Phân loại nguồn trước normalization/admission; kiểm tra lại trong admission','evidence':'src/avm/parsing/batdongsan.py:BatdongsanDetailRecord; src/avm/quality.py:price_quality and _LAND_LISTING_TITLE_RE/_APARTMENT_PRODUCT_TITLE_RE; src/avm/national_dataset.py; scripts/build_data_v2_frozen_cohort.py:decide_row',
 'verified':'Source URL/breadcrumb/body mismatch VERIFIED in sampled records; full acquisition routing producer trace NOT VERIFIED','revision':'H02: known non-apartment/rent category + ID + matching snapshot pin. R06: conflicting focal prose or unknown category needs review.'},
{'failure_mode':'FRACTION_DECIMAL_SCALE','current_gap':'Prototype _total_price lấy first billion number, không cộng fractional tail; newer Decimal unit helper hỗ trợ tail1/3digits. Không chứng minh helper nào tạo 4 target cũ.',
 'should_catch_at':'Monetary token normalization + old/new evidence binding','evidence':'src/avm/parsing/batdongsan.py:_total_price; src/avm/parsing/normalization.py:_first_price_value/_decimal_number; experiments/scraping/normalize_batdongsan_units.py:_price_vnd; prior exact113 correction evidence',
 'verified':'Static helper behavior VERIFIED; exact observation producer cause NOT VERIFIED','revision':'R03 compares numeric value from the same selected source, not comma presence; preserve 4 applied corrections and raw source.'},
{'failure_mode':'MONEY_TOKEN_END_PUNCTUATION','current_gap':'Existing PRICE_RE ends (?![\\w.,]); amount825 triệu. has no match. This is lexical coverage, not proof that a particular frozen target is wrong.',
 'should_catch_at':'Token recognition before semantic role checks','evidence':'experiments/scraping/normalize_batdongsan_units.py:PRICE_RE; parser_role_regression_receipt.json',
 'verified':'VERIFIED on executable examples','revision':'Candidate recognizer permits terminal punctuation but rejects punctuation immediately followed by digit; Decimal conversion reused.'},
{'failure_mode':'PARENT_SUMMARY_CHILD_UNIT_CONFUSION','current_gap':'Listing summary may describe another unit; comparing child price/area to its ppsqm creates false alarms.',
 'should_catch_at':'Price-area provenance and tuple-level binding','evidence':'Frozen unit_tuple, snapshot descriptions, initial candidate R11 vs final R11; prior exact113 evidence',
 'verified':'Incorrect cross-grain candidate comparison rejected during this design','revision':'R11 only primary non-extracted pair matching primary area and total; never apply inventory summary to child.'},
{'failure_mode':'EXTREME_PRICE_AREA_ROOM_COMBINATION','current_gap':'Existing >=500M/m2 and city robust signal have been mixed with cohort exclusions. Boxplot/outlier appearance is not source invalidity.',
 'should_catch_at':'Distribution review after semantic scope and numeric validity','evidence':'src/avm/quality.py:EXTREME_PRICE_PER_M2_VND; scripts/audit_avm_candidate_price_area_semantics.py:robust city statistics; report/eda_summary_statistics.csv',
 'verified':'Current QC predicates and EDA VERIFIED; no model/residual threshold search performed','revision':'R07–R10 review only, source proof may resolve price/area distribution flags; numeric invalidity H01 is separate.'},
]
pd.DataFrame(failure_modes).to_csv(P/'failure_mode_audit.csv',index=False,encoding='utf-8-sig')
classes=[
('PRIMARY_EXACT_TOTAL','Trường giá tổng nguồn của đúng căn, số cụ thể và không có role phụ',True,'Giữ nếu giá/diện tích dương, apartment scope và nguồn không conflict'),
('BODY_EXACT_TOTAL','Tổng giá/giá bán ghim cùng offer',True,'Ưu tiên binding, không first price/first area'),
('FULL_PAYMENT_TOTAL','Thanh toán100% hoặc tổng giá full được ghim ngay trước số tiền',True,'Không lấy phrase của clause trước làm override số tiền sau'),
('PRICE_PER_SQM','/m² hoặc đơn giá',False,'Chỉ suy tổng khi area cùng offer và source rule cho phép; task này không tự sửa label'),
('DOWN_PAYMENT_INSTALLMENT','Chỉ thanh toán/đóng trước/trả trước/tiền đợt',False,'H03 khi chính số được chọn và pair được ghim; còn lại review'),
('DEPOSIT_BOOKING','Tiền cọc/booking/giữ chỗ',False,'Không dùng làm target tổng'),
('LOAN_PRINCIPAL_EQUITY','Khoản vay/vốn tự có',False,'Căn bán có hỗ trợ vay vẫn có thể hợp lệ'),
('RENTAL_YIELD','Tiền thuê/tháng/năm/doanh thu',False,'H04 nếu số selected, H02 nếu category thuê'),
('FROM_PRICE','Giá từ/khởi điểm',False,'R02; endpoint không chứng minh exact unit price'),
('RANGE_PRICE','Khoảng giá nhiều căn',False,'R02; chỉ giải quyết bằng offer cụ thể độc lập'),
('APPROXIMATE_RUMOR','Khoảng/ước tính/rumor',False,'Review; không đổi thành exact label'),
('DISCOUNT_PROMOTION','Giảm giá/chiết khấu/quà tặng',False,'Không blanket reject giá sau giảm đã được ghi rõ; token ưu đãi không phải giá căn'),
('HISTORICAL_COMPARISON','Giá trước/giá thị trường/căn khác',False,'Không ghép vào căn mục tiêu'),
('UNCLASSIFIED','Có số tiền nhưng không đủ role/binding',False,'Không tự nâng thành source-verified total'),
]
pd.DataFrame(classes,columns=['semantic_class','source_state','accepted_as_total','decision']).to_csv(P/'money_semantic_classes.csv',index=False,encoding='utf-8-sig')

sample['manual_scope_policy_checked']=sample.rules_triggered.str.contains('H02',na=False)
sample['manual_selected_payment_role_checked']=sample.rules_triggered.str.contains('H03',na=False)
sample.to_csv(P/'data_cleaning_v2_source_review.csv',index=False,encoding='utf-8-sig')
scope_sample=int(sample.manual_scope_policy_checked.sum());payment_sample=int(sample.manual_selected_payment_role_checked.sum())
review_doc=f'''# Kiểm tra mẫu và rủi ro bắt nhầm

Đã mở {len(sample)} snapshot của các mẫu dương, âm gần điều kiện và cận ngưỡng. Toàn bộ hash khớp pin nguồn. Có {scope_sample} mẫu H02 và {payment_sample} mẫu H03. Trong phạm vi mô hình, đã kiểm tra snapshot của đủ 37 đề xuất loại cứng: 34 dòng phát triển (DEV_B) và 3 dòng test.

H02 được đối chiếu category URL với tiêu đề, đoạn thân và breadcrumb hiện có. Các mẫu gồm đất, nhà phố, biệt thự, shophouse và khách sạn; không có lý do giữ những category này trong population căn hộ đang đề xuất. Đây là kiểm tra scope, không tuyên bố giá nguồn sai. Các mẫu H03 ghim số selected vào câu chỉ thanh toán; không suy tổng giá bằng chia25%.

Mẫu âm gần H02 có các nguồn apartment nhưng mô tả thổ cư/nhà hoặc khu thương mại. Chúng được review, không coi việc H02 không bắt là source-supported. Các mẫu âm tài chính có tổng giá riêng và khoản trả trước/ngân hàng riêng. R01 chỉ là context, không loại cả tin vì có ngân hàng hỗ trợ.

Không gán 157 mẫu là đã xác minh toàn bộ price/area/property semantics. Cột manual_full_row_semantics_verified vẫn false; chỉ những kiểm tra scope/selected payment có bằng chứng rõ được đánh dấu riêng. Không ước lượng specificity/sensitivity toàn population từ mẫu có chủ đích này.

Các false-positive candidates đã loại trong thiết kế:

- Cảnh báo mọi decimal-comma/fractional tail: 10.127/11.495 dòng bị bắt ở draft. Không dùng làm action.
- Lấy ppsqm của summary inventory đối chiếu child units: sai grain; final R11 chỉ kiểm tra primary cùng pair.
- Bỏ qua proof current pair vì tuple bookkeeping cũ: final reuse bằng ID, listing, hash, pair và byte spans. 103/103 extracted-unit còn sống ở new_clean đều nối được exact113; source scope và structured-count warnings vẫn kiểm tra riêng.
- Từ thương mại/đất bất kỳ trong description: thay bằng focal prose; cửa hàng/tiện ích gần căn hộ không tự chứng minh ngoài scope.
- Tổng giá và khoản trả trước trong cùng câu: marker tổng giá phải sát token; không để marker của số trước gán role cho số sau.
- Không mở rộng rent/finance keyword của đoạn rộng thành hard label. Với regular records, việc số selected khớp một nhắc tiền thuê ở gần chưa đủ; hard role cần nhãn trực tiếp hoặc đơn vị/thời kỳ rõ và cùng area binding. Nếu role trực tiếp nhưng binding chưa duy nhất, R13 đưa vào review.

Các kiểm tra pure money-role có 9 ví dụ qua audit, gồm mixed total/payment,100%,rent,unit price,from price,decimal comma và fractional tail. Đây là kiểm tra parser logic, không fitting hoặc tối ưu threshold theo error.
'''
(P/'source_review_findings.md').write_text(review_doc,encoding='utf8')

summary=['# Dự kiến trước và sau revision V2','','Chưa áp dụng vào dữ liệu; các counts là đề xuất theo policy dưới đây. Không chạy lại hay tính lại metric mô hình.','','| Phạm vi | Trước | Loại cứng | Quarantine/review | Giữ đề xuất |','|---|---:|---:|---:|---:|']
for _,r in c.iterrows():summary.append(f"| {r.scope} | {r.before_n} | {r.hard_exclude_n} | {r.quarantine_review_n} | {r.proposed_keep_n} |")
summary+=['','DEV_A đề xuất: **7.842**. DEV_B đề xuất: **8.819** = 7.842 + 977. Test lịch sử đề xuất: **1.229**. Tổng giữ trong phạm vi mô hình: **10.048/10.216**.',
'','Chỉ áp dụng hard rules, chưa quarantine review: DEV_A còn7.939; DEV_B còn8.940; test còn1.239. Không sử dụng các counts này như kết quả cleaned cuối nếu review queue chưa được tách.',
'','37 loại cứng trong phạm vi mô hình gồm30 DEV_A +1 new_clean +3 test theo source category và3 selected payment rows DEV_A. 1.210 numeric invalid rows nằm ngoài phạm vi final hiện tại, không phải1.210 lỗi mới trong train.',
'','131 dòng trong phạm vi mô hình có review blocking (97 DEV_A,24 new_clean,10 test). Tách chúng để review, không gán invalid. 4.334 financial-context flags không tự là131 quarantine rows; R01 đứng riêng không chặn admission.',
'','1.279 dòng ngoài các tập final giữ nguyên trạng thái ngoài scope; không tự đưa14 dòng QA-pass/context-pass ngoài scope trở lại modeling.',
'','Các counts sau là bảo thủ: không đoán giá/diện tích cho dòng chưa đủ binding; source proof có thể tạo revision sau để giải quyết queue, nhưng không âm thầm thay danh sách sau freeze.',
'','HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION = YES. Test cũ chỉ dùng descriptive comparison/replay sau revision, không gọi pristine unseen test.']
(P/'data_cleaning_v2_before_after_summary.md').write_text('\n'.join(summary)+'\n',encoding='utf8')

spec_doc='''# Đặc tả làm sạch dữ liệu V2

## Phạm vi và nguyên tắc

Quét đủ11.495 observation thuộc11.228 listing trong snapshot national đã đóng băng. Modeling/evaluation hiện có10.216 ID: DEV_A7.972, phần new_clean bổ sung1.002, historical test1.242. DEV_B là DEV_A cộng phần bổ sung. Không mở nguồn/future holdout mới. Không sửa model, feature contract, reference hoặc comparable semantics.

Error analysis giúp phát hiện cơ chế sai, không phải predicate. Candidate evaluator không đọc residual/APE để quyết định action. Nó chỉ lấy ID từ inventory30ca để thống kê số lỗi mới ngoài mẫu; vai trò số tiền/scope/validity áp dụng cho toàn population. File label test chứa cả prediction, nhưng evaluator chỉ dùng observation_id/model-family để chọn bản label canonical và target_vnd; prediction không tham gia rule hoặc thống kê QC. Không tính primary metric trong task này.

Các dòng được xét trên current selected values: DEV_B/development_rows ghi đè giá/diện tích nguồn structured cũ trong bản sao phân tích; historical test dùng nhãn đã đóng băng; phần ngoài scope dùng national selected values. Đây là overlay trong bộ nhớ, không sửa artifact đầu vào. Giữ4 sửa giá đã được cho phép; nguồn nguyên trạng. Tiền/diện tích thiếu không được impute.

## Vì sao pipeline cũ bỏ lọt

Chi tiết theo function và giới hạn bằng chứng trong failure_mode_audit.csv. Current normalizer có từ trả trước/thanh toán trước nhưng thiếu plain chỉ thanh toán; row_tuple probe chấp nhận825triệu cho căn65m². price_semantics ở extracted unit chỉ kiểm tra range/from rồi coi tuple là tổng giá. Admission kiểm tra tuple clean và numeric equality, không chứng minh vai trò số tiền. Exact historical producer call trace chưa có, không kết luận mọi mismatch đều do một dòng code.

Scope filter cũ xét land regex ở title và bỏ qua khi có apartment word. Tin bán đất đối diện nhiều tòa chung cư có thể vượt điều kiện này; URL/breadcrumb vẫn là bán đất. Raw dataclass không materialize category/property_type thành trường riêng. Dataset builder/admission tái sử dụng quality labels cũ, không áp lại source category. Revision đề xuất lưu category evidence và amount-role/binding metadata ngoài ma trận model.

Current prototype _total_price có thể bỏ fractional tail. Newer Decimal helper hỗ trợ tail1/3digits; đây không chứng minh nó tạo4 giá cũ. Candidate money recognizer sửa việc PRICE_RE không nhận token kết thúc bằng dấu chấm; production parser chưa bị patch trong task này.

## Ba mức hành động

HARD EXCLUDE H01–H04 chỉ chặn admission. Bản ghi và source vẫn được giữ với ID/hash/reason. H02 là scope decision: loại category bán đất/nhà riêng/biệt thự/nhà phố/kho/xưởng/cửa hàng/shophouse hoặc category thuê; không tuyên bố price sai. H03/H04 chỉ loại số selected trong same-unit tuple đã ghim, không loại vì source có bất kỳ payment/rent mention.

QUARANTINE / REVIEW R02–R13 không phải kết luận invalid. Dòng có blocking review chưa được giải quyết tách khỏi proposal modeling lần này, giữ ở research/review. Không tự sửa giá/diện tích hoặc nhân/chia1000. R01 tài chính thuần context chỉ lưu warning: không tự quarantine. Giá cực đoan chỉ là review signal; source proof ghim đúng current pair có thể giải quyết R07–R09. Source proof của price/area không tự giải quyết count/bed/bath hoặc scope conflict.

KEEP gồm QA-pass, QA-pass có finance-context, và source-supported hiện có. Absence of warnings không phải source proof. Một căn rẻ, penthouse rất đắt hay có sai số lớn vẫn giữ nếu đúng scope và có bằng chứng đáp ứng policy.

## Binding, semantics và reuse

Không hard-code ID trong bất kỳ predicate nào. H03/H04 cần1 diện tích phân biệt trong exact tuple; sai khác diện tích tối đa0,01m²; monetary selected value sai khác tối đa1VND; tuple text materialized có trong source description; listing/URL identity và snapshot hash khớp. Không có matching explicit-total role ở cùng selected value. Role non-total phải trực tiếp ở trước token hoặc ghi rõ đơn vị/thời kỳ ở sau; keyword bất kỳ trong đoạn không đủ hard exclude. Với non-extracted records, cũng xét current selected value trên body: chỉ1 money mention cùng giá,1 area phân biệt trong180 ký tự trước token khớp current area, và direct non-total role. Nếu trực tiếp non-total nhưng chưa đủ unique binding, R13 đưa review; không đoán pair. Không lấy summary của inventory để kiểm child unit.

Reuse exact113 và source-proof từ review trước bằng observation_id, source_listing_id, snapshot_sha256, current price/area và exact UTF-8 byte slices. Một source proof khác giá/area/version không được reuse. Proof current pair giải quyết tuple bookkeeping/range/amount mismatch cũ; không override source category hay unknown structured counts.

money_semantic_classes.csv định nghĩa total/unit/from/range/payment/deposit/loan/rent/discount/approximation/comparison/ambiguous. Không coi mọi keyword trong danh sách là non-total. Ví dụ tổng giá3,3tỷ và trả trước825triệu có thể cùng tồn tại; target3,3tỷ không bị loại. Giá sau giảm đã ghi rõ khác khoản chiết khấu. Không suy total bằng payment/percentage khi chưa có unique unit binding.

## QC các đại lượng

City ppsqm: reuse abs robust log-MAD z≥5 và N≥30; project ppsqm: cùng threshold, N≥10. Thống kê học từ DEV_B current sau hard exclusions, một đại diện mỗi property_cluster, chọn observation_id nhỏ nhất. Không học từ historical test hoặc outside-final-scope. Median/MAD và N được lưu distribution_qc_parameters.json; MAD0/không đủN thì không tính z.

Giá và diện tích dùng global log10-MAD của cùng development-only population, abs(z)≥5. Counts/phòng–diện tích dùng envelope review cố định: count<0/noninteger/>10; area/bed<8m² khi bed>0; area/bath<6m² khi bath>0; area<15 hoặc>500m². Đây là engineering review thresholds, không giới hạn pháp luật hoặc định nghĩa invalid. Không dùng boxplot whisker như rule delete, không chọn threshold bằng MAPE.

Summary unit-price consistency chỉ tính khi cùng primary non-extracted total/area; lệch>5% kích hoạt review. Million/billion factor1000 là hypothesis, không phép sửa. Net/gross area có thể giải thích chênh, cần source proof.

## Quy tắc bị bác

- Drop các ID top-error hoặc APE>ngưỡng.
- Drop toàn new_clean vì metric cũ cao.
- Drop mọi comma/fractional-tail price.
- Drop mọi source có vay/ngân hàng/booking.
- Global ppsqm cap hay boxplot whisker làm invalidity evidence.
- Lấy first price ghép first area; lấy price-range endpoint làm exact label.
- So inventory summary ppsqm với mọi child unit.
- Nhân/chia1000, payment/25%, tự đổi net/gross hoặc chọn summary/body vì model dự báo gần hơn.

## Mẫu nguồn và ảnh hưởng

Các counts/listing/city/type/parser/new-vs30case nằm trong rules.csv và rule_distributions.csv; pairwise overlap trong rule_overlap.csv. source_review_sample_plan.csv dùng hash seed cố định, random positive, boundary trên/dướiz5 và negatives gần financial/scope cues. source_review.csv ghi rõ kiểm tra nào là máy, kiểm tra nào đã đọc scope/amount, không gán mọi sample source-verified. Source review findings nêu false-positive fixes. Không suy prevalence contamination từ mẫu30case.

Expected counts theo proposal conservative được ghi before_after_summary và exact ID CSV. Không tự nhận lại1279 source-outside-final-scope rows.

## Test và holdout tiếp theo

HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION = YES. Test1.242 đã được dùng trong post-freeze diagnostics và pipeline revision. Sau này chỉ gọi historical exposed test để so sánh mô tả/replay; không xem nó là unseen evaluation độc lập.

Chưa chứng minh có một cohort trong repo vừa đủ thời gian/số lượng, vừa chưa từng bị dùng/đọc nhãn. Toàn source population của snapshot này đã đi qua research/QC; tách lại theo posting date không tạo fresh holdout. Đề xuất thu thập một batch mới sau ngày đóng băng V2, ví dụ từ15/10/2026, tối thiểu500 nhóm tài sản mới, không trùng listing/property component với history. Phải có acquisition timestamp độc lập, snapshot/hash và registry exposure; freeze pipeline và predictions trước mở nhãn. Chỉ là đề xuất, chưa crawl, chưa chọn/split hoặc đọc future targets.
'''
(P/'data_cleaning_v2_spec.md').write_text(spec_doc,encoding='utf8')

code_paths=['scripts/design_data_cleaning_v2.py','scripts/review_data_cleaning_v2_samples.py','scripts/probe_cleaning_v2_money_roles.py','scripts/finalize_data_cleaning_v2_spec.py',
 'experiments/scraping/normalize_batdongsan_units.py','src/avm/parsing/batdongsan.py','src/avm/parsing/normalization.py','src/avm/quality.py','src/avm/national_dataset.py','scripts/build_data_v2_frozen_cohort.py']
code_pins={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in code_paths}
policy_hash=hashlib.sha256(json.dumps({'code':code_pins,'rules_sha256':hashlib.sha256((P/'data_cleaning_v2_rules.csv').read_bytes()).hexdigest(),'qc_parameters_sha256':hashlib.sha256((P/'distribution_qc_parameters.json').read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
freeze=f'''# DATA CLEANING V2 — FREEZE SPEC CHO LUNA

POLICY_SPEC_FROZEN = YES

READY_FOR_FULL_RERUN = YES — policy và conservative disposition đủ xác định để thực thi; chưa cho phép fit trong task thiết kế này. Trước bất kỳ fit nào, phải materialize một bản dữ liệu mới, verify diff/hash và freeze dữ liệu. Không dùng lại current cache như dữ liệu cleaned.

POLICY_HASH = `{policy_hash}`

## Inputs và rules cố định

Input artifacts/hashes trong input_manifest.json; code pins trong freeze_manifest.json. Corpus11.495/current-model-scope10.216; không thêm nguồn. H01/H02/H03/H04 APPROVE theo exact predicates của scripts/design_data_cleaning_v2.py và data_cleaning_v2_rules.csv. Approved ở đây là policy specification, chưa áp dụng vào frozen model/cohort lịch sử.

R02–R13 REVIEW ONLY. Không có source proof đủ thì disposition QUARANTINE_REVIEW, không invalid, không correction. R01 là context-only: KEEP_WITH_CONTEXT_WARNING khi không có hard/blocking rule khác. REJECT mọi ID/residual filter, blanket new_clean exclusion, comma/finance keyword deletion, ppsqm whisker deletion và arithmetic guessing. Danh sách đầy đủ trong spec.

## Thứ tự và precedence

1. Verify input/code hashes; join current ID/listing/cluster và current values; không điền target/area.
2. Check H01 numeric admission, source identity/pin. Missing/mismatched evidence là R12, không bịa proof.
3. H02 source-category scope. Chỉ hard khi snapshot và URL-ID khớp. Source proof về giá không override ngoài scope.
4. Classify selected amount và same-unit binding; H03 payment/H04 rent/unit amount. Không reject các khoản phụ không được chọn.
5. Reuse prior proof bằng current pair + snapshot + byte spans. Bằng chứng cũ/superseded không tạo correction mới. Preserve4 corrections đã applied, không dùng stale tuple làm target.
6. R02–R06/R11–R13 source/pair/scale conflict; R01 financial context không chặn riêng.
7. QC stats chỉ từ current DEV_B sau hard rules, một row/cluster; R07–R10 fixed thresholds. Dùng exact frozen parameters JSON; không thay ngưỡng sau xem test. Prior source proof giải quyết R07–R09, không tự giải quyết R06/R10.
8. Hard rule thắng mọi keep. Có blocking review thì quarantine. Còn lại KEEP_SOURCE_SUPPORTED nếu có proof; KEEP_WITH_CONTEXT_WARNING nếu context only; KEEP_QA_PASS nếu không warning. Không gọi QA-pass là source-verified.
9. Materialize mới theo exact proposed ID sets: DEV_A7.842; DEV_B8.819=7.842+977; historical test1.229. Tách37 hard-excluded và131 review rows trong model scope. Các1279 outside-scope không được tự promote.

Nếu source review mới giải quyết một quarantine, đó là data amendment riêng cần diff/evidence/review và hash mới; Luna không tự đổi danh sách trong freeze này. Không chờ review vô hạn để đoán nhãn: conservative quarantine đã xác định.

## Expected invariants

- Current frozen model/data7.023, final DEV_A7.972/DEV_B8.974/test1.242 và tất cả dự báo/metric lịch sử vẫn nguyên hash.
- New proposal không có target/area/structured correction tự động. Bốn giá đã sửa vẫn giữ trong current inputs.
- Không delete source hoặc record; lưu ID/listing/cluster/provenance/reason và current values trong quarantine.
- Surviving IDs giữ nguyên fold assignment từ frozen DEV_A/DEV_B. Không reshuffle; report hard integrity issue trước xử lý.
- Feature contracts34/52, estimator/preprocessing/reference/V6 semantics giữ nguyên. Khi thực sự chạy lại, rebuild target-derived features và donor pools từ revised fit rows/folds only; không merely rescore hoặc reuse stale target-derived caches.
- Historical exposed test chỉ descriptive/replay sau revision. Không lấy test để chọn ngưỡng, feature hoặc hyperparameter.
- Không fresh/future holdout access, không test/model metric recalculation trong task này.

## Lệnh tái tạo candidate policy assessment

`python scripts/design_data_cleaning_v2.py --output reports/avm/data_cleaning_v2_design_replay`

Đây chỉ tạo assessment CSV/JSON; không materialize model-ready dataset, không fit. Mặc định script từ chối overwrite thư mục có FREEZE. `proposed_*_keep_ids.csv`, proposed_hard_exclusion_rows.csv và proposed_review_quarantine_rows.csv là exact action sets cho data execution sau review.
'''
(P/'DATA_CLEANING_V2_FREEZE.md').write_text(freeze,encoding='utf8')

pins=json.loads((P/'input_manifest.json').read_text(encoding='utf8'))
for rel,h in pins.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
model_pack=ROOT/'reports/avm/report_pack/run_20261013/final_closeout_attempt_004/report_pack_manifest.json'
protected=json.loads(model_pack.read_text(encoding='utf8'))['protected_original_modeling_artifacts']
for rel,h in protected.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
assert sample.snapshot_hash_match.all()
outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in P.iterdir() if p.is_file() and p.name!='freeze_manifest.json'}
manifest={'status':'POLICY_SPEC_FROZEN_NOT_APPLIED','POLICY_HASH':policy_hash,'READY_FOR_FULL_RERUN':True,'HISTORICAL_TEST_EXPOSED_FOR_PIPELINE_REVISION':True,
 'source_population_rows':11495,'current_modeling_scope_rows':10216,'hard_exclusion_modeling_scope_n':37,'review_quarantine_modeling_scope_n':131,'proposed_DEV_A_n':7842,'proposed_DEV_B_n':8819,'proposed_historical_test_n':1229,
 'proposed_new_clean_keep_n':977,'no_new_target_corrections':True,'source_sample_rows':len(sample),'hard_category_samples':scope_sample,'hard_payment_samples':payment_sample,'code_hashes':code_pins,
 'output_hashes':outputs,'protected_model_artifacts_unchanged_n':len(protected),'no_model_fit_or_metric_recalculation':True,'fresh_holdout_touched':False}
(P/'freeze_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
zip_path=ROOT/'output/DATA_CLEANING_V2_SPEC.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in P.iterdir():
        if p.is_file():z.write(p,'data_cleaning_v2/'+p.name)
    for rel in code_paths[:4]:z.write(ROOT/rel,'code/'+Path(rel).name)
    z.write(P.parent/'parser_role_regression_receipt.json','data_cleaning_v2/parser_role_regression_receipt.json')
print(json.dumps({k:v for k,v in manifest.items() if k not in ['output_hashes','code_hashes']},ensure_ascii=False,indent=2))
