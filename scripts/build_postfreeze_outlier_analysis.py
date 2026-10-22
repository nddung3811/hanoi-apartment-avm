"""Descriptive ExtraTrees error analysis. Reads frozen artifacts; never fits or edits them."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'reports/avm/data_v2/run_20261013/final_4model_round_attempt_001'
OUT=ROOT/'report/postfreeze_outlier_analysis_v1'
OUT.mkdir(exist_ok=True)
inputs={}
def pin(p):
    inputs[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def csv(p):return pd.read_csv(pin(p))
def jsonl(p):return pd.read_json(pin(p),lines=True)
dev=jsonl(RUN/'cv_predictions_v1/DEV_A__34__ExtraTreesRegressor__extra_320_leaf3_80pct.jsonl')
features=csv(ROOT/'report/data/deep_eda_v1/development_oof_logical_features.csv')
fields=['observation_id','area_m2','bedrooms','bathrooms','city','district','project_id','reference_ppsqm','reference_support','reference_fallback_level','distance_primary_center_m']
dev=dev.merge(features[fields],on='observation_id',validate='one_to_one').rename(columns={'target_vnd':'actual_vnd','reference_fallback_level':'fallback_level'})
dev['population']='DEV_A_OOF'
test=csv(ROOT/'report/data/tables/test_row_error_diagnostics.csv')
test=test[test.model_family.eq('ExtraTreesRegressor')].copy()
query=jsonl(ROOT/'reports/avm/data_v2/run_20261013/heldout_query_packet_7023_v1/targetfree_inference_rows.jsonl')
test=test.merge(query[['observation_id','source_listing_id','property_cluster_id','bedrooms','bathrooms','project_id']],on='observation_id',validate='one_to_one')
test['reference_support']=np.expm1(test.reference_support_log1p).round().astype(int)
test['population']='HISTORICAL_TEST'
assert len(dev)==7972 and len(test)==1242
data=pd.concat([dev,test],ignore_index=True)
data['reference_support']=data.reference_support.round().astype(int)
data['residual_vnd']=data.prediction_vnd-data.actual_vnd
data['absolute_error_vnd']=data.residual_vnd.abs()
data['signed_pct_error']=100*data.residual_vnd/data.actual_vnd
data['ape_percent']=data.signed_pct_error.abs()
data['actual_ppsqm_vnd']=data.actual_vnd/data.area_m2
data['reference_estimated_price_vnd']=data.reference_ppsqm*data.area_m2
data['reference_ape_percent']=100*(data.reference_estimated_price_vnd/data.actual_vnd-1).abs()
data['support_band']=pd.cut(data.reference_support,[-1,4,19,99,np.inf],labels=['0–4','5–19','20–99','100+']).astype(str)
data['price_band']=pd.cut(data.actual_vnd,[0,1e9,3e9,5e9,10e9,20e9,np.inf],right=False,labels=['<1B','1–3B','3–5B','5–10B','10–20B','20B+']).astype(str)
data['area_band']=pd.cut(data.area_m2,[0,50,80,120,np.inf],right=False,labels=['<50','50–80','80–120','120+']).astype(str)
data['bedrooms_missing']=data.bedrooms.isna()
data['bathrooms_missing']=data.bathrooms.isna()
summaries=[];groups=[];selected=[]
for population,d in data.groupby('population'):
    q=d.ape_percent.quantile(.95)
    data.loc[d.index,'tail_p95']=d.ape_percent.ge(q)
    summaries.append({'population':population,'n':len(d),'MAPE_percent':d.ape_percent.mean(),'MdAPE_percent':d.ape_percent.median(),'P95_percent':q,
        'APE_gt20_n':int(d.ape_percent.gt(20).sum()),'APE_gt50_n':int(d.ape_percent.gt(50).sum()),'APE_gt100_n':int(d.ape_percent.gt(100).sum()),
        'tail_p95_n':int(d.ape_percent.ge(q).sum()),'tail_share_total_APE_percent':100*d.loc[d.ape_percent.ge(q),'ape_percent'].sum()/d.ape_percent.sum(),
        'top5_absolute_error_share_SSE_percent':100*d.nlargest(5,'absolute_error_vnd').absolute_error_vnd.pow(2).sum()/d.absolute_error_vnd.pow(2).sum()})
    for field in ['fallback_level','support_band','price_band','area_band','city','bedrooms_missing','bathrooms_missing']:
        for label,g in d.groupby(field,dropna=False):
            groups.append({'population':population,'group_field':field,'group_value':str(label),'n':len(g),'MAPE_percent':g.ape_percent.mean(),'MdAPE_percent':g.ape_percent.median(),
                'MAE_vnd':g.absolute_error_vnd.mean(),'bias_pp':g.signed_pct_error.mean(),'APE_gt50_n':int(g.ape_percent.gt(50).sum()),'comparison_min_n20':len(g)>=20})
    a=d.sort_values(['ape_percent','observation_id'],ascending=[False,True]).head(10).assign(selection='TOP10_APE')
    b=d.sort_values(['absolute_error_vnd','observation_id'],ascending=[False,True]).head(5).assign(selection='TOP5_ABSOLUTE_ERROR')
    sel=pd.concat([a,b]);sel=sel.groupby('observation_id',sort=False).agg({c:('first' if c!='selection' else lambda s:' + '.join(sorted(set(s)))) for c in sel.columns if c!='observation_id'}).reset_index()
    selected.append(sel)
cases=pd.concat(selected,ignore_index=True)
assert len(cases)==30 and not cases.duplicated(['population','observation_id']).any()

# Manual observations refer to the existing listing body, not to error thresholds.
# Unsupported semantics remain unconfirmed. No replacement label is inferred.
review={
'46214691':('CONFIRMED_PAYMENT_NOT_TOTAL','Khoản 630/825 triệu và 1,2 tỷ được mô tả là khoản thanh toán, không phải tổng giá. Không suy giá tổng bằng phép chia 25%.',['Chỉ thanh toán 25%','Chỉ thanh toán 630 triệu','Chỉ thanh toán 825 triệu','Chỉ thanh toán 1,2 tỷ']),
'46214233':('CONFIRMED_SCOPE_MISMATCH','Thân tin bán đất đấu giá 100 m², không phải căn hộ. Tổng giá 3,5 tỷ chưa được thân tin xác nhận.',['Bán đất khu đấu giá Thống Nhất 100m²','Đất vuông vắn']),
'46317375':('CONFIRMED_SCOPE_MISMATCH','Thân tin bán nền 180 m², đơn giá 14,5 triệu/m². Phép nhân ra 2,61 tỷ đúng số học nhưng sai phạm vi căn hộ.',['Bán nhanh nền Phú Gia','180m²','14,5 triêu/m²']),
'46014954':('BODY_PAIR_SUPPORTED','31 m²/240 triệu được thân tin hỗ trợ. Nguồn nêu cầu thang bộ; 2 triệu/tháng là giá cho thuê riêng. Sai số lớn không chứng minh lỗi nhãn.',['Diện tích 31 m²','Lầu 3 giá: 240 triệu','Cầu thang bộ']),
'46185870':('UNRESOLVED_SOURCE_PAIR','Nguồn mô tả tập thể tầng 5, cơi nới khoảng 80 m²; không có giá 1,7 tỷ trong thân tin. Chưa chứng minh target sai.',['Căn tập thể 3PN','cơi nới','80m²']),
'45876966':('BODY_PAIR_SUPPORTED','60 m²/1,1 tỷ được hỗ trợ; nguồn nêu diện thu nhập thấp và thời điểm giao nhà 2028. Khác biệt phân khúc là giả thuyết mô tả.',['thu nhập thấp','1,1 tỷ','diện tích 60m²']),
'46225937':('PAIR_MENTION_SCOPE_UNRESOLVED','52,64 m²/949 triệu có trong body; mô tả sổ riêng thổ cư/đường trước nhà chưa đủ xác nhận loại căn hộ.',['52.64m2','949 triệu','thổ cư']),
'46225746':('PAIR_MENTION_SCOPE_UNRESOLVED','59 m²/1,2 tỷ có trong body; phạm vi nhà/căn hộ chưa rõ.',['Diện tích lớn 59m2','1,2 tỷ','thổ cư']),
'46128699':('BODY_PAIR_SUPPORTED','Penthouse 376,43 m²/250 tỷ được body ghim; cực trị giá không tự là dữ liệu sai.',['Diện tích: 376,43m²','Giá bán: 250 tỷ']),
'44056529':('BODY_PAIR_SUPPORTED','Inventory có cặp penthouse 292 m²/130 tỷ và 450 m²/180 tỷ riêng.',['Penthouse 292m²: 130 tỷ','Penthouse 450m²: 180 tỷ']),
'46245851':('BODY_PAIR_SUPPORTED','Inventory ghim căn tòa Lake 240 m²/170 tỷ, khác căn SEA và range ở đoạn khác.',['Toà Lake (Marriott): 240M2','Giá bán 170 tỷ']),
'43400179':('BODY_PAIR_SUPPORTED','Offer chính 215 m²/76 tỷ được hỗ trợ; các giá 30,5/90 tỷ thuộc inventory khác.',['215m²','Giá bán: 76 tỷ']),
'46211376':('UNRESOLVED_SOURCE_PAIR','Thân tin Tiên Dương 2 nói chuẩn bị nhận hồ sơ; không ghim 46 m²/1,2 tỷ. Không tự suy summary sai.',['Tiên Dương 2','chuẩn bị nhận hồ sơ']),
'45934384':('UNRESOLVED_SOURCE_PAIR_LOCATION_WARNING','Body hỗ trợ 100 m² nhưng không nêu tổng giá; địa danh Trường Sa cần xác minh.',['Trường Sa','100m²']),
'46295536':('BODY_PAIR_SUPPORTED','52 m²/695 triệu được hỗ trợ; giá thấp không tự là nhãn sai.',['Diện tích: 52m²','695 triệu']),
'42926657':('BODY_PAIR_SUPPORTED','50,1 m²/2,7 tỷ được hỗ trợ; VAT/phí bảo trì đã gồm trong giá.',['50,1m²','2,7 tỷ']),
'45003799':('BODY_PAIR_SUPPORTED','65 m²/1 tỷ 680 triệu được hỗ trợ; mới chưa ngăn phòng.',['65m²','1 tỷ 680 triệu']),
'46317368':('UNRESOLVED_SOURCE_PAIR','Body là bài booking/giá rumor, không ghim căn 30 m²/888,88 triệu.',['giá rumor','booking']),
'46330795':('BODY_PRICE_DISAGREEMENT_UNRESOLVED','Current 61 m²/2,85 tỷ; body 61 m²/2,9 tỷ. Giữ xung đột, không tự chọn một giá.',['61m²','giá 2.9 tỷ']),
'46214464':('BODY_PAIR_SUPPORTED','65 m²/3 tỷ được hỗ trợ; nguồn mô tả tầng cao, view sông, full nội thất.',['65m²','Giá bán: 3 tỷ']),
'46193625':('BODY_PAIR_SUPPORTED','80 m²/3 tỷ được hỗ trợ; tầng trung trên 10, nội thất và hướng view có trong body.',['Diện tích 80m²','Giá bán 3 tỷ']),
'43753454':('BODY_PAIR_SUPPORTED','38,8 m²/2,58 tỷ được hỗ trợ.',['38,8m²','2,58 tỷ']),
'46264643':('BODY_PAIR_SUPPORTED','250 m²/57 tỷ được hỗ trợ; căn nhà thô có bể bơi/view Hồ Tây.',['250m²','Giá 57 tỷ']),
'43029076':('BODY_PAIR_SUPPORTED','77 m²/35,7 tỷ được body hỗ trợ, dù giá/m² cao.',['77m²','35.7 tỷ']),
'39982651':('UNRESOLVED_SOURCE_PAIR','Body hỗ trợ Duplex 336 m²/sân vườn nhưng không nêu tổng giá 29,5 tỷ.',['Duplex 336m²','sân vườn']),
'45904905':('BODY_PAIR_SUPPORTED','155 m²/26,5 tỷ được hỗ trợ; nội thất cao cấp và bao thuế phí.',['155m2','26,5 tỷ']),
'46243105':('BODY_PAIR_SUPPORTED_AREA_BASIS','25 tỷ ghim 146 m² tim tường/137 m² thông thủy; current 146 m² đúng một cách đo được nêu.',['146m²','137m²','25 TỶ']),
}
evidence=[]
for i,row in cases.iterrows():
    lid=str(row.observation_id).split(':')[0]
    path=ROOT/'data/raw/detail_html'/f'{lid}.html'
    status,note,quotes=review[lid]
    if not path.exists():status='NO_EXISTING_SNAPSHOT';note='Không có snapshot hiện có để đối chiếu.';quotes=[]
    else:
        raw=pin(path).read_bytes();text=raw.decode('utf8',errors='strict')
        body=BeautifulSoup(text,'html.parser').select_one('.re__detail-content')
        assert body is not None
        body_text=body.get_text(' ',strip=True)
        for q in quotes:
            assert q in body_text,(lid,q)
            start=text.find(q)
            if start>=0:
                begin=len(text[:start].encode('utf8'));end=begin+len(q.encode('utf8'))
                assert raw[begin:end].decode('utf8')==q
                evidence.append({'observation_id':row.observation_id,'snapshot_path':path.relative_to(ROOT).as_posix(),'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'exact_raw_quote':q,'byte_offset_start':begin,'byte_offset_end_exclusive':end,'body_selector':'.re__detail-content'})
            else:
                evidence.append({'observation_id':row.observation_id,'snapshot_path':path.relative_to(ROOT).as_posix(),'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'normalized_body_quote':q,'byte_offset_start':None,'byte_offset_end_exclusive':None,'body_selector':'.re__detail-content','status':'DISPLAY_ONLY_NOT_EXACT_SPAN'})
    cases.loc[i,'source_review_status']=status;cases.loc[i,'source_review_note_vi']=note
    cases.loc[i,'action']='REVIEW_REQUIRED_NO_CHANGE_APPLIED' if status.startswith('CONFIRMED_') else 'DESCRIPTIVE_ONLY_NO_CHANGE_APPLIED'
data.to_csv(OUT/'all_row_diagnostics.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(summaries).to_csv(OUT/'tail_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(groups).to_csv(OUT/'group_diagnostics.csv',index=False,encoding='utf-8-sig')
cases.to_csv(OUT/'selected_cases_source_review.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(evidence).to_csv(OUT/'exact_source_evidence.csv',index=False,encoding='utf-8-sig')
critical=cases[cases.source_review_status.str.startswith('CONFIRMED_')]
critical.to_csv(OUT/'hard_correctness_findings_review_only.csv',index=False,encoding='utf-8-sig')
assert len(critical)==5

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for ax,(pop,d) in zip(axes,data.groupby('population')):
    x=np.sort(d.ape_percent.to_numpy());ax.plot(x,np.arange(1,len(x)+1)/len(x));ax.set_xscale('symlog',linthresh=1)
    ax.axvline(20,color='#999999',linestyle='--');ax.axvline(50,color='#b85c38',linestyle='--');ax.set(title=f'{pop} · N={len(d):,}',xlabel='APE (%) — trục symlog',ylabel='Tỷ lệ tích lũy');ax.grid(alpha=.2)
fig.savefig(OUT/'error_tail_ecdf.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for ax,(pop,d) in zip(axes,data.groupby('population')):
    top=d.nlargest(10,'absolute_error_vnd');labels=top.observation_id.astype(str).str.replace(':confirmed_unit','',regex=False).str.replace(':extracted_unit:',':U',regex=False)
    assert labels.is_unique
    ax.barh(labels,top.absolute_error_vnd/1e9,color='#526CC2');ax.invert_yaxis();ax.set(title=f'{pop} · top 10 sai số tiền',xlabel='Sai số tuyệt đối (tỷ VND)')
fig.savefig(OUT/'absolute_error_tail.png',dpi=160);plt.close(fig)

report=['# Phân tích các trường hợp sai số lớn — ExtraTrees','',
'Phạm vi: 7.972 dự báo kiểm chứng chéo và 1.242 dự báo test lịch sử đã đóng băng. Không chạy lại mô hình hoặc sửa dữ liệu. Test chỉ được phân tích mô tả sau khi đã chấm.',
'','## Cách chọn và đối chiếu','',
'Mỗi tập chọn 10 bản ghi có APE lớn nhất và 5 bản ghi có sai số tiền lớn nhất; hợp các ID thành 30 trường hợp. Đây là mẫu có chủ đích để giải thích sai số, không phải ước lượng tỷ lệ lỗi dữ liệu. Những điểm vượt P95, 50% hoặc 100% chỉ là nhóm mô tả sai số, không phải quy tắc loại dữ liệu.',
'','Đối chiếu với đặc trưng theo fold, số nhóm tài sản tham chiếu, cấp tham chiếu và snapshot nguồn hiện có. Với test, artifact thống kê hiện có cho số lượng/cấp tham chiếu; không có đơn giá tham chiếu trong bảng này nên để thiếu, không tính ngược từ dự báo. Bằng chứng nguồn lưu hash và byte offsets; trích dẫn đã chuẩn hóa nhưng không tìm được byte slice được đánh dấu riêng.',
'','## Phần đuôi sai số','',
'| Tập | N | MAPE | P95 | APE >50% | APE >100% | Phần tổng APE của nhóm ≥P95 |','|---|---:|---:|---:|---:|---:|---:|']
for s in summaries:
    report.append(f"| {s['population']} | {s['n']} | {s['MAPE_percent']:.3f}% | {s['P95_percent']:.3f}% | {s['APE_gt50_n']} | {s['APE_gt100_n']} | {s['tail_share_total_APE_percent']:.2f}% |")
report+=['','## Những vấn đề được nguồn xác nhận','',
'Ba bản ghi `46214691:extracted_unit:1/2/3` trong nhóm new_proxy của tập phát triển dùng 630 triệu, 825 triệu và 1,2 tỷ làm target. Body mô tả đây là khoản “chỉ thanh toán”, trong chương trình trả 25% giá trị căn hộ. Đây là nhầm vai trò số tiền được nguồn xác nhận. Không đề xuất tổng giá bằng cách chia cho 25% vì chưa có bảng giá từng căn độc lập.',
'','Hai bản ghi `46214233:confirmed_unit` và `46317375:confirmed_unit` thuộc old_overlap nhưng body bán đất/nền. Riêng `46317375` có 180 m² × 14,5 triệu/m² = 2,61 tỷ, khớp số học với target; loại bất động sản vẫn không khớp phạm vi căn hộ.',
'','Năm ID nằm trong `hard_correctness_findings_review_only.csv`. Các phát hiện cần được chủ dữ liệu xem xét trước khi dùng lại bộ dữ liệu. Lượt này không sửa cohort, nhãn, dự báo hoặc metrics và không mở lại bulk QA. Kết quả đóng băng hiện tại vẫn là kết quả trên tập có các bản ghi này; không nên mô tả là tập căn hộ đã được kiểm chứng ngữ nghĩa toàn bộ.',
'','## Sai số lớn nhưng nguồn hỗ trợ cặp giá–diện tích','',
'`46014954` có 31 m²/240 triệu, body nêu cầu thang bộ và thêm giá cho thuê 2 triệu/tháng. Tham chiếu OOF là khoảng 40,45 triệu/m², tương đương 1,254 tỷ cho diện tích này, trong khi model dự báo 1,126 tỷ. Tham chiếu có 156 nhóm tài sản nhưng lấy ở cấp quận: nhiều căn hỗ trợ không đảm bảo đúng phân khúc.',
'','`45876966` có 60 m²/1,1 tỷ, body nêu đối tượng thu nhập thấp và giao nhà năm 2028. `46295536` có 52 m²/695 triệu được body xác nhận. Đây là các ví dụ giá thấp có cơ sở nguồn. Phân khúc, điều kiện mua và thời điểm bàn giao có thể khác các căn tham chiếu; đây là giả thuyết đối chiếu, chưa phải nguyên nhân được chứng minh.',
'','Ở đầu giá cao, `46128699` ghim penthouse 376,43 m²/250 tỷ. Hai căn `44056529` ghim 292 m²/130 tỷ và 450 m²/180 tỷ. Target được body hỗ trợ dù sai số tiền rất lớn. Cực trị giá không đủ để gán lỗi dữ liệu.',
'','## Các trường hợp chưa đủ bằng chứng','',
'`46211376` là trường hợp test có APE lớn nhất: giá hiện tại 1,2 tỷ/46 m², dự báo khoảng 4,517 tỷ. Body nói dự án Tiên Dương 2 chuẩn bị nhận hồ sơ, không ghim cặp giá–diện tích. Chưa đủ căn cứ kết luận target sai. `45934384` chỉ ghim diện tích 100 m² và có địa danh Trường Sa cần xác minh. `46317368` là bài booking/giá rumor, chưa ghim offer cụ thể.',
'','`46330795` có giá hiện tại 2,85 tỷ cho 61 m² nhưng body nêu 2,9 tỷ. Ghi nhận xung đột, không tự chọn giá mới. `46185870` là căn tập thể cơi nới gần 80 m²; body không nêu tổng giá 1,7 tỷ. Không dùng sai số để phán giá summary sai.',
'','## Mức hỗ trợ và đặc điểm căn','',
'Bảng `group_diagnostics.csv` phân tích theo cấp tham chiếu, nhóm số căn hỗ trợ, giá, diện tích, thành phố và tình trạng thiếu phòng ngủ/phòng tắm. Nhóm dưới 20 bản ghi được đánh dấu, không dùng như kết luận ổn định. Các so sánh có thay đổi cơ cấu khu vực/phân khúc; không diễn giải thành tác động nhân quả.',
'','Trên test, 1.149 bản ghi dùng tham chiếu dự án có MAPE 8,454%; 86 bản ghi dùng quận/huyện có MAPE 26,077%. Cấp thành phố chỉ có 7 bản ghi, chưa đủ để so sánh ổn định. Ở OOF, MAPE tương ứng là 8,451% cho 7.319 bản ghi cùng dự án và 28,724% cho 574 bản ghi cùng quận/huyện. Số lượng hỗ trợ lớn không tự bảo đảm đúng phân khúc.',
'','## Kết luận','',
'Phần đuôi gồm nhiều cơ chế: nhầm khoản thanh toán, bất động sản ngoài phạm vi, căn giá thấp có điều kiện riêng, căn cao cấp và trường hợp thiếu bằng chứng giá trong body. Không thể dùng một ngưỡng APE để quyết định sửa hay loại tất cả. Năm vấn đề được nguồn xác nhận cần review riêng; những dòng còn lại giữ đúng mức bằng chứng đã có.',
'','## File kèm theo','',
'- `all_row_diagnostics.csv`: 9.214 dòng ExtraTrees, không nhân bốn mô hình.','- `tail_summary.csv`, `group_diagnostics.csv`: thống kê phần đuôi và các nhóm.','- `selected_cases_source_review.csv`: 30 trường hợp, lý do chọn và nhận xét nguồn.','- `exact_source_evidence.csv`: trích dẫn nguồn/hash/offset.','- `hard_correctness_findings_review_only.csv`: 5 ID cần chủ dữ liệu review, chưa áp dụng action.','- Hai hình ECDF và top sai số tiền; dữ liệu dựng hình có trong bảng từng dòng.']
(OUT/'analysis_report_vi.md').write_text('\n'.join(report)+'\n',encoding='utf8')
protected=json.loads(pin(ROOT/'reports/avm/report_pack/run_20261013/final_closeout_attempt_004/report_pack_manifest.json').read_text(encoding='utf8'))['protected_original_modeling_artifacts']
for rel,h in protected.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
for rel,h in inputs.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==h,rel
outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='REPORT_PACK_manifest.json'}
manifest={'status':'PASS','primary_model':'ExtraTrees DEV_A/34','DEV_A_OOF_N':7972,'historical_test_N':1242,'selected_cases_n':len(cases),'hard_correctness_review_ids':critical.observation_id.tolist(),
 'source_status_counts':cases.source_review_status.value_counts().to_dict(),'no_model_or_target_change':True,'bulk_QA_reopened':False,'fresh_holdout_touched':False,'input_hashes':inputs,'output_hashes':outputs,
 'code_entrypoint':'scripts/build_postfreeze_outlier_analysis.py','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'figures':[{'file':'error_tail_ecdf.png','population':'DEV_A OOF + historical test','N':[7972,1242],'data':'all_row_diagnostics.csv','definition':'ECDF of APE'}, {'file':'absolute_error_tail.png','population':'DEV_A OOF + historical test','N':[7972,1242],'data':'all_row_diagnostics.csv','definition':'Top 10 absolute prediction errors per population'}]}
(OUT/'REPORT_PACK_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':'PASS','cases':len(cases),'critical':len(critical),'summary':summaries,'source_counts':manifest['source_status_counts']},ensure_ascii=False,indent=2))
