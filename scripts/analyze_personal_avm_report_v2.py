"""Post-hoc descriptive analyses only. Reads frozen DEV/OOF artifacts; no fit or predict."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path.cwd();R=ROOT/'report';D=R/'data/personal_final_v2';F=R/'figures/personal_final_v2';T=R/'tables/personal_final_v2'
for p in [D,F,T]:p.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001'
A=RUN/'DEV_A/development_rows.jsonl';OOF=RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv';P52=RUN/'cv_predictions_v1/DEV_A__52__ExtraTreesRegressor__extra_320_leaf3_80pct.jsonl'
POLICY={'reference_support_bins':[0,1,4,9,19,'unbounded'],'group_comparison_min_n':5,'comparison_same_rows':True,'room_display_min_n':30,'conditional_scope':'reference_fallback_level=project; known canonical project','delta_definition':'100*(APE52-APE34); same frozen ExtraTrees params/IDs/folds','similarity_bins':'mean_selected_donor_similarity qcut 4; duplicates=drop, never split ties','effective_n_bins':[0,1,2,4,5.000001],'same_project_share_bins':'exact 0; (0,.5); [.5,1); exact 1 after clipping floating error to [0,1]','no_model_changes':True}
(D/'analysis_plan.json').write_text(json.dumps(POLICY,ensure_ascii=False,indent=2),encoding='utf8')
canonical=pd.read_json(A,lines=True).set_index('observation_id');df=pd.read_csv(OOF).set_index('observation_id');pr=pd.read_json(P52,lines=True).set_index('observation_id').loc[df.index]
assert len(df)==7842 and df.index.is_unique and set(df.index)==set(canonical.index)
assert np.array_equal(df.target_vnd,pr.target_vnd) and np.array_equal(df.fold_id,pr.fold_id)
df['project_id']=canonical.project_id;df['route']=df.index.to_series().str.split(':').str[1];df['origin_group']=canonical.origin_group
assert np.isclose(100*df.ape_fraction.mean(),9.827531529670694)
assert np.isclose(100*np.mean(abs(pr.prediction_vnd/pr.target_vnd-1)),9.925006407015)
df['actual_log_ppsqm']=np.log(df.target_vnd/df.area_m2);df['reference_residual_log']=df.actual_log_ppsqm-df.reference_ppsqm_log
df['reference_APE']=100*abs(np.exp(df.reference_ppsqm_log)/(df.target_vnd/df.area_m2)-1)
df['comparable_APE']=100*abs(np.exp(df.comparable_log_ppsqm)/(df.target_vnd/df.area_m2)-1)
df['support']=np.rint(np.expm1(df.reference_support_clusters_log1p)).astype(int)
df['APE34']=100*df.ape_fraction;df['APE52']=100*abs(pr.prediction_vnd/pr.target_vnd-1);df['delta_APE_pp']=df.APE52-df.APE34
def known(s):return s.notna() & ~s.astype(str).isin(['UNKNOWN','RARE_PROJECT',''])
cn={'Dong Nai':'Đồng Nai','Ha Nam':'Hà Nam','Binh Dinh':'Bình Định','Quang Ninh':'Quảng Ninh','Long An':'Long An','Hanoi':'Hà Nội','Ho Chi Minh City':'TP. Hồ Chí Minh','Da Nang':'Đà Nẵng','Binh Duong':'Bình Dương','Hung Yen':'Hưng Yên','Khanh Hoa':'Khánh Hòa','Hai Phong':'Hải Phòng','Ba Ria Vung Tau':'Bà Rịa–Vũng Tàu'}
tiers={'project':'Dự án','city_district':'Thành phố--quận','city':'Thành phố','global':'Toàn tập'}
figs=[];tabs=[]
def num(x,dec=2):return f'{x:,.{dec}f}'.replace(',','@').replace('.',',').replace('@','.')
def esc(s):return str(s).replace('%',r'\%').replace('&',r'\&').replace('_',r'\_')
def table(name,cols,rows,caption,label):
 pd.DataFrame(rows,columns=cols).to_csv(D/(name+'_display.csv'),index=False,encoding='utf-8-sig')
 spec='l'+'r'*(len(cols)-1)
 h=r'\begingroup\small\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{longtable}{'+spec+'}\n'+r'\caption{'+esc(caption)+'}'+r'\label{'+label+r'}\\'+'\n'+r'\toprule '+' & '.join(map(esc,cols))+r'\\\midrule'+'\n'+r'\endfirsthead'+'\n'+r'\toprule '+' & '.join(map(esc,cols))+r'\\\midrule\endhead'+'\n'
 body='\n'.join(' & '.join(map(esc,row))+r' \\' for row in rows)
 (T/(name+'.tex')).write_text(h+body+'\n'+r'\bottomrule\end{longtable}\endgroup'+'\n',encoding='utf8');tabs.append(name)
def save(name,fig,data,definition,n):
 fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig);data.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig');figs.append({'name':name,'population':'frozen DEV_A OOF unless explicitly descriptive','N':n,'definition':definition})
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
# 1. Within-project reference context. Not a globally computed project median.
cond=df[df.reference_fallback_level.eq('project') & known(df.project_id)].copy();corr=[]
for c in ['area_log','bedrooms','bathrooms','distance_primary_center_m','poi_density_1km','road_density_1km','distance_airport_m']:
 x=cond[c];valid=x.notna();corr.append({'field':c,'N':int(valid.sum()),'spearman_actual_log_ppsqm':float(x[valid].corr(cond.loc[valid,'actual_log_ppsqm'],method='spearman')),'spearman_residual_to_oof_project_ref':float(x[valid].corr(cond.loc[valid,'reference_residual_log'],method='spearman'))})
cor=pd.DataFrame(corr);cor.to_csv(D/'conditional_correlations.csv',index=False,encoding='utf-8-sig')
fig,aa=plt.subplots(2,2,figsize=(9,6));plot=[]
q=pd.qcut(cond.area_m2,8,duplicates='drop');med=cond.groupby(q,observed=True).agg(area=('area_m2','median'),residual=('reference_residual_log','median'),N=('area_m2','size'));aa[0,0].scatter(cond.area_m2,cond.reference_residual_log,s=3,alpha=.1);aa[0,0].plot(med.area,med.residual,'o-',color='#a43c35');aa[0,0].set_xscale('log');aa[0,0].set_xlabel('Diện tích (m², log)');aa[0,0].set_ylabel('Chênh log đơn giá');med.to_csv(D/'area_conditional_bins.csv')
for ax,c,l in [(aa[0,1],'bedrooms','Phòng ngủ'),(aa[1,0],'bathrooms','Phòng tắm')]:
 groups=[(k,v) for k,v in cond.dropna(subset=[c]).groupby(c) if len(v)>=30];ax.boxplot([v.reference_residual_log for k,v in groups],tick_labels=[f'{k:g}\nN={len(v):,}' for k,v in groups],showfliers=False);ax.set_xlabel(l);ax.set_ylabel('Chênh log đơn giá')
aa[1,1].axis('off');aa[1,1].text(.02,.88,f'N = {len(cond):,} bản ghi có tham chiếu dự án\n\nChênh log đơn giá =\nlog(đơn giá căn) − log(tham chiếu OOF)\n\nKhông dùng trung vị dự án tính toàn tập.\nĐây là liên hệ quan sát, không phải tác động nhân quả.',va='top',fontsize=11)
for ax in aa.flat[:3]:ax.axhline(0,color='grey',lw=.7)
save('unit_conditioned',fig,cond[['area_m2','bedrooms','bathrooms','reference_residual_log']].reset_index(),'Structure vs residual to existing fold-safe project reference; box groups N>=30',len(cond))
# 2. Descriptive common-row robust dispersion at 3 spatial grains.
v=df[known(df.city)&known(df.district)&known(df.project_id)].copy();v['city_district']=v.city+' | '+v.district
for c in ['city','city_district','project_id']:v[c+'_count']=v.groupby(c)[c].transform('size')
v=v[(v[['city_count','city_district_count','project_id_count']]>=5).all(axis=1)].copy();disp=[];gd=[]
for c,label in [('city','Thành phố'),('city_district','Thành phố--quận'),('project_id','Dự án')]:
 baseline=v.groupby(c).actual_log_ppsqm.transform('median');dev=abs(v.actual_log_ppsqm-baseline);disp.append({'level':label,'N':len(v),'groups':v[c].nunique(),'median_absolute_log_deviation':float(dev.median()),'P90_absolute_log_deviation':float(dev.quantile(.9))})
 gd.extend({'observation_id':i,'level':label,'absolute_log_deviation':float(d)} for i,d in dev.items())
disp=pd.DataFrame(disp);disp.to_csv(D/'spatial_dispersion_summary.csv',index=False,encoding='utf-8-sig');gd=pd.DataFrame(gd)
fig,ax=plt.subplots(figsize=(8.6,3.2));ax.barh(disp.level,disp.median_absolute_log_deviation,color='#347b96');ax.set_xlabel('Trung vị |log đơn giá − trung vị nhóm|');
for i,row in disp.iterrows():ax.text(row.median_absolute_log_deviation+.004,i,num(row.median_absolute_log_deviation,3)+f'; {row.groups:,} nhóm',va='center')
ax.set_xlim(0,disp.median_absolute_log_deviation.max()*1.65)
save('spatial_dispersion',fig,gd,'Descriptive within-group full DEV_A medians; exact same rows at all three levels; min 5/group; never model input',len(v))
# 3. Reference support and fallback summaries.
df['support_bin']=pd.cut(df.support,[0,1,4,9,19,np.inf],labels=['1','2–4','5–9','10–19','20+'])
rs=[]
for k,g in df.groupby('support_bin',observed=True):rs.append({'support_bin':str(k),'N':len(g),'mean_reference_APE':g.reference_APE.mean(),'median_reference_APE':g.reference_APE.median(),'P90_reference_APE':g.reference_APE.quantile(.9)})
rs=pd.DataFrame(rs);rs.to_csv(D/'reference_support_summary.csv',index=False,encoding='utf-8-sig')
composition=[]
for k,g in df.groupby('support_bin',observed=True):
 z=g[g.reference_fallback_level=='project'];composition.append({'support_bin':str(k),'N':len(g),'project_reference_percent':100*len(z)/len(g),'project_reference_N':len(z),'project_reference_MdAPE':z.reference_APE.median(),'project_reference_mean_APE':z.reference_APE.mean()})
pd.DataFrame(composition).to_csv(D/'reference_support_composition.csv',index=False,encoding='utf-8-sig')

rt=[]
for k in tiers:
 g=df[df.reference_fallback_level==k];rt.append({'tier':k,'label':tiers[k],'N':len(g),'coverage_percent':len(g)/len(df)*100,'support_median':g.support.median(),'support_P25':g.support.quantile(.25),'support_P75':g.support.quantile(.75),'reference_MdAPE':g.reference_APE.median(),'reference_P90_APE':g.reference_APE.quantile(.9)})
rt=pd.DataFrame(rt);rt.to_csv(D/'reference_tier_summary.csv',index=False,encoding='utf-8-sig')
table('reference_tiers',['Cấp tham chiếu','N','Tỷ lệ (%)','Hỗ trợ trung vị','MdAPE (%)'],[[z.label,z.N,num(z.coverage_percent),num(z.support_median,0),num(z.reference_MdAPE)] for z in rt.itertuples()],'Phạm vi và chất lượng giá tham chiếu OOF trên tập A. Hỗ trợ là số nhóm tài sản. Nhóm toàn tập chỉ có một bản ghi.','tab:personal-reference-tier')
table('reference_support',['Số nhóm hỗ trợ','N','APE trung bình (%)','MdAPE (%)','P90 (%)'],[[z.support_bin,z.N,num(z.mean_reference_APE),num(z.median_reference_APE),num(z.P90_reference_APE)] for z in rs.itertuples()],'Sai số của giá tham chiếu OOF theo khoảng hỗ trợ cố định; đây không phải sai số mô hình cuối.','tab:personal-reference-support')
# 4. GEO residual comparison and fold-safe correlations, same project-tier rows.
fig,aa=plt.subplots(2,2,figsize=(9,6))
for ax,c,label,scale in zip(aa.flat,['distance_primary_center_m','poi_density_1km','road_density_1km','distance_airport_m'],['Khoảng cách trung tâm (km)','Mật độ tiện ích (điểm/km²)','Mật độ đường (m/km²)','Khoảng cách sân bay (km)'],[.001,1,1,.001]):
 g=cond[[c,'reference_residual_log']].dropna();ax.scatter(g[c]*scale,g.reference_residual_log,s=3,alpha=.1,color='#347b96');b=pd.qcut(g[c],8,duplicates='drop');m=g.groupby(b,observed=True).median();ax.plot(m[c]*scale,m.reference_residual_log,'o-',color='#a43c35');ax.axhline(0,color='grey',lw=.7);ax.set_xlabel(label);ax.set_ylabel('Chênh log đơn giá')
save('geo_conditioned',fig,cond[['distance_primary_center_m','poi_density_1km','road_density_1km','distance_airport_m','reference_residual_log']].reset_index(),'GEO vs residual to fold-safe project reference; medians in prespecified 8 quantile bins per variable',len(cond))
# 5. Comparable usefulness of same-model 52 vs 34, not a new candidate.
df['mean_similarity_bin']=pd.qcut(df.mean_selected_donor_similarity,4,duplicates='drop')
df['eff_bin']=pd.cut(df.effective_selected_donor_n,[0,1,2,4,5.000001],include_lowest=True,labels=['0–1','>1–2','>2–4','>4–5'])
share=df.same_project_similarity_weighted_share.clip(0,1)
df['project_share_bin']=np.select([share.eq(0),share.lt(.5),share.lt(1)],['0','>0–<50%','50–<100%'],default='100%')
cb=[]
for c in ['mean_similarity_bin','eff_bin','project_share_bin','selected_parent_fallback_tier']:
 for k,g in df.groupby(c,observed=True,dropna=False):cb.append({'dimension':c,'group':str(k),'N':len(g),'mean_similarity':g.mean_selected_donor_similarity.mean(),'effective_N_median':g.effective_selected_donor_n.median(),'comparable_MdAPE':g.comparable_APE.median(),'mean_delta_pp':g.delta_APE_pp.mean(),'median_delta_pp':g.delta_APE_pp.median(),'win52_percent':g.delta_APE_pp.lt(0).mean()*100,'donor_relative_iqr_median':g.selected_donor_ppsqm_relative_iqr.median()})
cb=pd.DataFrame(cb);cb.to_csv(D/'comparable_quality_summary.csv',index=False,encoding='utf-8-sig')
fig,aa=plt.subplots(2,2,figsize=(9,6))
for ax,c,title in zip(aa.flat,['mean_similarity_bin','eff_bin','project_share_bin','selected_parent_fallback_tier'],['Mức tương đồng trung bình','Số căn hiệu dụng','Tỷ trọng cùng dự án','Phạm vi căn tương đồng']):
 q=cb[cb.dimension==c].copy();labels=q.group.tolist()
 if c=='mean_similarity_bin':labels=[(f'Q{i+1}\nN={n:,}' if k!='nan' else f'Không có căn\nN={n:,}') for i,(k,n) in enumerate(zip(q.group,q.N))]
 else:labels=[f'{tiers.get(str(k),str(k))}\nN={n:,}' for k,n in zip(q.group,q.N)]
 xx=np.arange(len(q));ax.plot(xx,q.mean_delta_pp,'o',color='#a43c35',label='Trung bình');ax.plot(xx,q.median_delta_pp,'s',color='#347b96',label='Trung vị');ax.axhline(0,color='grey',lw=.7);ax.set_xticks(xx,labels,fontsize=8);ax.set_title(title);ax.set_ylabel('ΔAPE 52 − 34 (điểm %)');ax.legend(fontsize=8)
save('comparable_delta',fig,cb,'Matched ExtraTrees DEV_A params/IDs/folds. Negative delta favors 52. Similarity bins are frozen quantiles, no test labels used.',7842)
cs=cb[cb.dimension.isin(['mean_similarity_bin','project_share_bin'])]
table('comparable_delta',['Nhóm','N','Δ trung bình','Δ trung vị','52 thấp hơn (%)'],[[(('Tương đồng Q'+str(i+1)) if z.dimension=='mean_similarity_bin' and z.group!='nan' else ('Không có căn' if z.dimension=='mean_similarity_bin' else 'Cùng dự án '+z.group)),z.N,num(z.mean_delta_pp,3),num(z.median_delta_pp,3),num(z.win52_percent)] for i,z in enumerate(cs.itertuples())],'So sánh OOF ExtraTrees-52 với ExtraTrees-34 theo mức tương đồng và tỷ trọng cùng dự án. Δ là điểm phần trăm; âm nghĩa là bộ 52 có APE thấp hơn.','tab:personal-comparable-delta')
# 6. Structured missingness by city and row pathway. Unavailable 7 attributes excluded.
missing={c:df[c].isna() for c in ['bedrooms','bathrooms','distance_primary_center_m']};missing['project_id']=~known(df.project_id)
mr=[]
for dim in ['city','route']:
 for k,g in df.groupby(dim,observed=True):
  mr.append({'dimension':dim,'group':str(k),'N':len(g),**{c+'_missing_percent':m.loc[g.index].mean()*100 for c,m in missing.items()}})
mr=pd.DataFrame(mr);mr.to_csv(D/'missingness_by_group.csv',index=False,encoding='utf-8-sig')
city=mr[(mr.dimension=='city')&(mr.N>=100)].sort_values('N',ascending=False);fig,ax=plt.subplots(figsize=(8.8,3.5));vals=city[[c+'_missing_percent' for c in missing]].to_numpy();im=ax.imshow(vals,aspect='auto',cmap='Blues');ax.set_xticks(range(4),['Phòng ngủ','Phòng tắm','GEO','Dự án']);ax.set_yticks(range(len(city)),[f'{cn.get(k,k)}; N={n:,}' for k,n in zip(city.group,city.N)])
for i in range(len(city)):
 for j in range(4):ax.text(j,i,num(vals[i,j],1),ha='center',va='center',color='white' if vals[i,j]>vals.max()*.5 else 'black',fontsize=8)
fig.colorbar(im,ax=ax,label='Tỷ lệ thiếu đầu vào (%)');save('missingness_city',fig,city,'Missing model-relevant inputs by city with N>=100; never raw-missingness claim for 7 unavailable attributes',int(city.N.sum()))
# 7. Quantitative model error segmentation, OOF only.
def err(g):
 a=g.APE34;return {'N':len(g),'MAPE':a.mean(),'MdAPE':a.median(),'P90':a.quantile(.9),'P95':a.quantile(.95),'Within20':a.le(20).mean()*100}
er=[]
for dim in ['reference_fallback_level','support_bin','route']:
 for k,g in df.groupby(dim,observed=True):er.append({'dimension':dim,'group':str(k),**err(g)})
for c,m in missing.items():
 for state in [False,True]:er.append({'dimension':c+'_missing','group':'Thiếu' if state else 'Có thông tin',**err(df[m==state])})
er=pd.DataFrame(er);er.to_csv(D/'error_segmentation.csv',index=False,encoding='utf-8-sig')
e=er[er.dimension=='reference_fallback_level'];order={k:i for i,k in enumerate(tiers)};e=e.assign(order=e.group.map(order)).sort_values('order')
table('error_reference_tier',['Tham chiếu','N','MAPE','MdAPE','P95','Within20'],[[tiers[z.group],z.N,num(z.MAPE),num(z.MdAPE),num(z.P95),num(z.Within20)] for z in e.itertuples()],'Sai số OOF của ExtraTrees-34 theo cấp tham chiếu. Các chỉ số là phần trăm. Nhóm toàn tập có N=1, không đại diện một phân bố.','tab:personal-error-tier')
e=er[er.dimension=='support_bin']
table('error_reference_support',['Số nhóm hỗ trợ','N','MAPE','MdAPE','P95','Within20'],[[z.group,z.N,num(z.MAPE),num(z.MdAPE),num(z.P95),num(z.Within20)] for z in e.itertuples()],'Sai số OOF của ExtraTrees-34 theo số nhóm tài sản hỗ trợ tham chiếu; khoảng nhóm xác định trước khi phân tích.','tab:personal-error-support')
# Row-level reproducibility data excludes test and contains no new predictions.
df.reset_index()[['observation_id','fold_id','project_id','route','reference_fallback_level','support','support_bin','reference_residual_log','reference_APE','comparable_APE','APE34','APE52','delta_APE_pp','mean_selected_donor_similarity','effective_selected_donor_n','same_project_similarity_weighted_share','selected_parent_fallback_tier']].to_csv(D/'posthoc_rows.csv',index=False,encoding='utf-8-sig')
summary={'N':len(df),'conditional_N':len(cond),'spatial_common_N':len(v),'spatial_dispersion':disp.to_dict('records'),'conditional_correlations':cor.to_dict('records'),'reference_tiers':rt.to_dict('records'),'reference_support':rs.to_dict('records'),'comparable_quality':cb.to_dict('records'),'overall_mean_delta_pp':float(df.delta_APE_pp.mean()),'mean_similarity_quantile_edges':[str(x) for x in df.mean_similarity_bin.cat.categories],'all_done_from_frozen_artifacts':True}
def safe(x):
 if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
 if isinstance(x,list):return [safe(v) for v in x]
 if isinstance(x,float) and not np.isfinite(x):return None
 return x
(D/'findings.json').write_text(json.dumps(safe(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [A,OOF,P52]}
(D/'analysis_manifest.json').write_text(json.dumps({'sources':sources,'figures':figs,'tables':tabs,'policy':POLICY,'model_fits':0,'predictions_generated':0,'test_used_for_new_analysis':False},ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'N':len(df),'conditional_N':len(cond),'spatial_common_N':len(v),'figures':len(figs),'tables':len(tabs),'overall_mean_delta':df.delta_APE_pp.mean()}))
