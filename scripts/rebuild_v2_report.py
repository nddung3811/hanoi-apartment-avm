"""Rebuild report products from frozen V2; no model fits or predictions."""
from pathlib import Path
import json, shutil, re, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from independent_v2_report_audit import ROOT, RUN, OUT, load, rows, sha

R=ROOT/'report'; D=R/'data/reviewed_v2'; F=R/'figures/reviewed_v2'; T=R/'tables/reviewed_v2'
REG=[]; TABLE_REG=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def text(p,s): p.write_text(s.strip()+'\n',encoding='utf8')
def num(x,d=2):return f'{x:,.{d}f}'.replace(',','@').replace('.',',').replace('@','.')
def esc(s):return str(s).replace('_',r'\_\allowbreak{}').replace('%',r'\%').replace('&',r'\&')
def table(name,heads,body,caption,label,widths=None):
    pd.DataFrame(body,columns=heads).to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
    spec=''.join('p{'+str(w)+r'\textwidth}' for w in widths) if widths else 'l'+'r'*(len(heads)-1)
    out=r'\begingroup\small\setlength{\tabcolsep}{3pt}'+'\n'+r'\begin{longtable}{'+spec+'}\n'+r'\caption{'+re.sub(r'(?<!\\)%',r'\\%',caption)+'}'+r'\label{'+label+r'}\\'+'\n'+r'\toprule '+ ' & '.join(heads)+r'\\ \midrule'+'\n'+r'\endfirsthead'+'\n'+r'\toprule '+' & '.join(heads)+r'\\ \midrule\endhead'+'\n'
    out+='\n'.join(' & '.join(esc(v) for v in row)+r' \\' for row in body)+'\n'+r'\bottomrule\end{longtable}\endgroup'
    text(T/(name+'.tex'),out)
    TABLE_REG.append(dict(table=name,population='DEV_A V2 unless explicitly historical/replay in definition',N=7842,definition=caption,generated_data_artifact=str((D/(name+'.csv')).relative_to(R)),tex_artifact=str((T/(name+'.tex')).relative_to(R))))
    return r'\input{tables/reviewed_v2/'+name+'}'
def fig(name,caption,label=None,height='.46'):
    return '\n'+r'\begin{figure}[H]\centering'+'\n'+r'\includegraphics[width=.98\linewidth,height='+height+r'\textheight,keepaspectratio]{figures/reviewed_v2/'+name+'.png}\n'+r'\caption{'+re.sub(r'(?<!\\)%',r'\\%',caption)+'}'+r'\label{'+(label or 'fig:v2-'+name)+'}\n'+r'\end{figure}'+'\n'
def save(name,figure,question,data,pop='DEV_A V2',n=7842):
    figure.tight_layout();figure.savefig(F/(name+'.png'),dpi=170,bbox_inches='tight');plt.close(figure)
    data.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
    REG.append(dict(asset=name,population=pop,N=n,question=question,source_artifact=str((RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv').relative_to(ROOT)),source_hash=sha(RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv'),generated_data_artifact=str((D/(name+'.csv')).relative_to(R)),figure=str((F/(name+'.png')).relative_to(R)),definition=question))

def main():
    assert load(OUT/'independent_verification.json')['status']=='PASS'
    assert load(OUT/'supplemental_verification.json')['status']=='PASS'
    backup=ROOT/'temp/report_before_v2_review'
    if not backup.exists():shutil.copytree(R,backup)
    for p in [D,F,T]:p.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv')
    canonical=pd.DataFrame(rows(RUN/'DEV_A/development_rows.jsonl')).set_index('observation_id')
    # Error table stores the fold-specific encoded project category (including
    # RARE_PROJECT). It is not the canonical project identity for project EDA.
    df['model_project_id']=df.project_id
    df['project_id']=df.observation_id.map(canonical.project_id)
    project_labels=pd.read_csv(R/'data/deep_eda_v1/project_statistics.csv').set_index('project_id').project_label.to_dict()
    city_labels={'Hanoi':'Hà Nội','Ho Chi Minh City':'TP. Hồ Chí Minh','Da Nang':'Đà Nẵng','Binh Duong':'Bình Dương','Hung Yen':'Hưng Yên','Khanh Hoa':'Khánh Hòa','Hai Phong':'Hải Phòng','Ba Ria Vung Tau':'Bà Rịa–Vũng Tàu'}
    df['price_B']=df.target_vnd/1e9;df['ppsqm_M']=df.price_per_sqm_vnd/1e6
    df['ref_M']=np.exp(df.reference_ppsqm_log)/1e6
    df['support']=np.expm1(df.reference_support_clusters_log1p).round()
    df['reference_APE']=100*abs(np.exp(df.area_times_reference_price_log)/df.target_vnd-1)
    df['APE_percent']=100*df.ape_fraction
    df['center_km']=df.distance_primary_center_m/1000
    df['airport_km']=df.distance_airport_m/1000
    df['road_m']=df.distance_major_road_m
    stats=[]
    for col in ['price_B','area_m2','ppsqm_M','bedrooms','bathrooms','center_km','ref_M','support','selected_donor_count','effective_selected_donor_n']:
        s=df[col].dropna(); q=s.quantile([0,.01,.05,.25,.5,.75,.95,.99,1])
        stats.append(dict(field=col,missing=int(df[col].isna().sum()),missing_rate=float(df[col].isna().mean()),**{f'P{int(k*100)}':float(v) for k,v in q.items()},IQR=float(q[.75]-q[.25])))
    pd.DataFrame(stats).to_csv(D/'eda_summary_statistics.csv',index=False)
    st={s['field']:s for s in stats}; nbed=st['bedrooms']['missing'];nbath=st['bathrooms']['missing'];ngeo=int(df.distance_primary_center_m.isna().sum())
    subtype=df.observation_id.str.split(':').str[1].value_counts()
    fullmetrics=pd.read_csv(OUT/'four_family_authoritative_metrics.csv')
    effects=pd.read_csv(OUT/'feature_34_52_24_pairs.csv');paired=pd.read_csv(OUT/'DEV_A_DEV_B_same_ID_24_pairs.csv')
    allcv=pd.read_csv(OUT/'all_48_independent_metrics.csv')
    review=load(OUT/'same_id_and_removed.json')
    # Distribution figure: max two panels per row; values are never removed.
    ff,ax=plt.subplots(2,2,figsize=(8,6))
    for a,c,title in zip(ax.flat,['price_B','area_m2','ppsqm_M','price_B'],['Giá chào (tỷ đồng)','Diện tích (m²)','Đơn giá (triệu đồng/m²)','Phân bố tích lũy giá chào']):
        x=df[c].dropna()
        if a==ax[1,1]:a.plot(np.sort(x),np.arange(1,len(x)+1)/len(x));a.set_ylabel('Tỷ lệ tích lũy')
        else:a.hist(x,bins=np.geomspace(x.min(),x.max(),45),color='#347b96');a.set_ylabel('Số bản ghi')
        a.set_xscale('log');a.set_xlabel(title)
    save('distributions',ff,'Giá, diện tích và đơn giá phân bố ra sao?',df[['observation_id','price_B','area_m2','ppsqm_M']])
    # Structural boxes.
    ff,aa=plt.subplots(2,2,figsize=(8,6))
    for a,y,x,lab in zip(aa.flat,['area_m2','price_B','ppsqm_M','area_m2'],['bedrooms','bedrooms','bedrooms','bathrooms'],['Diện tích (m²)','Giá (tỷ đồng)','Đơn giá (triệu/m²)','Diện tích (m²)']):
        gg=[(k,g[y].dropna()) for k,g in df.groupby(x) if len(g)>=30]
        a.boxplot([v for k,v in gg],tick_labels=[f'{int(k)}\nN={len(v)}' for k,v in gg],showfliers=False)
        a.set_xlabel('Phòng ngủ' if x=='bedrooms' else 'Phòng tắm');a.set_ylabel(lab)
        if y!='area_m2':a.set_yscale('log')
    save('rooms',ff,'Số phòng liên hệ với diện tích, giá và đơn giá thế nào?',df[['observation_id','bedrooms','bathrooms','area_m2','price_B','ppsqm_M']])
    ff,aa=plt.subplots(1,2,figsize=(8,3.6))
    for a,y,lab in zip(aa,['price_B','ppsqm_M'],['Giá (tỷ đồng)','Đơn giá (triệu/m²)']):
        a.hexbin(df.area_m2,df[y],xscale='log',yscale='log',mincnt=1,gridsize=30,cmap='Blues');a.set_xlabel('Diện tích (m², log)');a.set_ylabel(lab+'; log')
    save('area_relationships',ff,'Cùng diện tích có cùng giá hay không?',df[['observation_id','area_m2','price_B','ppsqm_M']])
    # City/project boxes use N >= 30, top ten support. Project names from upstream inventory if available.
    for col,name,label in [('city','location_boxes','Thành phố'),('project_id','project_boxes','Mã dự án')]:
        counts=df[col].value_counts(); keys=counts[counts>=30].head(8).index
        gg=[df[df[col]==k].ppsqm_M for k in keys]
        ff,a=plt.subplots(figsize=(8,4));a.boxplot(gg,vert=False,tick_labels=[f'{k} (N={len(g)})' for k,g in zip(keys,gg)],showfliers=False)
        a.set_yticklabels([f'{(city_labels.get(k,k) if col=="city" else project_labels.get(k,k))} (N={len(g)})' for k,g in zip(keys,gg)],fontsize=9)
        a.set_xscale('log');a.set_xlabel('Đơn giá (triệu đồng/m², log)');a.set_ylabel('Dự án' if col=='project_id' else label)
        save(name,ff,'Đơn giá khác nhau giữa các nhóm có đủ dữ liệu thế nào?',df[df[col].isin(keys)][['observation_id',col,'ppsqm_M']],n=int(sum(map(len,gg))))
    ps=df.groupby('project_id').size()
    ff,aa=plt.subplots(1,2,figsize=(8,3.5))
    cats=pd.cut(ps,[0,1,4,5,19,49,np.inf],labels=['1','2–4','5','6–19','20–49','50+']).value_counts(sort=False)
    aa[0].bar(cats.index,cats.values,color='#347b96');aa[0].set_xlabel('Số bản ghi mỗi dự án');aa[0].set_ylabel('Số dự án')
    cluster=df.groupby('property_cluster_id').size(); cc=cluster.value_counts().sort_index()
    aa[1].bar(cc.index.astype(str),cc.values,color='#a76735');aa[1].set_yscale('log');aa[1].set_xlabel('Số bản ghi mỗi nhóm tài sản');aa[1].set_ylabel('Số nhóm (log)')
    save('support_structure',ff,'Dự án và nhóm tài sản có dữ liệu dày hay mỏng?',pd.concat([pd.DataFrame({'entity_type':'project','entity_id':ps.index,'N':ps.values}),pd.DataFrame({'entity_type':'property_cluster','entity_id':cluster.index,'N':cluster.values})]))
    # Missing before imputation includes base logical fields; UNKNOWN is explicit.
    inv=pd.read_csv(R/'base_feature_inventory.csv'); cols=inv.Feature.tolist()
    miss=[]
    for c in cols:
        s=df['model_project_id'] if c=='project_id' else df[c];m=s.isna();unknown=s.astype(str).eq('UNKNOWN');zero=pd.to_numeric(s,errors='coerce').eq(0)
        miss.append(dict(field=c,missing_n=int(m.sum()),unknown_n=int(unknown.sum()),zero_n=int(zero.sum()),missing_pct=float(m.mean()*100),unknown_pct=float(unknown.mean()*100)))
    ms=pd.DataFrame(miss);ms.to_csv(D/'missing_states.csv',index=False)
    ff,aa=plt.subplots(1,2,figsize=(8,4))
    unavailable={'listing_floor','listing_furniture','listing_legal_status_claim','listing_house_orientation','listing_balcony_orientation','area_basis','listing_building_tower'}
    mm=ms[~ms.field.isin(unavailable)&((ms.missing_n+ms.unknown_n)>0)].sort_values(['unknown_pct','missing_pct'])
    display=dict(zip(inv.Feature,inv['Tên tiếng Việt']))
    aa[0].barh(mm.field.map(display),mm.missing_pct,label='NaN',color='#347b96');aa[0].barh(mm.field.map(display),mm.unknown_pct,left=mm.missing_pct,label='UNKNOWN',color='#b87836');aa[0].set_xlabel('Tỷ lệ (%)');aa[0].legend(fontsize=8)
    mc=['bedrooms','bathrooms','distance_primary_center_m','project_id','district'];co=df[mc].isna().astype(int).T.dot(df[mc].isna().astype(int))/len(df)*100
    aa[1].imshow(co,cmap='Blues');aa[1].set_xticks(range(len(mc)),['PN','PT','GEO','Dự án','Quận']);aa[1].set_yticks(range(len(mc)),['PN','PT','GEO','Dự án','Quận'])
    for i in range(len(mc)):
        for j in range(len(mc)):aa[1].text(j,i,num(co.iloc[i,j],1),ha='center',va='center',fontsize=8)
    aa[1].set_title('Cùng thiếu (% tổng số dòng)')
    save('missingness',ff,'Thiếu ở trường nào và trường nào thường cùng thiếu?',ms)
    co.to_csv(D/'co_missingness.csv')
    pd.DataFrame(df[mc].isna().astype(int),index=df.index).assign(observation_id=df.observation_id).to_csv(D/'co_missingness_by_row.csv',index=False)
    # Representative GEO relationships; no extrapolation or threshold tuning.
    ff,aa=plt.subplots(2,2,figsize=(8,6));gc=['center_km','airport_km','poi_density_1km','road_density_1km']
    for a,c,lab in zip(aa.flat,gc,['Khoảng cách trung tâm (km)','Khoảng cách sân bay (km)','Mật độ POI (điểm/km²)','Mật độ đường (m/km²)']):
        ss=df[[c,'ppsqm_M']].dropna();a.scatter(ss[c],ss.ppsqm_M,s=2,alpha=.1,color='#347b96')
        q=pd.qcut(ss[c],8,duplicates='drop');med=ss.groupby(q,observed=True).median();a.plot(med[c],med.ppsqm_M,color='#a43c35',marker='o');a.set_ylabel('Đơn giá (triệu/m², log)');a.set_yscale('log');a.set_xlabel(lab)
    save('geo_relationships',ff,'Đơn giá thay đổi theo vị trí và tiện ích thế nào?',df[['observation_id',*gc,'ppsqm_M']])
    ff,aa=plt.subplots(1,2,figsize=(8,3.8))
    aa[0].hexbin(df.ref_M,df.ppsqm_M,xscale='log',yscale='log',mincnt=1,gridsize=30,cmap='Blues');rr=[min(df.ref_M.min(),df.ppsqm_M.min()),max(df.ref_M.max(),df.ppsqm_M.max())];aa[0].plot(rr,rr,'--',color='#a43c35');aa[0].set_xlabel('Đơn giá tham chiếu OOF (triệu/m²)');aa[0].set_ylabel('Đơn giá nguồn (triệu/m²)')
    levels=df.reference_fallback_level.value_counts().index
    aa[1].boxplot([df[df.reference_fallback_level==k].reference_APE for k in levels],tick_labels=[f'{k}\nN={int((df.reference_fallback_level==k).sum())}' for k in levels],showfliers=False);aa[1].set_ylabel('APE của giá neo (%)');aa[1].tick_params(axis='x',labelsize=8)
    save('reference',ff,'Giá neo ngoài fold khớp nguồn đến đâu và cần dự phòng ở đâu?',df[['observation_id','ref_M','ppsqm_M','support','reference_fallback_level','reference_APE']])
    ff,aa=plt.subplots(2,2,figsize=(8,5.8))
    for a,c,l in zip(aa.flat,['selected_donor_count','effective_selected_donor_n','best_selected_donor_similarity','same_project_similarity_weighted_share'],['Số căn chọn','Số căn hiệu dụng','Mức tương đồng cao nhất','Tỷ trọng cùng dự án']):a.hist(df[c].dropna(),bins=20,color='#347b96');a.set_xlabel(l);a.set_ylabel('Số dòng')
    save('comparable',ff,'Các căn được chọn có hỗ trợ và mức tương đồng thế nào?',df[['observation_id','selected_donor_count','effective_selected_donor_n','best_selected_donor_similarity','same_project_similarity_weighted_share','selected_parent_fallback_tier']])
    # Frozen quality changes: no model-driven removal.
    funnel=pd.DataFrame({'giai_doan':['Phạm vi cũ','Loại cứng','Rà soát riêng','Giữ V2','DEV_B','Replay lịch sử'],'N':[10216,37,131,10048,8819,1229]})
    ff,a=plt.subplots(figsize=(8,3.2));a.barh(funnel.giai_doan[::-1],funnel.N[::-1],color=['#347b96']*6)
    for i,x in enumerate(funnel.N[::-1]):a.text(x+50,i,f'{x:,}'.replace(',','.'),va='center')
    a.set_xlim(0,11800);a.set_xlabel('Số bản ghi; hai nhánh cuối cộng thành 10.048')
    save('cleaning',ff,'Cleaning V2 thay đổi phạm vi ra sao?',funnel,pop='Inherited model scope',n=10216)
    # Errors from immutable stored predictions only.
    test=pd.read_csv(RUN/'closeout_v2/tables/primary_test_error_analysis_all.csv')
    ff,aa=plt.subplots(1,2,figsize=(8,3.8))
    for dd,l in [(df,'OOF'),(test,'Replay lịch sử')]:
        xx=np.sort(dd.ape_fraction*100);aa[0].plot(xx,np.arange(1,len(xx)+1)/len(xx),label=l)
        xx=np.sort(dd.absolute_error_vnd/1e9);aa[1].plot(xx,np.arange(1,len(xx)+1)/len(xx),label=l)
    aa[0].set_xlabel('APE (%)');aa[1].set_xlabel('Sai số tuyệt đối (tỷ đồng)')
    for a in aa:a.set_xscale('symlog',linthresh=1);a.set_ylabel('Tỷ lệ tích lũy');a.legend()
    save('error_tails',ff,'Sai số phần đuôi khác với sai số điển hình thế nào?',pd.concat([df[['split','observation_id','ape_fraction','absolute_error_vnd']],test[['split','observation_id','ape_fraction','absolute_error_vnd']]]),pop='OOF + exposed replay',n=9071)
    groups=pd.read_csv(OUT/'error_groups_reviewed.csv')
    ff,aa=plt.subplots(1,2,figsize=(8,3.8))
    for a,c,l in zip(aa,['price_band','reference_fallback_level'],['Khoảng giá (tỷ đồng)','Phạm vi tham chiếu']):
        g=groups[(groups.split=='OOF')&(groups.group_field==c)];a.bar(g.group,g.mape_fraction*100,color='#347b96');a.set_xlabel(l);a.set_ylabel('MAPE OOF (%)');a.tick_params(axis='x',labelsize=8)
        if c=='price_band':a.set_xticks(range(len(g)),['<1','1–3','3–5','5–10','10–20','≥20'])
        else:a.set_xticks(range(len(g)),[{'city':'Thành phố','city_district':'Quận','global':'Toàn tập','project':'Dự án'}.get(x,x) for x in g.group])
        for x,y,n in zip(range(len(g)),g.mape_fraction*100,g.n):a.text(x,y,f'N={n}',ha='center',va='bottom',fontsize=8)
    save('error_groups',ff,'Sai số theo phân khúc giá và phạm vi tham chiếu?',groups)
    # Corrected SHAP figures. Matrix is frozen, not regenerated.
    importance=pd.read_csv(OUT/'shap_logical_importance_reviewed.csv');family=pd.read_csv(OUT/'shap_family_shares_reviewed.csv')
    ff,aa=plt.subplots(1,2,figsize=(8,4.8));top=importance.head(10).iloc[::-1]
    viet=dict(zip(inv.Feature,inv['Tên tiếng Việt']))
    aa[0].barh(top.logical_feature.map(viet),top.mean_abs_grouped_shap_log_price,color='#347b96');aa[0].set_xlabel('Mean |SHAP|; thang log giá')
    fl={'reference/price-anchor':'Giá neo/tham chiếu','structural/unit':'Cấu trúc căn','GEO/location':'Vị trí/GEO','categorical/control':'Phân loại khác'}
    aa[1].barh(family.feature_family.map(fl),family.share_of_sum_mean_abs_logical_SHAP*100,color='#a76735');aa[1].set_xlabel('Tỷ trọng attribution (%)')
    save('shap_global',ff,'Đặc trưng nào chi phối dự báo trong mẫu OOF?',importance,pop='ExtraTrees OOF deterministic SHAP sample',n=1000)
    z=np.load(RUN/'closeout_v2/shap_oof_logical_values.npz');sv=z['shap_values_log_price'];names=z['logical_feature_names'].tolist();rng=np.random.default_rng(20261014)
    ff,a=plt.subplots(figsize=(8,4.8));targets=importance.head(8).logical_feature.tolist()[::-1]
    for j,c in enumerate(targets):
        idx=names.index(c);xx=pd.to_numeric(current_col(df,z['observation_ids'],c),errors='coerce');color=np.asarray(xx,float);finite=color[np.isfinite(color)];lo,hi=np.quantile(finite,[.05,.95]) if len(finite) else (0,1)
        cc=np.clip((color-lo)/(hi-lo if hi>lo else 1),0,1);cc=np.where(np.isfinite(cc),cc,.5);a.scatter(sv[:,idx],j+rng.normal(0,.10,len(sv)),c=cc,cmap='coolwarm',s=5,alpha=.55)
    a.set_yticks(range(len(targets)),[viet[c] for c in targets]);a.axvline(0,color='grey',lw=.7);a.set_xlabel('SHAP; log giá. Màu đỏ: giá trị cao, xanh: thấp.')
    save('shap_beeswarm',ff,'Chiều và độ phân tán đóng góp của các biến mạnh nhất?',pd.DataFrame(sv,columns=names).assign(observation_id=z['observation_ids']),pop='OOF SHAP sample',n=1000)
    ff,aa=plt.subplots(2,2,figsize=(8,5.8));plotdata=[]
    for a,c in zip(aa.flat[:3],['area_times_reference_price_log','reference_ppsqm_log','area_log']):
        x=np.asarray(current_col(df,z['observation_ids'],c),float);v=sv[:,names.index(c)]
        a.scatter(x,v,s=5,alpha=.4,color='#347b96');a.axhline(0,color='grey',lw=.7);a.set_xlabel(viet[c]);a.set_ylabel('SHAP (log giá)')
        plotdata.extend(dict(observation_id=i,feature=c,value=float(xx),SHAP_log_price=float(vv)) for i,xx,vv in zip(z['observation_ids'],x,v))
    refnames=[r.logical_feature for r in importance.itertuples() if r.feature_family=='reference/price-anchor']
    refblock=sv[:,[names.index(c) for c in refnames]].astype(float).sum(axis=1)
    aa[1,1].hist(refblock,bins=35,color='#a76735');aa[1,1].axvline(0,color='grey');aa[1,1].set_xlabel('Tổng SHAP khối giá neo (log giá)');aa[1,1].set_ylabel('Số dòng mẫu')
    plotdata.extend(dict(observation_id=i,feature='reference_block_sum',value=float(v),SHAP_log_price=float(v)) for i,v in zip(z['observation_ids'],refblock))
    save('shap_dependence',ff,'Các biến số mạnh nhất có đóng góp theo chiều nào và giá neo dịch dự báo ra sao?',pd.DataFrame(plotdata),pop='OOF SHAP sample',n=1000)
    # Local examples from saved deterministic sample, same IDs and values.
    local=load(RUN/'closeout_v2/shap_oof_local_examples.json')['examples']; localrows=[]
    ff,aa=plt.subplots(2,2,figsize=(8,6))
    for a,e in zip(aa.flat,local):
        ii=z['observation_ids'].tolist().index(e['observation_id']);v=sv[ii].astype(float);ix=np.argsort(abs(v))[-6:];other=v.sum()-v[ix].sum();con=np.r_[other,v[ix]]; lab=['Các biến còn lại']+[viet[names[k]] for k in ix]
        criterion={'largest_ape':'APE lớn nhất mẫu','largest_absolute_error':'Sai số tiền lớn nhất mẫu','typical_error':'Sai số điển hình','accurate_case':'Sai số thấp'}.get(e['example_type'],e['example_type'])
        a.barh(lab,con,color=['#a43c35' if x>0 else '#347b96' for x in con]);a.axvline(0,color='grey');a.set_title(criterion+'\n'+e['observation_id'].split(':')[0]+'; APE '+num(e['ape_fraction']*100,1)+'%',fontsize=9);a.tick_params(axis='y',labelsize=7);a.set_xlabel('Đóng góp log giá')
        localrows.append(dict(observation_id=e['observation_id'],criterion=e['example_type'],actual_B=e['target_vnd']/1e9,predicted_B=e['prediction_vnd']/1e9,APE_percent=e['ape_fraction']*100,base_log=e['base_value_log_price']))
    save('shap_local',ff,'Đóng góp các biến trong bốn ví dụ chọn theo tiêu chí mẫu?',pd.DataFrame(localrows),pop='OOF SHAP sample; four illustrative cases',n=4)
    shutil.copy2(RUN/'closeout_v2/shap_oof_local_examples.json',D/'shap_local_original_records.json')
    # Diagram follows verified construction order, not model-family assumptions.
    flow=pd.DataFrame([
        ['Dữ liệu căn','Diện tích, phòng, dự án, GEO; giá giữ riêng','Định sẵn'],
        ['Chia nhóm','Năm phần; cùng tin/tài sản cùng phần','Nhận diện'],
        ['Gỡ nhãn dòng cần dự báo','Giá neo và căn tương đồng lấy từ phần huấn luyện','Có dùng giá huấn luyện'],
        ['Tạo đặc trưng','34 biến cơ sở hoặc 34 + 18 biến tương đồng','Chia nhóm bên trong cho dòng huấn luyện'],
        ['Xử lý số','Điền trung vị, chuẩn hóa, cột báo thiếu','Học từ phần huấn luyện'],
        ['Mã hóa phân loại','UNKNOWN; one-hot; loại mới → toàn 0','Học từ phần huấn luyện'],
        ['Ma trận và mô hình','Nhãn log giá tách riêng; số cột mã hóa tùy phần','Mô hình chính: ExtraTrees / 34']
    ],columns=['stage','transformation','fit_scope'])
    ff,a=plt.subplots(figsize=(8,6));a.axis('off')
    for i,row in enumerate(flow.itertuples(index=False)):
        y=.94-i*.145
        a.text(.5,y,row.stage+'\n'+row.transformation+'\n'+row.fit_scope,ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.45',fc='#fff0df' if i==2 else '#e8f1f5',ec='#347b96'),transform=a.transAxes)
        if i<6:a.annotate('',xy=(.5,y-.105),xytext=(.5,y-.054),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#347b96'))
    save('model_input_flow',ff,'Dòng căn trở thành ma trận mô hình theo fold ra sao?',flow)
    # Tables for main report.
    coretable=table('numeric_summary',['Biến','P1','P25','Median','P75','P95','P99','Thiếu'],[[label,*[num(st[c][k],2) for k in ['P1','P25','P50','P75','P95','P99']],str(st[c]['missing'])] for c,label in [('price_B','Giá (tỷ)'),('area_m2','Diện tích (m²)'),('ppsqm_M','Đơn giá (triệu/m²)'),('bedrooms','Phòng ngủ'),('bathrooms','Phòng tắm')]],'Phân vị trên 7.842 bản ghi trước điền thiếu.','tab:v2-numeric')
    def mettable(split,name,cap):
        zz=fullmetrics[fullmetrics.evaluation==split]
        return table(name,['Mô hình','MAPE','MdAPE','MAE','RMSE','P95','Bias','Within20'],[[r.family.replace('Regressor',''),num(r.mape_fraction*100,3),num(r.mdape_fraction*100,3),num(r.mae_vnd/1e6,1),num(r.rmse_vnd/1e9,3),num(r.p95_ape_fraction*100,3),num(r.signed_percentage_bias,3),num(r.within_20_fraction*100,3)] for r in zz.itertuples()],cap+' MAPE/MdAPE/P95/Within20: %; bias: điểm phần trăm; MAE: triệu; RMSE: tỷ đồng.','tab:v2-'+name)
    mt=mettable('OOF','oof_results','Kết quả Grouped OOF; N=7.842; bốn cấu hình đều dùng tập A và 34 đặc trưng.')
    tt=mettable('HISTORICAL_REPLAY','replay_results','Replay mô tả trên 1.229 bản ghi lịch sử đã tiếp xúc.')
    comparison=table('same_id',['Chỉ số','V1 toàn tập','V1 trên ID giữ','V2'],[[lab,num(review['V1_full'][key]*factor,dec),num(review['V1_shared'][key]*factor,dec),num(review['V2_shared'][key]*factor,dec)] for key,lab,factor,dec in [('mape_fraction','MAPE (%)',100,4),('mae_vnd','MAE (triệu)',1e-6,2),('rmse_vnd','RMSE (tỷ)',1e-9,3),('r2','R²',1,4)]],'Hai cách so sánh V1/V2: toàn tập V1 N=7.972; ID giữ N=7.842; V2 N=7.842.','tab:v2-same')
    clean=table('cleaning_counts',['Phạm vi trước V2','Ban đầu','Loại cứng','Rà soát riêng','Giữ'],[['Tập A',7972,33,97,7842],['Nhóm phục hồi bổ sung',1002,1,24,977],['Test lịch sử',1242,3,10,1229],['Tổng duy nhất',10216,37,131,10048]],'Hành động theo policy đã đóng băng, không dựa trên sai số mô hình.','tab:v2-clean')
    # Rewrite narrative only after evidence audit.
    chapters={}
    chapters['ch01_overview']=r'''\chapter{Tổng quan bài toán}\label{ch:overview}
\section{Mục tiêu và đầu ra}
Dự án ước lượng giá chào bán căn hộ từ tin rao. Một đầu vào mô tả một căn cụ thể, gồm diện tích, số phòng nếu có, dự án và vị trí. Đầu ra là giá chào ước lượng bằng VND, kèm giá tham chiếu và mức hỗ trợ để chuyên viên kiểm tra.

Đơn vị dự báo là cặp giá--diện tích gắn với cùng một căn, không phải toàn trang tin. Một trang có thể giới thiệu nhiều căn hoặc chứa cả giá bán, khoản thanh toán và giá cho thuê. Phân biệt vai trò của các số tiền là một phần của công việc dữ liệu.

\section{Phạm vi thực hiện}
Dữ liệu nguồn có 11.495 bản ghi từ 11.228 tin riêng biệt. Các bước chính gồm trích xuất căn, chuẩn hóa đơn vị, nối dự án/vị trí, liên kết tài sản, kiểm tra nguồn, bổ sung thông tin địa lý và tạo đặc trưng trong từng phần huấn luyện.

Vòng cuối dùng hai tập phát triển: tập A gồm 7.842 bản ghi; tập B thêm 977 bản ghi từ nhánh phục hồi, tổng 8.819. Bốn họ mô hình được thử với hai bộ 34/52 đặc trưng và ba cấu hình mỗi họ. ExtraTrees trên tập A, bộ 34 được chọn bằng OOF.

\section{Cách đọc kết quả}
Grouped OOF là bằng chứng đánh giá chính. Tập kiểm tra lịch sử còn 1.229 bản ghi đã được tiếp xúc trong quá trình rà soát dữ liệu/pipeline. Kết quả trên tập này là replay mô tả để đối chiếu, không phải đánh giá trên một holdout mới chưa từng tiếp xúc.

Thống kê, EDA và SHAP trong báo cáo đọc từ dữ liệu, dự báo và cấu hình đã đóng băng. Không dùng các phân tích sau huấn luyện để thay đổi mô hình. Bảng chi tiết, dữ liệu tạo hình và ghi nhận kiểm tra độc lập được lưu riêng để đối chiếu.
'''
    old=(backup/'chapters/ch02_data.tex').read_text(encoding='utf8')
    old=old.replace('Dữ liệu cuối gồm 7.972 bản ghi phát triển và 1.242 bản ghi kiểm tra lịch sử.','Sau Cleaning V2, tập phát triển A có 7.842 bản ghi; replay lịch sử có 1.229 bản ghi. Tập B gồm tập A và 977 bản ghi phục hồi.')
    old=re.sub(r'Tập cuối có 6\.010.*?\n',f'Tập A có {num(subtype.get("confirmed_unit",0),0)} bản ghi xác định ở cấp căn, {num(subtype.get("extracted_unit",0),0)} bản ghi tách từ tin nhiều căn và {num(len(df)-subtype.get("confirmed_unit",0)-subtype.get("extracted_unit",0),0)} bản ghi từ biểu mẫu. Đây là đường tạo bản ghi, không phải mức xác minh nguồn.\n',old)
    old=old.replace(r'\input{tables/data_record_grain.tex}','')
    old=re.sub(r'\\begin\{figure\}\[H\].*?\\end\{figure\}',lambda m:fig('support_structure','Số bản ghi mỗi dự án và mỗi nhóm tài sản trong tập A, N=7.842. Nhóm trùng được dùng để chia dữ liệu, không tự xóa theo histogram.'),old,flags=re.S)
    old=old.replace('750 bản ghi thiếu phòng ngủ, 1.142 thiếu phòng tắm và 322 thiếu nhóm GEO đang dùng.',f'{num(nbed,0)} bản ghi thiếu phòng ngủ, {num(nbath,0)} thiếu phòng tắm và {num(ngeo,0)} thiếu khoảng cách tới trung tâm.')
    old=old.replace('7.972','7.842').replace('full-huấn luyện cuối','lần huấn luyện toàn tập cuối').replace('full-huấn luyện','huấn luyện toàn tập').replace('CSV kèm báo cáo','Hồ sơ điện tử')
    cluster_listings=df.groupby('property_cluster_id').source_listing_id.nunique()
    listing_sizes=df.groupby('source_listing_id').size()
    listing_areas=df.groupby('source_listing_id').area_m2.nunique()
    old=re.sub(r'Tập cuối có 7\.800 mã tin và 7\.723 nhóm tài sản; 58 nhóm có nhiều mã tin\.',f'Tập A V2 có {num(df.source_listing_id.nunique(),0)} mã tin và {num(df.property_cluster_id.nunique(),0)} nhóm tài sản; {num(int((cluster_listings>1).sum()),0)} nhóm có nhiều mã tin.',old)
    old=old.replace('Có 49 tin chứa nhiều bản ghi; 47 tin có nhiều giá trị diện tích.',f'Có {num(int((listing_sizes>1).sum()),0)} tin chứa nhiều bản ghi; {num(int((listing_areas>1).sum()),0)} tin có nhiều giá trị diện tích.')
    old=old.replace('Diện tích thông thủy và tim tường không được tự quy đổi nếu thiếu bằng chứng về cách đo.','Diện tích thông thủy là phần sử dụng bên trong căn; tim tường tính theo cách đo bao gồm phần tường quy định. Hai diện tích không tương đương. Không tự quy đổi khi thiếu bằng chứng nguồn. Giá trị diện tích đang dùng được giữ theo nguồn sau kiểm tra hợp lệ; nhiều bản ghi chưa xác định đáng tin cậy cách đo. Trường cách đo diện tích trong bộ đầu vào hiện vẫn ở trạng thái UNKNOWN. Sự không đồng nhất này có thể ảnh hưởng đơn giá và việc ghép căn tương đồng.')
    chapters['ch02_data']=old
    chapters['ch03_eda']=rf'''\chapter{{Khám phá dữ liệu}}\label{{ch:eda}}
\section{{Giá, diện tích và phần đuôi}}
Các thống kê dưới đây dùng tập A V2, N=7.842, trước điền thiếu. Giá trung vị {num(st['price_B']['P50'])} tỷ đồng; P95 {num(st['price_B']['P95'])} tỷ. Diện tích trung vị {num(st['area_m2']['P50'],0)} m²; đơn giá trung vị {num(st['ppsqm_M']['P50'])} triệu đồng/m². Giá trị cực đoan được giữ trong thống kê nếu còn đủ điều kiện nguồn và phạm vi.
{coretable}
{fig('distributions','Bốn góc nhìn của phân bố tập A. Trục log giữ toàn bộ giá trị dương, không xóa bản ghi để vẽ hình.')}
Giá và diện tích có phần đuôi dài. Log giá là nhãn của mô hình đã chốt; EDA V2 không chọn lại phép biến đổi. P99 và giá trị lớn nhất được lưu trong bảng phân vị điện tử, không dùng làm ngưỡng loại.

\section{{Số phòng và quy mô căn}}
Trong 7.842 bản ghi, {num(nbed,0)} thiếu phòng ngủ và {num(nbath,0)} thiếu phòng tắm. Hộp chỉ dùng nhóm có ít nhất 30 bản ghi; N được ghi theo từng nhóm. Giá tổng và đơn giá được xem riêng, vì căn nhiều phòng có thể đắt hơn chỉ do diện tích lớn hơn.
{fig('rooms','Diện tích, giá và đơn giá theo số phòng. Râu 1,5 IQR; ẩn điểm ngoài râu để đọc hộp, không loại điểm khỏi dữ liệu.',height='.52')}
{fig('area_relationships','Quan hệ diện tích với giá tổng và đơn giá. Màu đậm là nhiều quan sát; cả hai trục dùng log.')}
Diện tích và giá tổng có Spearman {num(df.area_m2.corr(df.target_vnd,method='spearman'),3)}; diện tích và đơn giá có Spearman {num(df.area_m2.corr(df.price_per_sqm_vnd,method='spearman'),3)}. Chênh lệch giá giữa các căn cùng diện tích vẫn rộng; số phòng và diện tích chưa mô tả hết vị trí/phân khúc.

\section{{Mặt bằng giá theo khu vực và dự án}}
So sánh đơn giá tách ảnh hưởng quy mô khỏi tổng giá. Hình chỉ chọn các nhóm nhiều dữ liệu, không xếp hạng thị trường bằng các dự án một hoặc hai bản ghi.
{fig('location_boxes','Đơn giá theo tám thành phố có nhiều bản ghi, mỗi nhóm N≥30. Toàn bộ nhóm hợp lệ dùng để tính hộp; ẩn điểm ngoài râu; trục log.')}
{fig('project_boxes','Đơn giá ở tám dự án có nhiều bản ghi nhất, mỗi nhóm N≥30. Mã dự án chỉ là nhãn kiểm chứng, không phải thứ hạng chất lượng dự án.')}
Có {num(len(ps),0)} mã dự án có dữ liệu trong tập A; {num(int((ps==1).sum()),0)} dự án chỉ có một bản ghi; {num(int(ps.between(2,4).sum()),0)} dự án có 2--4 bản ghi. Số bản ghi này khác số nhóm tài sản độc lập. Bộ tham chiếu đếm nhóm tài sản và dùng dự phòng khi thông tin địa phương yếu.

\section{{Dữ liệu thiếu và vị trí}}
Trạng thái thiếu trước điền được tách khỏi 0 và UNKNOWN. POI bằng 0 nghĩa là không có điểm trong bán kính theo dữ liệu vị trí đã nối, không đồng nghĩa thiếu vị trí. Bảy thuộc tính tin bị khóa UNKNOWN theo bộ đầu vào; chưa thể dùng tỷ lệ này để kết luận nguồn hoàn toàn không ghi thuộc tính.
{fig('missingness','Bên trái: thiếu ở các đầu vào đang sử dụng; bảy thuộc tính chưa khai thác ổn định không đưa vào biểu đồ. Bên phải: tỷ lệ cùng thiếu trên tổng 7.842 dòng; PN/PT là phòng ngủ/phòng tắm.')}
Khoảng cách trung tâm, sân bay, mật độ tiện ích và mật độ đường được chọn để xem quan hệ vị trí. Đường trung vị theo tám nhóm phân vị chỉ mô tả dữ liệu, không phải tác động riêng của từng biến.
{fig('geo_relationships','Bốn biến GEO đại diện và đơn giá. Điểm mờ là từng bản ghi; đường đỏ là trung vị theo nhóm phân vị; không tạo ngưỡng mới.',height='.54')}

\section{{Giá tham chiếu và hỗ trợ căn tương đồng}}
Giá neo của từng dòng dưới đây chỉ dùng giá của các phần huấn luyện khác. APE của giá neo không phải APE của mô hình cuối. Cần xem số nhóm hỗ trợ và phạm vi cùng với giá, vì nhiều căn trong quận chưa bảo đảm cùng phân khúc.
{fig('reference','Tham chiếu ngoài fold so với đơn giá nguồn; sai số giá neo theo phạm vi dự phòng. N được ghi cho mỗi nhóm.')}
{fig('comparable','Mức hỗ trợ của bộ chọn tối đa năm căn: số chọn, số hiệu dụng, mức giống nhau và tỷ trọng cùng dự án. Đây là đầu vào bộ 52; mô hình chính dùng bộ 34.',height='.50')}
\section{{Các phát hiện chính}}
\begin{{itemize}}[itemsep=3pt]
\item Giá có phần đuôi dài; báo cáo cả sai số phần trăm và sai số tuyệt đối, không chỉ MAPE.
\item Căn cùng diện tích có nhiều mức giá; cần vị trí, dự án và giá tham chiếu bên cạnh cấu trúc căn.
\item {num(int((ps<5).sum()),0)} dự án có dưới năm bản ghi; số hỗ trợ và phạm vi dự phòng cần đi cùng giá neo.
\item {num(nbed,0)} dòng thiếu phòng ngủ; mô hình cần điền theo phần huấn luyện và giữ cột báo thiếu.
\item Tin nhiều căn và tin lặp tạo nhiều bản ghi liên quan; chia nhóm nhận diện tài sản để đánh giá.
\item Chọn đủ năm căn không đồng nghĩa năm căn đều cùng dự án hoặc rất giống căn cần dự báo.
\end{{itemize}}
'''
    chapters['ch04_quality']=rf'''\chapter{{Làm sạch và kiểm soát chất lượng dữ liệu}}\label{{ch:quality}}
\section{{Từ tín hiệu bất thường đến quy tắc dữ liệu}}
Rà soát ban đầu tìm các chuỗi giá, đơn vị và cặp giá--diện tích chưa rõ. Giá trên mét vuông cực đoan chỉ là tín hiệu đối chiếu. Ngưỡng robust theo thành phố giúp tránh dùng cùng một mức đơn giá cho mọi thị trường; không coi râu boxplot là điều kiện loại.

Rà nguồn exact 113 bản ghi tách từ tin nhiều căn xác nhận bốn giá sai và mười trường hợp chưa đủ bằng chứng/ngoài phạm vi. Bốn giá đã sửa theo nguồn từ trước vòng mô hình V1; V2 giữ nguyên các sửa này. Phát hiện cần giữ: một số bản ghi phục hồi có giá trích không khớp nguồn mà điều kiện nhận dữ liệu trước đó chưa phát hiện.

Phân tích sau mô hình giúp tìm các cơ chế cần kiểm tra. Quyết định V2 được chuyển thành quy tắc chung, độc lập mô hình, đóng băng rồi quét toàn bộ 11.495 bản ghi. Không có điều kiện loại theo ID, APE hay residual.
\section{{Hai cơ chế có bằng chứng rõ}}
Thứ nhất, số tiền được chọn có thể là khoản thanh toán trước thay vì tổng giá. Ba bản ghi của cùng một tin ghi 45 m²/630 triệu, 65 m²/825 triệu và 87 m²/1,2 tỷ; nguồn mô tả khoản thanh toán. Không lấy từ khóa ngân hàng ở đâu đó trong tin để loại mọi căn, cũng không chia khoản thanh toán cho một tỷ lệ để đoán tổng giá.

Thứ hai, danh mục nguồn xác định tin thuộc đất, nhà riêng, biệt thự hoặc sản phẩm khác ngoài căn hộ. Nội dung có thể nhắc chung cư ở bên cạnh hay ghi số phòng, nhưng không đủ để đổi loại sản phẩm. Trong phạm vi mô hình, 34 dòng bị loại theo bằng chứng danh mục nguồn; đây là sai phạm vi, chưa chắc số giá của chúng sai.
\section{{Loại cứng, rà soát riêng và giữ}}
\textbf{{Loại cứng}} dùng khi bằng chứng rõ về phạm vi, số không hợp lệ hoặc vai trò khoản tiền được chọn. \textbf{{Rà soát riêng}} dùng khi chưa đủ căn cứ nhận vào mô hình; không gán toàn bộ nhóm này là dữ liệu sai. \textbf{{Giữ}} gồm bản ghi có bằng chứng nguồn khớp và bản ghi không có cảnh báo cần hành động theo policy hiện tại. Không có cảnh báo chưa phải xác minh ngữ nghĩa từng căn.
{clean}
{fig('cleaning','Phạm vi 10.216 bản ghi: loại cứng 37, rà soát riêng 131, giữ 10.048. DEV_B và replay là hai nhánh không trùng; tập A là tập con DEV_B.')}
Tập A giảm 130 dòng, còn 7.842. Nhánh phục hồi giảm 25 dòng, giữ 977; tập B có 8.819. Test lịch sử giảm 13 dòng, còn 1.229. Bản ghi bị tách vẫn được lưu cùng lý do và nguồn, không bị xóa.

\section{{Quy tắc bảo toàn dữ liệu}}
Không tự sửa giá cực đoan, nhân/chia 1.000 hay đổi diện tích từ suy đoán. Sửa giá cần bằng chứng nguồn xác định duy nhất đúng căn. Diện tích tim tường/thông thủy chưa rõ được giữ theo nguồn, không tự chuyển đổi. Số phòng hoặc GEO thiếu không được thay vào dữ liệu nguồn; điền thiếu chỉ xảy ra trong bộ xử lý của phần huấn luyện.

V2 không có thêm hiệu chỉnh target. Bốn giá trước đây còn ở tập B: 2,00→2,85; 14,00→14,80; 3,00→3,20; 5,00→5,80 tỷ. Mã căn, mã tin, nhóm tài sản và fold của các dòng giữ lại không đổi. 131 trường hợp tách riêng có thể được kiểm tra trong một phiên dữ liệu khác, không được âm thầm quay lại tập V2.
'''
    old=(backup/'chapters/ch05_features.tex').read_text(encoding='utf8')
    old=old.replace('Từ dữ liệu đã xử lý đến đầu vào mô hình','Xây dựng đặc trưng và đầu vào mô hình')
    old=old.replace('CSV kèm báo cáo','Hồ sơ điện tử kèm báo cáo').replace('bằng chứng code','bằng chứng triển khai').replace('theo code','theo quy trình đã kiểm tra').replace('full-huấn luyện','huấn luyện toàn tập')
    old=re.sub(r'Ở năm fold phát triển cuối,.*?\n',r'Ở năm phần huấn luyện V2, bộ 34 tạo '+', '.join(str(v) for v in pd.read_csv(RUN/'closeout_v2/tables/encoded_matrix_widths.csv').query("population=='DEV_A' and logical_feature_width==34").encoded_width)+r' cột sau mã hóa. Đây là cột tiền xử lý, không phải số đặc trưng logic. Danh sách loại chỉ học từ phần huấn luyện, nên số cột có thể khác giữa các phần.'+'\n',old)
    old=old.replace('7.972','7.842')
    old=re.sub(r'\\begin\{figure\}\[H\].*?\\end\{figure\}','',old,flags=re.S)
    old+=r'''
\section{Diện tích, giá neo và các biến chưa sử dụng được}
Log diện tích và giá neo tổng đều dùng diện tích hiện có. Trường cách đo diện tích vẫn UNKNOWN; chưa thể điều chỉnh riêng thông thủy so với tim tường. Mô hình cũng chưa khai thác đáng tin cậy tầng, nội thất, pháp lý, hướng căn, hướng ban công và tòa nhà. Giữ tên các trường trong bộ logic không có nghĩa chúng đang mang thông tin.

Bộ 34 gồm cấu trúc căn, vị trí, giá neo và biến phân loại. Bộ 52 thêm ba tín hiệu giá tương đồng, sáu biến hồ sơ/chênh lệch diện tích--phòng, hai độ phân tán, bốn biến tương đồng/hỗ trợ và ba biến thành phần/phạm vi. Bảng đủ 34 và 18 đặc trưng nằm trong phụ lục và hồ sơ điện tử.
'''
    old+=fig('model_input_flow','Luồng tạo đầu vào theo phần huấn luyện. Khối màu nhạt dùng giá từ phần huấn luyện; không được nhìn giá của dòng đang dự báo.',height='.56')
    chapters['ch05_features']=old
    chapters['ch06_method']=r'''\chapter{Thiết kế đánh giá, mô hình và lựa chọn siêu tham số}\label{ch:method}
\section{Grouped 5-Fold Cross-Validation}
Mỗi nhóm liên kết bởi cùng tin hoặc cùng tài sản nằm trong một phần dữ liệu. Năm lượt huấn luyện trên bốn phần và dự báo phần còn lại tạo OOF; mỗi dòng được dự báo đúng một lần bởi mô hình chưa học dòng đó. Các dòng giữ từ V1 giữ nguyên phần đã gán.

Tập B mở rộng bản đồ tập A, không chia ngẫu nhiên lại các ID chung. Đủ 7.842 ID chung giữ cùng fold. Kiểm tra tin/nhóm tài sản giữa phần huấn luyện và phần dự báo không có giao nhau ở cả hai tập.
\section{Ngăn rò rỉ nhãn}
Giá của dòng cần dự báo được gỡ trước khi tạo đầu vào. Giá tham chiếu và các căn tương đồng chỉ lấy từ phần huấn luyện. Với các dòng huấn luyện, quy trình chia nhóm thêm bên trong để mỗi dòng không tự cung cấp giá cho đặc trưng của nó.

Điền trung vị, chuẩn hóa số và học danh sách loại đều diễn ra trên ma trận huấn luyện của mỗi lượt. Tập cần dự báo chỉ được biến đổi bằng bộ xử lý đã học. Khi replay, pool tham chiếu chỉ gồm tập phát triển đã chọn. GEO được bổ sung độc lập giá; không tính một bộ giá tham chiếu toàn cục rồi dùng chung cho năm phần.
\section{Bốn họ mô hình}
LightGBM, XGBoost và CatBoost dùng boosting cây; ExtraTrees tổng hợp các cây có bước chọn ngưỡng ngẫu nhiên \citep{lightgbm,xgboost,catboost,extratrees}. Cả bốn dùng cùng cách xử lý số và one-hot, kể cả CatBoost; không có nhánh mã hóa categorical gốc riêng cho CatBoost trong vòng này.

Nhãn huấn luyện là $\log(y)$, với $y$ là giá chào VND. Dự báo được đưa về VND bằng hàm mũ; không có hiệu chỉnh hậu nghiệm được chọn theo replay lịch sử.
\section{Tìm kiếm có giới hạn bằng grouped CV}
Thiết kế cố định là bốn họ × hai tập × hai bộ đặc trưng × ba cấu hình = 48 ứng viên; mỗi ứng viên năm lượt, tổng 240 fits. Đây là grid nhỏ đã chốt, không phải tìm kiếm exhaustive hoặc AutoML.

Mỗi họ thay độ phức tạp cây, số cây/vòng và mức điều chuẩn trong ba cấu hình. Bộ 34/52 và tập A/B cũng được so sánh bằng OOF; không chọn đặc trưng từ nhãn replay. Bảng dưới ghi chính xác các giá trị đã chạy; các tham số còn lại được giữ theo cấu hình đóng băng.
'''
    tuning=table('tuning',['Mô hình','Ba cấu hình đã chạy','Nhóm tham số thay đổi'],[
        ['LightGBM','31 lá/500 vòng/0,05/leaf 10; 15/180/0,05/15; 31/240/0,035/25','Số lá, vòng, learning rate, min leaf; L2: 1, 1, 2'],
        ['XGBoost','depth 3/180/0,05/weight 1; 4/260/0,04/5; 5/320/0,035/2','Độ sâu, vòng, learning rate, min child weight'],
        ['CatBoost','depth 4/180/0,05/L2 3; 5/260/0,04/5; 6/320/0,035/10','Độ sâu, vòng, learning rate, L2'],
        ['ExtraTrees','240 cây/leaf 2/100%; 320/3/80%; 400/4/100%','Số cây, min leaf, tỷ lệ cột xét mỗi split']
    ],'Ba cấu hình mỗi họ trong grid V2. Không suy ra giá trị từ tên cấu hình.','tab:v2-tuning',[.15,.48,.29])
    chapters['ch06_method']+=tuning+r'''
\section{Tiêu chí chọn và chốt trước replay}
Tiêu chí chính là MAPE OOF gộp trên toàn bộ các dòng truy vấn. Cấu hình thắng từng họ được chọn trong 12 ứng viên của họ; mô hình chính là cấu hình có MAPE thấp nhất trong toàn bộ 48. Quy tắc phá hòa lần lượt dùng P95, MdAPE, độ lớn bias, Within20 rồi độ đơn giản bộ dữ liệu/đặc trưng.

ExtraTrees tập A/34 đứng đầu trước replay. Bốn cấu hình được huấn luyện toàn bộ tập đã chọn, lưu mô hình và dự báo không dùng nhãn test rồi mới chấm replay V2. Test lịch sử đã tiếp xúc trong review pipeline; trình tự này bảo vệ lựa chọn V2, không biến nó thành một holdout độc lập mới.

\section{Chỉ số báo cáo}
MAPE là trung bình $|\hat y-y|/y$; MdAPE là trung vị. P90/P95 là phân vị APE. MAE/RMSE dùng VND; RMSE nhạy với căn giá rất cao. Bias là trung bình $(\hat y-y)/y$ nhân 100, báo theo điểm phần trăm; Within20 là tỷ lệ APE không quá 20\%. R² dùng giá VND, không dùng thang log.
'''
    chapters['ch07_results']=rf'''\chapter{{Kết quả và lựa chọn mô hình}}\label{{ch:results}}
\section{{Kết quả OOF và cấu hình được chọn}}
Bốn cấu hình thắng theo họ đều chọn tập A và bộ 34. ExtraTrees có MAPE OOF thấp nhất, 9,8275\%, nên là mô hình chính. Cấu hình dùng 320 cây, tối thiểu ba dòng mỗi lá và 80\% cột tại mỗi bước chia. Không chọn lại theo replay.
{mt}
ExtraTrees đạt MdAPE 5,8507\%; 88,0005\% dự báo trong sai số 20\%. RMSE 3,286 tỷ cao hơn MAE 636,615 triệu do các căn giá cao. LightGBM có RMSE OOF thấp hơn, 2,983 tỷ; vì vậy ExtraTrees không tốt nhất ở mọi chỉ số. Protocol dùng MAPE làm tiêu chí chính.
\section{{Tập phát triển và khối tương đồng}}
Thêm 18 biến có giá trị tăng thêm khác nhau theo họ và tập. Trên tập A, cấu hình 34 tốt hơn 52 khi lấy cấu hình tốt nhất từng hợp đồng ở cả bốn họ. Trên tập B, 52 tốt hơn ở XGBoost/CatBoost; 34 tốt hơn ở LightGBM/ExtraTrees. Không kết luận các biến tương đồng luôn có hại.

Trung bình 12 cặp cùng mô hình/tham số trên tập A, ΔMAPE(52−34) = {num(effects.query("population=='DEV_A'").delta_52_minus_34_pp.mean(),6)} điểm phần trăm. Trên tập B, cùng thống kê = {num(effects.query("population=='DEV_B'").delta_52_minus_34_pp.mean(),6)} điểm. Đây là effect của V2, không dùng số ở vòng V1.

Khi đánh giá toàn bộ tập B, mỗi họ có MAPE cao hơn tập A ở cấu hình thắng. Khi dùng mô hình huấn luyện từ B nhưng chỉ chấm 7.842 ID chung, trung bình 24 cặp ΔMAPE = {num(paired.delta_pp.mean(),6)} điểm phần trăm. Phân bố tập đánh giá và thay đổi thông tin huấn luyện là hai phép so sánh khác nhau; không suy ra dữ liệu phục hồi sai hoặc một hiệu ứng nhân quả.
\section{{Cleaning V2: so sánh toàn tập và cùng ID}}
{comparison}
Chênh toàn tập 10,2106\%→9,8275\% gồm thay đổi thành phần. Trên 7.842 ID giữ lại, nhãn không đổi; dự báo V1 đạt 9,8396\%, V2 9,8275\%, chênh −0,0121 điểm. MAE tăng 628,36→636,62 triệu, RMSE tăng 3,077→3,286 tỷ; R² giảm 0,8125→0,7861.

130 dòng rời tập A có MAPE V1 32,5891\%, nhưng chúng được tách bằng policy nguồn đã chốt, không vì số sai này. So sánh sau đó chỉ giúp mô tả thành phần tập đánh giá. Không trình bày Cleaning V2 như cải thiện đồng đều mọi chỉ số.
\section{{Replay trên test lịch sử đã tiếp xúc}}
{tt}
ExtraTrees đạt MAPE 9,8751\% và Within20 90,9683\%. Trên cùng 1.229 ID này, dự báo V1 có MAPE 9,7070\%. Không dùng so sánh replay để quay lại chọn V1 hoặc đổi họ mô hình; tập lịch sử đã tham gia rà soát pipeline.

\section{{Kết quả âm tính và giới hạn suy luận}}
Vòng không dùng giá tham chiếu trước đây kém hơn phương án tham chiếu. Ứng viên giá tương đồng premium ban đầu không vượt control cùng thời điểm. Trên tập 7.023, 18 biến cho 10,924\% so với T00 10,874\%, chênh +0,049685 điểm; bootstrap theo nhóm chứa 0. Những kết quả này thuộc các mốc lịch sử, không phải comparator trực tiếp của V2.

Ở V1 mở rộng, nhóm phục hồi vẫn có khoảng cách sai số sau bốn sửa giá và mười tách riêng. Điều đó chưa chứng minh toàn nhóm không hợp lệ. V2 dùng policy dữ liệu, giữ 977 dòng trong nhánh B và so sánh A/B bằng grouped CV. Kết quả cuối vẫn chọn A/34 cho cả bốn họ.
'''
    src=pd.read_csv(OUT/'source_examples_reverified.csv'); srctab=table('source_cases',['Trường hợp','Giá nguồn','Dự báo V2','APE','Kết luận nguồn'],[[r.observation_id.split(':')[0],num(r.target_vnd/1e9,3),num(r.prediction_vnd/1e9,3),num(r.APE_percent,1),('31 m²/240 triệu khớp thân tin' if r.observation_id.startswith('46014954') else 'Penthouse 376,43 m²/250 tỷ khớp nguồn')] for r in src.itertuples()],'Hai ví dụ cực đoan còn trong V2, kiểm tra lại hash/cặp giá/đoạn nguồn. Giá: tỷ; APE: %.','tab:v2-source',[.14,.14,.14,.09,.40])
    tail=load(OUT/'OOF_tail.json');tailtest=load(OUT/'HISTORICAL_REPLAY_tail.json')
    chapters['ch08_error']=rf'''\chapter{{Phân tích sai số và trường hợp bất thường}}\label{{ch:error}}
\section{{Sai số điển hình và phần đuôi}}
MAPE không mô tả hết các trường hợp sai nhiều tiền. Trong OOF, {tail['APE_over_50']} dòng có APE trên 50\%, {tail['APE_over_100']} trên 100\%. Nhóm từ P95 trở lên có {tail['P95_rows']} dòng, đóng góp {num(tail['P95_share_sum_APE']*100,1)}\% tổng APE. Năm sai số tuyệt đối lớn nhất đóng góp {num(tail['top5_SSE_share']*100,1)}\% tổng bình phương sai số.
{fig('error_tails','Phân bố tích lũy APE và sai số tuyệt đối từ predictions đóng băng. OOF N=7.842; replay lịch sử N=1.229; trục giãn để giữ phần đuôi.')}
Replay có {tailtest['APE_over_50']} dòng APE trên 50\%, {tailtest['APE_over_100']} trên 100\%. Các phân tích replay chỉ mô tả kết quả đã chốt, không tạo ngưỡng loại hay vòng tuning mới.
\section{{Phân khúc giá, diện tích và tham chiếu}}
{fig('error_groups','MAPE OOF theo khoảng giá và phạm vi giá neo; số dòng ghi trên từng cột. Nhóm ít dữ liệu không dùng để kết luận chắc chắn.')}
Giá thấp dễ có APE cao vì mẫu số nhỏ; căn giá rất cao có thể chi phối RMSE dù APE vừa phải. Bảng điện tử còn phân tích theo diện tích, thành phố và trạng thái thiếu số phòng. So sánh nhóm là mô tả, không tách được riêng tác động vị trí, giá, dự án và đặc điểm căn.

Tham chiếu cùng dự án và phạm vi quận/thành phố có độ hỗ trợ khác nhau. Số nhóm tham chiếu lớn không bảo đảm đúng phân khúc, nhất là nhà tập thể giá thấp hoặc penthouse giá cao. Thông tin căn chọn ở bộ 52 chỉ bổ sung bối cảnh cho review; ExtraTrees cuối không dùng 18 biến này.
\section{{Đối chiếu nguồn cho ví dụ cụ thể}}
\textbf{{Sai số dự báo lớn không đủ để kết luận bản ghi nguồn sai.}} Hai ví dụ dưới được giữ sau V2 và tái kiểm tra nguồn phục vụ báo cáo; không tạo thêm thay đổi dữ liệu.
{srctab}
Căn 31 m² có giá bán 240 triệu, thân tin ghi cầu thang bộ; 2 triệu/tháng là giá thuê riêng, không phải nhãn giá bán. Giá nguồn cực thấp vẫn có bằng chứng. Penthouse 376,43 m²/250 tỷ cũng có cặp nguồn khớp; sai số tuyệt đối lớn không cho phép sửa giá bằng dự báo.

Các ví dụ này cho thấy giới hạn của thông tin đầu vào và phân khúc tham chiếu, nhưng chưa chứng minh nguyên nhân riêng cho từng phần sai số. Những ca khác chỉ có diagnostic từ dữ liệu cấu trúc được ghi là ứng viên cần review; không gán các nhãn heuristic thành nguyên nhân đã xác nhận.
\section{{Thông tin thiếu và trường hợp chưa đủ bằng chứng}}
Mô hình chưa đọc đáng tin cậy tầng, chất lượng nội thất, pháp lý, hướng, tòa và cách đo diện tích. Chênh lệch trong cùng dự án có thể còn do các thuộc tính này. So sánh có/không thiếu phòng không chứng minh thiếu là nguyên nhân sai; nguồn và phân khúc có thể khác nhau đồng thời.

Không rà lại toàn bộ ca lỗi lớn của V2. Trường hợp nguồn chưa xác minh được vẫn ghi chưa rõ; review sau huấn luyện không âm thầm tạo vòng cleaning mới. Nếu một cơ chế mới có bằng chứng, cần đưa vào backlog phiên dữ liệu sau bằng quy tắc tổng quát và quyết định nguồn độc lập.
'''
    chapters['ch09_shap']=rf'''\chapter{{Giải thích mô hình bằng SHAP}}\label{{ch:shap}}
\section{{Mô hình, mẫu giải thích và thang giá}}
SHAP dùng ExtraTrees V2 tập A/34 đã chọn. Mỗi dòng mẫu được giải thích bằng mô hình của fold không học dòng đó. Mẫu ngẫu nhiên có seed cố định gồm 200 dòng mỗi fold, tổng 1.000/7.842 dòng, tương đương 12,75\%. Không tính SHAP trên test trong lượt V2 này.

Replay tái dựng predictions khớp đủ 7.842 dòng theo receipt; phép SHAP/additivity kiểm tra trên 1.000 dòng, không phải toàn tập. Sai lệch tối đa trước nén khoảng $1,02\times10^{{-7}}$; khi đọc tệp float32 khoảng $1,87\times10^{{-6}}$ trên thang log.
\begin{{equation}}
\log(\widehat{{y}}_i)=b_i+\sum_j\phi_{{ij}}.
\end{{equation}}
$b_i$ là giá trị nền của mô hình fold; $\phi_{{ij}}$ là đóng góp SHAP trên log giá. Không trình bày chúng như số tiền VND trực tiếp. Với tổng một nhóm biến, $\exp(\sum\phi)$ là hệ số nhân trong phép phân rã dự báo, không phải tác động nhân quả.
\section{{Vai trò giá neo, cấu trúc và vị trí}}
{fig('shap_global','Mean absolute SHAP sau gộp cột mã hóa về biến logic, mẫu OOF N=1.000. Tỷ trọng nhóm là tổng mean absolute logical SHAP, không phải tỷ lệ phương sai được giải thích.')}
Giá neo/tham chiếu chiếm 70,30\% tổng mean absolute logical SHAP; cấu trúc căn 17,00\%; GEO/vị trí 12,04\%; phân loại khác 0,66\%. Biến giá neo tổng gồm log diện tích cộng log đơn giá tham chiếu nằm trong nhóm giá neo, không xếp vào nhóm “khác”.

Mô hình hành xử chủ yếu như giá neo kèm điều chỉnh cấu trúc và vị trí. Các biến liên quan cùng chia attribution; không cộng tỷ trọng để suy ra đóng góp nhân quả của giá tham chiếu hay diện tích. Cột tin bị khóa UNKNOWN có SHAP bằng 0 trong mẫu.
{fig('shap_beeswarm','Chiều và độ phân tán SHAP của tám biến mạnh nhất trong mẫu. Màu chỉ giá trị biến; với biến phân loại, màu không có nghĩa thứ tự.')}
{fig('shap_dependence','Ba biến số được chọn từ ranking global của mẫu; panel cuối là tổng signed SHAP khối giá neo. Đây là quan hệ attribution với đầu vào, không phải hiệu ứng nhân quả.',height='.50')}
\section{{Ví dụ cục bộ}}
{fig('shap_local','Bốn ví dụ chọn từ mẫu bằng tiêu chí đã lưu: APE thấp, điển hình, APE lớn nhất và sai số tiền lớn nhất. Màu đỏ nâng log giá, xanh hạ log giá; không chọn lại để minh họa đẹp.',height='.53')}
Giá nguồn, dự báo, APE và giá trị nền của từng ví dụ nằm ở phụ lục. Hình cộng các đóng góp còn lại vào một thanh, không bỏ chúng khỏi đẳng thức. Ví dụ sai số lớn chỉ phản ánh hành vi mô hình trong mẫu, không đại diện chắc chắn cho toàn bộ phần đuôi.

SHAP giải thích dự báo đã có. Không dùng attribution để mở lại lựa chọn đặc trưng, thay mô hình hoặc gán một biến là nguyên nhân thị trường. Mẫu 1.000 dòng đủ cho tóm tắt hành vi chung và ví dụ; chưa có kiểm tra độ ổn định ranking bằng các mẫu khác.
'''
    chapters['ch10_application']=r'''\chapter{Khả năng ứng dụng, phạm vi tin cậy và hướng phát triển}\label{ch:application}
\section{Đầu ra hỗ trợ quyết định}
Một kết quả AVM nên đi kèm ngữ cảnh: giá chào ước lượng, đơn giá ước lượng, giá neo, phạm vi tham chiếu và số nhóm hỗ trợ. Nếu có giá đang chào, có thể báo chênh với ước lượng. Nếu không có giá đang chào, vẫn dự báo từ các thuộc tính căn mà không cần tự tạo nhãn.

Các cảnh báo cần hiển thị riêng gồm: thiếu số phòng/vị trí, ít hỗ trợ cùng dự án, tham chiếu phải mở rộng sang quận/thành phố và sản phẩm vượt phạm vi căn hộ. Thông tin căn tương đồng có thể dùng để chuyên viên kiểm tra; mô hình chính không cần chạy khối 18 để dự báo.

Kết quả phù hợp cho sàng lọc và đối chiếu mặt bằng giá chào. Trường hợp cảnh báo hoặc sản phẩm hiếm cần xem nguồn và đặc điểm căn; không trả một con số với độ chính xác giả định không có trong đánh giá.
\section{Phạm vi tin cậy hiện tại}
Bằng chứng chính là grouped OOF của tập đã kiểm soát dữ liệu. Test lịch sử đã được tiếp xúc trong rà soát pipeline; chưa có fresh/temporal holdout. Địa lý và dự án có mức phủ không đều. Khi không có thông tin cùng dự án, giá neo rộng hơn có thể không phản ánh đúng phân khúc căn.

Các thuộc tính tầng, nội thất, pháp lý, hướng căn, hướng ban công, tòa và cách đo diện tích chưa dùng được đáng tin cậy. Bảy trường này vẫn UNKNOWN trong bộ đầu vào. Diện tích thông thủy và tim tường chưa được phân biệt nhất quán; không có chuyển đổi tự động. Điều này ảnh hưởng đơn giá, giá neo tổng và so khớp diện tích.

Chưa có khoảng dự báo được hiệu chỉnh, chưa kiểm tra drift vận hành, chưa đo chất lượng trên nguồn mới hoặc thời điểm mới. Mẫu SHAP chỉ mô tả attribution của mô hình; không thay đánh giá độ tin cậy cho từng ca mới.
\section{Trước khi vận hành thực tế}
Cần thu thập dữ liệu theo thời gian sau phiên này và giữ một holdout mới không tham gia rà soát/tuning. Cùng lúc, cải thiện trích xuất thuộc tính cấp căn, xác định cách đo diện tích khi có bằng chứng, theo dõi thay đổi mẫu ghi giá và nhóm sản phẩm nguồn.

Chính sách review nên dựa trên bằng chứng sản phẩm, thiếu đầu vào và mức hỗ trợ, không chỉ dựa trên giá dự báo. Cần hiệu chỉnh độ bất định theo nhóm đủ mẫu, thêm cổng sản phẩm ngoài phân bố, theo dõi tỷ lệ dự phòng giá neo và mức phủ dự án. Lịch huấn luyện lại gắn với phiên dữ liệu, kiểm tra nguồn, drift và lưu vết cấu hình.

Mô hình và bộ xử lý phải được triển khai cùng phiên thư viện đã đóng băng. Trong rà soát độc lập, máy mặc định có scikit-learn 1.8.0 trong khi artifact ghi 1.9.1; không dùng việc đọc object ở runtime khác để tuyên bố replay vận hành đã PASS. Môi trường chuẩn và kiểm tra replay riêng là điều kiện bàn giao thực thi.
'''
    chapters['ch11_limits']=r'''\chapter{Kết luận}\label{ch:conclusion}
Công việc dữ liệu bắt đầu từ tin nguồn, không từ một bảng giá sạch có sẵn. Tin nhiều căn được tách theo cặp giá--diện tích, giữ nhận diện và dấu nguồn. Kiểm tra độc lập phát hiện hai cơ chế rõ: khoản thanh toán được dùng như tổng giá và sản phẩm ngoài căn hộ được nhận vào do ngữ cảnh văn bản.

Cleaning V2 áp dụng quy tắc chung đã đóng băng: 37 dòng loại cứng, 131 dòng tách để review, giữ 10.048 dòng trong phạm vi kế thừa. Quarantine không phải kết luận nguồn sai. Tập A có 7.842 dòng, tập B 8.819 và replay lịch sử 1.229; bốn sửa giá trước đó được bảo toàn.

Grouped CV so sánh 48 cấu hình của bốn họ mô hình với hai bộ đầu vào. ExtraTrees tập A/34 đạt OOF MAPE 9,8275\%, MdAPE 5,8507\% và Within20 88,0005\%; được chọn trước replay. Replay lịch sử đạt MAPE 9,8751\%, chỉ là bằng chứng mô tả trên tập đã tiếp xúc.

So sánh cùng ID không cho thấy một bước cải thiện lớn do cleaning: ΔMAPE −0,0121 điểm, trong khi MAE/RMSE tăng. Giá neo chi phối attribution của mô hình; vị trí và cấu trúc căn vẫn tham gia điều chỉnh. Căn giá cực thấp/cao có nguồn xác nhận vẫn có thể được dự báo kém.

Bản hiện tại là mô hình hỗ trợ phân tích giá chào có kiểm soát nguồn và đánh giá theo nhóm. Bước tiếp theo trước vận hành là dữ liệu thời gian mới, thuộc tính cấp căn/cách đo diện tích đáng tin cậy, kiểm tra độ bất định và runtime triển khai; không phải tiếp tục chọn mô hình bằng kết quả lịch sử đã tiếp xúc.
'''
    history=table('historical_flow',['Mốc dữ liệu','N','Lý do chuyển tiếp'],[
        ['Nguồn',11495,'11.228 tin; gồm các phân vùng lịch sử'],
        ['Phát triển an toàn',9299,'Giới hạn phân vùng và điều kiện có thể xử lý'],
        ['Qua admission cũ',8075,'Nhận theo điều kiện dữ liệu đã chốt'],
        ['Sau review đơn giá',8035,'40 tín hiệu robust theo thành phố, quyết định dữ liệu lịch sử'],
        ['Sau exact-113',8025,'4 sửa giá, 10 tách riêng; sửa giá không làm giảm N'],
        ['Phạm vi đã kiểm chứng',7023,'1.002 dòng phục hồi lưu ở nhánh nghiên cứu'],
        ['Tập A V1',7972,'Thêm 949 dòng kiểm chứng cũ vào phát triển'],
        ['Tập A V2',7842,'33 loại cứng và 97 tách để rà soát']
    ],'Các mốc lịch sử có ý nghĩa dữ liệu. Không phải mỗi giảm N đều cải thiện mô hình.','tab:v2-history',[.27,.10,.53])
    chapters['ch04_quality']=chapters['ch04_quality'].replace(r'\section{Hai cơ chế có bằng chứng rõ}',history+'\n'+r'\section{Hai cơ chế có bằng chứng rõ}')
    # Detailed software-version issue belongs in reproducibility notes.
    chapters['ch10_application']=chapters['ch10_application'].replace('Trong rà soát độc lập, máy mặc định có scikit-learn 1.8.0 trong khi artifact ghi 1.9.1; không dùng việc đọc object ở runtime khác để tuyên bố replay vận hành đã PASS. ','')
    for k,v in chapters.items():text(R/'chapters'/(k+'.tex'),v)
    # Compact appendix: inventory is conceptual; exact formulas stay in CSV.
    base=table('base_features',['STT','Biến logic','Ý nghĩa / nhóm'],[[i+1,r.Feature,r['Tên tiếng Việt']+'; '+r['Nhóm']] for i,(_,r) in enumerate(inv.iterrows())],'34 biến logic; số cột mã hóa không phải số biến logic.','tab:v2-base',[.06,.42,.42])
    comp=pd.read_csv(R/'comparable_feature_inventory.csv')
    com=table('comparable_features',['STT','Biến logic','Ý nghĩa'],[[i+1,r.Feature,r['Tên tiếng Việt']] for i,r in enumerate(comp.itertuples(index=False,name=None))] if False else [[i+1,r.Feature,r['Tên tiếng Việt']] for i,(_,r) in enumerate(comp.iterrows())],'18 biến thêm từ các căn được bộ chọn lựa chọn.','tab:v2-comp',[.06,.52,.32])
    foldtab=table('folds',['Fold','Query N','Fit N','Listing trùng','Cluster trùng'],[[int(f),int((df.fold_id==f).sum()),len(df)-int((df.fold_id==f).sum()),0,0] for f in range(5)],'Kiểm tra nhóm outer fold của tập A V2.','tab:v2-folds')
    loc=table('local_cases',['Mã tin','Giá','Dự báo','APE','Nền log'],[[r['observation_id'].split(':')[0],num(r['actual_B'],3),num(r['predicted_B'],3),num(r['APE_percent'],2),num(r['base_log'],4)] for r in localrows],'Ví dụ SHAP của mẫu OOF; giá/dự báo: tỷ đồng, APE: %.','tab:v2-local')
    extra=table('extra_metrics',['Mô hình','OOF P90','OOF R²','Replay P90','Replay R²'],[[fam.replace('Regressor',''),num(fullmetrics[(fullmetrics.family==fam)&(fullmetrics.evaluation=='OOF')].iloc[0].p90_ape_fraction*100,3),num(fullmetrics[(fullmetrics.family==fam)&(fullmetrics.evaluation=='OOF')].iloc[0].r2,4),num(fullmetrics[(fullmetrics.family==fam)&(fullmetrics.evaluation=='HISTORICAL_REPLAY')].iloc[0].p90_ape_fraction*100,3),num(fullmetrics[(fullmetrics.family==fam)&(fullmetrics.evaluation=='HISTORICAL_REPLAY')].iloc[0].r2,4)] for fam in fullmetrics.family.unique()],'P90 và R² bổ sung cho các bảng kết quả chính; P90 là %.','tab:v2-extra')
    text(R/'appendices/technical_appendix.tex',r'\chapter{Bảng kiểm chứng bổ sung}\label{app:technical}'+'\n'+r'\section{Danh sách đặc trưng}'+base+com+r'\section{Kiểm tra và so sánh}'+foldtab+extra+r'\section{Ví dụ SHAP và hồ sơ điện tử}'+loc+r'''
Mẫu SHAP 1.000 dòng, 200/fold; replay predictions 7.842 dòng là kiểm tra riêng. Tệp nén dùng float32 nên sai lệch cộng khoảng 1,87e-6 log-price. Số liệu global dùng gộp signed theo biến logic trước tính mean absolute.

Hồ sơ điện tử giữ công thức 34/18, xử lý thiếu, lineage, phân vị, 48 kết quả OOF, thông số 12 cấu hình, 24 cặp so sánh và bằng chứng nguồn. Các hash/byte offsets và danh sách ID không in toàn bộ trong PDF. Không có causal claim từ A/B, V1/V2 hoặc SHAP.
''')
    main=(R/'main.tex').read_text(encoding='utf8')
    abstract=r'''Dự án ước lượng giá chào bán căn hộ từ tin rao Batdongsan. Dữ liệu nguồn gồm 11.495 bản ghi từ 11.228 tin riêng biệt. Một tin nhiều căn được tách thành các cặp giá--diện tích có dấu nguồn; giá tổng được phân biệt với đơn giá, khoản thanh toán và khoảng giá.

Rà soát nguồn trước đây sửa bốn giá và tách mười trường hợp. Cleaning V2 sau đó áp dụng quy tắc chung về vai trò khoản tiền, phạm vi sản phẩm và bằng chứng chưa đủ: 37 dòng loại cứng, 131 dòng review riêng trong 10.216 dòng kế thừa. Dữ liệu nguồn được giữ nguyên; quarantine chưa phải kết luận sai. Tập A có 7.842 dòng; tập B thêm 977 dòng phục hồi, tổng 8.819; replay lịch sử có 1.229 dòng.

Bốn họ mô hình được so sánh qua Grouped 5-Fold CV, hai tập và hai bộ 34/52 đặc trưng, tổng 48 cấu hình và 240 fits. Giá neo và căn tương đồng chỉ dùng nhãn phần huấn luyện; không để tin/nhóm tài sản giao nhau giữa huấn luyện và dự báo. ExtraTrees tập A/34 có OOF MAPE thấp nhất 9,8275\%, MdAPE 5,8507\% và Within20 88,0005\%; được chọn trước replay.

Replay trên tập lịch sử đã tiếp xúc cho MAPE 9,8751\% và Within20 90,9683\%. Đây là kết quả mô tả, không phải holdout độc lập mới. So sánh V1/V2 cùng 7.842 ID chỉ giảm MAPE 0,0121 điểm phần trăm; MAE và RMSE tăng. Không gán mức giảm toàn tập cho tác động trực tiếp của cleaning.

SHAP trên mẫu OOF 1.000 dòng cho thấy giá neo chi phối attribution, bên cạnh cấu trúc và vị trí. Mô hình phù hợp hỗ trợ chuyên viên đối chiếu giá chào; cần dữ liệu thời gian mới, thuộc tính cấp căn/cách đo diện tích tốt hơn và kiểm tra độ bất định trước vận hành.
'''
    begin=main.index('\nDự án',main.index(r'\chapter*{Tóm tắt}'));end=main.index(r'\tableofcontents',begin)
    main=main[:begin]+'\n'+abstract+'\n'+main[end:]
    # Keep compact front matter; full figure/table lists in electronic inventory.
    main=main.replace(r'\tableofcontents\listoffigures\listoftables',r'\tableofcontents')
    text(R/'main.tex',main)
    # Current docs must not claim V1 counts or old SHAP apply to V2.
    for name in ['base_feature_inventory.csv','comparable_feature_inventory.csv','preprocessing_contract.csv','preprocessing_missing_contract.csv','feature_lineage.csv','data_pipeline_inventory.csv']:
        pp=R/name;s=(backup/name).read_text(encoding='utf-8-sig');s=s.replace('7.972','7.842').replace('7972','7842').replace('1.242','1.229').replace('1242','1229');text(pp,s)
    contract=pd.read_csv(R/'preprocessing_missing_contract.csv')
    for ix,row in contract.iterrows():
        key=row['Variable/group']
        if key in df:
            ss=df['model_project_id'] if key=='project_id' else df[key]
            contract.loc[ix,'Missing rate']=ss.isna().mean()*100
            contract.loc[ix,'UNKNOWN rate']=ss.astype(str).eq('UNKNOWN').mean()*100
    contract.to_csv(R/'preprocessing_missing_contract.csv',index=False,encoding='utf-8-sig')
    pipeline=pd.read_csv(R/'data_pipeline_inventory.csv')
    pipeline.loc[pipeline.Stage=='Final scope','Row count']='7.972 (historical DEV_A V1)'
    pipeline.loc[pipeline.Stage=='Final scope','Output']='Historical DEV_A V1 before Cleaning V2'
    v2stage=dict(zip(pipeline.columns,['Cleaning V2','Inherited 10.216 + frozen generalized policy','Bản ghi giữ / loại / review','IDs, targets, area, reasons','37 hard + 131 review; no new target corrections; preserve folds','DEV_A / DEV_B / historical replay','7.842 / 8.819 / 1.229','materialize_data_cleaning_v2_cohort.py; data_v2_manifest.json; independent_verification.json','YES: exact IDs, values, hashes']))
    i=pipeline.index[pipeline.Stage=='Final scope'][0]+1
    pipeline=pd.concat([pipeline.iloc[:i],pd.DataFrame([v2stage]),pipeline.iloc[i:]],ignore_index=True)
    pipeline.to_csv(R/'data_pipeline_inventory.csv',index=False,encoding='utf-8-sig')
    # Full authoritative tables remain machine readable outside the PDF.
    for p in OUT.glob('*.csv'):shutil.copy2(p,D/p.name)
    for reg in REG:
        if reg['asset'].startswith('shap_'):
            source=RUN/'closeout_v2/shap_oof_logical_values.npz'
        elif reg['asset']=='cleaning':
            source=RUN/'data_v2_manifest.json'
        elif reg['asset']=='model_input_flow':source=ROOT/'scripts/run_final_4model_round.py'
        else:source=RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv'
        reg['source_artifact']=str(source.relative_to(ROOT));reg['source_hash']=sha(source)
        reg['source_artifacts']=json.dumps({str(source.relative_to(ROOT)):sha(source),**({str((RUN/'closeout_v2/tables/primary_test_error_analysis_all.csv').relative_to(ROOT)):sha(RUN/'closeout_v2/tables/primary_test_error_analysis_all.csv')} if reg['asset']=='error_tails' else {})})
        reg['figure_hash']=sha(F/(reg['asset']+'.png'));reg['data_hash']=sha(D/(reg['asset']+'.csv'))
    pd.DataFrame(REG).to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
    for tr in TABLE_REG:
        source=OUT/'four_family_authoritative_metrics.csv' if tr['table'] in ['oof_results','replay_results','extra_metrics'] else OUT/'independent_verification.json'
        tr['source_artifact']=str(source.relative_to(ROOT));tr['source_hash']=sha(source)
        tr['generated_data_hash']=sha(D/(tr['table']+'.csv'))
        if tr['table']=='replay_results':tr['population']='HISTORICAL_EXPOSED_REPLAY V2';tr['N']=1229
        elif tr['table']=='cleaning_counts':tr['population']='Inherited model scope';tr['N']=10216
        elif tr['table'] in ['base_features','comparable_features']:tr['population']='Logical contract';tr['N']=34 if tr['table']=='base_features' else 18
        elif tr['table']=='source_cases':tr['population']='Verified OOF case examples';tr['N']=2
        elif tr['table']=='local_cases':tr['population']='OOF SHAP sample cases';tr['N']=4
    pd.DataFrame(TABLE_REG).to_csv(D/'table_manifest.csv',index=False,encoding='utf-8-sig')
    text(R/'README.md',r'''# Báo cáo AVM V2 đã rà soát độc lập
Mở `main.tex` trên Overleaf, chọn XeLaTeX. Natbib và bibliography tường minh; không cần Biber. Bản này cũng có nhánh pdfLaTeX tiếng Việt.

Số liệu chính: DEV_A 7.842, DEV_B 8.819, replay lịch sử đã tiếp xúc 1.229. ExtraTrees DEV_A/34, OOF MAPE 9,8275%; replay 9,8751%. Không có model fit/tune/đổi dữ liệu trong lần dựng báo cáo.

Hình và dữ liệu hiện hành: `figures/reviewed_v2`, `data/reviewed_v2`, `tables/reviewed_v2`. Tệp lịch sử vẫn giữ trong repo nhưng không phải bằng chứng số liệu V2. Review kỹ thuật ở closeout V2; nguồn CSV phía sau mỗi hình và metrics đủ chín chỉ số giữ trong gói.

Chưa biên dịch/kiểm tra PDF trên máy: không có bộ LaTeX hoạt động và tải công cụ bị chặn mạng. Không coi kiểm tra tĩnh là PASS bố cục PDF. Cần biên dịch và đọc render trước khi gửi bản PDF cuối.
''')
    text(D/'evidence_manifest.json',json.dumps(dict(population='DEV_A V2',N=7842,inputs={str(p.relative_to(ROOT)):sha(p) for p in [RUN/'selected_final_configs_frozen_v1.json',RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv',RUN/'closeout_v2/shap_oof_logical_values.npz',OUT/'independent_verification.json',OUT/'supplemental_verification.json']},no_model_change=True),ensure_ascii=False,indent=2))
    print('REPORT_V2_SOURCE_REBUILT; figures='+str(len(REG)))

def current_col(df,ids,col):return df.set_index('observation_id').loc[ids,col]
if __name__=='__main__':main()
