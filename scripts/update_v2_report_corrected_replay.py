"""Update only replay-dependent report products from verified frozen results."""
from pathlib import Path
import json,sys,shutil,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from independent_v2_report_audit import ROOT,RUN,OUT,load,sha,metrics
from rebuild_v2_report import table,num,TABLE_REG
R=ROOT/'report';D=R/'data/reviewed_v2';F=R/'figures/reviewed_v2'
REPAIR=OUT/'replay_geo_repair_v1';DER=REPAIR/'report_dependents_corrected'

def write(p,s):p.write_text(s.strip()+'\n',encoding='utf8')
def main():
    assert load(REPAIR/'repair_verification.json')['status']=='PASS'
    assert load(DER/'best52_corrected_verification.json')['status']=='PASS'
    assert load(DER/'OOF_matrix_preservation.json')['status']=='PASS'
    fm=pd.read_csv(DER/'four_family_authoritative_metrics_GEO_corrected.csv');mm=pd.read_csv(DER/'corrected_replay_34_and_52_full_metrics.csv')
    cp=pd.read_csv(DER/'family_34_52_compact_comparison.csv');shared=pd.read_csv(REPAIR/'same_ID_1229_corrected_metrics.csv')
    primary=mm[(mm.family=='ExtraTreesRegressor')&(mm.logical_features==34)].iloc[0]
    v1=shared[(shared.family=='ExtraTreesRegressor')&(shared.version=='V1')].iloc[0]
    # Preserve drafts/old numbers; none of the frozen Luna evidence is overwritten.
    saved=REPAIR/'report_sources_before_replay_update';saved.mkdir(exist_ok=True)
    changed=['main.tex','chapters/ch05_features.tex','chapters/ch06_method.tex','chapters/ch07_results.tex','chapters/ch08_error.tex','chapters/ch11_limits.tex','appendices/technical_appendix.tex','README.md']
    for name in changed:
        p=saved/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():shutil.copy2(R/name,p)
    metricsfile=D/'four_family_authoritative_metrics_GEO_corrected.csv';shutil.copy2(DER/metricsfile.name,metricsfile)
    for file in ['corrected_replay_34_and_52_full_metrics.csv','family_34_52_compact_comparison.csv','primary_test_error_analysis_all_GEO_corrected.csv','primary_test_top_error_cases_GEO_corrected.csv','HISTORICAL_REPLAY_tail_corrected.json']:
        shutil.copy2(DER/file,D/file)
    shutil.copy2(REPAIR/'same_ID_1229_corrected_metrics.csv',D/'same_ID_1229_corrected_metrics.csv')
    summary=table('family_34_52_comparison',['Mô hình','OOF 34','OOF 52','Test 34','Test 52'],[[r.Family.replace('Regressor',''),num(r.OOF_34,4),num(r.OOF_52,4),num(r.corrected_replay_34,4),num(r.corrected_replay_52,4)] for r in cp.itertuples()],
        'Hai biểu diễn đặc trưng. OOF N=7.842; replay lịch sử đã sửa GEO N=1.229. MAPE (%). ExtraTrees-34 vẫn là mô hình chính theo OOF.','tab:v2-parallel')
    rr=mm[mm.logical_features==34]
    table('replay_results',['Mô hình','MAPE','MdAPE','MAE','RMSE','P95','Bias','Within20'],[[r.family.replace('Regressor',''),num(r.mape_fraction*100,3),num(r.mdape_fraction*100,3),num(r.mae_vnd/1e6,1),num(r.rmse_vnd/1e9,3),num(r.p95_ape_fraction*100,3),num(r.signed_percentage_bias,3),num(r.within_20_fraction*100,3)] for r in rr.itertuples()],
        'Replay lịch sử đã tiếp xúc sau sửa GEO; N=1.229; bộ 34. MAPE/MdAPE/P95/Within20: %; bias: điểm phần trăm; MAE: triệu; RMSE: tỷ đồng.','tab:v2-replay_results')
    # Full secondary metrics for both representations, machine readable + appendix.
    cv=pd.read_csv(OUT/'all_48_independent_metrics.csv');detail=[]
    for fam in cp.Family:
        for w in [34,52]:
            c=cv[(cv.population=='DEV_A')&(cv.family==fam)&(cv.logical_features==w)].sort_values('mape_fraction').iloc[0]
            z=mm[(mm.family==fam)&(mm.logical_features==w)].iloc[0]
            for ev,vals in [('OOF',c),('Tập test',z)]:
                detail.append(dict(family=fam,logical_features=w,evaluation=ev,**{k:vals[k] for k in ['n','mape_fraction','mdape_fraction','mae_vnd','rmse_vnd','p90_ape_fraction','p95_ape_fraction','signed_percentage_bias','within_20_fraction','r2']}))
    pd.DataFrame(detail).to_csv(D/'both_contracts_full_secondary_metrics.csv',index=False,encoding='utf-8-sig')
    rate=table('both_contracts_relative_metrics',['Mô hình / bộ','Đánh giá','MAPE','MdAPE','P90','P95','Within20'],[[r['family'].replace('Regressor','')+'/'+str(r['logical_features']),r['evaluation'],*[num(r[k]*100,3) for k in ['mape_fraction','mdape_fraction','p90_ape_fraction','p95_ape_fraction','within_20_fraction']]] for r in detail],
        'Metrics phần trăm của cả hai bộ; OOF N=7.842, tập test N=1.229.','tab:v2-both-relative')
    absolute=table('both_contracts_absolute_metrics',['Mô hình / bộ','Đánh giá','MAE','RMSE','Bias','R²'],[[r['family'].replace('Regressor','')+'/'+str(r['logical_features']),r['evaluation'],num(r['mae_vnd']/1e6,2),num(r['rmse_vnd']/1e9,3),num(r['signed_percentage_bias'],3),num(r['r2'],4)] for r in detail],
        'Metrics bổ sung: MAE triệu đồng, RMSE tỷ đồng, bias điểm phần trăm.','tab:v2-both-absolute')
    # Compact paired ExtraTrees diagnostics: no feature/model selection.
    oo34=pd.read_json(RUN/'cv_predictions_v1/DEV_A__34__ExtraTreesRegressor__extra_320_leaf3_80pct.jsonl',lines=True).set_index('observation_id')
    oo52=pd.read_json(RUN/'cv_predictions_v1/DEV_A__52__ExtraTreesRegressor__extra_320_leaf3_80pct.jsonl',lines=True).set_index('observation_id').loc[oo34.index]
    scored=pd.read_json(REPAIR/'corrected_scored_predictions.jsonl',lines=True)
    t34=scored[(scored.version=='V2')&(scored.model_family=='ExtraTreesRegressor')].set_index('observation_id')
    s52=pd.read_json(DER/'best52_corrected_scored_predictions.jsonl',lines=True)
    t52=s52[s52.family=='ExtraTreesRegressor'].set_index('observation_id').loc[t34.index]
    pairs=[];raw=[]
    fig,aa=plt.subplots(1,2,figsize=(8,3.5))
    for a,pop,b,x in zip(aa,['OOF','Tập test'],[oo34,t34],[oo52,t52]):
        assert b.index.equals(x.index) and np.array_equal(b.target_vnd,x.target_vnd)
        bape=abs(b.prediction_vnd/b.target_vnd-1)*100;xape=abs(x.prediction_vnd/x.target_vnd-1)*100;delta=xape-bape
        pairs.append(dict(population=pop,n=len(b),mean_delta_APE_52_minus_34_pp=float(delta.mean()),wins_52=int((delta<0).sum()),losses_52=int((delta>0).sum()),ties=int((delta==0).sum())))
        for values,lab in [(bape,'34'),(xape,'52')]:a.plot(np.sort(values),np.arange(1,len(values)+1)/len(values),label=lab)
        a.set_xscale('symlog',linthresh=1);a.set_xlabel('APE (%)');a.set_ylabel('Tỷ lệ tích lũy');a.set_title(pop+f'; N={len(b):,}');a.legend(title='Bộ đặc trưng')
        raw.extend(dict(population=pop,observation_id=i,APE34=float(v),APE52=float(w),delta_pp=float(dd)) for i,v,w,dd in zip(b.index,bape,xape,delta))
    fig.tight_layout();fig.savefig(F/'extratrees_34_52_parallel.png',dpi=170,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(raw).to_csv(D/'extratrees_34_52_parallel.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(pairs).to_csv(D/'extratrees_34_52_paired_summary.csv',index=False,encoding='utf-8-sig')
    # Only combined error-tail chart depends on replay. All OOF-only figures kept.
    oo=pd.read_csv(RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv');test=pd.read_csv(DER/'primary_test_error_analysis_all_GEO_corrected.csv')
    fig,aa=plt.subplots(1,2,figsize=(8,3.8))
    for dd,l in [(oo,'OOF'),(test,'Tập test')]:
        for a,col,mul,lab in zip(aa,['ape_fraction','absolute_error_vnd'],[100,1e-9],['APE (%)','Sai số tuyệt đối (tỷ đồng)']):
            values=np.sort(dd[col]*mul);a.plot(values,np.arange(1,len(values)+1)/len(values),label=l);a.set_xlabel(lab);a.set_xscale('symlog',linthresh=1);a.set_ylabel('Tỷ lệ tích lũy');a.legend()
    fig.tight_layout();fig.savefig(F/'error_tails.png',dpi=170,bbox_inches='tight');plt.close(fig)
    pd.concat([oo[['split','observation_id','ape_fraction','absolute_error_vnd']],test[['split','observation_id','ape_fraction','absolute_error_vnd']]]).to_csv(D/'error_tails.csv',index=False,encoding='utf-8-sig')
    tail=load(DER/'HISTORICAL_REPLAY_tail_corrected.json')
    rep=num(primary.mape_fraction*100,4);within=num(primary.within_20_fraction*100,4);oldrep='9,8751'
    for name in ['main.tex','chapters/ch11_limits.tex']:
        p=R/name;s=p.read_text(encoding='utf8').replace(oldrep,rep).replace('90,9683',within)
        s=s.replace('Replay lịch sử đạt MAPE','Replay lịch sử sau sửa GEO đạt MAPE').replace('Replay trên tập lịch sử đã tiếp xúc cho MAPE','Replay trên tập lịch sử đã tiếp xúc, sau sửa ánh xạ vị trí, cho MAPE')
        write(p,s)
    p=R/'chapters/ch06_method.tex';s=p.read_text(encoding='utf8')
    s+=r'''
\section{Sửa lỗi đầu vào replay lịch sử}
Rà soát độc lập phát hiện gói vị trí của test không được chuyển đúng sang 15 cột GEO, khiến chúng thành thiếu trước dự báo. Nhánh này đã sửa và kiểm tra từng giá trị của 1.229 dòng: 1.203 dòng có GEO, 26 dòng thiếu thật vẫn thiếu. Các biến còn lại, thứ tự dòng và bộ 34/52 giữ nguyên.

V1 cũng bị cùng lỗi. Replay sửa dùng các mô hình đã lưu, không huấn luyện lại hoặc đổi cấu hình. Dự báo sửa được đóng băng trước khi tính lại metrics lịch sử. Các số replay trước sửa được giữ để truy nguyên nhưng không dùng trong bảng kết quả hiện hành. Đây là sửa luồng đầu vào, không phải vòng chọn mô hình theo test.
'''
    write(p,s)
    p=R/'chapters/ch07_results.tex';s=p.read_text(encoding='utf8')
    start=s.index(r'\section{Tập phát triển và khối tương đồng}')
    s=s[:start]+r'\section{Hai biểu diễn 34 và 52 đặc trưng}'+'\n'+summary+'\n'+s[start+len(r'\section{Tập phát triển và khối tương đồng}'):]
    s=s.replace('Thêm 18 biến có giá trị tăng thêm khác nhau theo họ và tập.','Cả hai bộ được đánh giá như hai biểu diễn đầu vào. Thêm 18 biến có giá trị tăng thêm khác nhau theo họ và tập. ExtraTrees là mô hình đại diện để phân tích sâu cả hai bộ; protocol chính vẫn dùng cấu hình ExtraTrees-34 đã chọn bằng OOF.')
    paragraph=f'ExtraTrees-52 có OOF MAPE {num(cp[cp.Family=="ExtraTreesRegressor"].iloc[0].OOF_52,4)}\\%, so với {num(cp[cp.Family=="ExtraTreesRegressor"].iloc[0].OOF_34,4)}\\% ở bộ 34. Tập test cho bộ 52 là {num(cp[cp.Family=="ExtraTreesRegressor"].iloc[0].corrected_replay_52,4)}\\%, bộ 34 là {rep}\\%. Kết quả trên hai tập đánh giá khác nhau; không dùng replay để đổi cấu hình chính hoặc kết luận bộ 52 luôn tốt/xấu.\n'
    oldbegin=s.index('ExtraTrees đạt MAPE 9,8751');oldend=s.index(r'\section{Kết quả âm tính',oldbegin)
    replacement=f'ExtraTrees-34 đạt MAPE {rep}\\%, Within20 {within}\\%. Trên cùng 1.229 ID, replay V1 cũng đã sửa GEO có MAPE {num(v1.mape_fraction*100,4)}\\%; V2 {rep}\\%. Đây là so sánh mô tả, không dùng để chọn lại mô hình. Các số 9,7070\\%/9,8751\\% trước sửa bị thay thế vì cùng mất dữ liệu vị trí.\n\n'+paragraph+'\n'
    s=s[:oldbegin]+replacement+s[oldend:];write(p,s)
    p=R/'chapters/ch08_error.tex';s=p.read_text(encoding='utf8')
    s=re.sub(r'Replay có \d+ dòng APE trên 50\\%, \d+ trên 100\\%\.',f'Replay sau sửa GEO có {tail["APE_over_50"]} dòng APE trên 50\\%, {tail["APE_over_100"]} trên 100\\%.',s)
    s+=r'''
\section{ExtraTrees với hai bộ đầu vào}
\begin{figure}[H]\centering
\includegraphics[width=.98\linewidth,height=.40\textheight,keepaspectratio]{figures/reviewed_v2/extratrees_34_52_parallel.png}
\caption{Phân bố APE của ExtraTrees-34 và ExtraTrees-52 trên cùng ID. Bên trái OOF, bên phải replay lịch sử đã sửa GEO. Không chọn lại mô hình từ hình này.}\label{fig:v2-extra-parallel}
\end{figure}
'''
    s+=f'Trên {pairs[0]["n"]:,} dòng OOF, bộ 52 có sai số thấp hơn ở {pairs[0]["wins_52"]:,} dòng và cao hơn ở {pairs[0]["losses_52"]:,} dòng; mean ΔAPE(52−34) là {num(pairs[0]["mean_delta_APE_52_minus_34_pp"],4)} điểm. Trên replay, tương ứng {pairs[1]["wins_52"]:,}/{pairs[1]["losses_52"]:,}, mean ΔAPE {num(pairs[1]["mean_delta_APE_52_minus_34_pp"],4)} điểm. Các mức cải thiện không đều giữa mean, median và phần đuôi; khối tương đồng được xem trong cả hai bối cảnh đánh giá.\n'
    write(p,s)
    p=R/'appendices/technical_appendix.tex';s=p.read_text(encoding='utf8');s+=r'\section{Metrics đầy đủ của hai biểu diễn}'+'\n'+rate+'\n'+absolute+'\n';write(p,s)
    p=R/'README.md';s=p.read_text(encoding='utf8').replace('replay 9,8751%',f'tập test {rep}%')
    s+='\nReplay cũ của V1/V2 và best-52 đều mất GEO, đã superseded. Kết quả hiện hành trong data/reviewed_v2/corrected_replay_34_and_52_full_metrics.csv. Mô hình không được fit/tune/chọn lại. ExtraTrees-34 vẫn là protocol chính; 34/52 được báo cáo song song.\n';write(p,s)
    # Refresh only manifests for changed/new products.
    fr=pd.read_csv(D/'figure_manifest.csv');ix=fr.index[fr.asset=='error_tails'][0]
    fr.loc[ix,'source_artifacts']=json.dumps({str((RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv').relative_to(ROOT)):sha(RUN/'closeout_v2/tables/primary_oof_error_analysis_all.csv'),str((DER/'primary_test_error_analysis_all_GEO_corrected.csv').relative_to(ROOT)):sha(DER/'primary_test_error_analysis_all_GEO_corrected.csv')})
    fr.loc[ix,'figure_hash']=sha(F/'error_tails.png');fr.loc[ix,'data_hash']=sha(D/'error_tails.csv')
    new=dict(fr.iloc[ix]);new.update(asset='extratrees_34_52_parallel',question='Khối tương đồng thay đổi phân bố sai số ExtraTrees ra sao?',figure='figures/reviewed_v2/extratrees_34_52_parallel.png',generated_data_artifact='data/reviewed_v2/extratrees_34_52_parallel.csv',figure_hash=sha(F/'extratrees_34_52_parallel.png'),data_hash=sha(D/'extratrees_34_52_parallel.csv'))
    fr=pd.concat([fr,pd.DataFrame([new])],ignore_index=True);fr.to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
    tr=pd.read_csv(D/'table_manifest.csv')
    for row in TABLE_REG:
        row.update(population='OOF DEV_A V2 + corrected historical exposed replay',N='7842 / 1229',source_artifact=str((DER/'corrected_replay_34_and_52_full_metrics.csv').relative_to(ROOT)),source_hash=sha(DER/'corrected_replay_34_and_52_full_metrics.csv'),generated_data_hash=sha(R/row['generated_data_artifact']))
        tr=tr[tr.table!=row['table']];tr=pd.concat([tr,pd.DataFrame([row])],ignore_index=True)
    tr.to_csv(D/'table_manifest.csv',index=False,encoding='utf-8-sig')
    write(D/'REPLAY_SUPERSESSION.md','Replay V1, V2/34 và supplementary_best52 trước sửa GEO đều superseded. Không dùng các metrics này để báo cáo hiện hành. Bản gốc giữ nguyên trong run roots; corrected artifacts append-only trong sol_review/replay_geo_repair_v1. OOF, cohort, folds, contracts, model weights và selection không đổi.')
    print('REPORT_REPLAY_NUMBERS_UPDATED=YES; REPRESENTATIONS_34_52_PARALLEL=YES')

if __name__=='__main__':main()
