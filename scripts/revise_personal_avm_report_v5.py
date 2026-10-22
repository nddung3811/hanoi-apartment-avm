"""Mentor-facing report edits and saved-prediction summaries; no model execution."""
from pathlib import Path
import hashlib,json,shutil,re
import numpy as np
import pandas as pd
R=Path('report');D=R/'data/personal_final_v5';T=R/'tables/personal_final_v5'
for p in [D,T]:p.mkdir(parents=True,exist_ok=True)
B=Path('temp/report_before_personal_final_v5')
for p in [R/'main.tex',R/'README.md',R/'report_manifest.json',*(R/'chapters').glob('*.tex'),R/'appendices/technical_appendix.tex',R/'tables/reviewed_v2/same_id.tex']:
    q=B/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():shutil.copy2(p,q)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def num(x,n=2):return f'{x:,.{n}f}'.replace(',','@').replace('.',',').replace('@','.')
def edit(path,pairs):
    p=R/path;s=p.read_text(encoding='utf8')
    for a,b in pairs:
        assert a in s,(str(p),a[:80]);s=s.replace(a,b)
    p.write_text(s,encoding='utf8')
run=Path('reports/avm/data_v2/run_20261014/data_cleaning_v2_full_rerun_attempt_001')
source=run/'closeout_v2/tables/primary_oof_error_analysis_all.csv'
df=pd.read_csv(source).set_index('observation_id');post_source=R/'data/personal_final_v2/posthoc_rows.csv'
post=pd.read_csv(post_source).set_index('observation_id').loc[df.index]
assert len(df)==7842 and df.index.is_unique and set(df.index)==set(post.index)
y=df.target_vnd.to_numpy();base=np.exp(df.reference_ppsqm_log.to_numpy())*df.area_m2.to_numpy();pred=df.prediction_vnd.to_numpy()
base_ape=100*abs(base/y-1);model_ape=100*abs(pred/y-1)
assert np.allclose(base_ape,post.reference_APE) and np.allclose(model_ape,post.APE34)
def metrics(pred):
    e=pred-y;a=100*abs(e/y)
    return dict(N=len(y),MAPE=a.mean(),MdAPE=np.median(a),MAE_vnd=np.mean(abs(e)),RMSE_vnd=np.sqrt(np.mean(e**2)),P90=np.quantile(a,.9),P95=np.quantile(a,.95),bias_pp=100*np.mean(e/y),Within20=100*np.mean(a<=20))
metrics_table=pd.DataFrame([dict(method='Giá tham chiếu × diện tích',**metrics(base)),dict(method='ExtraTrees-34',**metrics(pred))]);metrics_table.to_csv(D/'reference_baseline_metrics.csv',index=False,encoding='utf-8-sig')
rows=pd.DataFrame(dict(observation_id=df.index,fold_id=df.fold_id,source_listing_id=df.source_listing_id,property_cluster_id=df.property_cluster_id,target_vnd=y,reference_price_vnd=base,prediction34_vnd=pred,reference_APE=base_ape,APE34=model_ape,APE52=post.APE52.to_numpy()))
rows.to_csv(D/'paired_baseline_rows.csv',index=False,encoding='utf-8-sig')
body=[]
for z in metrics_table.itertuples():body.append(' & '.join([z.method,num(z.MAPE),num(z.MdAPE),num(z.MAE_vnd/1e6),num(z.RMSE_vnd/1e9,3),num(z.Within20)])+r' \\')
tex=r'''\begin{table}[!htbp]\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Đối chứng trên cùng 7.842 dự báo OOF. Giá tham chiếu và ExtraTrees dùng cùng phần chia; giá tham chiếu chỉ lấy từ phần huấn luyện.}\label{tab:mentor-baseline}
\begin{tabular}{lrrrrr}\toprule
Phương án & \shortstack{MAPE\\(\%)} & \shortstack{MdAPE\\(\%)} & \shortstack{MAE\\(triệu)} & \shortstack{RMSE\\(tỷ)} & \shortstack{Within20\\(\%)}\\\midrule
'''+ '\n'.join(body)+r'''
\bottomrule\end{tabular}
\end{table}
'''
(T/'reference_baseline.tex').write_text(tex,encoding='utf8')
# Paired bootstrap from SAVED OOF values. Connected listing/property identities
# remain together; models stay fixed, no feature selection or test analysis.
parent={i:i for i in range(len(rows))}
def root(i):
    while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
    return i
for c in ['source_listing_id','property_cluster_id']:
    for ids in rows.groupby(c,dropna=False).indices.values():
        if len(ids)>1:
            r=root(int(ids[0]))
            for i in ids[1:]:parent[root(int(i))]=r
rows['bootstrap_group']=[root(i) for i in range(len(rows))]
groups=rows.groupby('bootstrap_group');sizes=groups.size().to_numpy()
deltas=np.column_stack([groups.apply(lambda g:(g.APE34-g.reference_APE).sum(),include_groups=False).to_numpy(),groups.apply(lambda g:(g.APE52-g.APE34).sum(),include_groups=False).to_numpy()])
rng=np.random.default_rng(20261015);draws=[]
for start in range(0,2000,64):
    idx=rng.integers(0,len(sizes),size=(min(64,2000-start),len(sizes)));draws.extend((deltas[idx].sum(axis=1)/sizes[idx].sum(axis=1)[:,None]).tolist())
draws=np.array(draws);ci=[]
for j,(name,point) in enumerate([('ExtraTrees-34 − giá tham chiếu',model_ape.mean()-base_ape.mean()),('ExtraTrees-52 − ExtraTrees-34',post.APE52.mean()-model_ape.mean())]):
    lo,hi=np.quantile(draws[:,j],[.025,.975]);ci.append(dict(comparison=name,N=7842,identity_groups=len(sizes),delta_MAPE_pp=point,CI95_low_pp=lo,CI95_high_pp=hi))
pd.DataFrame(ci).to_csv(D/'paired_bootstrap_summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(draws,columns=['model34_minus_reference_pp','model52_minus_model34_pp']).to_csv(D/'paired_bootstrap_draws.csv',index=False)
edit('chapters/ch07_results.tex',[
 ('ExtraTrees có MAPE OOF thấp nhất, 9,8275\\%','ExtraTrees có MAPE OOF thấp nhất, 9,83\\%'),
 ('ExtraTrees đạt MdAPE 5,8507\\%; 88,0005\\% dự báo','ExtraTrees đạt MdAPE 5,85\\%; 88,00\\% dự báo'),
 ('RMSE 3,286 tỷ cao hơn MAE 636,615 triệu','RMSE 3,286 tỷ cao hơn MAE 636,62 triệu'),
 ('Trung bình 12 cặp cùng mô hình/tham số trên tập A, ΔMAPE(52−34) = 0,040017 điểm phần trăm. Trên tập B, cùng thống kê = -0,004323 điểm. Các mức chênh này được tính từ vòng so sánh sau lần làm sạch thứ hai.','Trên các cặp cùng mô hình và tham số, chênh MAPE trung bình của bộ 52 so với bộ 34 là +0,040 điểm phần trăm ở tập A và -0,004 điểm ở tập B.'),
 ('Khi đánh giá toàn bộ tập B, mỗi họ có MAPE cao hơn tập A ở cấu hình thắng. Khi dùng mô hình huấn luyện từ B nhưng chỉ chấm 7.842 ID chung, trung bình 24 cặp ΔMAPE = -0,193586 điểm phần trăm. Phân bố tập đánh giá và thay đổi thông tin huấn luyện là hai phép so sánh khác nhau; không suy ra nhóm dữ liệu bổ sung sai hoặc một hiệu ứng nhân quả.','Kết quả trên toàn tập B kém hơn tập A ở cấu hình tốt nhất của từng họ. Tuy nhiên, trên cùng các bản ghi của A, huấn luyện với dữ liệu mở rộng có thể cho kết quả khác. Hai phép so có tập đánh giá khác nhau; chi tiết đối chiếu cùng bản ghi nằm ở phụ lục.'),
 ('ExtraTrees-34 đạt MAPE 9,1320\\% và Within20 90,7242\\%.','ExtraTrees-34 đạt MAPE 9,13\\% và Within20 90,72\\%.'),
 ('ExtraTrees-52 có OOF MAPE 9,9250\\%, so với 9,8275\\% ở bộ 34. MAPE trên tập test của bộ 52 là 9,0477\\%, bộ 34 là 9,1320\\%.','ExtraTrees-52 có OOF MAPE 9,93\\%, so với 9,83\\% ở bộ 34. MAPE trên tập test của bộ 52 là 9,05\\%, bộ 34 là 9,13\\%.')])
p=R/'chapters/ch07_results.tex';s=p.read_text(encoding='utf8');needle='\\section{Hai biểu diễn 34 và 52 đặc trưng}'
extra=r'''\paragraph{Giá trị tăng thêm so với giá tham chiếu.}
Phương án đối chứng lấy diện tích căn nhân đơn giá tham chiếu, chưa có điều chỉnh từ mô hình. Cả hai phương án được chấm trên cùng 7.842 bản ghi và giá nguồn.
\input{tables/personal_final_v5/reference_baseline}
ExtraTrees giảm MAPE từ 10,93\% xuống 9,83\%, tương đương 1,10 điểm phần trăm. MdAPE giảm từ 6,51\% xuống 5,85\%; tỷ lệ trong sai số 20\% tăng từ 86,51\% lên 88,00\%. RMSE tăng từ 2,873 lên 3,286 tỷ đồng; phần điều chỉnh của mô hình không cải thiện mọi chỉ số. Khoảng bất định của phép so ghép cặp được giữ ở phụ lục.

'''
s=s.replace(needle,extra+needle);p.write_text(s,encoding='utf8')
# Remove duplicate closing subsection responsible for almost empty input page 19.
p=R/'chapters/ch05_features.tex';s=p.read_text(encoding='utf8');start=s.index('\\section{Diện tích, giá tham chiếu và các biến chưa sử dụng được}')
s=s[:start].rstrip()+'\n';s=s.replace('\\FloatBarrier\n\nNhóm bổ sung','Nhóm bổ sung')
s=s.replace('Bộ 34 tạo khoảng 554--583 cột sau mã hóa, tùy phần huấn luyện.','Bộ 34 tạo khoảng 554--583 cột sau mã hóa, tùy phần huấn luyện.')
s=s.replace('\\includegraphics[width=\\linewidth]{figures/reviewed_v2/model_input_flow.png}','\\includegraphics[width=\\linewidth,height=.29\\textheight,keepaspectratio]{figures/reviewed_v2/model_input_flow.png}')
p.write_text(s,encoding='utf8')
# Same-ID column labels: full distinct labels in each column.
edit('tables/reviewed_v2/same_id.tex',[
 (r'\shortstack{Trước rà soát\\Toàn tập}',r'\shortstack{Trước rà soát --\\toàn tập}'),
 (r'\shortstack{Trước rà soát\\Cùng bản ghi}',r'\shortstack{Trước rà soát --\\cùng ID}'),
 (r'\shortstack{Sau rà soát\\Cùng bản ghi}',r'\shortstack{Sau rà soát --\\cùng ID}')])
# Short practical scope statement, reusing existing diagnostic results.
edit('chapters/ch10_application.tex',[
 ('Ước lượng phù hợp cho bước sàng lọc và đối chiếu mặt bằng giá chào.','Ước lượng phù hợp nhất cho bước đối chiếu căn có thông tin dự án và giá tham chiếu cùng dự án. Trong OOF, nhóm này có MAPE 8,15\\%, so với 27,41\\% ở cấp thành phố--quận và 39,61\\% ở cấp thành phố. Với hai nhóm sau, chuyên viên cần kiểm tra thêm mặt bằng giá và đặc điểm căn trước khi sử dụng ước lượng.')])
# Preserve dependence data but avoid two large standalone SHAP float pages.
p=R/'chapters/ch09_shap.tex';s=p.read_text(encoding='utf8');m=re.search(r'\\begin\{figure\}\[htbp\].*?shap_dependence\.png.*?\\end\{figure\}',s,re.S)
# Anchor the regex to just the dependence figure (not earlier figures).
m=re.search(r'\\begin\{figure\}\[htbp\]\s*\\centering\s*\\includegraphics[^\n]*shap_dependence\.png.*?\\end\{figure\}',s,re.S);assert m
dep=m.group(0);s=s[:m.start()]+s[m.end():]
s=s.replace('\\section{Ví dụ cục bộ}','Đồ thị quan hệ SHAP với các biến số và phân bố đóng góp của nhóm giá tham chiếu nằm ở phụ lục.\n\n\\section{Ví dụ cục bộ}')
s=s.replace('height=.53\\textheight','height=.49\\textheight').replace('\\begin{figure}[htbp]','\\begin{figure}[!htbp]')
p.write_text(s,encoding='utf8')
p=R/'appendices/technical_appendix.tex';s=p.read_text(encoding='utf8')
s+=r'''
\section{Đối chiếu ghép cặp và quan hệ SHAP bổ sung}
Trên cùng 7.842 bản ghi, trung bình 24 cặp cùng mô hình/tham số, MAPE khi huấn luyện với tập B thấp hơn tập A 0,194 điểm phần trăm. Phép so này khác với đánh giá toàn bộ tập B vì chỉ chấm các bản ghi chung; không diễn giải thành tác động nhân quả của việc mở rộng dữ liệu.

Khoảng 95\% dưới đây được tính bằng 2.000 lần lấy mẫu lại các nhóm nối bởi cùng tin hoặc cùng tài sản, giữ nguyên dự báo OOF. Chênh âm nghĩa là phương án đứng trước có MAPE thấp hơn. Khoảng này mô tả biến động của phép so trên dữ liệu đã có, không thay thế đánh giá trên dữ liệu mới.
\begin{table}[!htbp]\centering\small
\caption{Chênh MAPE ghép cặp trên 7.842 bản ghi OOF, đơn vị điểm phần trăm.}\label{tab:mentor-paired-ci}
\begin{tabular}{lrrr}\toprule Phép so & Chênh & Cận dưới & Cận trên\\\midrule
'''
for z in ci:s+=' & '.join([z['comparison'],num(z['delta_MAPE_pp'],3),num(z['CI95_low_pp'],3),num(z['CI95_high_pp'],3)])+r' \\'+'\n'
s+=r'\bottomrule\end{tabular}\end{table}'+'\n'+dep.replace('[htbp]','[!htbp]')+'\n'
p.write_text(s,encoding='utf8')
# Float-only pages start near top, not vertically centered in large white space.
edit('main.tex',[(r'\raggedbottom\setlength{\parskip}',r'\makeatletter\setlength{\@fptop}{0pt}\makeatother'+'\n'+r'\raggedbottom\setlength{\parskip}')])
manifest=dict(sources={str(source):sha(source),str(post_source):sha(post_source)},N=7842,model_fits=0,new_inference=0,seed=20261015,bootstrap_replicates=2000,bootstrap_identity_groups=len(sizes),code_entry_point=__file__,code_hash=sha(Path(__file__)),metrics=metrics_table.to_dict('records'),bootstrap=ci)
(D/'analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'metrics':manifest['metrics'],'bootstrap':ci},ensure_ascii=True))
