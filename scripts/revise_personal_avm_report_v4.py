"""Report-only descriptive revision. No model loading, training or prediction."""
from pathlib import Path
import json, hashlib, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('report'); D=R/'data/personal_final_v4'; F=R/'figures/personal_final_v4'
for p in [D,F]:p.mkdir(parents=True,exist_ok=True)
for p in [* (R/'chapters').glob('*.tex'),R/'appendices/technical_appendix.tex',R/'report_manifest.json',R/'README.md']:
    q=Path('temp/report_before_personal_final_v4')/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():shutil.copy2(p,q)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
assets=[]
def save(name,fig,data,source,question,n,definition):
    fig.tight_layout();fig.savefig(F/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)
    data.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
    assets.append(dict(name=name,population='Tập phát triển chính sau làm sạch',N=n,question=question,source_artifact=source.as_posix(),source_hash=sha(source),generated_data_artifact=(D/(name+'.csv')).as_posix(),data_hash=sha(D/(name+'.csv')),figure=(F/(name+'.png')).as_posix(),figure_hash=sha(F/(name+'.png')),definition=definition))
s=R/'data/personal_final_v2/spatial_dispersion.csv';g=pd.read_csv(s)
levels=['Thành phố','Thành phố--quận','Dự án'];values=[g.loc[g.level.eq(k),'absolute_log_deviation'].to_numpy() for k in levels]
assert all(len(x)==5884 for x in values)
fig,ax=plt.subplots(figsize=(8.5,4.0));b=ax.boxplot(values,tick_labels=levels,showfliers=False,patch_artist=True)
for box in b['boxes']:box.set_facecolor('#c7dce5')
for i,x in enumerate(values,1):
    ax.annotate(f'Trung vị {np.median(x):.3f}'.replace('.',','),(i,np.median(x)),xytext=(8,10),textcoords='offset points',fontsize=10)
ax.set_ylabel('|log đơn giá − trung vị nhóm|');ax.grid(axis='y',alpha=.2)
save('hierarchical_dispersion',fig,g,s,'Độ phân tán trong nhóm khác nhau thế nào ở ba cấp trên cùng các căn?',5884,'Boxplot: median/IQR/1.5 IQR whiskers; outliers hidden visually only. Common min-5 eligibility; descriptive full-group median, never model input.')
s=R/'data/reviewed_v2/support_structure.csv';p=pd.read_csv(s);p=p[p.entity_type.eq('project')].copy()
assert len(p)==1077 and p.N.eq(1).sum()==317 and p.N.between(2,4).sum()==310
bins=pd.cut(p.N,[0,1,4,5,19,49,np.inf],labels=['1','2–4','5','6–19','20–49','50+'])
counts=bins.value_counts(sort=False);summary=pd.DataFrame({'records_per_project':counts.index.astype(str),'projects':counts.values})
summary.to_csv(D/'project_support_summary.csv',index=False,encoding='utf-8-sig')
fig,ax=plt.subplots(figsize=(8.5,3.5));ax.bar(summary.records_per_project,summary.projects,color='#347b96')
for i,n in enumerate(summary.projects):ax.text(i,n+4,str(n),ha='center',fontsize=10)
ax.set_ylim(0,summary.projects.max()*1.18);ax.set_xlabel('Số bản ghi trong dự án');ax.set_ylabel('Số dự án')
save('project_sparsity',fig,p,s,'Bao nhiêu dự án có ít hoặc nhiều bản ghi?',7842,'Known project counts in frozen DEV_A; six descriptive bins, not reference support or eligibility thresholds.')
s=R/'data/reviewed_v2/area_relationships.csv';a=pd.read_csv(s);assert len(a)==7842 and a.observation_id.is_unique
corr={k:float(a.area_m2.corr(a[k],method='spearman')) for k in ['price_B','ppsqm_M']}
(D/'descriptive_relationships.json').write_text(json.dumps(corr,indent=2),encoding='utf8')
def fig(path,caption,label,height='.36'):
    return '\n\\begin{figure}[htbp]\\centering\n\\includegraphics[width=\\linewidth,height='+height+'\\textheight,keepaspectratio]{figures/'+path+'}\n\\caption{'+caption+'}\\label{'+label+'}\n\\end{figure}\n'
old=(R/'chapters/ch03_eda.tex').read_text(encoding='utf8')
dist=old[old.index('\\input{tables/reviewed_v2/numeric_summary}'):old.index('\\section{Cấu trúc mặt bằng')]
missing=old[old.index('Thiếu đầu vào được tách'):old.index('\\Needspace')].strip()
missing=missing.replace('chưa xác định quan hệ nhân quả với sai số.','chưa tách riêng được ảnh hưởng của nguồn và địa bàn.')
text=r'''\chapter{Khám phá dữ liệu}\label{ch:eda}
Phân tích dùng tập phát triển chính sau làm sạch, gồm 7.842 bản ghi trước điền thiếu. Chương này khảo sát dữ liệu quan sát: phân bố, khác biệt giữa thị trường, quan hệ diện tích--giá, độ phủ dự án và thông tin thiếu. Các phép đối chiếu với giá tham chiếu hoặc dự báo mô hình nằm ở Chương~\ref{ch:error}.
\section{Phân bố giá, diện tích và đơn giá}
Giá trung vị là 3,45 tỷ đồng, P95 là 15,00 tỷ. Diện tích trung vị là 66 m² và đơn giá trung vị là 55,34 triệu đồng/m². Biểu đồ trên thang log thể hiện cả vùng tập trung và phần đuôi. Các phân vị mô tả dữ liệu, không phải ngưỡng loại bản ghi.
'''+dist+r'''
\section{Đơn giá theo thị trường}
Biểu đồ hộp so sánh tám thành phố có nhiều bản ghi nhất trong các nhóm có ít nhất 30 bản ghi. Trong mỗi thành phố vẫn có khoảng đơn giá rộng; trung vị không thay thế được phân bố. Các thị trường khác nhau cả về dự án và phân khúc căn, nên phép so này chỉ mô tả thành phần dữ liệu, không đo tác động riêng của thành phố lên giá.
'''+fig('reviewed_v2/location_boxes.png','Đơn giá theo tám thành phố có nhiều bản ghi nhất, chọn từ nhóm có ít nhất 30 bản ghi; N ghi ở từng nhóm. Hộp là khoảng tứ phân vị, đường giữa là trung vị, râu theo quy tắc 1,5 IQR. Trục log; ẩn điểm ngoài râu để dễ đọc, không loại khỏi phân tích.','fig:research-city')+r'''
\section{Diện tích và giá}
'''+f'Tương quan Spearman giữa diện tích và giá tổng là {corr["price_B"]:.3f}; giữa diện tích và đơn giá là {corr["ppsqm_M"]:.3f}'.replace('.',',')+r'''. Giá tổng liên hệ với diện tích một phần do quan hệ giá tổng = diện tích × đơn giá. Quan hệ diện tích--đơn giá còn lẫn khác biệt dự án và phân khúc; không diễn giải thành mức tăng giá do diện tích.
'''+fig('reviewed_v2/area_relationships.png','Diện tích với giá tổng và đơn giá trên 7.842 bản ghi. Mỗi ô hexbin biểu diễn số căn trong vùng; cả hai trục dùng thang log.','fig:research-area')+r'''
Cùng một khoảng diện tích vẫn có nhiều mức giá. Biểu đồ số phòng ở phụ lục bổ sung cách diện tích và giá phân bố theo phòng ngủ/phòng tắm; các nhóm ít bản ghi không dùng để suy rộng.
\section{Cấu trúc giá theo cấp thị trường}
Phép so dùng cùng 5.884 bản ghi có thành phố, quận và dự án xác định; mỗi nhóm có ít nhất năm bản ghi ở cả ba cấp. Với mỗi cấp, lấy trung vị log đơn giá của nhóm rồi đo độ lệch tuyệt đối từng căn. Trung vị độ lệch là 0,194 ở cấp thành phố, 0,148 ở cấp thành phố--quận và 0,050 ở cấp dự án.

Nhóm dự án tập trung hơn trên cùng các căn đủ điều kiện. Biểu đồ vẫn giữ độ phân tán quanh trung vị thay vì chỉ so ba giá trị trung tâm. Các nhóm nhỏ không tham gia phép so; kết quả không đại diện toàn bộ dự án. Trung vị này được tính toàn nhóm chỉ để mô tả, không phải đặc trưng OOF và không chứng minh tác động nhân quả của dự án.
'''+fig('personal_final_v4/hierarchical_dispersion.png','Phân bố độ lệch tuyệt đối quanh trung vị log đơn giá tại ba cấp, cùng N = 5.884. Hộp và râu theo quy tắc 1,5 IQR; ẩn điểm ngoài râu trong hình, giữ đủ dữ liệu trong tính toán.','fig:personal-dispersion')+r'''
\section{Độ phủ và mức thưa của dự án}
Tập phát triển chính có 1.077 dự án: 317 chỉ có một bản ghi, 310 có 2--4 bản ghi; tổng cộng 627 dự án có dưới năm bản ghi. Số bản ghi không đồng nghĩa số tài sản độc lập vì một tài sản có thể được đăng lại.
'''+fig('personal_final_v4/project_sparsity.png','Phân bố số bản ghi của 1.077 dự án theo sáu khoảng. Đây là số bản ghi quan sát, không phải số căn hỗ trợ giá tham chiếu trong từng phần huấn luyện.','fig:research-sparsity','.30')+r'''
Dữ liệu dự án có đuôi dài: nhiều dự án ít căn, một số dự án tập trung nhiều bản ghi. Giá tham chiếu chỉ dựa vào cùng dự án sẽ không luôn sẵn có khi tách các tin liên quan hoặc gặp dự án mới. Cơ chế dự phòng được mô tả ở Chương~\ref{ch:features}; chất lượng của nó được đánh giá ở Chương~\ref{ch:error}.
\section{Cấu trúc dữ liệu thiếu}
'''+missing+r'''
\section{Vị trí và thông tin GEO}
Khoảng cách và mật độ tiện ích bổ sung mô tả vị trí ngoài tên địa bàn. Hình bổ sung ở phụ lục thể hiện quan hệ với đơn giá, kèm trung vị theo nhóm phân vị. Phép so toàn tập có thể lẫn khác biệt dự án và phân khúc, nên chưa kết luận mức đóng góp riêng của từng biến. Chương~\ref{ch:error} xét tiếp liên hệ sau khi đối chiếu giá tham chiếu ngoài fold.
\section{Các phát hiện chính}
Giá và đơn giá có đuôi dài; thang log giúp quan sát cả vùng phổ biến và căn giá cao. Thị trường thành phố khác nhau nhưng cũng có độ phân tán trong từng nhóm. Trên cùng 5.884 căn đủ điều kiện, nhóm dự án tập trung hơn nhóm địa bàn rộng.

Có 627 dự án dưới năm bản ghi, nên cần đọc độ phủ cùng số tài sản độc lập và cơ chế dự phòng. Thông tin thiếu tập trung theo cách tạo bản ghi và địa bàn; số 0 và thuộc tính chưa khai thác không được gộp thành thiếu. Diện tích và vị trí có liên hệ quan sát với giá, nhưng các liên hệ này cần được kiểm tra tiếp trong thiết kế đánh giá có kiểm soát rò rỉ.
'''
(R/'chapters/ch03_eda.tex').write_text(text,encoding='utf8')
app=R/'appendices/technical_appendix.tex';s=app.read_text(encoding='utf8')
s+='\n\\section{Quan hệ mô tả bổ sung}\n'+fig('reviewed_v2/rooms.png','Diện tích, giá và đơn giá theo số phòng. Chỉ hiện nhóm có ít nhất 30 bản ghi; N ghi ở từng nhóm. Ẩn điểm ngoài râu, không xóa dữ liệu.','fig:research-rooms','.46')+fig('reviewed_v2/geo_relationships.png','Đơn giá và bốn biến GEO trên các bản ghi có dữ liệu. Đường đỏ là trung vị theo nhóm phân vị. Quan hệ mô tả toàn tập có thể lẫn khác biệt dự án và phân khúc; chẩn đoán dùng tham chiếu OOF nằm ở Chương~\\ref{ch:error}.','fig:personal-raw-geo','.46')
app.write_text(s,encoding='utf8')
for name in ['ch01_overview.tex','ch06_method.tex','ch07_results.tex']:
    p=R/'chapters'/name;s=p.read_text(encoding='utf8')
    s=s.replace('tập A có 7.842 bản ghi; tập B thêm','tập phát triển chính (A) có 7.842 bản ghi; tập phát triển mở rộng (B) thêm')
    s=s.replace('Hai bộ 34 và 52 đặc trưng cho phép','Bộ cơ sở gồm 34 trường logic; bộ mở rộng thêm 18 trường căn tương đồng, tổng 52. Hai bộ cho phép')
    s=s.replace('Mỗi bản ghi có một dự báo OOF từ mô hình không học bản ghi đó.','Dự báo ngoài fold (OOF) nghĩa là mỗi bản ghi được dự báo bởi mô hình không học bản ghi đó.')
    s=s.replace('Các dòng giữ từ V1 giữ nguyên phần đã gán.','Các bản ghi giữ lại sau rà soát dữ liệu giữ nguyên phần đã gán trước đó.')
    s=s.replace('dự báo V1 đạt 9,8396\\%, V2 9,8275\\%','dự báo trước rà soát đạt 9,8396\\%, sau rà soát đạt 9,8275\\%')
    s=s.replace('130 dòng rời tập A có MAPE V1','130 bản ghi rời tập phát triển chính có MAPE trước rà soát')
    s=s.replace('phiên bản V1 đạt MAPE 9,2223\\%, phiên bản V2 đạt 9,1320\\%','mô hình trước rà soát đạt MAPE 9,2223\\%, sau rà soát đạt 9,1320\\%')
    p.write_text(s,encoding='utf8')
pd.DataFrame(assets).to_csv(D/'figure_manifest.csv',index=False,encoding='utf-8-sig')
(D/'analysis_manifest.json').write_text(json.dumps({'figures':assets,'verified_spearman':corr,'model_fits':0,'predictions_generated':0,'code':__file__,'code_hash':sha(Path(__file__))},ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'spearman':corr,'project_support':summary.to_dict('records')},ensure_ascii=True))
