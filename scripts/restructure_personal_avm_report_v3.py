from pathlib import Path
import re,json,shutil
import pandas as pd
R=Path('report');D=R/'data/personal_final_v3';D.mkdir(parents=True,exist_ok=True)
backup=Path('temp/report_before_personal_final_v3')
for p in [R/'chapters/ch03_eda.tex',R/'chapters/ch08_error.tex',R/'appendices/technical_appendix.tex',R/'tables/personal_final_v2/comparable_estimate_quality.tex',R/'data/personal_final_v2/comparable_estimate_quality_display.csv',R/'report_manifest.json',R/'README.md']:
 q=backup/p.relative_to(R);q.parent.mkdir(parents=True,exist_ok=True)
 if not q.exists():shutil.copy2(p,q)
def split_sections(p):
 s=p.read_text(encoding='utf8');m=list(re.finditer(r'\\section\{([^}]+)\}',s));return s[:m[0].start()],{z.group(1):s[z.end():m[i+1].start() if i+1<len(m) else len(s)] for i,z in enumerate(m)}
def write(p,s):p.write_text(s.strip()+'\n',encoding='utf8')
_,eda=split_sections(R/'chapters/ch03_eda.tex');_,diag=split_sections(R/'chapters/ch08_error.tex')
# EDA is now dataset structure/coverage, with no estimator-performance evaluation.
market=eda['Cấu trúc thị trường và độ phân tán trong nhóm']
missing=eda['Thông tin thiếu có tập trung theo nhóm không?'].replace('\\Needspace{8\\baselineskip}','')
eda_source=r'''\chapter{Khám phá dữ liệu}\label{ch:eda}
\section{Phân bố giá, diện tích và đơn giá}
'''+eda['Phân bố giá, diện tích và đơn giá']+r'''
\section{Cấu trúc mặt bằng giá theo thành phố, quận và dự án}
'''+market+r'''
\section{Độ phủ và mức thưa của dự án}
Tập A có 1.077 dự án, trong đó 317 dự án chỉ có một bản ghi và 310 có 2--4 bản ghi. Tổng cộng 627 dự án có dưới năm bản ghi. Số bản ghi không đồng nghĩa số tài sản độc lập, vì một tin hoặc một tài sản có thể xuất hiện nhiều lần.

Độ phủ dự án không đồng đều. Cách đối chiếu chỉ dùng căn cùng dự án sẽ không luôn có đủ dữ liệu, nhất là khi phải tách các tin liên quan hoặc dự án chưa xuất hiện trong phần huấn luyện. Quan sát này là lý do cần thiết kế cơ chế dự phòng; cách tạo giá tham chiếu được trình bày ở Chương~\ref{ch:features}, còn chất lượng của nó được đánh giá sau đó.
\section{Cấu trúc dữ liệu thiếu}
'''+missing+r'''
\Needspace{7\baselineskip}
\section{Các phát hiện chính}
Giá, diện tích và đơn giá có phần đuôi dài; các phân vị mô tả quy mô dữ liệu, không phải điều kiện loại bản ghi. Trên cùng 5.884 căn đủ dữ liệu để so, đơn giá tập trung hơn ở cấp dự án so với thành phố và quận. Đây là khác biệt quan sát trong cách nhóm thị trường, không phải tỷ lệ giá được giải thích bởi dự án.

Có 627 dự án dưới năm bản ghi, nên độ phủ thưa phải được đọc cùng số nhóm tài sản độc lập. Thông tin thiếu cũng tập trung theo cách tạo bản ghi và địa bàn: bản ghi tách từ tin nhiều căn có mức thiếu số phòng cao hơn, còn GEO có mức phủ khác nhau giữa các thành phố.

Các quan sát trên định hướng việc giữ thông tin dự án, thiết kế cơ chế dự phòng và xử lý thiếu theo phần huấn luyện. Chương~\ref{ch:features} mô tả các thành phần đó; hiệu quả của chúng được đánh giá ở các chương sau.
'''
write(R/'chapters/ch03_eda.tex',eda_source)
# Move reference evaluation, preserving its estimator/OOF scope and every number.
reference=eda['Dự án ít dữ liệu và chất lượng giá tham chiếu'];start=reference.index('Tham chiếu cùng dự án được dùng');reference=reference[start:]
struct=eda['Quan hệ cấu trúc căn sau khi đối chiếu dự án']
geo=eda['Vị trí sau khi đối chiếu giá dự án'].replace('Hình GEO chưa đối chiếu dự án được giữ ở phụ lục như mô tả tín hiệu tổng thể.','Các hệ số trước và sau đối chiếu được tính trên cùng phạm vi có tham chiếu dự án, với những bản ghi có dữ liệu của từng biến.')
comp=eda['Chất lượng căn tương đồng'].replace('chia mức tương đồng trung bình thành bốn nhóm phân vị, giữ nguyên các giá trị bằng nhau.','chia mức tương đồng trung bình thành bốn nhóm phân vị, giữ nguyên các giá trị bằng nhau. Q1 là nhóm thấp nhất, Q4 là nhóm cao nhất.').replace('Chương~\\ref{ch:error} kiểm tra tiếp việc thông tin này có giúp bộ 52 giảm sai số mô hình hay không.','Chất lượng giá từ căn tương đồng không tự chứng minh mô hình bộ 52 tốt hơn. Mục~\\ref{sec:comparable-model-delta} so sánh dự báo hoàn chỉnh của hai bộ đầu vào.')
paired=diag['Bộ 34 và 52 có khác nhau theo chất lượng căn tương đồng?']
paired=paired.replace('Q1 có chênh APE trung bình +0,435 điểm, Q3 là -0,116 điểm và Q4 là +0,003 điểm.','Q1 có chênh APE trung bình +0,435 điểm, Q2 là +0,066 điểm, Q3 là -0,116 điểm và Q4 là +0,003 điểm.')
paired=paired.replace('Trên toàn tập OOF, bộ 52 thấp hơn ở 3.881 bản ghi và cao hơn ở 3.961 bản ghi; chênh APE trung bình là +0,0975 điểm. Trên tập test, bộ 52 thấp hơn ở 654 bản ghi và cao hơn ở 575 bản ghi; chênh trung bình là -0,0843 điểm. Test chỉ dùng để mô tả kết quả đã chốt. Không chọn lại đặc trưng hoặc mô hình từ các nhóm sai số.','Trên toàn tập OOF, bộ 52 thấp hơn ở 3.881 bản ghi và cao hơn ở 3.961 bản ghi; chênh APE trung bình là +0,0975 điểm. Giá tổng hợp từ các căn giống nhau hơn có sai số thấp hơn, nhưng 18 đặc trưng bổ sung chưa tạo được mức cải thiện mô hình ổn định giữa các nhóm này.\n\nChênh trung bình trên tập test là -0,0843 điểm, chỉ dùng mô tả kết quả đã chốt. Các khoảng nhóm không được chọn bằng test và kết quả test không dùng để đổi mô hình hoặc đặc trưng.')
source=r'''\chapter{Phân tích sai số và chẩn đoán mô hình}\label{ch:error}
\section{Sai số tổng thể và phần đuôi}
'''+diag['Sai số điển hình và phần đuôi']+r'''
\section{Giá tham chiếu và mức hỗ trợ}
\paragraph{Chất lượng của giá tham chiếu.}
Các bảng dưới đo sai số của bộ tạo giá tham chiếu, chưa phải sai số mô hình cuối. Tham chiếu được tạo ngoài phần đánh giá và chỉ dùng giá của phần huấn luyện tương ứng.

'''+reference+r'''
\paragraph{Sai số của mô hình cuối theo thông tin tham chiếu.}
Bảng~\ref{tab:personal-error-tier} đo dự báo ExtraTrees-34, khác với hai bảng đánh giá giá tham chiếu phía trên.
'''+diag['Sai số theo phạm vi và mức hỗ trợ tham chiếu']+r'''
\section{Tín hiệu còn lại quanh giá tham chiếu}
\paragraph{Cấu trúc căn.}
'''+struct+r'''
\paragraph{Thông tin vị trí.}
'''+geo+r'''
Các tương quan đơn điệu ban đầu giảm mạnh sau khi đối chiếu bối cảnh giá dự án. Điều đó không có nghĩa các biến cấu trúc và GEO vô ích; mô hình cây còn có thể dùng quan hệ phi tuyến và tương tác. Chương~\ref{ch:shap} xem các điều chỉnh này trong dự báo hoàn chỉnh bằng SHAP.
\section{Chất lượng giá từ căn tương đồng}
'''+comp+r'''
\section{Bộ 34 và 52 theo chất lượng căn tương đồng}\label{sec:comparable-model-delta}
'''+paired+r'''
\section{Thông tin thiếu và các trường hợp bất thường}
\paragraph{Những đầu vào chưa đủ thông tin.}
'''+diag['Thông tin thiếu và trường hợp chưa đủ bằng chứng']+r'''
\paragraph{Các căn giá cực đoan có bằng chứng nguồn.}
'''+diag['Các căn giá cực đoan có bằng chứng nguồn']
write(R/'chapters/ch08_error.tex',source)
# Fix the nonexistent fifth quantile without touching any metric or row membership.
p=R/'tables/personal_final_v2/comparable_estimate_quality.tex';s=p.read_text(encoding='utf8');assert re.search(r'^Q5 & 1 &',s,re.M);s=re.sub(r'^Q5 & 1 &','Không có căn tương đồng & 1 &',s,flags=re.M);s=s.replace('Nhóm không chọn được căn dùng giá dự phòng.','Q1 thấp nhất, Q4 cao nhất. Trường hợp không chọn được căn dùng giá dự phòng và không thuộc nhóm phân vị.');write(p,s)
p=R/'data/personal_final_v2/comparable_estimate_quality_display.csv';x=pd.read_csv(p);first=x.columns[0];mask=x[first].eq('Q5');assert mask.sum()==1 and x.loc[mask,'N'].iloc[0]==1;x.loc[mask,first]='Không có căn tương đồng';x.to_csv(p,index=False,encoding='utf-8-sig')
# Prevent the Q5 label from reappearing when missing group labels are read by pandas.
p=Path('scripts/revise_personal_avm_report_v2.py');s=p.read_text(encoding='utf-8-sig');s=s.replace("'Q'+str(i+1) if z.group!='nan' else 'Không có căn'","'Q'+str(i+1) if pd.notna(z.group) and str(z.group)!='nan' else 'Không có căn tương đồng'");write(p,s)
# Only remove one genuinely redundant figure; preserve the source image/data in repository.
p=R/'appendices/technical_appendix.tex';s=p.read_text(encoding='utf8');pattern=r'\\begin\{figure\}\[htbp\]\s*\\centering\s*\\includegraphics\[[^\]]*\]\{figures/reviewed_v2/geo_relationships\.png\}.*?\\end\{figure\}'
s,n=re.subn(pattern,'',s,flags=re.S);assert n==1;write(p,s)
mapping=[
 ('4.1 Phân bố','4.1 Phân bố','Giữ'),('4.2 Phân tán trong nhóm','4.2 Cấu trúc mặt bằng giá','Giữ'),
 ('4.3 Độ phủ dự án','4.3 Độ phủ và mức thưa','Giữ dữ liệu thô'),('4.3 Chất lượng tham chiếu/phạm vi/hỗ trợ','8.2 Giá tham chiếu và mức hỗ trợ','Chuyển nguyên số liệu'),
 ('4.4 Cấu trúc căn theo phần chênh','8.3 Tín hiệu còn lại quanh giá tham chiếu','Chuyển công thức, số liệu và hình'),('4.5 GEO theo phần chênh','8.3 Tín hiệu còn lại quanh giá tham chiếu','Chuyển số liệu và hình'),
 ('4.6 Chất lượng căn tương đồng','8.4 Chất lượng giá từ căn tương đồng','Chuyển bảng; Q5 đổi thành Không có căn tương đồng'),
 ('4.7 Thông tin thiếu','4.4 Cấu trúc dữ liệu thiếu','Giữ'),('4.8 Các phát hiện chính','4.5 Các phát hiện chính','Viết lại chỉ dùng quan sát dữ liệu'),
 ('8.2 Sai số mô hình theo tham chiếu','8.2 Giá tham chiếu và mức hỗ trợ','Tách rõ khỏi sai số giá tham chiếu'),('8.3 Bộ 34/52 theo chất lượng','8.5 Bộ 34/52 theo chất lượng','Giữ mọi nhóm'),
 ('8.4 Căn cực đoan và 8.5 thiếu thông tin','8.6 Thiếu và trường hợp bất thường','Gộp'),('Phụ lục: GEO thô với đơn giá','Ngoài PDF','Bỏ hình trùng; giữ PNG/CSV trong repository')]
pd.DataFrame(mapping,columns=['old_section','new_section','action']).to_csv(D/'section_mapping.csv',index=False,encoding='utf-8-sig')
(D/'revision_plan.json').write_text(json.dumps({'main_question_order':['data structure','feature construction','OOF diagnostic evaluation'],'no_new_analysis':True,'no_model_change':True,'deleted_pdf_figure':'fig:personal-raw-geo','kept_figures':['price CDF panel','all reference-residual plots','paired delta panel including effective N']},ensure_ascii=False,indent=2),encoding='utf8')
print('Moved reference/comparable diagnostics to Chapter 8, retained raw EDA, fixed Q5 and removed one redundant appendix figure.')
