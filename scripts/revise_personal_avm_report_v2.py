from pathlib import Path
import json,shutil,re
import pandas as pd
r=Path('report');d=r/'data/personal_final_v2';t=r/'tables/personal_final_v2'
backup=Path('temp/report_before_personal_final_v2')
for p in [r/'main.tex',*(r/'chapters').glob('*.tex'),r/'appendices/technical_appendix.tex',r/'README.md',r/'report_manifest.json']:
 q=backup/p.relative_to(r);q.parent.mkdir(parents=True,exist_ok=True)
 if not q.exists():shutil.copy2(p,q)
oldzip=Path('output/AVM_V2_mentor_final_Overleaf.zip');arch=Path('output/AVM_V2_mentor_before_personal_analysis.zip')
if not arch.exists():shutil.copy2(oldzip,arch)
def write(n,s):(r/n).write_text(s.strip()+'\n',encoding='utf8')
def edit(n,pairs):
 p=r/n;s=p.read_text(encoding='utf8')
 for a,b in pairs:
  assert a in s,(n,a[:70]);s=s.replace(a,b)
 write(n,s)
def fig(name,caption,label,height='.46'):
 return '\n'+r'\begin{figure}[htbp]\centering'+'\n'+r'\includegraphics[width=\linewidth,height='+height+r'\textheight,keepaspectratio]{figures/personal_final_v2/'+name+'.png}\n'+r'\caption{'+caption+'}'+r'\label{'+label+'}\n'+r'\end{figure}'+'\n'
def table(name,heads,body,caption,label):
 def esc(s):return str(s).replace('%',r'\%').replace('&',r'\&')
 pd.DataFrame(body,columns=heads).to_csv(d/(name+'_display.csv'),index=False,encoding='utf-8-sig')
 out=r'\begingroup\small\setlength{\tabcolsep}{4pt}'+'\n'+r'\begin{longtable}{'+'l'+'r'*(len(heads)-1)+'}\n'+r'\caption{'+esc(caption)+'}'+r'\label{'+label+r'}\\'+'\n'+r'\toprule '+' & '.join(map(esc,heads))+r'\\\midrule'+'\n'+r'\endfirsthead'+'\n'+r'\toprule '+' & '.join(map(esc,heads))+r'\\\midrule\endhead'+'\n'
 out+='\n'.join(' & '.join(map(esc,x))+r' \\' for x in body)+'\n'+r'\bottomrule\end{longtable}\endgroup'+'\n';(t/(name+'.tex')).write_text(out,encoding='utf8')
def num(x,n=2):return f'{x:,.{n}f}'.replace(',','@').replace('.',',').replace('@','.')
s=(r/'main.tex').read_text(encoding='utf8');old='\\include{chapters/ch03_eda}\n\\include{chapters/ch04_quality}';assert old in s;s=s.replace(old,'\\include{chapters/ch04_quality}\n\\include{chapters/ch03_eda}');write('main.tex',s)
edit('chapters/ch02_data.tex',[
 ('Tập A có 5.936 bản ghi xác định ở cấp căn, 254 bản ghi tách từ tin nhiều căn và 1.652 bản ghi từ biểu mẫu. Đây là đường tạo bản ghi, không phải mức xác minh nguồn.','Tập A có 5.936 bản ghi xác định ở cấp căn, 254 bản ghi tách từ tin nhiều căn và 1.652 bản ghi từ biểu mẫu. Đây là cách tạo bản ghi, không phải mức xác minh nguồn. Con số 254 thuộc tập A hiện tại; đợt rà nguồn 113 bản ghi ở Chương~\\ref{ch:quality} thuộc nhóm dữ liệu bổ sung, không phải 113 bản ghi trong nhóm 254 này.')])
edit('chapters/ch04_quality.tex',[
 ('Rà soát đủ 113 bản ghi tách từ tin nhiều căn xác nhận bốn giá bị trích sai và mười trường hợp chưa đủ bằng chứng hoặc ngoài phạm vi.','Đợt rà nguồn kiểm tra đủ 113 bản ghi tách căn thuộc nhóm dữ liệu bổ sung trước làm sạch, từ 40 tin đã lưu. Đợt này xác nhận bốn giá bị trích sai và mười trường hợp chưa đủ bằng chứng hoặc ngoài phạm vi. Các mã bản ghi của đợt rà này không giao với 254 bản ghi tách căn trong tập A. Sau các bước làm sạch, tập B hiện còn 102 bản ghi thuộc đợt rà 113; đây là hai phạm vi khác nhau.')])
# Extra tables use the prescribed groups and unchanged underlying observations.
cq=pd.read_csv(d/'comparable_quality_summary.csv');q=cq[cq.dimension=='mean_similarity_bin'];body=[]
for i,z in enumerate(q.itertuples()):body.append([('Q'+str(i+1) if pd.notna(z.group) and str(z.group)!='nan' else 'Không có căn tương đồng'),z.N,('—' if pd.isna(z.mean_similarity) else num(z.mean_similarity,3)),num(z.comparable_MdAPE),('—' if pd.isna(z.donor_relative_iqr_median) else num(z.donor_relative_iqr_median,3))])
table('comparable_estimate_quality',['Tương đồng','N','Mức TB','MdAPE (%)','IQR/median'],body,'Chất lượng giá từ căn tương đồng theo bốn nhóm phân vị của mức tương đồng trung bình. Nhóm không chọn được căn dùng giá dự phòng. IQR/median là độ phân tán đơn giá các căn được chọn.','tab:personal-comparable-quality')
mr=pd.read_csv(d/'missingness_by_group.csv');rr=mr[mr.dimension=='route'];names={'confirmed_unit':'Xác định cấp căn','extracted_unit':'Tách từ tin nhiều căn','listing_form_proxy':'Biểu mẫu tin','uncertain_form_proxy':'Biểu mẫu chưa rõ'}
table('missingness_routes',['Cách tạo bản ghi','N','PN (%)','PT (%)','GEO (%)'],[[names[z.group],z.N,num(z.bedrooms_missing_percent),num(z.bathrooms_missing_percent),num(z.distance_primary_center_m_missing_percent)] for z in rr.itertuples()],'Thiếu đầu vào theo cách tạo bản ghi trên tập A. PN/PT là phòng ngủ/phòng tắm; không bao gồm bảy thuộc tính chưa khai thác ổn định.','tab:personal-missing-route')
# EDA now follows the cleaning chapter and emphasizes conditions/support.
s=r'''\chapter{Khám phá dữ liệu}\label{ch:eda}
\section{Phân bố giá, diện tích và đơn giá}
Phân tích dùng tập A sau làm sạch, gồm 7.842 bản ghi trước điền thiếu. Giá trung vị là 3,45 tỷ đồng, P95 là 15,00 tỷ. Diện tích trung vị là 66 m² và đơn giá trung vị là 55,34 triệu đồng/m². Phần đuôi giá dài nên báo cáo cần cả sai số phần trăm và sai số tiền. Các phân vị chỉ mô tả tập dữ liệu, không phải ngưỡng loại bản ghi.
\input{tables/reviewed_v2/numeric_summary}
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth,height=.48\textheight,keepaspectratio]{figures/reviewed_v2/distributions.png}
\caption{Phân bố giá, diện tích, đơn giá và giá tích lũy trên tập A. Trục log giữ toàn bộ giá trị dương.}\label{fig:v2-distributions}
\end{figure}
\section{Cấu trúc thị trường và độ phân tán trong nhóm}
Để so cùng một tập căn, phân tích giữ 5.884 bản ghi có thành phố, quận và dự án xác định, với mỗi nhóm có ít nhất năm bản ghi ở cả ba cấp. Với từng cấp, lấy trung vị log đơn giá của nhóm rồi đo độ lệch tuyệt đối từng căn so với trung vị đó. Trung vị độ lệch là 0,194 ở cấp thành phố, 0,148 ở cấp thành phố--quận và 0,050 ở cấp dự án.

Đây là thống kê mô tả dùng trung vị toàn nhóm, không được đưa vào mô hình hoặc dùng để đánh giá OOF. Các nhóm nhỏ bị loại khỏi phép so này; kết quả không đại diện mọi dự án trong dữ liệu. Trên cùng các bản ghi đủ điều kiện, nhóm dự án có đơn giá tập trung hơn địa bàn rộng, phù hợp với việc ưu tiên dự án khi tạo giá tham chiếu.
'''+fig('spatial_dispersion','Độ lệch tuyệt đối quanh trung vị log đơn giá theo ba cấp, trên cùng 5.884 bản ghi. Nhóm có ít nhất năm bản ghi; thống kê mô tả, không phải đặc trưng OOF.','fig:personal-dispersion','.32')+r'''
\section{Dự án ít dữ liệu và chất lượng giá tham chiếu}
Tập A có 1.077 dự án, trong đó 317 dự án chỉ có một bản ghi và 310 có 2--4 bản ghi. Số bản ghi khác số nhóm tài sản độc lập. Một dự án ít bản ghi vẫn có thể có tham chiếu riêng nếu còn ít nhất một nhóm tài sản hợp lệ trong phần huấn luyện. Khi không còn nhóm phù hợp, bộ tạo giá tham chiếu mở rộng sang thành phố--quận, thành phố rồi toàn tập.

Tham chiếu cùng dự án được dùng cho 7.208 bản ghi, tương đương 91,92\%. Nhóm này có MdAPE của giá tham chiếu là 5,99\%; cấp thành phố--quận là 21,13\% và cấp thành phố là 40,95\%. Nhóm toàn tập chỉ có một bản ghi, nên không dùng để kết luận về chất lượng của cấp này. Giá tham chiếu dưới đây đều được tạo ngoài phần đánh giá; giá của chính căn không tham gia phép tính.
\input{tables/personal_final_v2/reference_tiers}
\input{tables/personal_final_v2/reference_support}
Sai số không giảm đều theo số hỗ trợ. APE trung bình giảm từ 10,27\% ở nhóm một tài sản xuống 8,94\% ở nhóm 10--19, nhưng tăng lên 14,38\% ở nhóm 20+. Khoảng 80,11\% nhóm 20+ dùng tham chiếu dự án, so với 97,91\% ở nhóm 10--19. Phạm vi và thành phần căn khác nhau góp phần vào phép so này; ngay trong cấp dự án, nhóm 20+ cũng không có sai số thấp nhất. Số căn hỗ trợ là thông tin về độ dày dữ liệu, không bảo đảm khớp phân khúc.
\section{Quan hệ cấu trúc căn sau khi đối chiếu dự án}
Trên 7.208 bản ghi có tham chiếu dự án OOF, đặt
\begin{equation}
r_i=\log\!\left(\frac{y_i}{a_i}\right)-\log\!\left(p_i^{\mathrm{ref,OOF}}\right),
\end{equation}
trong đó $y_i$ là giá chào VND, $a_i$ là diện tích m² và $p_i^{\mathrm{ref,OOF}}$ là đơn giá tham chiếu từ phần huấn luyện. $r_i$ đo chênh đơn giá của căn với bối cảnh dự án ngoài mẫu. Phép so này chưa kiểm soát mọi đặc điểm riêng của căn hoặc mọi khác biệt giữa các phần chia.

Tương quan Spearman của log diện tích với log đơn giá là 0,323; với $r_i$ chỉ còn -0,057. Với phòng ngủ, hai hệ số là 0,168 và -0,004; phòng tắm là 0,184 và -0,020. Không thấy quan hệ đơn điệu mạnh của số phòng sau khi đối chiếu giá dự án theo cách này. Điều đó không loại trừ quan hệ phi tuyến hay tương tác mà mô hình cây sử dụng.
'''+fig('unit_conditioned','Diện tích và số phòng so với chênh log đơn giá từ tham chiếu dự án OOF. Đường đỏ là trung vị theo tám nhóm phân vị diện tích. Hộp số phòng chỉ dùng nhóm N ít nhất 30; ẩn điểm ngoài râu, không xóa dữ liệu.','fig:personal-unit-conditioned','.47')+r'''
\section{Vị trí sau khi đối chiếu giá dự án}
Trong cùng nhóm có tham chiếu dự án, khoảng cách tới trung tâm có tương quan Spearman -0,537 với log đơn giá, nhưng chỉ 0,001 với $r_i$. Mật độ tiện ích lần lượt là 0,522 và 0,003; mật độ đường là 0,373 và -0,001; khoảng cách sân bay là -0,280 và 0,004. Phần lớn liên hệ đơn điệu quan sát ở mức toàn nhóm không còn rõ khi đối chiếu giá dự án.

Các hệ số gần 0 không chứng minh GEO vô ích. Địa lý còn liên quan tới việc phân vùng thị trường và các quan hệ phi tuyến; phép so trên chỉ xét liên hệ từng biến với chênh đơn giá theo tham chiếu. Hình GEO chưa đối chiếu dự án được giữ ở phụ lục như mô tả tín hiệu tổng thể.
'''+fig('geo_conditioned','Bốn biến GEO với chênh log đơn giá theo tham chiếu dự án OOF. Dùng các bản ghi có thông tin của từng biến; đường đỏ là trung vị theo tám nhóm phân vị.','fig:personal-geo-conditioned','.47')+r'''
\section{Chất lượng căn tương đồng}
Bộ chọn lấy tối đa năm nhóm tài sản, nhưng số lượng không nói hết chất lượng đối chiếu. Với 7.841 bản ghi có căn được chọn, chia mức tương đồng trung bình thành bốn nhóm phân vị, giữ nguyên các giá trị bằng nhau. Một bản ghi không chọn được căn được báo riêng.
\input{tables/personal_final_v2/comparable_estimate_quality}
MdAPE của giá ước lượng từ căn tương đồng giảm từ 17,08\% ở Q1 xuống 5,61\% ở Q4; độ phân tán đơn giá của các căn cũng giảm. Tuy vậy, số căn hiệu dụng hầu hết gần năm: 7.791 bản ghi nằm trong khoảng trên bốn đến năm. Vì biến này ít thay đổi, không đủ căn cứ kết luận riêng tác động của số căn hiệu dụng. Chương~\ref{ch:error} kiểm tra tiếp việc thông tin này có giúp bộ 52 giảm sai số mô hình hay không.
\section{Thông tin thiếu có tập trung theo nhóm không?}
Thiếu đầu vào được tách khỏi số 0. Không có tiện ích trong bán kính là 0, không phải thiếu vị trí. Bảy thuộc tính tầng, nội thất, pháp lý, hướng căn, hướng ban công, cách đo diện tích và tòa nhà chưa khai thác ổn định được ghi riêng, không coi là nguồn thiếu 100\%.
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth,height=.40\textheight,keepaspectratio]{figures/reviewed_v2/missingness.png}
\caption{Thiếu các đầu vào đang sử dụng và mức cùng thiếu trên 7.842 bản ghi. Mười lăm biến GEO có cùng tập bản ghi thiếu; các thuộc tính chưa khai thác không nằm trong thanh tỷ lệ.}\label{fig:v2-missingness}
\end{figure}
\input{tables/personal_final_v2/missingness_routes}
Thiếu số phòng tập trung ở cách tạo bản ghi: nhóm tách từ tin nhiều căn thiếu phòng ngủ 56,30\% và phòng tắm 100\%, trong khi nhóm xác định cấp căn là 6,77\% và 10,12\%. Với tin nhiều căn, số phòng tắm được giữ thiếu nếu không ghép được riêng cho từng căn; đây không phải bằng chứng rằng tin gốc không ghi phòng tắm.

Thiếu còn khác theo địa bàn. Trong các thành phố có ít nhất 100 bản ghi, Đà Nẵng không có bản ghi thiếu GEO, Hà Nội thiếu 5,85\% và Quảng Ninh thiếu 14,10\%. Hình theo thành phố nằm ở phụ lục. Những khác biệt này gắn với nguồn và cách tạo bản ghi, chưa xác định quan hệ nhân quả với sai số.
\Needspace{8\baselineskip}
\section{Các phát hiện chính}
Trên các bản ghi đủ hỗ trợ để so sánh, dự án là nhóm giá tập trung hơn thành phố và quận. Tham chiếu dự án bao phủ phần lớn tập A, nhưng dữ liệu thưa và giới hạn loại tài sản tham chiếu vẫn cần cấp dự phòng. Số hỗ trợ phải được đọc cùng phạm vi; nhóm nhiều hỗ trợ không luôn có sai số thấp hơn.

Sau khi đối chiếu tham chiếu dự án OOF, quan hệ đơn điệu của số phòng và các biến GEO với chênh đơn giá đều yếu. Chất lượng giá từ căn tương đồng tốt hơn ở nhóm giống nhau hơn, nhưng chưa bảo đảm bộ 52 cải thiện mô hình cuối. Cách tạo bản ghi và địa bàn có mức thiếu khác nhau. Vì vậy, đầu vào ở Chương~\ref{ch:features} cần giữ cả giá tham chiếu, phạm vi, mức hỗ trợ, cấu trúc căn và cột báo thiếu, thay vì chỉ một con số giá hoặc số căn.
'''
write('chapters/ch03_eda.tex',s)
edit('chapters/ch05_features.tex',[
 ('Bộ cơ sở có 34 đặc trưng logic: 22 biến số, một cột báo thiếu quận/huyện và 11 biến phân loại. Trong 22 biến số có ba biến căn hộ, bốn biến hỗ trợ/giá tham chiếu và 15 biến không gian. Biến thành phố/quận được xem là thông tin vị trí; bảy thuộc tính tin chưa khai thác được vẫn có trong danh sách đặc trưng.','Bộ cơ sở gồm 34 trường logic đầu vào: 22 biến số, một cột báo thiếu quận/huyện và 11 biến phân loại. Trong đó bảy trường cấp căn hiện chưa có thông tin đủ ổn định để phân biệt giữa các căn và đang ở trạng thái chưa xác định: tầng, nội thất, pháp lý, hướng căn, hướng ban công, cách đo diện tích và tòa nhà. Trong 22 biến số có ba biến căn hộ, bốn biến hỗ trợ/giá tham chiếu và 15 biến không gian. Số trường logic không phải số cột sau mã hóa.')])
# Detailed older experiments are moved to appendix; same-ID cleaning comparison is kept.
p=r/'chapters/ch07_results.tex';s=p.read_text(encoding='utf8');start=s.index('\\section{Kết quả âm tính và giới hạn suy luận}');historical=s[start:];(d/'historical_experiment_text_before_move.txt').write_text(historical,encoding='utf8');s=s[:start]+r'''\paragraph{Liên hệ với các thử nghiệm trước.}
Các thử nghiệm trước không cho thấy lợi ích ổn định khi bỏ giá tham chiếu hoặc thêm tín hiệu căn tương đồng ở thiết kế ban đầu. Do khác phạm vi dữ liệu và cách xử lý, các giá trị lịch sử không được so trực tiếp với vòng đánh giá cuối. Chi tiết được giữ ở phụ lục.
''';write('chapters/ch07_results.tex',s)
# Quantitative error chapter; new tables replace a largely unsegmented narrative.
p=r/'chapters/ch08_error.tex';s=p.read_text(encoding='utf8');start=s.index('\\section{Phân khúc giá, diện tích và tham chiếu}');end=s.index('\\section{Các căn giá cực đoan có bằng chứng nguồn}')
new=r'''\section{Sai số theo phạm vi và mức hỗ trợ tham chiếu}
\input{tables/personal_final_v2/error_reference_tier}
Khi có tham chiếu dự án, MAPE OOF là 8,15\% và 91,54\% dự báo nằm trong sai số 20\%. Với tham chiếu thành phố--quận, các số tương ứng là 27,41\% và 49,10\%; cấp thành phố là 39,61\% và 37,66\%. Đây là khác biệt quan sát giữa các nhóm, không phải tác động riêng của việc đổi cấp tham chiếu. Căn không có hỗ trợ dự án có thể đồng thời khác phân khúc hoặc thiếu thuộc tính.

Nhóm hỗ trợ 5--9 có MAPE 8,30\%; nhóm 10--19 là 8,35\%; nhóm 20+ là 11,75\%. Không thể dùng số hỗ trợ cao làm bảo đảm dự báo tốt. Giá rất thấp dễ có sai số phần trăm cao vì mẫu số nhỏ; căn giá rất cao có thể chi phối sai số tiền. Bảng đầy đủ theo hỗ trợ nằm ở phụ lục.
\section{Bộ 34 và 52 có khác nhau theo chất lượng căn tương đồng?}
So sánh dùng cùng 7.842 bản ghi, cùng phần chia và cùng tham số ExtraTrees. Đặt $\Delta_i=\mathrm{APE}_{52,i}-\mathrm{APE}_{34,i}$ theo điểm phần trăm; giá trị âm nghĩa là bộ 52 có sai số thấp hơn. Các nhóm phân vị mức tương đồng và các khoảng tỷ trọng dự án được xác định trước khi đọc sai số.
\input{tables/personal_final_v2/comparable_delta}
Nhóm tương đồng Q1 có chênh APE trung bình +0,435 điểm, Q3 là -0,116 điểm và Q4 là +0,003 điểm. Với Q4, bộ 52 có APE thấp hơn ở 49,54\% bản ghi. Giá từ căn tương đồng chính xác hơn khi mức giống nhau cao, nhưng lợi ích tăng thêm cho mô hình cuối không tăng đều. Trong nhóm toàn bộ căn chọn cùng dự án, chênh trung bình chỉ khoảng -0,021 điểm. Chưa có bằng chứng về cải thiện ổn định của bộ 52 chỉ từ các chỉ báo chất lượng này.

Trên toàn tập OOF, bộ 52 thấp hơn ở 3.881 bản ghi và cao hơn ở 3.961 bản ghi; chênh APE trung bình là +0,0975 điểm. Trên tập test, bộ 52 thấp hơn ở 654 bản ghi và cao hơn ở 575 bản ghi; chênh trung bình là -0,0843 điểm. Test chỉ dùng để mô tả kết quả đã chốt. Không chọn lại đặc trưng hoặc mô hình từ các nhóm sai số.
'''
s=s[:start]+new+s[end:];start=s.index('\\section{ExtraTrees với hai bộ đầu vào}');s=s[:start]
s=s.replace('So sánh có/không thiếu phòng không chứng minh thiếu là nguyên nhân sai; nguồn và phân khúc có thể khác nhau đồng thời.','Nhóm thiếu GEO có MAPE OOF 16,37\\%, so với 9,56\\% ở nhóm có GEO. Nhóm thiếu dự án có MAPE 27,68\\%, so với 9,34\\% khi có thông tin. Với phòng ngủ, hai mức là 11,66\\% và 9,65\\%. Nhóm thiếu thông tin có sai số quan sát cao hơn trong dữ liệu hiện có; nguồn và phân khúc khác nhau đồng thời, nên không kết luận thiếu thông tin làm sai số tăng.')
write('chapters/ch08_error.tex',s)
# Note immediately alongside reference group share; no change to SHAP computation.
p=r/'chapters/ch09_shap.tex';s=p.read_text(encoding='utf8');needle='Giá tham chiếu chiếm 70,30\\%';assert needle in s;pos=s.index('\n',s.index(needle));s=s[:pos]+ '\n\nTỷ trọng lớn của nhóm giá tham chiếu không đến từ việc giá của dòng đang dự báo tham gia vào phép tính tham chiếu; các giá tham chiếu trong phân tích OOF chỉ được tạo từ phần huấn luyện tương ứng.'+s[pos:];write('chapters/ch09_shap.tex',s)
# Supplemental facts and selected figures, never a full artifact dump.
p=r/'appendices/technical_appendix.tex';s=p.read_text(encoding='utf8');s+=r'''
\section{Các thử nghiệm trước và phạm vi rà nguồn}
Ở tập 7.023 bản ghi trước vòng cuối, mô hình cơ sở đạt MAPE 10,874\%; mô hình thêm 18 biến tương đồng đạt 10,924\%, chênh +0,049685 điểm phần trăm. Khoảng tin cậy bootstrap theo nhóm chứa 0. Thử nghiệm không dùng giá tham chiếu và ứng viên tương đồng ban đầu không cải thiện so với phương án cơ sở cùng thời điểm. Các số này thuộc phạm vi khác, không phải phép so trực tiếp với tập A hiện tại.

Đợt rà 113 bản ghi tách căn thuộc nhóm dữ liệu bổ sung trước làm sạch, từ 40 tin. Có 99 trường hợp nguồn hỗ trợ, bốn trường hợp cần sửa giá, tám chưa đủ bằng chứng và hai ngoài phạm vi. Không có mã nào trong nhóm 254 bản ghi tách căn của tập A. Tập B hiện giữ 102 mã từ đợt rà 113. Các phạm vi và thời điểm khác nhau nên không cộng 254 với 113 để suy ra số căn duy nhất.
\section{Phân tích bổ sung theo nhóm}
\input{tables/personal_final_v2/error_reference_support}
'''+fig('comparable_delta','Chênh APE OOF của ExtraTrees-52 và ExtraTrees-34 theo bốn chỉ báo chất lượng căn tương đồng. Trung bình và trung vị có thể khác chiều; các nhóm N nhỏ không đủ để kết luận chắc chắn.','fig:personal-comparable-delta','.46')+fig('missingness_city','Thiếu đầu vào theo thành phố có ít nhất 100 bản ghi. Không gồm bảy thuộc tính chưa sử dụng ổn định; tỷ lệ là mô tả theo nhóm.','fig:personal-missing-city','.4')+r'''
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth,height=.46\textheight,keepaspectratio]{figures/reviewed_v2/geo_relationships.png}
\caption{Quan hệ GEO với đơn giá chưa đối chiếu dự án. Hình mô tả tín hiệu tổng thể; các hệ số sau đối chiếu tham chiếu dự án được trình bày ở Chương~\ref{ch:eda}.}\label{fig:personal-raw-geo}
\end{figure}
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth,height=.32\textheight,keepaspectratio]{figures/reviewed_v2/extratrees_34_52_parallel.png}
\caption{Phân bố APE của ExtraTrees với bộ 34 và 52 trên cùng bản ghi OOF và test.}\label{fig:personal-extra-parallel}
\end{figure}
''';write('appendices/technical_appendix.tex',s)
# Make the input-flow figure useful as a section figure, rather than a lone final float.
p=r/'chapters/ch05_features.tex';s=p.read_text(encoding='utf8');match=re.search(r'\n\\begin\{figure\}\[htbp\].*?model_input_flow\.png.*?\\end\{figure\}',s,re.S);assert match
flow=match.group(0);s=s[:match.start()]+s[match.end():];insert=s.index('\\section{Diện tích, giá tham chiếu');s=s[:insert]+flow+'\n\\FloatBarrier\n'+s[insert:];write('chapters/ch05_features.tex',s)
print('Updated current personal source: cleaning precedes conditional EDA; quantitative error chapter; all frozen metrics preserved.')
