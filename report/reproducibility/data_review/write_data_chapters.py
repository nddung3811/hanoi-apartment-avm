"""Write report narrative and tables from verified inventories and frozen EDA."""
from pathlib import Path
import json,re,csv
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'report';D=R/'data/deep_eda_v1'
facts=json.loads((D/'key_findings.json').read_text(encoding='utf8'))
assets=pd.read_csv(D/'figure_manifest.csv').set_index('figure_id')
def fig(name,caption=None,wide=False):
    row=assets.loc['deep-'+name];cap=(caption or row['finding'])+f" Phạm vi: {row['population']}; N={int(row['N']):,}."
    cap=cap.replace('DEV_A final development','tập phát triển cuối').replace('historical DEV 8,075 before flag exclusion','tập phát triển trước loại cờ').replace('source/history/final development','các mốc dữ liệu nguồn và phát triển').replace('N=7,972','N=7.972').replace('N=8,075','N=8.075').replace('N=11,495','N=11.495')
    cap=tex(cap)
    b='\n'+r'\begin{figure}[htbp]\centering'+'\n'+r'\includegraphics[width=0.98\linewidth,height=0.65\textheight,keepaspectratio]{'+row['report_file']+'}\n'+r'\caption{'+cap+r'}\label{fig:deep-'+name+'}\n'+r'\end{figure}'+'\n'
    return '\n'+r'\begin{landscape}'+'\n'+b+r'\FloatBarrier\end{landscape}'+'\n' if wide else b
def tex(x):
    text=str(x)
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','_':r'\_\allowbreak{}','#':r'\#','$':r'\$','{':r'\{','}':r'\}'}
    return re.sub(r'[\\&%_#$\{\}]',lambda m:mapping[m.group()],text)
def table(path,title,label,headers,rows,widths):
    header_names={'Order':'STT','Công thức/transform':'Công thức/biến đổi','Missing handling':'Xử lý thiếu','Stage':'Bước','Grain':'Đơn vị bản ghi','Transformation':'Xử lý','Row count':'Quy mô','Verified':'Kiểm chứng','Variable/group':'Biến/nhóm','Missing rate':'Thiếu (%)','Treatment':'Xử lý','Median':'Trung vị'}
    headers=[tex(header_names.get(x,x)) for x in headers]
    text=r'\begingroup\small\setlength{\tabcolsep}{3pt}'+'\n'+r'\begin{longtable}{'+''.join('p{'+str(w)+r'\textwidth}' for w in widths)+'}\n'+r'\caption{'+title+r'}\label{'+label+r'}\\'+'\n'+r'\toprule '+' & '.join(headers)+r' \\ \midrule'+'\n'+r'\endfirsthead'+'\n'+r'\toprule '+' & '.join(headers)+r' \\ \midrule\endhead'+'\n'
    for row in rows:text+=' & '.join(tex(v) for v in row)+r' \\'+'\n'
    text+=r'\bottomrule\end{longtable}\endgroup'+'\n';path.write_text(text,encoding='utf8')
pre=pd.read_csv(R/'preprocessing_contract.csv')
table(R/'tables/data_preprocessing_summary.tex','Từ trường nguồn đến đầu vào mô hình.','tab:data-preprocess',['Trường','Xử lý đã áp dụng','Đầu vào mô hình'],pre[['Trường nguồn','Xử lý','Biến mô hình']].values.tolist(),[.17,.41,.32])
qc=[['Giá/diện tích thiếu hoặc không hợp lệ','Kiểm tra hữu hạn và >0','Không nhận vào DEV; không điền nhãn','Điều kiện admission, không phải ngưỡng EDA'],['Số phòng/GEO thiếu','Null và cột báo thiếu','Median fit, scaler và indicator; zero giữ là giá trị','750 thiếu phòng ngủ; 1.142 thiếu phòng tắm; 322 thiếu GEO'],['Tổng giá/đơn giá/đơn vị','Code semantics và đối chiếu nguồn','Chỉ sửa giá khi nguồn hỗ trợ duy nhất','Không suy số tiền từ khoảng giá hoặc khoản trả góp'],['Tin nhiều căn/ghép giá–diện tích','Tuple/source_row + review 113 bản ghi','Giữ 99; sửa 4; tách 8 chưa rõ +2 ngoài phạm vi','Không tự coi first price/first area là cùng căn'],['Tin trùng/cùng tài sản','Identity edges MATCH/DISTINCT/POSSIBLE','Union MATCH; giữ nhóm cùng fold; không gộp POSSIBLE','7.723 cluster; 58 cluster nhiều listing ở DEV cuối'],['Cờ đơn giá theo thành phố','Cờ robust MAD đã có trước mô hình','Loại đúng 40 theo quyết định chủ dữ liệu','8.075 →8.035; không sửa giá hoặc tune threshold'],['Nhánh phục hồi chưa kiểm tra hết','Provenance và giới hạn thời gian','1.002 bản ghi giữ nghiên cứu/mở rộng','Không kết luận toàn bộ là invalid từ sai số mô hình']]
table(R/'tables/data_quality_actions.tex','Phát hiện, xử lý và kết quả kiểm soát dữ liệu.','tab:data-quality-actions',['Vấn đề','Phát hiện','Xử lý','Kết quả'],qc,[.19,.22,.24,.25])
summary=pd.read_csv(R/'eda_summary_statistics.csv').set_index('Variable')
statrows=[]
for c,unit,scale in [('asking_price_vnd','tỷ VND',1e9),('area_m2','m²',1),('ppsqm_million','triệu VND/m²',1),('bedrooms','phòng',1),('bathrooms','phòng',1)]:
    row=summary.loc[c];statrows.append([{'asking_price_vnd':'Giá chào','area_m2':'Diện tích','ppsqm_million':'Đơn giá','bedrooms':'Phòng ngủ','bathrooms':'Phòng tắm'}[c],unit]+[f'{row[k]/scale:.2f}'.replace('.',',') for k in ['P1','Median','P95','P99']]+[str(int(row['N']-row['Valid_N']))])
table(R/'tables/data_numeric_summary.tex','Phân vị của các biến chính trong 7.972 bản ghi; tính trước điền thiếu.','tab:data-numeric-summary',['Biến','Đơn vị','P1','Trung vị','P95','P99','Thiếu'],statrows,[.14,.16,.10,.11,.10,.10,.09])
units=pd.read_csv(D/'multi_unit_source_example.csv');table(R/'tables/data_multi_unit_example.tex','Ba căn cùng tin 43807537 được nguồn hỗ trợ; giữ riêng cặp giá–diện tích.','tab:data-unit-example',['Căn trong tin','Diện tích (m²)','Giá (tỷ VND)','Đoạn bằng chứng (byte)'],[[i+1,f'{r.area_m2:.2f}'.replace('.',','),f'{r.price_vnd/1e9:.2f}'.replace('.',','),f'{r.start}–{r.end}'] for i,r in enumerate(units.itertuples())],[.17,.22,.22,.26])
types=pd.read_csv(D/'observation_subtype_composition.csv')
type_names={'confirmed_unit':'Căn theo cặp giá–diện tích đã xác nhận ở bước tạo dữ liệu','extracted_unit':'Căn tách từ tin nhiều căn','listing_form_proxy':'Cặp lấy theo biểu mẫu tin','uncertain_form_proxy':'Cặp theo biểu mẫu còn bất định'}
table(R/'tables/data_record_grain.tex','Loại bản ghi của tập phát triển cuối; nhãn upstream không là chứng nhận ngữ nghĩa độc lập.','tab:data-record-grain',['Loại bản ghi','N','Thiếu phòng ngủ','Thiếu phòng tắm'],[[type_names[r.observation_subtype],r.N,r.bed_missing_n,r.bath_missing_n] for r in types.itertuples()],[.45,.09,.18,.18])
numericmissing=[['Số phòng và GEO','NaN; zero là giá trị hợp lệ','Median phần huấn luyện → StandardScaler; thêm indicator từng biến'],['Biến tham chiếu/tương đồng','Không có số phù hợp → NaN; count có thể bằng 0','Cùng cách xử lý số; giá tham chiếu chỉ tạo từ fit'],['City/district và fallback','Thiếu → UNKNOWN','One-hot fit-only; loại mới → tất cả cột của biến bằng 0'],['Project','Thiếu → UNKNOWN; support <5 cluster → RARE_PROJECT','Ngưỡng cố định theo fit; encoder fit-only'],['Bảy thuộc tính tin','Adapter khóa None → UNKNOWN','Giữ trong logical contract; chỉ có một mức UNKNOWN'],['Biến hoàn toàn thiếu trong fit','Không có trung vị','Giữ cột, điền 0; indicator=1 cho giá trị thiếu']]
table(R/'tables/data_missing_treatment.tex','Xử lý thiếu theo từng nhóm biến.','tab:data-missing-treatment',['Nhóm','Biểu diễn thiếu','Xử lý đã áp dụng'],numericmissing,[.22,.30,.38])
pd.DataFrame(qc,columns=['Vấn đề','Phát hiện','Xử lý','Kết quả']).to_csv(D/'table_quality_actions.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(numericmissing,columns=['Nhóm','Biểu diễn thiếu','Xử lý']).to_csv(D/'table_missing_treatment.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(statrows,columns=['Biến','Đơn vị','P1','Trung vị','P95','P99','Thiếu']).to_csv(D/'table_numeric_summary.csv',index=False,encoding='utf-8-sig')
c2=r'''\chapter{Dữ liệu và quy trình tiền xử lý}\label{ch:data}
\section{Nguồn dữ liệu và đơn vị bản ghi}
Dữ liệu nguồn gồm 11.228 tin rao trên Batdongsan, tạo thành 11.495 bản ghi giá--diện tích. Một tin không luôn tương ứng với một căn: tin nhiều căn có thể tạo nhiều bản ghi. Mỗi bản ghi giữ mã căn quan sát, mã tin nguồn và mã nhóm bất động sản để truy nguyên và chia dữ liệu.

Trang nguồn được lưu cùng dấu vết thu thập. Có 10.878 bản ghi dùng thời điểm từ chương trình thu thập; 617 bản ghi dùng thời điểm sửa tệp lưu thay thế. Thời điểm sửa tệp không phải ngày đăng tin. Dữ liệu cuối gồm 7.972 bản ghi phát triển và 1.242 bản ghi kiểm tra lịch sử.

Giá cuối dùng đơn vị VND, diện tích dùng m². Giá chào là nhãn, không phải một cột đầu vào của căn cần dự báo. Mã tin và nhóm tài sản dùng để kiểm tra trùng/rò rỉ, không được mã hóa thành đặc trưng giá.

Trang HTML là dữ liệu thô. Bản ghi đã parse giữ riêng chuỗi giá, giá VND, diện tích m², nội dung mô tả, địa chỉ, thuộc tính căn và các trường truy nguyên như phiên bản parser, cảnh báo, trường nguồn. Parser hiện có chỉ lấy phần tin chính, tránh giá/diện tích của các thẻ gợi ý. Cấu trúc lớp bản ghi được lưu trong raw\_listing\_schema.csv; không coi một số đã parse là giá trị được nguồn xác nhận.

Tập cuối có 6.010 bản ghi loại confirmed, 284 bản ghi tách từ tin nhiều căn và 1.678 bản ghi dạng biểu mẫu/proxy. Các tên loại phản ánh đường tạo dữ liệu, chưa là kết luận chất lượng của lượt báo cáo này.
\input{tables/data_record_grain.tex}
\section{Tách căn và chuẩn hóa giá--diện tích}
Code xử lý phân biệt tổng giá, giá trên mỗi mét vuông, giá thương lượng, giá khởi điểm và khoảng giá. Các trạng thái này được lưu trước khi xét điều kiện nhận dữ liệu. Số tiền theo tỷ hoặc triệu được chuyển về VND; một giá trị số lấy được từ văn bản chưa đủ chứng minh đó là tổng giá của căn.

Một tin có thể chứa nhiều cặp giá--diện tích. Các cặp được tách thành bản ghi riêng, có dòng nguồn và bằng chứng ghép cùng căn. Ví dụ tin 43807537 có ba căn 50,61 m²/3,30 tỷ, 56 m²/3,35 tỷ và 121 m²/6,20 tỷ. Bằng chứng của từng căn đã được kiểm tra theo đoạn nguồn lưu; Bảng~\ref{tab:data-unit-example} ghi các cặp riêng. Lấy giá đầu tiên với diện tích thứ hai sẽ tạo một căn không có bằng chứng trong nguồn.
\input{tables/data_multi_unit_example.tex}
Số phòng ngủ của bản ghi tách từ tin nhiều căn chỉ được lấy khi cấu hình căn ghi rõ. Số phòng tắm của loại bản ghi này được giữ thiếu, thay vì lấy số chung của toàn tin. Diện tích thông thủy và tim tường không được tự quy đổi nếu thiếu bằng chứng về cách đo.

Rà soát nguồn đã xác nhận bốn giá bị trích sai. Tuy nhiên, chưa có dấu vết chạy theo từng bản ghi để chứng minh chính xác bộ tạo tuple hoặc đoạn code nào đã tạo sai số tiền. Phần này được ghi chưa kiểm chứng ở inventory; không coi việc đọc helper hiện tại là bằng chứng nguyên nhân của dữ liệu lịch sử.
\section{Dự án, địa chỉ, vị trí và liên kết tài sản}
Dự án được nối bằng bằng chứng liên kết dự án trên trang nguồn. Tên và tên khác được lưu để đối chiếu; tên gần giống nhau không đủ để tự gộp dự án. City/district được giữ theo bản ghi đã chuẩn hóa. Nghiên cứu đối chiếu địa giới hành chính phiên bản 0.2 chưa được áp dụng vào mô hình cuối.

Tọa độ và dữ liệu không gian được nối qua mã bản ghi/mã tin cùng thông tin nguồn. Tọa độ dự án hoặc tòa nhà chỉ được dùng khi nhận diện có căn cứ. Các biến không gian gồm khoảng cách tới sáu loại vị trí, số tiện ích trong bán kính, mật độ tiện ích, độ đa dạng tiện ích và mật độ đường. Không có tọa độ hợp lệ hoặc thiếu lớp dữ liệu thì giá trị GEO được giữ thiếu. Số tiện ích bằng 0 được giữ bằng 0.

Độ đa dạng tiện ích dùng entropy chuẩn hóa; mật độ tiện ích là số điểm trên diện tích tìm kiếm, mật độ đường là độ dài trên diện tích. Dữ liệu OSM và điểm trung tâm đã được ghim. GEO được bổ sung độc lập với giá, trước khi chia dữ liệu mô hình.

Khoảng cách tới trung tâm chính là khoảng cách tới điểm gần nhất trong danh sách có nhãn primary, không mặc định là trung tâm hành chính của thành phố ghi trên tin. Các khoảng cách tới đường, sân bay, hồ, sông và bờ biển cũng là khoảng cách không gian từ lớp đã lưu, không phải thời gian di chuyển. Kiểm tra GEO parity xác nhận cùng cách materialize giữa các tập, chưa là kiểm định độc lập độ đúng của mọi tọa độ dự án.

Liên kết tài sản phân biệt cặp đã xác nhận cùng căn, khác căn và chưa chắc chắn. Các cặp xác nhận cùng căn được nối thành nhóm. Tập cuối có 7.800 mã tin và 7.723 nhóm tài sản; 58 nhóm có nhiều mã tin. Nhiều căn thuộc cùng tin chưa chứng minh tin đăng lại, nhưng các bản ghi cùng tin vẫn phải giữ chung khi chia fold.

Có 49 tin chứa nhiều bản ghi; 47 tin có nhiều giá trị diện tích. Nhóm tài sản trong dữ liệu là đơn vị liên kết phục vụ chống rò rỉ, không đảm bảo mỗi nhóm là đúng một căn vật lý. Cả ReferenceIndex và V6 lấy một đại diện mỗi nhóm, tránh để một tin nhiều căn lặp lại quá nhiều trong danh sách tham chiếu.
'''+fig('cluster_structure','Cấu trúc nhóm tài sản trong tập phát triển. Trục số nhóm dùng log để nhìn được cả nhóm đơn lẻ và nhóm nhiều bản ghi.')+r'''
\section{Dữ liệu thiếu và hình dạng sau xử lý}
Giá và diện tích bắt buộc hữu hạn, dương; nhãn không được điền bằng trung vị. Số phòng và GEO được phép thiếu. Trong tập cuối, 750 bản ghi thiếu phòng ngủ, 1.142 thiếu phòng tắm và 322 thiếu nhóm GEO đang dùng.

Nguồn thiếu và thiếu do bộ đầu vào là hai việc khác nhau. Bảy trường gồm tầng, nội thất, pháp lý, hướng căn, hướng ban công, cách đo diện tích và tòa nhà được adapter khóa về thiếu. Sau ánh xạ chúng đều là UNKNOWN. Vì vậy, tỷ lệ UNKNOWN của bảy cột trong ma trận không được dùng để kết luận nguồn không có thông tin.
\input{tables/data_missing_treatment.tex}
Các tham số trung vị, trung bình/độ lệch chuẩn và danh sách loại của encoder được học trên phần huấn luyện mỗi fold. Với full-fit cuối, chúng được học trên 7.972 bản ghi phát triển. Tập kiểm tra chỉ dùng bộ transform đã lưu. Một loại phân loại chưa từng thấy được mã hóa bằng các cột 0 của biến đó, không tự tạo cột mới.

Trước tiền xử lý theo fold, bộ cơ sở là ma trận logic 34 cột. Sau điền thiếu, chuẩn hóa và mã hóa, số cột thay đổi theo danh sách loại của phần huấn luyện. Chi tiết ma trận cuối và bộ mở rộng được trình bày ở Chương~\ref{ch:features}.

Các bản ghi phát triển không có cùng số trường metadata: nhánh gộp thêm chỉ mang các covariate và GEO đã xét, trong khi nhánh trusted còn nhiều trường truy nguyên. Adapter chỉ lấy các trường đã chốt để tạo ma trận chung; số trường của một JSON record không được dùng làm số đặc trưng mô hình. Thống kê schema và mức hiện diện của từng trường được lưu riêng.
'''
c3=r'''\chapter{Khám phá dữ liệu}\label{ch:eda}
\section{Giá, diện tích và phần đuôi phân bố}
Chương này dùng 7.972 bản ghi phát triển đã đóng băng. Giá trung vị 3,50 tỷ VND, P95 15,50 tỷ và P99 32,929 tỷ. Giá lớn nhất 250 tỷ vẫn nằm trong thống kê, không bị cắt để biểu đồ đẹp hơn. Phân vị và mức thiếu được tính trước khi điền dữ liệu.
\input{tables/data_numeric_summary.tex}
'''+fig('core_distributions','Phân bố giá, diện tích và đơn giá. Trục x log giữ toàn bộ giá trị dương; số liệu gốc không bị cắt.',wide=True)+r'''
Diện tích trung vị 66 m², P99 khoảng 215,29 m², lớn nhất 599 m². Đơn giá trung vị 55,56 triệu VND/m²; P99 khoảng 217,95 triệu. Các giá trị ở đuôi là bằng chứng về phân bố, chưa phải nhãn dữ liệu sai. Mô hình cuối đã dùng log giá và log diện tích; lượt EDA này không thay đổi các phép biến đổi đó.
\section{Số phòng, diện tích và giá}
Số phòng ngủ trung vị là hai. Có 4.102 căn ghi hai phòng ngủ và 750 căn chưa có số phòng. Các hộp dưới dùng nhóm có ít nhất 30 bản ghi; số bản ghi được ghi trên trục. Điểm ngoài râu bị ẩn để đọc hộp, nhưng vẫn được giữ khi tính phân vị và các bảng thống kê.
'''+fig('structural_relationships','Diện tích, giá tổng và đơn giá theo phòng ngủ. Cả ba đại lượng được xem riêng; nhiều phòng ngủ không tự đồng nghĩa đơn giá cao.',wide=True)+r'''
Diện tích có Spearman 0,741 với log giá tổng, nhưng chỉ 0,336 với đơn giá. Hai mối liên hệ này khác nhau: căn lớn thường có tổng giá cao hơn, còn đơn giá chịu ảnh hưởng của vị trí và phân khúc. Nhóm căn cùng diện tích vẫn có nhiều mức giá.
'''+fig('area_price','Diện tích và giá tổng: nền màu thể hiện mật độ bản ghi; đường đỏ là trung vị theo mười nhóm phân vị.')+fig('area_ppsqm','Diện tích và đơn giá: xem riêng phần giá trên mỗi mét vuông, thay vì dùng giá tổng để suy ra đơn giá.')+r'''
Các biểu đồ phòng tắm và diện tích nằm trong phụ lục. Số phòng thiếu không được gán bằng 0 khi thống kê. Bảy bản ghi ghi 0 phòng ngủ được giữ riêng; không coi chúng là missing chỉ vì bằng 0.
\section{Khác biệt theo thành phố, quận và dự án}
Trong các thành phố có nhiều bản ghi được trình bày, đơn giá trung vị ở Hà Nội khoảng 81,94 triệu VND/m², TP. Hồ Chí Minh 75,00 triệu, Đà Nẵng 67,17 triệu và Bình Dương 42,68 triệu. So sánh đơn giá theo khu vực giúp phân biệt quy mô căn với mặt bằng giá địa phương.
'''+fig('ppsqm_city','Đơn giá theo các thành phố có nhiều dữ liệu. Hộp dùng toàn bộ giá trị hợp lệ; râu 1,5 IQR, ẩn điểm ngoài râu; trục y log.')+fig('ppsqm_district','Đơn giá theo mười nhóm thành phố–quận/huyện có nhiều bản ghi. Ghép city với district để không gộp các quận trùng tên.')+r'''
Tập có 1.087 dự án được nhận diện và 218 bản ghi thiếu mã dự án. Có 321 dự án chỉ có một bản ghi, 312 dự án có 2--4 bản ghi và 69 dự án có đúng năm bản ghi. Đây là mức hỗ trợ mô tả trên toàn tập, khác số nhóm tham chiếu sẵn có trong một fold.
'''+fig('project_support','Phân bố số bản ghi theo dự án. N của hình là số dự án, không phải số căn.')+r'''
FourS Tower có 134 bản ghi, đơn giá trung vị khoảng 49,08 triệu VND/m²; Sun Urban City có 120 bản ghi, khoảng 28,11 triệu; Capital Square có 80 bản ghi, khoảng 84,67 triệu. Hình tiếp theo chỉ dùng dự án có ít nhất 30 bản ghi. Bảng đầy đủ lưu trung vị, IQR và city/district của từng dự án.
'''+fig('ppsqm_project','Đơn giá tại mười dự án có nhiều dữ liệu. Tên, mã dự án, N và IQR đầy đủ nằm trong bảng điện tử; trục y log.')+r'''
\section{Vị trí và mức thiếu thông tin}
Sáu biến đại diện được chọn theo độ phủ, độ biến thiên và ý nghĩa: khoảng cách tới trung tâm, đường lớn, sân bay, mật độ tiện ích, mật độ đường và số trung tâm thương mại. Chọn biến để mô tả không thay đổi bộ đầu vào của mô hình.

Trên toàn tập, Spearman giữa khoảng cách tới trung tâm và đơn giá là -0,543; giữa mật độ tiện ích và đơn giá là +0,515. Các quan hệ chưa kiểm soát khác biệt thành phố/dự án. Đường trung vị theo nhóm phân vị giúp đọc xu hướng mà không bị một vài điểm giá cao che hết dữ liệu.

Khi tính riêng từng thành phố, khoảng cách tới trung tâm và đơn giá có Spearman -0,722 ở TP. Hồ Chí Minh, -0,467 ở Hà Nội và +0,041 ở Khánh Hòa. Quan hệ toàn tập không được áp thành cùng một quy luật cho mọi địa phương; bảng điện tử giữ đủ kết quả theo thành phố và N.
'''+fig('geo_relationships','Sáu biến vị trí và đơn giá. Đường đỏ là trung vị theo tám nhóm phân vị; trục đơn giá log. Không diễn giải tương quan là nhân quả.',wide=True)+r'''
Độ phủ 15 biến GEO là 95,96\%. Các trường GEO thiếu đồng thời ở 322 bản ghi. Các trường số phòng thiếu không trùng hoàn toàn với GEO; phần chênh số phòng giữa căn và căn tương đồng còn phụ thuộc hồ sơ các căn được chọn.
'''+fig('missing_pattern','Trái: tỷ lệ NaN và UNKNOWN trong ma trận logic. Phải: tỷ lệ hai trường đồng thời thiếu. Bảy thuộc tính bị khóa UNKNOWN được phân biệt với missing nguồn.',wide=True)+r'''
Mức thiếu được lưu ở hai lớp. Lớp nguồn chỉ đối chiếu được 7.023 bản ghi trusted trong materialization đã ghim; không gán tỷ lệ nguồn của chúng cho 949 bản ghi gộp thêm. Lớp ma trận logic được thống kê đủ 7.972 bản ghi. Không có bằng chứng để đổi một giá trị thiếu thành “không áp dụng” nếu nguồn không ghi trạng thái đó.
\section{Tham chiếu và các căn tương đồng}
Có 7.319 bản ghi có giá tham chiếu cùng dự án, 574 dùng quận/huyện, 78 dùng thành phố và một dùng toàn tập. Giá tham chiếu trực tiếp, trước điều chỉnh của mô hình, có MAPE ngoài fold 11,347\%.

Theo phạm vi, tham chiếu cùng dự án có MAPE 9,079\%; quận/huyện 34,430\%; thành phố 54,274\%. Nhóm thành phố có 78 bản ghi; nhóm toàn tập chỉ một bản ghi và không đủ để so sánh mức sai số chung. Đây là sai số của giá tham chiếu, không phải của mô hình cuối.
'''+fig('reference_analysis','Giá tham chiếu ngoài fold, số căn hỗ trợ và phạm vi dự phòng. Mỗi giá tham chiếu chỉ lấy từ phần huấn luyện tương ứng.',wide=True)+r'''
Nhóm có từ 30 căn hỗ trợ có MAPE tham chiếu khoảng 16,973\%, cao hơn nhóm 10--29 căn khoảng 9,362\%. Số căn lớn chưa đảm bảo tham chiếu phù hợp; nhóm có hỗ trợ lớn có thể đang dùng khu vực rộng. Các bảng lưu đồng thời phạm vi và số căn để tránh suy rằng thêm hỗ trợ luôn giảm sai số.

V6 chọn đủ năm căn cho 7.939/7.972 bản ghi. Trung vị số căn hiệu dụng khoảng 4,998, nhưng mức tương đồng và tỷ trọng cùng dự án còn khác nhau giữa các căn. Hình và hồ sơ căn tương đồng chi tiết được trình bày ở Chương~\ref{ch:features}.

\medskip\noindent\fbox{\begin{minipage}{0.93\linewidth}
\textbf{Các phát hiện chính từ EDA}
\begin{itemize}[leftmargin=1.3em,itemsep=2pt]
\item Giá có đuôi dài: trung vị 3,50 tỷ; P99 32,929 tỷ VND.
\item Diện tích liên hệ mạnh hơn với giá tổng (0,741) so với đơn giá (0,336).
\item Đơn giá khác nhau giữa thành phố và giữa các dự án có đủ dữ liệu.
\item 633/1.087 dự án có không quá bốn bản ghi; cần giữ mức hỗ trợ và phạm vi tham chiếu.
\item 322 bản ghi thiếu đồng thời GEO; bảy thuộc tính bị khóa UNKNOWN là một trạng thái khác.
\item Tham chiếu cùng dự án có sai số thấp hơn nhóm dùng phạm vi rộng trong tập này.
\item Số căn hỗ trợ lớn chưa đảm bảo tham chiếu phù hợp với căn cần dự báo.
\end{itemize}
\end{minipage}}
'''
c4=r'''\chapter{Làm sạch và kiểm soát chất lượng}\label{ch:quality}
\section{Điều kiện nhận dữ liệu và trường hợp cần kiểm tra}
Điều kiện nhận dữ liệu yêu cầu giá và diện tích hữu hạn, dương. Các mâu thuẫn rõ như diện tích không thuộc căn, thiếu giá tổng hoặc giá khoảng không ghép được với căn bị từ chối. Bản ghi tách từ tin nhiều căn phải có tuple hợp lệ, dòng nguồn và cặp giá--diện tích trùng với giá trị nhận vào.

Một số bản ghi từ nhánh chất lượng proxy hoặc đã bị tách ra có thể được nhận theo chính sách phục hồi đã chốt. Việc nhận lại không đồng nghĩa mọi ngữ nghĩa của nguồn đã được kiểm chứng. Bảng dưới phân biệt phát hiện, hành động và kết quả.
\input{tables/data_quality_actions.tex}
\section{Đơn giá bất thường theo thành phố}
Cờ robust đã được định nghĩa trước mô hình, trên log10 đơn giá theo từng thành phố. Thành phố có ít nhất 30 bản ghi mới được tính; công thức là $z=0{,}6745(\log_{10}(p/a)-m_c)/MAD_c$. Cờ được bật khi $|z|\geq5$.

Biểu đồ dùng đúng giá trị z đã lưu trong audit, không tính lại median/MAD trên tập cuối. Ngưỡng toàn quốc đơn giản dễ trộn lẫn khác biệt mặt bằng giá giữa thành phố. Ngay cả cờ theo thành phố cũng chỉ là dấu hiệu rà soát; quyết định loại đúng 40 bản ghi đã có được chủ dữ liệu phê duyệt.
'''+fig('preexisting_robust_signal','Cờ đơn giá theo thành phố ở 8.075 bản ghi trước loại cờ. Trục z chỉ hiển thị [-15,15]; mọi giá trị ngoài khoảng vẫn lưu trong CSV. Dấu cờ không tự chứng minh dữ liệu sai.',wide=True)+r'''
Không winsorize giá/diện tích trong pipeline mô hình cuối. Ngưỡng cờ chất lượng và ngưỡng N tối thiểu để vẽ boxplot có mục đích khác nhau; ngưỡng trình bày không loại bản ghi khỏi mô hình.
\section{Đối chiếu nguồn và hiệu chỉnh}
Trong nhánh dữ liệu phục hồi lịch sử, rà soát toàn bộ 113 bản ghi tách từ tin nhiều căn xác nhận 99 cặp được nguồn hỗ trợ, bốn lỗi giá, tám chưa đủ bằng chứng và hai ngoài phạm vi căn hộ. Bốn thay đổi là 2,00→2,85; 14,00→14,80; 3,00→3,20 và 5,00→5,80 tỷ VND. Mười trường hợp còn lại được tách để rà soát.

Các giá mới có bằng chứng gắn với đúng căn và diện tích; giá nguồn thô không bị sửa. Giá xấp xỉ, đầu mút của khoảng giá hoặc khoản thanh toán không được tự biến thành một giá tổng chính xác. Bảng~\ref{tab:corrections} lưu mã bản ghi và giá cũ/mới; hồ sơ điện tử có hash cùng vị trí byte của đoạn nguồn.

Phạm vi 113 bản ghi lịch sử không đồng nghĩa toàn bộ 284 bản ghi extracted trong tập phát triển cuối đã được review nguồn theo cùng cách. Báo cáo không gán nhãn source-verified cho toàn bộ các bản ghi này.

Nhánh phục hồi có lỗi giá mà bước admission trước đó chưa bắt được. Việc hiệu chỉnh không chứng minh toàn bộ nhánh này sai dữ liệu. Sau hiệu chỉnh, nhóm còn lại vẫn có MAPE 16,032\% và bias +6,732 điểm phần trăm trong thí nghiệm lịch sử; các số này được giữ làm kết quả điều tra, không dùng để gán nhãn invalid.
\section{Các mốc dữ liệu sau xử lý}
Từ 11.495 bản ghi nguồn, 9.299 bản ghi được chuẩn bị trong phạm vi development an toàn; 8.075 được nhận theo chính sách. Áp dụng cờ đã có giữ 8.035; sửa bốn giá và tách mười bản ghi còn 8.025.
'''+fig('quality_waterfall','Các mốc dữ liệu và thay đổi số lượng. Bốn giá sửa không làm giảm N; mốc cuối gộp thêm 949 bản ghi phát triển.')+r'''
Phạm vi trusted giữ 7.023 bản ghi, 1.002 bản ghi phục hồi giữ cho nghiên cứu mở rộng theo quyết định nguồn và giới hạn thời gian. Sau đó 949 bản ghi former-validation được gộp vào development cho thiết kế cuối, thành 7.972. Các mốc không đại diện cho cùng một phép “lọc để mô hình tốt hơn”; có mốc đổi phạm vi và có mốc thêm dữ liệu.
'''
c5=r'''\chapter{Từ dữ liệu đã xử lý đến đầu vào mô hình}\label{ch:features}
\section{Từ trường dữ liệu đến đặc trưng}
Giá nguồn trở thành nhãn log giá; diện tích trở thành log diện tích và tham gia giá tổng tham khảo. Phòng ngủ/phòng tắm giữ dạng số. Tọa độ được chuyển thành khoảng cách và thông tin tiện ích, không đưa trực tiếp latitude/longitude vào bộ 34.

Mã dự án và nhóm bất động sản còn được dùng để tính số nhóm hỗ trợ, chọn căn tham chiếu và kiểm tra rò rỉ. Bảng~\ref{tab:data-preprocess} nối trường nguồn với cách xử lý và đầu vào mô hình. CSV kèm báo cáo có công thức, phạm vi fit và bằng chứng code cho từng đặc trưng.
\input{tables/data_preprocessing_summary.tex}
'''+fig('raw_to_features','Các nhánh từ dữ liệu nguồn đến đặc trưng. Đỏ dùng giá của các căn fit; vàng học tham số từ fit; xanh là ánh xạ xác định.')+r'''
\section{Nhóm đặc trưng cơ sở}
Bộ cơ sở có 34 đặc trưng logic: 22 biến số, một cột báo thiếu district và 11 biến phân loại. Trong 22 biến số có ba biến căn hộ, bốn biến hỗ trợ/giá tham chiếu và 15 biến không gian. Biến city/district được xem là thông tin vị trí; bảy thuộc tính tin khóa thiếu vẫn nằm trong bộ đã đóng băng.

Log tự nhiên được dùng cho diện tích, đơn giá tham chiếu và giá tổng tham khảo. Log(1+x) được dùng cho số nhóm trong dự án và số căn tham chiếu. Các biến GEO, số phòng và cột báo thiếu district giữ thang gốc trước khi chuẩn hóa theo fold. Không có bước clip/winsorize hoặc loại outlier mới trong matrix builder.

Project được giữ mã riêng nếu phần fit có ít nhất năm nhóm tài sản; nếu ít hơn thì mã hóa nhóm dự án ít dữ liệu. Quy tắc này chỉ áp dụng cho biến phân loại project. Giá tham chiếu vẫn có thể dùng dự án có một căn hỗ trợ nếu có dữ liệu hợp lệ.
\section{Giá tham chiếu thị trường}
Bộ tham chiếu lấy một đại diện mỗi nhóm tài sản, chọn theo mã tin/mã bản ghi, độc lập với giá. Đơn giá là giá VND chia diện tích m². Ưu tiên cấp đầu tiên có dữ liệu: dự án, thành phố–quận, thành phố rồi toàn tập. Cấu hình cuối dùng trung vị và không làm trơn giữa các cấp.

Ba biến số là log đơn giá tham chiếu, log(1+số nhóm hỗ trợ) và log(diện tích căn × đơn giá tham chiếu); biến phân loại ghi cấp đã dùng. Giá tham chiếu dựa vào giá của phần huấn luyện. Với các dòng train, nó được tạo bằng chia nhóm năm phần bên trong; giá của chính dòng đó không đi vào tham chiếu.

Khi dự báo ngoài fold hoặc tập kiểm tra, chỉ phần fit được phép làm nguồn. Tập kiểm tra không tự tham chiếu lẫn nhau. Các biểu đồ của Chương~\ref{ch:eda} dùng giá tham chiếu ngoài fold đã lưu, không dùng tham chiếu tính toàn cục để đo sai số.
\section{Các căn tương đồng và 18 đặc trưng bổ sung}
V6 lấy một đại diện mỗi nhóm tài sản và lựa chọn tối đa năm căn trong cùng thành phố. Khoảng cách cấu trúc dùng log diện tích và số phòng có dữ liệu, chuẩn hóa theo IQR của fit. Chi phí phạm vi là 0 cho cùng dự án, 0,5 cho cùng quận và 1 cho phần còn lại của thành phố. Điểm xếp hạng bằng khoảng cách cộng chi phí này; ưu tiên dự án là ưu tiên mềm, không ép lấy năm căn cùng dự án.

Trọng số giảm theo $\exp(-s^2/2)$ của điểm xếp hạng. Giá tương đồng dùng trung vị có trọng số của log đơn giá, rồi kéo về trung vị cấp quận/thành phố theo $\alpha=N_{eff}/(N_{eff}+2)$. Số căn hiệu dụng là $(\sum w)^2/\sum w^2$. Nếu không có căn chọn được, giá dùng cấp dự phòng đã có trong fit.

Hồ sơ diện tích/phòng ngủ/phòng tắm dùng trung bình có trọng số của chính các căn được chọn; giá trị thiếu được bỏ riêng theo từng trường rồi chuẩn hóa lại trọng số. Các biến chênh số phòng so căn cần dự báo với hồ sơ này. Độ phân tán là IQR/median, không phải độ lệch chuẩn của toàn dự án.
'''+fig('comparable_support','Số căn chọn được, số hiệu dụng, mức tương đồng cao nhất và tỷ trọng cùng dự án. Chọn đủ năm căn không đồng nghĩa năm căn rất giống nhau.',wide=True)+r'''
Khối mới có 17 biến số và một biến phạm vi. Nó gồm ba tín hiệu giá, sáu đặc trưng hồ sơ/chênh lệch căn, hai độ phân tán, bốn mức tương đồng/hỗ trợ và ba biến thành phần/phạm vi. Công thức từng biến nằm trong bảng 18 đặc trưng ở phụ lục. Bốn biến giá tham chiếu cơ sở vẫn giữ nguyên; khối mới dùng danh sách V6 chọn, không tái sử dụng danh sách của bộ tham chiếu.
\section{Ma trận cuối và phạm vi học tham số}
Mỗi biến số được điền bằng trung vị fit, sau đó chuẩn hóa theo trung bình/độ lệch chuẩn fit. Cột báo thiếu được tạo cho mọi biến số, kể cả biến không thiếu ở lần fit đó. Biến hoàn toàn thiếu vẫn được giữ và điền 0. Vì vậy, mô hình nhận số đã xử lý và cột báo thiếu; không dựa vào cơ chế xử lý NaN gốc của LightGBM/XGBoost.

Các biến phân loại được one-hot. Danh sách loại chỉ học từ fit; loại chưa thấy khi dự báo biến thành các cột 0 của biến đó. Các mô hình trong vòng cuối dùng cùng quy trình này, kể cả CatBoost. Không có ordinal encoding riêng cho tầng hoặc hướng; những trường đó đang khóa UNKNOWN.

Ở năm fold development cuối, bộ 34 tạo lần lượt 588, 559, 575, 570 và 568 cột sau mã hóa; bộ 52 tạo 625, 596, 612, 607 và 605 cột. Full-fit trên 7.972 bản ghi tạo 642 cột cho ExtraTrees và 679 cột cho XGBoost. Đây là số cột mã hóa, không phải số đặc trưng logic. Số 602 cột trong hợp đồng triển khai T00 cũ thuộc tập 7.023, không dùng để mô tả ma trận cuối.
'''+fig('fold_model_input','Thứ tự thực thi theo code: GEO độc lập giá đã materialize; tham chiếu/tương đồng tạo theo fit; sau đó mới điền thiếu, chuẩn hóa và mã hóa.')+r'''
Nhãn log giá được lưu riêng với ma trận X. Bộ tiền xử lý full-fit và mô hình đã lưu được áp dụng nguyên trạng cho tập kiểm tra; không học lại từ các giá kiểm tra. Lượt phân tích này chỉ đọc code, thống kê đã đóng băng và tham số của các đối tượng đã lưu.
'''
for name,text in [('ch02_data',c2),('ch03_eda',c3),('ch04_quality',c4),('ch05_features',c5)]:
    text=text.replace(r'\section{',r'\Needspace{5\baselineskip}\section{');(R/'chapters'/f'{name}.tex').write_text(text,encoding='utf8')
# Long exact tables are review aids, not part of the narrative.
for filename,label,columns,widths,title in [
('base_feature_inventory','tab:base-exact',['Order','Tên tiếng Việt','Công thức/transform','Missing handling'],[.05,.22,.36,.27],'Đủ 34 đặc trưng cơ sở, đúng thứ tự logic.'),
('comparable_feature_inventory','tab:comparable-exact',['Order','Tên tiếng Việt','Công thức/transform','Missing handling'],[.05,.22,.36,.27],'Đủ 18 đặc trưng V6, đúng thứ tự; công thức chính xác giữ theo hợp đồng.'),
('data_pipeline_inventory','tab:pipeline-full',['Stage','Grain','Transformation','Row count','Verified'],[.15,.12,.32,.13,.18],'Inventory từ dữ liệu nguồn đến ma trận mô hình.'),
('preprocessing_missing_contract','tab:missing-full',['Variable/group','Missing rate','Treatment'],[.26,.10,.54],'Xử lý thiếu theo từng biến trong ma trận logic; tỷ lệ trước điền thiếu.'),
('preprocessing_contract','tab:preprocessing-full',['Trường nguồn','Vấn đề','Xử lý','Biến mô hình'],[.15,.20,.32,.23],'Hợp đồng tiền xử lý: trường nguồn, vấn đề, xử lý và đặc trưng.')]:
    data=pd.read_csv(R/(filename+'.csv')).fillna('')
    if filename in ('base_feature_inventory','comparable_feature_inventory'):
        data['Tên tiếng Việt']=data['Tên tiếng Việt']+' / '+data['Feature']
    table(R/'tables'/('deep_'+filename+'.tex'),title,label,columns,data[columns].values.tolist(),widths)
numericrows=[]
for c in ['asking_price_vnd','area_m2','ppsqm_million','log_asking_price','bedrooms','bathrooms','distance_primary_center_m','reference_ppsqm','reference_support','selected_donor_count','effective_selected_donor_n']:
    s=summary.loc[c];scale=1e9 if c=='asking_price_vnd' else 1e6 if c=='reference_ppsqm' else 1;unit='tỷ VND' if c=='asking_price_vnd' else 'triệu VND/m²' if c=='reference_ppsqm' else '';numericrows.append([s['Tên tiếng Việt']+(' / '+unit if unit else '')]+[f'{s[k]/scale:.3g}'.replace('.',',') for k in ['Min','P1','P5','P25','Median','P75','P95','P99','Max','IQR']]+[f'{s.Missing_rate_pct:.2f}'.replace('.',',')])
table(R/'tables/deep_quantiles.tex','Phân vị đầy đủ; số làm tròn trong PDF, CSV giữ đầy đủ độ chính xác.','tab:deep-quantiles',['Biến','Min','P1','P5','P25','Median','P75','P95','P99','Max','IQR','Thiếu %'],numericrows,[.18]+[.062]*11)
app=R/'appendices/technical_appendix.tex';old=app.read_text(encoding='utf8')
old=old.split('% BEGIN DEEP DATA APPENDIX')[0]
# Retain original charts/data in the package, but remove weak duplicate figure prints.
def remove_eda_block(m):
    b=m.group();key=re.search(r'figures/([^}]+)\.png',b).group(1)
    if key in {'pipeline_overview','reference_support','v6_selected_count','coverage_project_id','geo_distance_primary_center_m'}:return ''
    return b
old=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',remove_eda_block,old,flags=re.S)
old+=r'''
% BEGIN DEEP DATA APPENDIX
\Needspace{5\baselineskip}\section{Inventory và hợp đồng tiền xử lý đã kiểm chứng}
\begin{landscape}\input{tables/deep_data_pipeline_inventory.tex}\input{tables/deep_preprocessing_contract.tex}\end{landscape}
\input{tables/deep_preprocessing_missing_contract.tex}
\Needspace{5\baselineskip}\section{Danh sách đầy đủ đặc trưng và công thức}
\begin{landscape}\input{tables/deep_base_feature_inventory.tex}\input{tables/deep_comparable_feature_inventory.tex}\end{landscape}
\Needspace{5\baselineskip}\section{Phân vị đầy đủ và phân tích bổ sung}
\begin{landscape}\input{tables/deep_quantiles.tex}\end{landscape}
Các số liệu mô tả không thay đổi bộ dữ liệu hoặc cấu hình mô hình. Bảng điện tử giữ toàn bộ phân vị, mức thiếu, trạng thái UNKNOWN/zero và thống kê dự án. Các hình bổ sung trả lời câu hỏi cụ thể trong eda\_question\_manifest.csv.
'''
for key,row in assets.iterrows():
    if row['location']=='appendix':old+=fig(key.removeprefix('deep-'),wide=key in ('deep-numeric_association','deep-missing_by_city','deep-subject_comparable_profile','deep-development_test_parity'))
old+=r'\FloatBarrier'
app.write_text(old,encoding='utf8')
findings='''# Phát hiện từ audit pipeline và EDA

## Pipeline đã kiểm chứng

- Bộ 34 có 22 biến số, 1 báo thiếu district, 11 biến phân loại. Bộ 52 thêm 17 số +1 phạm vi.
- Median imputation, keep_empty_features=True; StandardScaler; indicator cho mọi biến số; one-hot ignore unseen.
- Bảy thuộc tính bị khóa thiếu trước model. UNKNOWN toàn cột không chứng minh nguồn thiếu toàn bộ.
- Dự án <5 cluster fit được gộp RARE_PROJECT ở biến phân loại. ReferenceIndex không áp ngưỡng 5 để nhận project reference.
- V6 có chi phí phạm vi mềm 0/0,5/1; không ép same-project top5. Giá dùng weighted median và shrinkage N_eff/(N_eff+2).
- GEO nằm trước CV và độc lập giá; tham chiếu/profile được tạo trước numeric/categorical preprocessing.
- Ma trận cuối 7972 khác ma trận triển khai 7023 trong hợp đồng lịch sử: full-fit ExtraTrees642, XGBoost679 encoded columns.

## EDA

- 1087 dự án, 321 có một bản ghi, 312 có2–4. Mức hỗ trợ phải ghi rõ theo bản ghi hay cluster.
- 7723 cluster, 7616 singleton; 58 cluster nhiều listing. Không coi nhiều unit/listing tự chứng minh repost.
- Spearman diện tích–log giá0,741; diện tích–ppsqm0,336. Cần phân biệt giá tổng và đơn giá.
- Hà Nội median81,94; TP.HCM75; Đà Nẵng67,17; Bình Dương42,68 triệu/m² trong các nhóm trình bày.
- Reference ngoài fold MAPE11,347%; project9,079%, district34,430%, city54,274%. Không phải model MAPE.
- Support≥30 không tự đảm bảo ít sai số; các cấp dự phòng có khác biệt thành phần.
- 7939/7972 query chọn đủ5 căn; effective N median4,998. Chọn đủ5 chưa chứng minh tương đồng cao.

## Giới hạn bằng chứng

Producer-level trace của lỗi trích giá lịch sử chưa có; không quy helper hiện tại thành nguyên nhân đã chứng minh. Chưa reparse toàn bộ raw hoặc replay GEO ở lượt này. Không suy trạng thái not-applicable khi nguồn/contract không mã hóa nó. Missing nguồn chỉ đối chiếu7023 rows, missing logical đủ7972. Test descriptive chỉ sau freeze; không dùng để chọn lại model.
'''
(R/'eda_findings.md').write_text(findings,encoding='utf8')
print('Rewrote chapters 2–5 and added exact technical tables.')
