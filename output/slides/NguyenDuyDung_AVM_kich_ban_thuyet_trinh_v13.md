# Kịch bản thuyết trình AVM

Bản v13 gồm 23 trang chính và 10 trang phụ lục. Toàn bộ lời thuyết trình và phần giải đáp khi được hỏi được nhúng trong Notes của từng trang PowerPoint.

## Slide 1. Dự đoán giá căn hộ chung cư Việt Nam

**Lời trình bày**

Em xin trình bày dự án dự đoán giá căn hộ chung cư từ dữ liệu tin rao. Mục tiêu là ước lượng giá chào của một căn dựa trên đặc điểm căn, vị trí và mặt bằng giá của dự án. Kết quả dùng để đối chiếu một tin rao với dữ liệu thị trường đang có.

**Chuyển ý:** Em sẽ trình bày từ cách chuẩn bị dữ liệu đến kết quả đánh giá và một ví dụ dự báo.

**Nếu được hỏi**

- Giá cần dự báo là giá chào bán, không phải giá giao dịch đã hoàn tất.
- Mô hình học log đơn giá trên m², sau đó nhân đơn giá dự báo với diện tích để trả về tổng giá căn hộ.

## Slide 2. Nội dung

**Lời trình bày**

Bài trình bày có năm phần. Đầu tiên là nguồn dữ liệu và cách xử lý tin rao. Tiếp theo là những khác biệt về đơn giá theo thị trường, cấu trúc căn và dự án. Từ đó em giải thích các nhóm đặc trưng, cách tạo giá tham chiếu, rồi trình bày đánh giá mô hình và cách đọc một dự báo cụ thể.

**Chuyển ý:** Trước khi đi vào quy trình, em xin tóm tắt kết quả chính.

## Slide 3. Kết quả chính

**Lời trình bày**

Mô hình được chọn là ExtraTrees. Trên tập test, MAPE đạt 8,74%, MdAPE đạt 5,94%. Sai lệch tuyệt đối trung bình theo tổng giá căn hộ là khoảng 504,4 triệu đồng. Ba chỉ số cùng mô tả kết quả của cấu hình mô hình được trình bày ở phần sau.

**Chuyển ý:** Để có kết quả đó, phần đầu tiên cần làm là đưa tin rao về dạng dữ liệu có thể so sánh và kiểm tra được.

**Nếu được hỏi**

- MAPE là trung bình sai số phần trăm tuyệt đối từng bản ghi. MAPE 8,74% không có nghĩa mọi căn đều sai số 8,74%, hoặc mô hình có “độ chính xác 91,26%”.
- MdAPE là trung vị sai số phần trăm tuyệt đối. MAE là mức lệch tuyệt đối trung bình bằng tiền; trên slide được đổi sang triệu đồng. Công thức của ba chỉ số có ở phụ lục.

## Slide 4. Nguồn dữ liệu

**Lời trình bày**

Dữ liệu đến từ ba nhóm thông tin. Tin rao trên Batdongsan cung cấp giá, diện tích, số phòng và mô tả căn. Thông tin dự án bổ sung tên, địa chỉ, quy mô và vị trí dự án. OpenStreetMap cung cấp đường, hồ và các điểm tiện ích để tính khoảng cách, số lượng và mật độ xung quanh.

Đợt dữ liệu được thu thập trong tháng 9/2026. Số lượng qua từng bước xử lý được trình bày ở sơ đồ sau phần minh họa tách tin nhiều căn.

**Chuyển ý:** Ví dụ tiếp theo cho thấy vì sao không thể chỉ lấy giá đầu tiên và diện tích đầu tiên trong tin.

**Nếu được hỏi**

- Ba cột là ba nhóm thông tin, không phải ba website đăng tin bán căn hộ. Tin rao và thông tin dự án đều có nguồn từ Batdongsan; OpenStreetMap không cung cấp giá.
- Tháng thu thập khác ngày đăng tin. Một tin được thu thập tháng 9 vẫn có thể ghi ngày đăng trước đó.
- Đối với phần lớn dữ liệu có giờ thu thập gốc. Một phần hồ sơ cũ dùng thời gian lưu bản nguồn, nên không dùng trường này để tuyên bố ngày thu thập chính xác cho từng dòng.

## Slide 5. Từ tin rao đến bản ghi căn hộ

**Lời trình bày**

Trong ví dụ này, tin rao có ba cặp thông tin xác định được: căn 50,61 m² giá 3,30 tỷ, căn 56 m² giá 3,35 tỷ và căn 121 m² giá 6,20 tỷ. Khi trích xuất, em giữ từng cặp giá và diện tích đi cùng nhau. Thuộc tính nào không xác định được cho từng căn thì không tự gán từ căn khác trong tin.

Sau đó, các tin đăng lại hoặc các bản ghi đã được liên kết cùng tài sản được gom nhóm. Nhóm này được dùng khi chia dữ liệu đánh giá để hạn chế một căn xuất hiện ở cả phần học và phần dự báo.

**Chuyển ý:** Khi đã xác định đúng đơn vị quan sát, em rà lại giá, diện tích và loại bất động sản.

**Nếu được hỏi**

- Nhiều căn trong cùng một dự án không có nghĩa là cùng một tài sản.
- Nếu nguồn chỉ có mức giá chung cho cả tin, bản ghi đó không được tự biến thành một căn đã xác minh riêng.
- Việc gom nhóm dựa trên mã tin và các liên kết tài sản đã có. Không có giao nhóm theo thông tin hiện có không đồng nghĩa phát hiện được mọi tin đăng lại ngoài thực tế.

## Slide 6. Dữ liệu qua các bước xử lý

**Lời trình bày**

Sơ đồ tóm tắt bốn mốc dữ liệu. Ban đầu có 11.228 tin rao. Khi tách các cặp giá và diện tích trong tin, dữ liệu có 11.495 bản ghi; số bản ghi tăng vì một tin có thể mô tả nhiều căn.

Sau bước kiểm tra giá và thông tin nguồn, còn 10.216 bản ghi để rà soát tiếp. Từ đó, em đối chiếu loại bất động sản, giá bán cả căn và các trường hợp thông tin chưa rõ, đồng thời giữ riêng nhóm dữ liệu bổ sung. Tập mô hình chính cuối cùng có 9.071 bản ghi, gồm 7.842 bản ghi huấn luyện và 1.229 bản ghi test.

**Chuyển ý:** Những bản ghi được giữ lại vẫn có thể thiếu một số thuộc tính. Phần tiếp theo là cách bổ sung và xử lý phần còn thiếu.

**Nếu được hỏi**

- Sơ đồ chỉ giữ bốn mốc chính. Bước kiểm tra ban đầu tách 1.279 bản ghi: 1.229 thiếu giá hoặc giá chưa đủ tin cậy, 40 có đơn giá cần rà soát và 10 tách sau đối chiếu nguồn.
- Trong 10.216 bản ghi, loại 34 trường hợp thuộc loại bất động sản khác và 3 trường hợp lấy khoản thanh toán làm giá cả căn; tách 131 bản ghi chưa đủ chắc chắn để kiểm tra thêm. Còn 10.048 bản ghi, gồm 9.071 dùng cho mô hình chính và 977 thuộc nhóm bổ sung được giữ riêng. Không gọi toàn bộ các bản ghi tách riêng là dữ liệu sai.
- Số lượng khớp như sau: 11.495 − 1.279 = 10.216; 10.216 − 34 − 3 − 131 = 10.048; 10.048 = 7.842 huấn luyện + 1.229 test + 977 bổ sung. Tổng cộng 1.447 bản ghi được tách qua hai vòng.
- Nhóm bổ sung ban đầu có 1.002 bản ghi; sau khi loại 1 và tách kiểm tra 24 còn 977. Nhóm được giữ riêng theo nguồn và phạm vi thời gian tiếp nhận của tập dữ liệu trước đó, không phải kết luận cả nhóm sai hoặc có sai số mô hình lớn.
- Trong 1.229 bản ghi này, 1.210 bản ghi có ô giá bán cả căn đang trống trong bảng dữ liệu sau xử lý. 19 bản ghi còn lại có giá: 14 được đánh dấu trích xuất sai, 2 đáng ngờ và 3 được tách theo đánh giá chất lượng riêng. Ba trường hợp cuối chưa có lý do cụ thể hơn trong bảng đối chiếu. Vì vậy, câu trên slide là cách gọi gộp; không có nghĩa cả 1.229 bản ghi đều trống giá. Ô giá trống sau xử lý cũng chưa chứng minh tin nguồn không ghi giá.
- Nhóm 40 đơn giá bất thường là tín hiệu rà soát, không phải kết luận sai chỉ dựa vào mức giá.
- Hai số 1.229 có ý nghĩa khác nhau: một là số bản ghi tách ở bước tiếp nhận ban đầu, một là số bản ghi test cuối cùng. Đây là hai nhóm khác nhau, trùng số lượng.
- Giá quá cao hoặc thấp chỉ là dấu hiệu cần kiểm tra. Không tự xóa một bản ghi chỉ vì nằm ngoài râu boxplot hoặc vì mô hình dự báo sai nhiều.

## Slide 7. Bổ sung thông tin và xử lý phần còn thiếu

**Lời trình bày**

Em ưu tiên bổ sung từ thông tin nguồn có căn cứ trước khi điền giá trị thiếu. Trên 7.842 bản ghi huấn luyện, bước này bổ sung được 170 giá trị phòng ngủ và 173 giá trị phòng tắm. Sau bổ sung vẫn còn 540 bản ghi thiếu phòng ngủ và 918 bản ghi thiếu phòng tắm.

Với các biến số nền như số phòng và các biến vị trí, trung vị được tính từ phần huấn luyện của từng lượt, đồng thời tạo cột báo thiếu. Với biến phân loại như nội thất và hướng căn, trường chưa xác định được giữ thành một trạng thái riêng để mã hóa.

**Chuyển ý:** Việc tính các giá trị xử lý thiếu phải đi cùng cách chia dữ liệu, để phần cần dự báo không ảnh hưởng đến bước học.

**Nếu được hỏi**

- Điền trung vị là bước tạo đầu vào cho mô hình, không có nghĩa đã tìm lại đúng số phòng trong thực tế. Cột báo thiếu giúp mô hình phân biệt hai trường hợp này.
- Các tỷ lệ mới như diện tích/phòng không được tính khi thiếu số phòng hoặc mẫu số không hợp lệ. Chúng giữ trạng thái thiếu và có cờ báo thiếu riêng.
- Số tiện ích bằng 0 khác dữ liệu tiện ích bị thiếu: 0 là không có điểm được ghi nhận trong bán kính đã xét.
- Không kết luận tầng, pháp lý hay tòa nhà không ảnh hưởng giá. Ba trường này chưa tạo được đầu vào phân biệt trong mô hình hiện tại; đó là tình trạng khai thác dữ liệu, không phải bằng chứng chúng không tồn tại trong nguồn.

## Slide 8. Chia tập huấn luyện và test

**Lời trình bày**

Tập chính gồm 7.842 bản ghi huấn luyện và 1.229 bản ghi test. Tập test ban đầu được hình thành bằng cách chia ngẫu nhiên có thể tái lập theo nhóm tài sản trong từng thành phố. Các bản ghi đã liên kết cùng tài sản đi chung khi chia tập. Phân vùng test được giữ lại qua các bước bổ sung và làm sạch dữ liệu.

Phần huấn luyện dùng đánh giá chéo năm phần, cũng giữ các mã tin và nhóm tài sản liên quan cùng phía trong mỗi lượt. Mục đích là tránh mô hình học từ một tin rồi được đánh giá bằng một tin khác của cùng tài sản. Kiểm tra theo mã tin và nhóm tài sản hiện có cho kết quả giao nhau giữa train và test bằng 0.

**Chuyển ý:** Phần EDA tiếp theo mô tả dữ liệu huấn luyện, trước hết là mặt bằng đơn giá giữa các thị trường.

**Nếu được hỏi**

- Về trùng lặp: dữ liệu có mã quan sát riêng nhưng chưa rút mọi nhóm tài sản xuống một bản ghi duy nhất. Tập train có 7.842 bản ghi, 7.694 mã tin và 7.619 nhóm tài sản. Một tin nhiều căn cũng có thể tạo nhiều bản ghi, nên trùng mã tin chưa đủ để kết luận trùng căn. Không nói rằng dữ liệu đã loại sạch mọi tin đăng lại.
- Khi chia đánh giá chéo, các liên kết cùng mã tin hoặc cùng nhóm tài sản được gom thành nhóm liên quan để tránh tách sang hai phía. Khi tạo giá tham chiếu, mỗi nhóm tài sản chỉ đóng góp một bản ghi đại diện, tránh một tài sản đăng nhiều tin được tính nhiều lần.
- Cách chia ban đầu dùng thứ tự giả ngẫu nhiên cố định của mã nhóm trong từng thành phố, với seed 42. Không chia theo thời gian và không chia ngẫu nhiên từng dòng. Chi tiết kỹ thuật là băm mã nhóm rồi sắp thứ tự, nên có thể tái lập.
- Phân vùng ban đầu dành khoảng 20% số nhóm cho test và 15% cho validation. Sau đó validation được nhập phần phát triển, dữ liệu huấn luyện được bổ sung và các tập được làm sạch. Vì vậy, không gọi tỷ lệ 7.842/1.229 hiện tại là chia 80/20 mới.
- Một dự án có nhiều căn khác nhau nên có thể xuất hiện ở cả hai tập. Điều được kiểm tra ở đây là giao mã tin và nhóm tài sản bằng 0.
- Tập test đã từng được xem trong lịch sử nghiên cứu. Trong vòng đang báo cáo, mô hình không được điều chỉnh sau khi có kết quả test.

## Slide 9. Đơn giá giữa các thị trường

**Lời trình bày**

Hình này so sánh tám thị trường có nhiều dữ liệu nhất, tổng cộng 6.241 bản ghi trong tập train. Trung vị đơn giá tại Hà Nội khoảng 81,5 triệu/m², TP. Hồ Chí Minh khoảng 74,1 triệu/m², còn Bình Dương khoảng 42,7 triệu/m².

Không chỉ trung vị khác nhau, độ rộng phân bố cũng khác nhau. Vì vậy, cùng một diện tích chưa đủ để đối chiếu giá giữa các thị trường. Mô hình cần nhận biết địa bàn và mặt bằng giá của khu vực.

**Chuyển ý:** Sau khác biệt giữa các thị trường, em thu hẹp vào Hà Nội để xem cấu trúc căn liên hệ với đơn giá như thế nào.

**Nếu được hỏi**

- Hộp chứa 50% giá trị ở giữa; đường trong hộp là trung vị. IQR là độ rộng hộp, bằng P75 trừ P25. Râu dùng quy tắc 1,5 IQR. Điểm ngoài râu được ẩn khi vẽ, không bị loại khỏi dữ liệu thống kê.
- Tám thị trường được chọn theo số lượng dữ liệu, không phải chọn nơi có chênh lệch giá đẹp nhất.
- Đây là phân bố các căn được ghi nhận, chưa phải so những căn giống hệt về dự án, diện tích, tầng và hướng.

## Slide 10. Diện tích và đơn giá tại Hà Nội

**Lời trình bày**

Trong 1.572 bản ghi Hà Nội, trung vị đơn giá thay đổi giữa các nhóm diện tích. Nhóm 45–65 m² có trung vị khoảng 71,4 triệu/m²; nhóm trên 110 m² khoảng 106 triệu/m². Mỗi nhóm vẫn có một khoảng phân tán khá rộng.

Dữ liệu này không ủng hộ giả định đơn giản rằng căn lớn luôn rẻ hơn trên mỗi m². Các nhóm còn khác nhau về dự án và phân khúc. Diện tích vì vậy được giữ làm đầu vào, đồng thời đọc cùng số phòng và thông tin dự án.

**Chuyển ý:** Với số phòng ngủ cũng cần cách đọc tương tự, thay vì cho rằng thêm phòng luôn làm đơn giá tăng.

**Nếu được hỏi**

- Các con số là trung vị của từng nhóm, không phải hệ số tác động của diện tích lên giá.
- Không dùng hình này để thay ngưỡng diện tích, loại ngoại lệ hoặc chọn lại đặc trưng sau khi mô hình đã chốt.

## Slide 11. Số phòng ngủ trong từng nhóm diện tích

**Lời trình bày**

Ở đây em xét đồng thời nhóm diện tích và số phòng ngủ tại Hà Nội. Mỗi ô ghi trung vị đơn giá và số bản ghi. Trong nhóm 85–110 m², nhóm hai phòng có trung vị khoảng 94,2 triệu/m², còn nhóm ba phòng khoảng 84 triệu/m².

Ví dụ này cho thấy không nên đọc số phòng một mình. Các đầu vào của mô hình có cả diện tích, số phòng và các tỷ lệ như diện tích trên phòng hoặc số phòng trên 100 m² để mô tả cách bố trí căn.

**Chuyển ý:** Cấu trúc căn vẫn chưa giải thích hết mặt bằng giá. Em xem tiếp khác biệt giữa các dự án trong cùng một quận.

**Nếu được hỏi**

- Hình chỉ hiện nhóm có ít nhất 30 bản ghi; dấu gạch là không đủ mẫu, không phải đơn giá bằng 0.
- Số phòng dùng trong EDA là thông tin quan sát được sau bổ sung nguồn, không dùng giá trị đã điền trung vị.
- Không kết luận ba phòng làm giảm giá. Các ô còn có thể khác về dự án, vị trí và phân khúc.
- Các tỷ lệ cùng chứa diện tích hoặc số phòng nên không phải những nguồn thông tin độc lập hoàn toàn.

## Slide 12. Đơn giá giữa các dự án tại Nam Từ Liêm

**Lời trình bày**

Đây là 86 bản ghi thuộc ba dự án tại Nam Từ Liêm. Trung vị của The Sapphire khoảng 62,8 triệu/m², Lumi Hanoi khoảng 73 triệu/m² và Masteri West Heights khoảng 80,6 triệu/m².

Ngay trong cùng một quận, phân bố đơn giá giữa các dự án vẫn khác nhau. Phần này minh họa lý do đưa dự án và mặt bằng giá tham chiếu vào đầu vào mô hình, thay vì chỉ dùng tên quận.

**Chuyển ý:** Ngoài địa bàn và dự án, các biến vị trí giúp mô tả khoảng cách và mức tiếp cận tiện ích.

**Nếu được hỏi**

- Chỉ minh họa ba dự án có từ 20 bản ghi trong phần dữ liệu đang xét, không đại diện toàn bộ dự án hoặc toàn quận.
- Không khẳng định các căn đã giống nhau về tầng, hướng, nội thất hay thời điểm rao. Đây là so sánh phân bố dự án, không phải ước lượng phần chênh giá thuần do dự án.

## Slide 13. Khoảng cách và đơn giá tại Hà Nội

**Lời trình bày**

Hình sử dụng 1.447 bản ghi Hà Nội ở những nhóm khoảng cách có đủ mẫu. Điểm tròn là trung vị đơn giá; dải đứng thể hiện khoảng từ P25 đến P75, tức 50% giá trị ở giữa.

Nhóm cách trung tâm 3–6 km có trung vị gần 98,9 triệu/m², trong khi nhóm 9–12 km khoảng 68,9 triệu/m². Đường giá không giảm đều ở mọi nhóm và phân bố trong nhóm còn rộng. Đây là thông tin vị trí để mô hình kết hợp cùng dự án và cấu trúc căn.

**Chuyển ý:** Các phần vừa rồi dẫn đến cách kết hợp thông tin: lấy mặt bằng tham chiếu từ dữ liệu học, rồi điều chỉnh theo từng căn.

**Nếu được hỏi**

- Chỉ hiện nhóm có từ 30 bản ghi. Dữ liệu thiếu khoảng cách và những nhóm quá ít mẫu không được vẽ trên hình này.
- Dải P25–P75 không phải khoảng tin cậy của trung vị. Nó cho biết độ phân tán đơn giá trong từng nhóm.
- Khoảng cách là biến GEO đã chuẩn bị từ dữ liệu vị trí; không được chọn lại điểm trung tâm để làm biểu đồ hoặc kết quả mô hình tốt hơn.

## Slide 14. Tạo đơn giá tham chiếu

**Lời trình bày**

Giá tham chiếu được tính theo bốn bước. Trước hết, gom các tin cùng tài sản. Mỗi nhóm chỉ chọn một bản ghi đại diện theo thứ tự mã cố định, không chọn bản ghi vì giá cao hay thấp. Từ bản ghi đại diện, tính đơn giá bằng giá chào chia cho diện tích. Sau đó lấy trung vị các đơn giá đại diện trong phạm vi phù hợp.

Phạm vi ưu tiên là cùng dự án. Nếu không có dữ liệu thì mở rộng lần lượt sang cùng thành phố và quận, cùng thành phố, rồi toàn phần huấn luyện. Căn cần dự báo và các tin cùng tài sản không được tham gia tính tham chiếu cho chính căn đó.

**Chuyển ý:** Em không chỉ lưu giá tham chiếu mà còn lưu phạm vi và số nhóm tài sản hỗ trợ giá đó.

**Nếu được hỏi**

- Không lấy trung vị trong từng nhóm tài sản rồi lại lấy trung vị các trung vị. Cách hiện tại chọn một bản ghi đại diện cho mỗi nhóm, tính đơn giá rồi lấy trung vị các đơn giá đó.
- Đại diện được chọn theo thứ tự mã tin và mã bản ghi cố định, độc lập với giá. Mục đích là một tài sản không được tính nhiều lần vì đăng lại.
- Tham chiếu không có nghĩa các căn giống hệt. Nó tóm tắt mặt bằng giá, còn các đặc điểm của căn được mô hình xử lý riêng.
- Với dòng học, tham chiếu được tạo bằng một lần chia nhóm bên trong phần huấn luyện. Với dòng dự báo của mỗi lượt, chỉ lấy từ phần học của lượt đó. Với test, chỉ lấy từ 7.842 bản ghi huấn luyện.
- Quy tắc hiện tại dùng phạm vi đầu tiên có dữ liệu; không tự thêm yêu cầu phải có ít nhất năm căn. Số nhóm hỗ trợ được lưu thành đầu vào để mô hình nhận biết mức hỗ trợ.

## Slide 15. Phạm vi và mức hỗ trợ của giá tham chiếu

**Lời trình bày**

Trong 6.289 bản ghi tính điểm đánh giá chéo, khoảng 92% lấy được tham chiếu từ cùng dự án. Phần còn lại mở rộng sang địa bàn hoặc phạm vi lớn hơn. Với những bản ghi tham chiếu cùng dự án, số nhóm tài sản hỗ trợ trung vị là 12.

Biểu đồ bên phải cho thấy mức hỗ trợ không giống nhau: có căn chỉ có một nhóm để tham chiếu, có căn có hàng chục nhóm. Vì vậy, số nhóm hỗ trợ và phạm vi tham chiếu đều được đưa vào mô hình cùng với mức giá.

**Chuyển ý:** Trang tiếp theo tổng hợp các thông tin này thành bốn nhóm đặc trưng.

**Nếu được hỏi**

- 92% tương ứng 5.787 trên 6.289 bản ghi. Đây là độ phủ tham chiếu cùng dự án, không phải tỷ lệ dự báo đúng.
- Con số 12 chỉ tính trong nhóm có tham chiếu cùng dự án, không phải trung vị của mọi bản ghi.
- “Nhóm hỗ trợ” là nhóm tài sản sau liên kết, không phải số tin đăng hoặc số căn giống hệt.
- Thống kê lấy từ tham chiếu của từng phần ngoài mẫu, không tính lại bằng giá của toàn bộ dữ liệu train.

## Slide 16. Đặc trưng của mô hình

**Lời trình bày**

Mô hình nhận bốn nhóm thông tin. Nhóm thứ nhất mô tả căn hộ: diện tích, số phòng, các tỷ lệ cấu trúc, nội thất và hướng. Nhóm thứ hai là địa bàn. Nhóm thứ ba gồm khoảng cách, số lượng và mật độ tiện ích. Nhóm cuối cùng là dự án, đơn giá tham chiếu và mức hỗ trợ.

Có 36 đặc trưng có thông tin thay đổi trước mã hóa; các tên trên slide là đại diện trong từng nhóm. Mô hình học log đơn giá, sau đó đổi về đơn giá và nhân với diện tích để trả tổng giá dự báo.

**Chuyển ý:** Các mô hình được so sánh trên cùng dữ liệu và cùng cách chia nhóm.

**Nếu được hỏi**

- Bộ đầu vào có 39 trường logic; ba trường không có biến thiên trong phiên bản này nên slide chính trình bày 36 trường có thông tin phân biệt. Sau mã hóa và thêm cột báo thiếu, mô hình học trên toàn bộ tập huấn luyện nhận 669 cột.
- 669 cột không có nghĩa đã tự thêm 669 đặc trưng nghiệp vụ. Nhiều cột được sinh từ mã hóa biến phân loại như dự án.
- Bộ mã hóa và các bước học từ dữ liệu chỉ được fit trên phần huấn luyện. Danh mục chưa gặp khi dự báo được xử lý theo quy tắc mã hóa đã có, không fit lại bằng test.

## Slide 17. Đánh giá chéo theo nhóm tài sản

**Lời trình bày**

Bảy nghìn tám trăm bốn mươi hai bản ghi huấn luyện được chia thành năm phần theo nhóm tài sản. Mỗi lượt học trên bốn phần và dự báo phần còn lại.

Cần phân biệt hai vai trò trong bảng. Phần thứ nhất có 1.553 bản ghi dùng khám phá và thiết kế, không tính vào điểm chọn mô hình. Dự báo trên bốn phần còn lại gồm 6.289 bản ghi mới được dùng so sánh các mô hình. Các bước xử lý thiếu, mã hóa và tạo tham chiếu cũng tuân theo phần học của từng lượt.

**Chuyển ý:** Kết quả so sánh tiếp theo đều được tính trên cùng 6.289 bản ghi đó.

**Nếu được hỏi**

- Vẫn có đủ năm mô hình theo năm lượt, nhưng điểm chọn không dùng dự báo của phần khám phá. Không nên gọi 6.289 là toàn bộ train.
- Phần khám phá vẫn có thể nằm trong dữ liệu học ở các lượt khác. Việc không tính điểm chọn không có nghĩa luôn loại 1.553 bản ghi này khỏi huấn luyện.
- Giá của phần đang dự báo không được dùng để tạo tham chiếu hay điền thiếu. Tin và nhóm tài sản liên quan không giao nhau giữa hai phía của mỗi lượt.

## Slide 18. So sánh mô hình bằng đánh giá chéo

**Lời trình bày**

Em so sánh ExtraTrees, LightGBM, XGBoost và CatBoost trên cùng phần đánh giá. ExtraTrees có MAPE thấp nhất, 9,64%, và MdAPE khoảng 6,06%. Ba mô hình còn lại có MAPE từ khoảng 10,09 đến 10,45%.

Nếu chỉ dùng đơn giá tham chiếu trung vị, MAPE là 10,93%. ExtraTrees giảm khoảng 1,29 điểm phần trăm so với cách này. Như vậy, việc kết hợp thông tin căn và vị trí có giá trị so với chỉ dự báo bằng mức tham chiếu chung.

**Chuyển ý:** Sau khi chọn ExtraTrees bằng đánh giá chéo, em xem kết quả trên tập test.

**Nếu được hỏi**

- MAPE là tiêu chí chọn chính. MdAPE cho biết sai số ở bản ghi giữa của phân bố, ít bị chi phối bởi một số trường hợp sai số rất lớn.
- 1,29 là điểm phần trăm MAPE, không phải nói giá dự báo tăng hoặc giảm 1,29%.
- So sánh với tham chiếu là so toàn bộ cách dự báo; không tách được tác động riêng của từng biến chỉ từ hai con số này.

## Slide 19. Kết quả trên tập test

**Lời trình bày**

Trên 1.229 bản ghi test, ExtraTrees đạt MAPE 8,74%, MdAPE 5,94%. Khoảng 91,46% dự báo có sai số không quá 20%. Sau quy đổi về tổng giá, MAE khoảng 504,4 triệu đồng.

Em giữ kết quả của cả bốn mô hình để đối chiếu các kiểu sai số. ExtraTrees được chọn bằng MAPE đánh giá chéo trước đó; bảng test không được dùng để chọn lại cấu hình.

**Chuyển ý:** Tiếp theo là cách mô hình sử dụng các nhóm thông tin để tạo dự báo.

**Nếu được hỏi**

- MAPE và MdAPE trong bài bằng nhau dù tính trên đơn giá hay tổng giá, vì tổng giá dự báo và thực tế đều dùng cùng diện tích của từng dòng. MAE được trình bày theo tổng giá, tính bằng triệu đồng.

## Slide 20. Giải thích dự báo của ExtraTrees

**Lời trình bày**

Hình SHAP dùng 800 bản ghi, chọn ngẫu nhiên 200 bản ghi từ mỗi phần trong bốn phần tính điểm. Mỗi bản ghi được giải thích bằng mô hình chưa học bản ghi đó.

Đơn giá tham chiếu có độ lớn đóng góp lớn nhất trong mẫu này. Các biến về địa bàn, diện tích và tiện ích tạo thêm những điều chỉnh. Mỗi chấm là một bản ghi; màu đỏ là giá trị biến cao, màu xanh là thấp. Chấm ở bên phải làm tăng dự báo so với mức nền của mô hình, bên trái làm giảm dự báo. Thang này là log đơn giá, không phải số tiền đồng.

**Chuyển ý:** Em dùng một tin cụ thể để ghép giá tham chiếu, giá mô hình và giá chào vào cùng một phép đối chiếu.

**Nếu được hỏi**

- Phần 2–5 trên slide tương ứng bốn phần tính điểm, không gồm phần khám phá. Cách lấy mẫu không dựa trên sai số đẹp hay xấu.
- Tác động SHAP là cách phân bổ dự báo của mô hình, không phải tác động nhân quả và không phải mức giá tăng giảm trực tiếp bằng VND.
- Biến “diện tích × đơn giá tham chiếu” là tổng giá tham chiếu quy đổi theo diện tích rồi lấy log, khác với log đơn giá tham chiếu.
- Mức đóng góp lớn của tham chiếu cần được đọc cùng cách tạo tham chiếu theo phần học ở slide 14 và 17. Nó không dùng giá của căn cần dự báo.
- Các biến có tương quan có thể chia sẻ đóng góp. SHAP nhỏ không tự chứng minh biến không có ích.

## Slide 21. Từ tham chiếu đến dự báo cho một tin rao

**Lời trình bày**

Ví dụ này là một tin tại Quận 2, TP. Hồ Chí Minh, có diện tích công bố 139 m². Đơn giá tham chiếu cùng dự án khoảng 202,13 triệu/m², tương đương tổng giá 28,10 tỷ đồng khi nhân với diện tích.

Mô hình dự báo khoảng 229,15 triệu/m², tương đương 31,85 tỷ. Giá chào trong dữ liệu là 30 tỷ đồng, nên sai số của ví dụ khoảng 6,17%. Ví dụ cho thấy tham chiếu là mốc giá, còn dự báo cuối cùng kết hợp thêm các thông tin của căn.

**Chuyển ý:** Em khép lại bằng phạm vi sử dụng kết quả.

**Nếu được hỏi**

- Tin được chọn vì sai số gần trung vị của mẫu giải thích, không phải vì đây là căn có giá phổ biến hoặc sai số thấp nhất.
- Tham chiếu của ví dụ có hai nhóm tài sản hỗ trợ; không nói đó là hai căn giống hệt về tầng, hướng và nội thất.
- Đây là một dự báo ngoài mẫu, không phải một căn đã được mô hình học rồi trình bày lại. Nguồn là thông tin giá ở cấp tin, không khẳng định đã xác minh toàn bộ thuộc tính của một căn độc lập.
- Ví dụ minh họa cách đọc đầu ra, không thay thế đánh giá trên toàn bộ tập dữ liệu.

## Slide 22. Kết luận và hạn chế

**Lời trình bày**

ExtraTrees được chọn để ước lượng giá chào căn hộ, với MAPE trên tập test là 8,74%. Mô hình kết hợp giá tham chiếu, đặc điểm căn và vị trí. Kết quả dùng để đối chiếu giá chào và sàng lọc các tin cần xem kỹ.

Phần dữ liệu còn bốn hạn chế. Cách đo diện tích tim tường và thông thủy chưa được phân biệt đầy đủ. Tầng, pháp lý và thông tin tòa nhà chưa được khai thác trong mô hình hiện tại. Số mẫu giữa các tỉnh/thành và dự án chưa đều; nhiều dự án chỉ có vài bản ghi. Đề tài cũng chưa được đánh giá trên một đợt dữ liệu mới thu thập ở thời điểm khác.

Đầu ra là ước lượng giá chào, chưa phải giá giao dịch hoặc kết luận thẩm định cho từng căn.

**Chuyển ý:** Em xin kết thúc phần trình bày chính.

**Nếu được hỏi**

- Trong tổng 9.071 bản ghi train và test, có 1.124 dự án xác định được mã; 630 dự án có dưới 5 bản ghi, gồm 316 dự án chỉ có một bản ghi. Có 40 tỉnh/thành, trong đó 27 địa bàn có dưới 100 bản ghi. Đây là thống kê mô tả, không phải ngưỡng loại dữ liệu.
- Phụ lục có bảng cách đo diện tích và biểu đồ số bản ghi theo dự án. Các mục này dùng giải thích phạm vi dữ liệu, không được dùng để điều chỉnh lại mô hình theo kết quả test.


## Slide 23. Cảm ơn

**Lời trình bày**

Em cảm ơn thầy và anh chị đã theo dõi. Em xin nhận các câu hỏi và góp ý.

**Khi trao đổi:** Dùng các trang phụ lục tiếp theo nếu cần giải thích số lượng dữ liệu, cách chia nhóm hoặc các trường hợp sai số lớn.

## Slide 24. Phụ lục A1: Số lượng qua các bước xử lý

**Lời trình bày khi được hỏi**

Bảng này đối chiếu số lượng theo từng nhóm dữ liệu. Tập huấn luyện chính từ 7.972 còn 7.842 bản ghi sau khi loại 33 và tách kiểm tra 97. Nhóm thu thập bổ sung từ 1.002 còn 977. Test từ 1.242 còn 1.229. Tổng cộng 10.216 còn 10.048, trong đó mô hình chính dùng 9.071 bản ghi train và test.

Chênh lệch 1.279 bản ghi so với 11.495 bản ghi nguồn thuộc các quyết định tiếp nhận trước đó: 1.229 thiếu giá hoặc giá chưa đủ tin cậy, 40 trường hợp đơn giá cần rà soát và 10 trường hợp tách sau đối chiếu nguồn. Chúng không được cộng lại vào 37 bản ghi loại và 131 bản ghi tách kiểm tra của vòng sau.

**Nếu được hỏi**

- Không coi mọi bước giảm số lượng là dữ liệu sai hoặc bằng chứng mô hình tốt hơn. Cần phân biệt điều kiện tiếp nhận, đối chiếu nguồn và chọn tập phát triển.
- 977 bản ghi bổ sung không được cộng vào 7.842 bản ghi huấn luyện của mô hình đang trình bày.

## Slide 25. Phụ lục A2: Mức khai thác thuộc tính từ nguồn

**Lời trình bày khi được hỏi**

Bảng thể hiện thông tin có thể sử dụng sau chuẩn hóa, trước khi điền giá trị thiếu. Phòng ngủ có thông tin ở 7.302 bản ghi và phòng tắm ở 6.924 bản ghi. Nội thất có thông tin ở 3.884 bản ghi; hướng nhà và hướng ban công ít hơn.

“Chưa xác định” không có nghĩa mô hình coi các căn đó cùng một hướng hay cùng nội thất. Nó là trạng thái thiếu thông tin, được giữ riêng trong đầu vào. Bảng cũng không khẳng định nguồn thô hoàn toàn không ghi thuộc tính đó.

**Nếu được hỏi**

- Hai căn cùng thiếu hướng không chứng minh chúng có cùng hướng. Mô hình chỉ có cùng trạng thái đầu vào ở trường đó.
- Các trường tầng, pháp lý và tòa/tháp chưa cung cấp biến thiên trong đầu vào hiện tại. Không dùng biểu đồ “100% thiếu nguồn” để mô tả tình trạng này.

## Slide 26. Phụ lục A3: Phân vùng và cách ly giá tham chiếu

**Lời trình bày khi được hỏi**

Có hai lớp tách dữ liệu. Lớp ngoài chia nhóm tài sản thành phần học và phần dự báo để đánh giá. Trong phần học, tham chiếu cho các dòng học lại được tạo bằng một lần chia nhóm bên trong, để một dòng không dùng giá của chính nó làm đầu vào.

Khi dự báo phần ngoài mẫu, chỉ dùng các nhóm tài sản từ phần học của lượt đó. Khi dự báo test, chỉ dùng tập 7.842 bản ghi huấn luyện. Kiểm tra theo mã tin và nhóm tài sản giữa train và test bằng 0.

**Nếu được hỏi**

- Lớp chia bên trong phục vụ xây đặc trưng từ dữ liệu giá, không phải một vòng dùng test để chọn đặc trưng.
- Mỗi dự báo ngoài mẫu cần đi cùng mô hình, bộ xử lý đầu vào và nguồn tham chiếu đúng lượt học. Không lấy một bảng tham chiếu tính bằng toàn bộ train để đánh giá chéo.

## Slide 27. Phụ lục A4: Đầu vào và cách xử lý thông tin thiếu

**Lời trình bày khi được hỏi**

Ba con số 39, 36 và 669 nói về ba mức biểu diễn. Có 39 trường logic trong đầu vào; 36 trường có thông tin thay đổi trong tập hiện tại. Sau mã hóa biến phân loại và thêm các cột báo thiếu, mô hình học trên toàn bộ tập huấn luyện nhận 669 cột.

Biến số nền dùng trung vị và cờ thiếu học từ phần huấn luyện. Các tỷ lệ không tính được giữ thiếu cùng cờ báo. Biến phân loại chưa xác định được mã hóa riêng; danh mục mã hóa chỉ được học từ phần huấn luyện.

**Nếu được hỏi**

- Có bước chuẩn hóa tỷ lệ của các biến số nền trong bộ tiền xử lý dùng chung. Đây không phải tuyên bố mô hình cây bắt buộc cần chuẩn hóa để hoạt động.
- Số cột sau mã hóa ở từng lượt có thể khác nhau do danh mục chỉ được học từ phần huấn luyện của lượt đó.
- Nếu một giá trị phân loại chưa từng gặp đi đến bộ mã hóa, nó không được tạo thêm cột mới; các cột mã hóa của trường đó nhận giá trị 0. Đây là quy tắc khác với nhóm “chưa xác định” đã có khi học.
- Nhóm dự án và tham chiếu có nhiều cột sau mã hóa do số lượng giá trị dự án, không có nghĩa mỗi cột là một nguồn dữ liệu mới.

## Slide 28. Phụ lục A5: Đóng góp của biểu diễn đơn giá và cấu trúc căn

**Lời trình bày khi được hỏi**

Bảng so các cách biểu diễn đầu vào và đầu ra trên cùng 6.289 bản ghi. Phương án dự báo tổng giá có MAPE khoảng 9,816%. Khi dự báo đơn giá và kết hợp thông tin nguồn cùng các tỷ lệ cấu trúc, MAPE khoảng 9,640%, chênh khoảng 0,176 điểm phần trăm.

Các dòng trung gian giúp xem phần cải thiện nằm ở đâu trong các cách biểu diễn đã thử. Đây là phân tích sau lựa chọn để giải thích kết quả, không phải dùng test để chọn thêm mô hình.

**Nếu được hỏi**

- Không cộng hoặc diễn giải chênh lệch từng dòng thành tác động nhân quả độc lập của một nhóm biến.
- Những mức chênh rất nhỏ cần đọc thận trọng; bảng không chứng minh mọi thuộc tính nguồn đều cải thiện dự báo.

## Slide 29. Phụ lục A6: Phân tích trường hợp sai số lớn

**Lời trình bày khi được hỏi**

Ví dụ này là căn 60 m², giá chào trong dữ liệu 820 triệu đồng, còn mô hình dự báo khoảng 1,98 tỷ. Mô hình đã điều chỉnh xuống từ mức nền như các thanh trên hình, nhưng vẫn dự báo cao hơn giá chào khá nhiều.

Khi gặp trường hợp này, cần đối chiếu lại thông tin nguồn, phạm vi tham chiếu và các đặc điểm riêng của căn mà dữ liệu chưa mô tả được. Sai số lớn là lý do để phân tích kỹ, không đủ để kết luận giá nguồn sai hoặc tự loại bản ghi.

**Nếu được hỏi**

- Ví dụ được chọn là trường hợp sai số cao trong cùng mẫu giải thích, không khẳng định là bản ghi sai số lớn nhất của toàn bộ dữ liệu.
- Đơn giá tham chiếu lấy ở cấp thành phố/quận, khoảng 40,45 triệu/m²; đơn giá mô hình khoảng 33,02 triệu/m², còn đơn giá chào khoảng 13,67 triệu/m². Mô hình đã thấp hơn tham chiếu nhưng chưa gần mức giá chào.
- Biểu đồ cộng dồn trên log đơn giá. Các thanh âm làm giảm dự báo so với mức nền của đúng mô hình ngoài mẫu; không đọc trực tiếp thành số tiền VND.
- Phân tích này không được dùng để sửa lại mô hình sau khi đã xem test.

## Slide 30. Phụ lục A7: Công thức các chỉ số đánh giá

**Lời trình bày khi được hỏi**

Với từng căn, em lấy độ lệch tuyệt đối giữa giá dự báo và giá chào. Chia độ lệch này cho giá chào rồi nhân 100 sẽ được sai số phần trăm tuyệt đối, gọi là APE. MAPE là trung bình các APE; MdAPE là trung vị các APE. Cả hai cùng tính bằng phần trăm.

MAE là trung bình độ lệch tuyệt đối bằng tiền. Trong bảng kết quả, em dùng tổng giá căn hộ và đổi đơn vị sang triệu đồng. MAPE cho biết mức sai số tương đối, còn MAE cho biết số tiền lệch trung bình. MdAPE giúp đọc mức sai số ở giữa phân bố mà ít chịu ảnh hưởng của một vài trường hợp sai số rất lớn.

**Nếu được hỏi**

- yᵢ là giá chào trong dữ liệu, ŷᵢ là giá dự báo và n là số bản ghi được đánh giá. Ký hiệu Σᵢ là cộng từ bản ghi thứ nhất đến bản ghi thứ n.
- Công thức được tính sau khi chuyển dự báo về thang giá, không tính trực tiếp trên log giá hoặc log đơn giá.
- Giá chào phải lớn hơn 0 để tính APE. MAPE và MdAPE trên đơn giá bằng kết quả trên tổng giá khi cả giá dự báo và giá chào đều dùng cùng diện tích của từng căn.
- MdAPE 5,94% nghĩa là ít nhất một nửa số bản ghi có APE không vượt quá khoảng mức này. MAPE 8,74% không được đổi thành “độ chính xác 91,26%”.

## Slide 31. Phụ lục A8: Cách đo diện tích trong dữ liệu mô hình

**Lời trình bày khi được hỏi**

Bảng này thống kê nhãn cách đo diện tích trong đầu vào mô hình. Trong 7.842 bản ghi huấn luyện, có 231 bản ghi được nhận diện là thông thủy, tương ứng 2,95%; 32 bản ghi là tim tường, tương ứng 0,41%; còn 7.579 bản ghi chưa xác định được nhãn. Với 1.229 bản ghi test, các số tương ứng là 67, 8 và 1.154.

Mô hình hiện dùng số diện tích đang lưu trong từng bản ghi. Khi có nhãn rõ thì dùng thêm nhãn thông thủy hoặc tim tường; chưa tự quy đổi mọi diện tích về cùng một cách đo. Nhóm chưa xác định mô tả tình trạng nhận diện của đầu vào, không chứng minh tin nguồn không ghi cách đo.

**Nếu được hỏi**

- Số liệu được đếm trực tiếp từ đầu vào chuẩn hóa đã lưu của mô hình, không phải thống kê tất cả các từ nhắc đến diện tích trong tin thô.
- Code hiện tại có thể để nhãn chưa xác định khi một nội dung ghi cả tim tường và thông thủy. Vì vậy không suy ra toàn bộ nhóm chưa xác định đều thiếu thông tin trong nguồn.
- Ví dụ một căn ghi 146 m² tim tường và 137 m² thông thủy: nếu diện tích đang lưu là 146 m² thì phép tính đơn giá dùng 146 m². Phiên bản mô hình hiện tại chưa tự chuyển sang 137 m².
- Cải thiện bước đối chiếu số diện tích với nhãn là một thay đổi dữ liệu cần được kiểm tra riêng, chưa được áp dụng để đổi các kết quả đang báo cáo.

## Slide 32. Phụ lục A9: Số bản ghi theo dự án

**Lời trình bày khi được hỏi**

Biểu đồ dùng toàn bộ 9.071 bản ghi huấn luyện và test. Có 8.825 bản ghi xác định được mã dự án, thuộc 1.124 dự án; 246 bản ghi còn lại chưa xác định được mã dự án. Mỗi cột cho biết có bao nhiêu dự án thuộc một khoảng số bản ghi.

Có 630 dự án dưới 5 bản ghi, trong đó 316 dự án chỉ có một bản ghi. Phân bố này giải thích vì sao bộ tạo giá tham chiếu cần lưu mức hỗ trợ và có phương án mở rộng phạm vi khi dự án không có dữ liệu phù hợp trong phần học.

**Nếu được hỏi**

- Đơn vị là bản ghi theo mã dự án, không khẳng định mỗi bản ghi là một căn độc lập đã xác minh. Dự án khác nhóm tài sản; một dự án có thể chứa nhiều căn hoặc nhiều tin của cùng căn.
- Đây là số lượng trên toàn bộ dữ liệu mô hình, không phải số căn hỗ trợ của từng dự báo. Biểu đồ mức hỗ trợ tham chiếu trong phần chính dùng riêng các nhóm tài sản thuộc phần huấn luyện của mỗi lượt.
- Thống kê không dùng giá hay sai số test và không thay đổi dữ liệu hoặc mô hình.


## Slide 33. Phụ lục A10: Sai số theo từng thị trường

**Lời trình bày khi được hỏi**

Các con số trên hình là sai số từ dự báo ngoài mẫu trong đánh giá chéo, không phải sai số test từng thành phố. Chỉ hiển thị thị trường có ít nhất 200 bản ghi.

Trong các nhóm đang xét, Bình Dương có MAPE khoảng 6,28%, Hà Nội khoảng 9,54% và Khánh Hòa khoảng 12,16%. Mức sai số khác nhau giúp đặt kỳ vọng phù hợp khi đọc dự báo ở từng thị trường, thay vì dùng một tỷ lệ chung cho mọi căn.


**Nếu được hỏi**

- Cỡ mẫu khác nhau được ghi trên từng thanh. Những thị trường ít dữ liệu hơn không được suy kết quả từ hình này.
- MAPE cao hơn chưa chứng minh dữ liệu nguồn sai. Có thể còn khác biệt về phân khúc, thuộc tính chưa quan sát hoặc mức hỗ trợ, nhưng cần bằng chứng riêng để xác định nguyên nhân.
