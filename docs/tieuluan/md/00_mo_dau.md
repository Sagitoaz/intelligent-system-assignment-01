# MỞ ĐẦU

## 1. Lý do chọn đề tài

Trí tuệ nhân tạo (Artificial Intelligence – AI) đã chuyển từ phòng thí nghiệm vào đời sống: mạng nơ-ron đọc ảnh y khoa, mô hình ngôn ngữ lớn trả lời câu hỏi chuyên môn, còn các tác tử (agent) tự lập kế hoạch và gọi công cụ để hoàn thành nhiệm vụ. Tại Việt Nam, Luật Trí tuệ nhân tạo có hiệu lực từ ngày 01/3/2026 [@vn_ai_law2025] đặt ra yêu cầu phát triển hệ thống AI vừa hiệu quả, vừa minh bạch và có trách nhiệm. Với người học, điều đó đòi hỏi không chỉ biết từng kỹ thuật riêng lẻ mà còn biết **kết hợp** chúng thành một hệ thống thông minh hoàn chỉnh: mô hình học từ dữ liệu, tri thức có cấu trúc, cơ chế truy hồi tài liệu và các tác tử phối hợp với nhau.

Tiểu luận chọn **bệnh tiểu đường** làm bài toán xuyên suốt. Đây là bệnh mạn tính phổ biến hàng đầu thế giới, với khoảng 589 triệu người trưởng thành mắc bệnh năm 2024 và hơn bốn phần mười chưa được chẩn đoán [@idf2025atlas]. Bài toán có đủ các thành phần để rèn luyện từng kỹ thuật của môn học: dữ liệu khảo sát và xét nghiệm công khai, quy mô lớn, cập nhật hằng năm cho học máy; ảnh y khoa cho mạng tích chập; tri thức y khoa chuẩn hóa cho Knowledge Graph và RAG; quy trình chăm sóc nhiều vai trò cho hệ đa tác tử. Song song, tiểu luận dùng hai bài toán **tài chính** (giá nhà và giá cổ phiếu) làm miền đối chứng, để làm rõ khác biệt giữa hồi quy và phân loại, giữa dữ liệu bảng và dữ liệu chuỗi thời gian, và để kiểm tra giới hạn của các mô hình khi tín hiệu yếu.

## 2. Mục tiêu nghiên cứu

1. Hệ thống hóa nền tảng của hệ thống thông minh: học máy và học sâu, mạng tích chập (CNN), mạng hồi quy (RNN, LSTM), Knowledge Graph và Neo4j, sinh có truy hồi (RAG), tác tử thông minh và hệ đa tác tử, theo trình tự từ trực giác đến công thức và mã nguồn.
2. Thực nghiệm từng kỹ thuật trên dữ liệu công khai **mới nhất có thể** (khảo sát CDC BRFSS 2025, NHANES 2021–2023, bài báo PubMed 2024–2026, giá cổ phiếu đến cuối năm 2026), với quy trình đánh giá trung thực: chia dữ liệu đúng cách, có đường cơ sở, có khoảng tin cậy và kiểm định theo thời gian.
3. Cài đặt các mô hình cốt lõi theo ba cách – tự viết bằng NumPy, Keras và PyTorch – để hiểu bản chất thuật toán thay vì chỉ gọi thư viện.
4. Xây dựng Knowledge Graph bệnh tiểu đường trên Neo4j từ nhiều nguồn, kết hợp với RAG để sinh câu trả lời có căn cứ và trích dẫn nguồn.
5. Phân tích kiến trúc và cơ chế phối hợp của hệ đa tác tử, làm nền tảng cho Project 01 – hệ đa tác tử hỗ trợ sàng lọc và tư vấn bệnh tiểu đường.

## 3. Câu hỏi nghiên cứu

- **CH1.** Trên dữ liệu bảng quy mô lớn (giá nhà, khảo sát sức khỏe), các mô hình học máy cơ bản và mạng nơ-ron nhiều lớp đạt hiệu quả thế nào so với đường cơ sở; mô hình học trên dữ liệu năm 2025 có giữ được chất lượng khi áp dụng cho năm khác không?
- **CH2.** CNN học được những đặc trưng gì từ ảnh, và hiệu quả của nó thay đổi thế nào từ ảnh đơn giản (Fashion-MNIST) đến ảnh tự nhiên (CIFAR-10) và ảnh y khoa (MedMNIST)?
- **CH3.** LSTM khắc phục vấn đề gradient biến mất của RNN đến mức nào, và các mạng hồi quy có dự báo giá cổ phiếu tốt hơn đường cơ sở đơn giản không?
- **CH4.** Knowledge Graph trên Neo4j hỗ trợ truy xuất, suy luận và RAG ra sao; cách truy hồi nào (từ khóa, vector, đồ thị) hiệu quả nhất cho câu hỏi về bệnh tiểu đường?
- **CH5.** Kiến trúc tác tử và cơ chế phối hợp nào phù hợp cho một hệ thống hỗ trợ bệnh tiểu đường gồm nhiều thành phần AI?

## 4. Đối tượng và phạm vi nghiên cứu

**Đối tượng nghiên cứu** là các kỹ thuật xây dựng hệ thống thông minh: học máy và mạng nơ-ron nhiều lớp, CNN, RNN/LSTM/GRU và Transformer cho chuỗi, mạng nơ-ron đồ thị, Knowledge Graph và cơ sở dữ liệu đồ thị Neo4j, RAG, tác tử thông minh, hệ đa tác tử và học tăng cường.

**Phạm vi dữ liệu** gồm các bộ dữ liệu công khai: khảo sát CDC BRFSS 2024–2025 và NHANES 08/2021–08/2023 (bệnh tiểu đường); dữ liệu bất động sản Hoa Kỳ (giá nhà); giá cổ phiếu từ Yahoo Finance (cổ phiếu); Fashion-MNIST, CIFAR-10 và MedMNIST (ảnh); PrimeKG, PubMed 2024–2026, MedQuAD và tài liệu NIDDK/CDC (tri thức y khoa). **Phạm vi ứng dụng**: các mô hình phục vụ học tập và sàng lọc tham khảo, không thay thế chẩn đoán của nhân viên y tế và không đưa ra khuyến nghị đầu tư.

## 5. Phương pháp nghiên cứu

Tiểu luận kết hợp **nghiên cứu tài liệu** (giáo trình kinh điển [@russell2021; @goodfellow2016], công trình gốc và công bố mới nhất đến năm 2026, trong đó có các nghiên cứu của nhóm giảng viên về cơ sở tri thức và hệ đa tác tử [@dieu1994kb; @nguyen2013trust]) với **thực nghiệm định lượng**. Mọi thực nghiệm tuân thủ các nguyên tắc: (i) mọi phép tiền xử lý chỉ học trên tập huấn luyện; (ii) siêu tham số và ngưỡng quyết định chỉ chọn trên tập xác thực, tập kiểm tra chỉ dùng một lần; (iii) dữ liệu theo thời gian được chia theo thời gian; (iv) mọi mô hình được so với đường cơ sở đơn giản; (v) số liệu trong báo cáo được điền tự động từ tệp kết quả, mã nguồn và notebook đi kèm cho phép tái lập.

## 6. Bố cục tiểu luận

Ngoài Mở đầu, Kết luận, Tài liệu tham khảo và Phụ lục, tiểu luận gồm bảy chương:

- **Chương 1** tổng quan lịch sử AI, ứng dụng trong y tế và tài chính, giới thiệu các bộ dữ liệu.
- **Chương 2** trình bày học máy và mạng nơ-ron nhiều lớp, thực nghiệm hồi quy giá nhà và phân loại bệnh tiểu đường.
- **Chương 3** trình bày mạng nơ-ron tích chập, thực nghiệm phân loại ảnh và ảnh y khoa.
- **Chương 4** trình bày RNN, LSTM và các mô hình chuỗi, thực nghiệm dự báo giá cổ phiếu.
- **Chương 5** trình bày Knowledge Graph, Neo4j và RAG cho bệnh tiểu đường.
- **Chương 6** trình bày học sâu trên đồ thị, nối Knowledge Graph với mạng nơ-ron.
- **Chương 7** trình bày tác tử thông minh, hệ đa tác tử và học tăng cường.

Hệ đa tác tử hỗ trợ bệnh tiểu đường xây dựng trên nền các chương này được trình bày trong báo cáo Project 01.
