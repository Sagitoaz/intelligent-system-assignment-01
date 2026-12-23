# MỞ ĐẦU

## 1. Lý do chọn đề tài

Trí tuệ nhân tạo (Artificial Intelligence – AI) đã chuyển từ phòng thí nghiệm vào đời sống: mạng nơ-ron đọc ảnh y khoa, mô hình ngôn ngữ lớn trả lời câu hỏi chuyên môn, còn các agent tự lập kế hoạch và gọi công cụ để hoàn thành nhiệm vụ. Tại Việt Nam, Luật Trí tuệ nhân tạo có hiệu lực từ ngày 01/3/2026 [@vn_ai_law2025] đặt ra yêu cầu phát triển hệ thống AI vừa hiệu quả, vừa minh bạch và có trách nhiệm. Với người học, điều đó đòi hỏi không chỉ biết từng kỹ thuật riêng lẻ mà còn biết **kết hợp** chúng thành một hệ thống thông minh hoàn chỉnh: mô hình học từ dữ liệu, tri thức có cấu trúc, cơ chế truy hồi tài liệu và các agent phối hợp với nhau.

Mỗi kỹ thuật của môn học phù hợp với một loại dữ liệu riêng, nên tiểu luận dùng **nhiều chủ đề và nhiều bộ dữ liệu công khai**: dữ liệu bảng (khảo sát sức khỏe, giá nhà), ảnh (Fashion-MNIST, CIFAR-10, ảnh y khoa), chuỗi thời gian (đường huyết đo liên tục, bụi mịn PM2.5 Hà Nội, giá cổ phiếu), văn bản và Knowledge Graph (tài liệu y khoa, bài báo khoa học). Hai lĩnh vực ứng dụng được đặt cạnh nhau: **y tế** (bệnh tiểu đường) và **tài chính** (giá nhà, giá cổ phiếu). Bệnh tiểu đường là chủ đề nối nhiều chương nhất và là nền của Project 01: đây là bệnh mạn tính phổ biến hàng đầu thế giới, khoảng 589 triệu người trưởng thành mắc bệnh năm 2024 và hơn bốn phần mười chưa được chẩn đoán [@idf2025atlas], đồng thời có dữ liệu khảo sát, ảnh võng mạc, tri thức y khoa và quy trình chăm sóc nhiều vai trò. Các bài toán tài chính đóng vai trò đối chứng: giúp làm rõ khác biệt giữa hồi quy và phân loại, giữa dữ liệu bảng và chuỗi thời gian, và kiểm tra giới hạn của mô hình khi tín hiệu dự báo yếu.

## 2. Mục tiêu nghiên cứu

1. Hệ thống hóa nền tảng của hệ thống thông minh: học máy và học sâu, mạng tích chập (CNN), mạng hồi quy (RNN, LSTM), Knowledge Graph và Neo4j, sinh có truy hồi (RAG), agent thông minh và hệ đa agent, theo trình tự từ trực giác đến công thức và mã nguồn.
2. Thực nghiệm từng kỹ thuật trên dữ liệu công khai **mới nhất có thể** (khảo sát CDC BRFSS 2025, NHANES 2021–2023, bài báo PubMed 2024–2026, giá cổ phiếu đến cuối năm 2026), với quy trình đánh giá trung thực: chia dữ liệu đúng cách, có baseline, có khoảng tin cậy và kiểm định theo thời gian.
3. Cài đặt các mạng sáu lớp theo ba cách – tự viết bằng NumPy, Keras và PyTorch – trên ba bộ dữ liệu mỗi chương (Chương 2, 3, 4), và giải thích mỗi mạng dưới dạng hợp của các hàm để hiểu bản chất thuật toán thay vì chỉ gọi thư viện.
4. Xây dựng Knowledge Graph về bệnh tiểu đường trên Neo4j từ nhiều nguồn, kết hợp với RAG để sinh câu trả lời có căn cứ và trích dẫn nguồn.
5. Phân tích kiến trúc và cơ chế phối hợp của hệ đa agent, làm nền tảng cho Project 01 – hệ đa agent hỗ trợ sàng lọc và tư vấn bệnh tiểu đường.

## 3. Câu hỏi nghiên cứu

- **CH1.** Trên dữ liệu bảng quy mô lớn (giá nhà, khảo sát sức khỏe), các mô hình học máy cơ bản và mạng nơ-ron nhiều lớp đạt hiệu quả thế nào so với baseline; mô hình học trên dữ liệu năm 2025 có giữ được chất lượng khi áp dụng cho năm khác không?
- **CH2.** CNN học được những đặc trưng gì từ ảnh, và hiệu quả của nó thay đổi thế nào từ ảnh đơn giản (Fashion-MNIST) đến ảnh tự nhiên (CIFAR-10) và ảnh y khoa (MedMNIST)?
- **CH3.** LSTM khắc phục vấn đề gradient biến mất của RNN đến mức nào, và các mạng hồi quy có dự báo giá cổ phiếu tốt hơn baseline đơn giản không?
- **CH4.** Knowledge Graph trên Neo4j hỗ trợ truy xuất, suy luận và RAG ra sao; cách truy hồi nào (từ khóa, vector, đồ thị) hiệu quả nhất cho câu hỏi về bệnh tiểu đường?
- **CH5.** Kiến trúc agent và cơ chế phối hợp nào phù hợp cho một hệ thống hỗ trợ bệnh tiểu đường gồm nhiều thành phần AI?

## 4. Đối tượng và phạm vi nghiên cứu

**Đối tượng nghiên cứu** là các kỹ thuật xây dựng hệ thống thông minh: học máy và mạng nơ-ron nhiều lớp, CNN, RNN/LSTM/GRU và Transformer cho chuỗi, mạng nơ-ron đồ thị, Knowledge Graph và cơ sở dữ liệu đồ thị Neo4j, RAG, agent thông minh, hệ đa agent và học tăng cường.

**Phạm vi dữ liệu** gồm các bộ dữ liệu công khai theo nhiều chủ đề: khảo sát CDC BRFSS 2024–2025 và NHANES 08/2021–08/2023 (sức khỏe, bệnh tiểu đường); dữ liệu bất động sản Hoa Kỳ (giá nhà); giá cổ phiếu từ Yahoo Finance; đường huyết liên tục CGMacros và bụi mịn PM2.5 Hà Nội (chuỗi thời gian); Fashion-MNIST, CIFAR-10 và MedMNIST (ảnh); PrimeKG, PubMed 2024–2026, MedQuAD và tài liệu NIDDK/CDC (tri thức và bài báo y khoa). **Phạm vi ứng dụng**: các mô hình phục vụ học tập và sàng lọc tham khảo, không thay thế chẩn đoán của nhân viên y tế và không đưa ra khuyến nghị đầu tư.

## 5. Phương pháp nghiên cứu

Tiểu luận kết hợp **nghiên cứu tài liệu** (giáo trình kinh điển [@russell2021; @goodfellow2016], công trình gốc và công bố mới nhất đến năm 2026, trong đó có các nghiên cứu của nhóm giảng viên về cơ sở tri thức và hệ đa agent [@dieu1994kb; @nguyen2013trust]) với **thực nghiệm định lượng**. Mọi thực nghiệm tuân thủ các nguyên tắc: (i) mọi phép tiền xử lý chỉ học trên tập huấn luyện; (ii) siêu tham số và ngưỡng quyết định chỉ chọn trên tập xác thực, tập kiểm tra chỉ dùng một lần; (iii) dữ liệu theo thời gian được chia theo thời gian; (iv) mọi mô hình được so với baseline đơn giản; (v) số liệu trong báo cáo được điền tự động từ tệp kết quả, mã nguồn và notebook đi kèm cho phép tái lập.

## 6. Bố cục tiểu luận và vai trò của AI trong từng chương

Ngoài Mở đầu, Kết luận, Tài liệu tham khảo và Phụ lục, tiểu luận gồm bảy chương. Chương 1 là tổng quan (lịch sử AI, ứng dụng trong y tế và tài chính, các bộ dữ liệu); sáu chương còn lại mỗi chương dùng một nhóm kỹ thuật AI cho một loại dữ liệu và một bài toán cụ thể, tóm tắt ở Bảng 0.1.

Bảng 0.1. Kỹ thuật AI, bài toán và kết quả chính của từng chương.
| Chương | AI dùng gì | AI làm gì (bài toán, dữ liệu) | Kết quả chính |
|---|---|---|---|
| 2. Học máy và mạng nơ-ron nhiều lớp | Hồi quy, phân loại, cây tăng cường gradient, MLP (NumPy, Keras, PyTorch) | **Dự báo giá nhà** trên {{v:ch2.house.n_rows}} tin đăng và **dự đoán nguy cơ tiểu đường** từ BRFSS 2025 (kiểm định thêm trên BRFSS 2024) và NHANES 2021–2023 | Giá nhà R² = {{v:ch2.house.hgb.r2}} (trên log giá); tiểu đường AUC = {{v:ch2.diab.dep.auc}} |
| 3. Mạng nơ-ron tích chập (CNN) | CNN, ResNet, Grad-CAM | **Phân loại ảnh**: quần áo (Fashion-MNIST), vật thể (CIFAR-10), ảnh võng mạc và ảnh da (MedMNIST) | Fashion-MNIST {{v:ch3.fm.mid_acc}}; CIFAR-10 {{v:ch3.cifar.best_acc}}; AUC ảnh da {{v:ch3.med.derma64.resnet18_imagenet.auc}}, ảnh võng mạc {{v:ch3.med.retin64.resnet18_imagenet.auc}} |
| 4. RNN và LSTM | RNN, LSTM, GRU, CNN-1D, Transformer (LSTM sáu lớp viết bằng NumPy, Keras, PyTorch) | **Dự báo chuỗi thời gian**: đường huyết, PM2.5 Hà Nội, lợi suất và hướng giá của {{v:ch4.n_tickers}} mã cổ phiếu; thí nghiệm gradient biến mất | Đường huyết sau 30 phút: RMSE {{v:deep.cgm.rmse}} mg/dL so với {{v:deep.cgm.naive.rmse}} của mốc giữ nguyên; cổ phiếu: không vượt baseline có ý nghĩa thống kê (p = {{v:ch4.sum_dm_p}}); LSTM chỉ nhớ xa hơn RNN khi khởi tạo cổng quên thiên về giữ |
| 5. Knowledge Graph, Neo4j và RAG | Knowledge Graph, Cypher, tìm kiếm từ khóa và vector, mô hình ngôn ngữ (Qwen) | **Lưu và truy vấn tri thức tiểu đường** ({{v:kg.nodes}} nút), **truy hồi tài liệu** và **trả lời có trích dẫn** | RAG tăng độ bám tài liệu từ {{v:gen.grounding_closed}} lên {{v:gen.grounding_rag}}; từ chối {{v:gen.refused_out_of_scope}} câu ngoài phạm vi; {{v:kbl.cell}} |
| 6. Học sâu trên đồ thị | GCN, GraphSAGE, GAT, GCN sáu lớp có kết nối tắt | **Phân loại chủ đề bài báo** PubMed dựa trên đồ thị trích dẫn ({{v:ch6.nodes}} bài); **dự đoán cạnh** trong PrimeKG | Độ chính xác: MLP {{v:ch6.random4.mlp.acc}}, GCN {{v:ch6.random4.gcn.acc}}, GraphSAGE {{v:ch6.random4.sage.acc}} |
| 7. Agent và hệ đa agent | Agent, hệ đa agent, MDP và học tăng cường, mô hình tin cậy | **Phối hợp nhiều agent** cho bài toán sàng lọc; **học chính sách tư vấn** bằng Q-learning | Khi coordinator hỏng: kiến trúc tập trung hoàn thành {{v:ch7.mas.cen.coord_done}} nhiệm vụ, phi tập trung {{v:ch7.mas.dec.coord_done}}; mô hình tin cậy đạt {{v:ch7.trust.liars.combo_full.all}} so với {{v:ch7.trust.liars.random.all}} khi chọn ngẫu nhiên |

Nhìn tổng thể, các chương lần lượt trình bày bốn việc nối tiếp nhau của một hệ thống thông minh: **học từ dữ liệu** (Chương 2, 3, 4), **biết gì** (Knowledge Graph ở Chương 5 và đồ thị ở Chương 6), **tìm và trả lời** (RAG ở Chương 5) và **phối hợp hành động** (agent ở Chương 7). Hệ đa agent hỗ trợ bệnh tiểu đường xây dựng trên nền các chương này được trình bày trong báo cáo Project 01.
