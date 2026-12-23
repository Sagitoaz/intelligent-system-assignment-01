# TÓM TẮT

Tiểu luận trình bày cách xây dựng một hệ thống thông minh, đi từ học máy, học sâu, Knowledge Graph và RAG tới hệ đa agent, với ứng dụng trong y tế (bệnh tiểu đường) và tài chính (giá nhà, cổ phiếu). Mỗi chương khảo sát các bộ dữ liệu công khai, giải thích mô hình dưới dạng hợp của các hàm và so sánh kết quả với mốc đơn giản.

Ở Chương 2, 3 và 4, một mạng sáu lớp được cài bằng ba cách (NumPy tự viết, Keras, PyTorch) và chấm trên ba bộ dữ liệu mỗi chương; ba cách cho kết quả tương đương. Mạng sâu có ích nhất khi dữ liệu có cấu trúc: CNN sáu lớp đạt {{v:deep.cifar.accuracy}} trên CIFAR-10 so với {{v:deep.cifar.lin.accuracy}} của hồi quy logistic; LSTM sáu lớp giảm sai số dự báo đường huyết từ {{v:deep.cgm.naive.rmse}} xuống {{v:deep.cgm.rmse}} mg/dL. Trên dữ liệu bảng, cây tăng cường vẫn ngang hoặc nhỉnh hơn, và không mô hình nào dự báo được lợi suất cổ phiếu tốt hơn mốc ngây thơ.

Phần tri thức gồm một Knowledge Graph {{v:kg.nodes}} nút, {{v:kg.edges}} cạnh trên Neo4j, truy vấn bằng Cypher và nối trực tiếp với RAG. {{v:kbl.abstract}} Chương 7 mô phỏng ba kiến trúc đa agent, học tăng cường và mô hình tin cậy; kết quả là nền cho hệ đa agent của Project 01.

**Từ khóa:** học máy, CNN, LSTM, Knowledge Graph, Neo4j, Cypher, RAG, mạng nơ-ron đồ thị, hệ đa agent, bệnh tiểu đường.
