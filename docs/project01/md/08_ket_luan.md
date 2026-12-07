# KẾT LUẬN

Báo cáo đã xây dựng và đánh giá **Phòng khám AI**, một hệ đa agent hỗ trợ sàng lọc nguy cơ và tư vấn kiến thức về bệnh tiểu đường, chạy hoàn toàn trên máy cá nhân. Hệ gồm sáu agent chuyên trách (dự đoán nguy cơ, tri thức, an toàn, phản biện, huấn luyện viên lối sống, báo cáo) và một bộ điều phối ghép ý kiến thành lời tư vấn cuối cùng.

**Kết quả chính.**

- *Mô hình học sâu.* Mạng MLP {{v:p.dl.n_features}} đặc trưng với {{v:p.dl.n_params}} tham số, huấn luyện trên {{v:p.dl.train_rows}} hồ sơ của khảo sát CDC BRFSS 2025, đạt AUC {{v:p.dl.auc}} và macro-F1 {{v:p.dl.f1}} trên {{v:p.dl.test_rows}} hồ sơ kiểm tra; AUC giữ ở {{v:p.dl.t_auc24}} khi áp dụng cho BRFSS 2024. Mô hình xếp hạng nguy cơ tương đối ổn định nhưng phát hiện tiền tiểu đường còn yếu (recall {{v:p.dl.recall_pre}}) và xác suất chưa được hiệu chuẩn.
- *Tri thức và RAG.* Đồ thị tri thức {{v:p.neo.nodes}} khái niệm, {{v:p.neo.edges}} quan hệ trên Neo4j, nối với kho {{v:p.corpus}} đoạn tài liệu của NIDDK, CDC và MedlinePlus. Truy hồi lai đạt hit@3 {{v:p.ret.hy.en_h3}} trên câu hỏi tiếng Anh; câu trả lời trích nguyên văn có nguồn, {{v:p.ans.cite}} câu có đường dẫn trích dẫn. Điểm cộng theo đồ thị chưa cải thiện thứ hạng đoạn so với BM25.
- *Phối hợp agent.* Trên {{v:p.co.n}} lượt hội chẩn có {{v:p.co.fail}} vi phạm giao thức; agent phản biện nâng mức nguy cơ ở {{v:p.co.escalated}} lượt khi số đo trực tiếp mâu thuẫn với dự đoán thống kê. Tình huống điển hình là hồ sơ có đường huyết lúc đói 190 mg/dL nhưng khảo sát "khỏe mạnh": mô hình đơn lẻ báo mức *{{v:p.sc.mlp_level}}*, hệ đa agent kết luận mức *{{v:p.sc.level}}* và giải thích lý do.
- *Hiệu năng và độ tin cậy.* Toàn luồng hội chẩn có trung vị {{v:p.lat.total.p50}} ms; không có lỗi máy chủ nào trên {{v:p.rel.n}} hồ sơ hỏng; khi Neo4j không khả dụng, hệ tự chuyển sang bản đồ thị lưu trong tệp với kết quả truy hồi giống hệt.

**Giới hạn.** Mô hình học từ dữ liệu khảo sát tự khai của Hoa Kỳ, không có xét nghiệm, nên chỉ ước lượng nguy cơ chứ không chẩn đoán; tỉ lệ báo động giả {{v:p.dl.false_alarm}} và chênh lệch giữa các nhóm tuổi cần được theo dõi. Đồ thị tri thức nhỏ, chưa được chuyên gia y khoa thẩm định; kho tài liệu bằng tiếng Anh; bộ câu hỏi đánh giá nhỏ và chưa có đánh giá của bác sĩ hay thử nghiệm với người dùng. Hệ thống là sản phẩm học tập, không phải thiết bị y tế.

**Hướng phát triển** (chưa cài đặt, Mục 7.4): tách agent thành dịch vụ độc lập và điều phối động; thay quy tắc ưu tiên cố định bằng mô hình tin cậy giữa các agent; hiệu chuẩn xác suất và bổ sung dữ liệu có xét nghiệm, dữ liệu Việt Nam; mở rộng đồ thị tri thức từ nguồn chuẩn có bác sĩ duyệt; bổ sung xác thực, phân quyền, mã hóa đường truyền và nhật ký kiểm toán trước khi đưa vào sử dụng thực tế.
