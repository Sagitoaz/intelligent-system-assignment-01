# TÓM TẮT

Báo cáo trình bày **Phòng khám AI**, một hệ đa agent hỗ trợ sàng lọc nguy cơ và tư vấn kiến thức về bệnh tiểu đường, chạy trên máy cá nhân. Một agent điều phối giao việc cho sáu agent chuyên môn: dự đoán nguy cơ bằng học sâu, tra cứu tri thức, kiểm tra an toàn bằng luật, phản biện, gợi ý sinh hoạt bằng học tăng cường và lập báo cáo.

Mô hình học sâu được huấn luyện trên {{v:p.dl.train_rows}} hồ sơ CDC BRFSS 2025, đạt AUC {{v:p.dl.auc}} trên tập kiểm tra. Tri thức gồm một Knowledge Graph trên Neo4j ({{v:p.neo.nodes}} khái niệm, {{v:p.neo.edges}} quan hệ) nối với {{v:p.corpus}} đoạn tài liệu của NIDDK, CDC, MedlinePlus; truy hồi lai đạt hit@3 {{v:p.ret.hy.en_h3}} trên câu hỏi tiếng Anh. Trong {{v:p.co.n}} lượt hội chẩn thử nghiệm, agent phản biện nâng mức nguy cơ ở {{v:p.co.escalated}} lượt khi số đo mâu thuẫn với dự đoán; toàn luồng mất trung vị {{v:p.lat.total.p50}} ms.

Hệ thống là sản phẩm học tập, không thay thế chẩn đoán của bác sĩ. Điểm yếu chính: phát hiện tiền tiểu đường còn kém, Knowledge Graph nhỏ và chưa được chuyên gia thẩm định.

**Từ khóa:** hệ đa agent, bệnh tiểu đường, học sâu, Knowledge Graph, Neo4j, Cypher, RAG, học tăng cường.
