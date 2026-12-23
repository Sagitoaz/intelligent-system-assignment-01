// =====================================================================================================
// Chuẩn bị cơ sở tri thức: ràng buộc khóa và chỉ mục.
//
// Ràng buộc UNIQUE giữ cho mỗi thực thể chỉ có MỘT nút (nạp lại nhiều lần không sinh bản trùng).
// Chỉ mục giúp tìm nhanh ĐIỂM XUẤT PHÁT; từ đó trở đi Neo4j đi theo con trỏ của cạnh.
// Các lệnh có IF NOT EXISTS nên chạy lại không lỗi. Bản Python tương ứng: neo4j_db/load.py, neo4j_db/embed.py
// =====================================================================================================

// @title: S1 – Ràng buộc khóa: mỗi bệnh có đúng một nút theo id
CREATE CONSTRAINT disease_id IF NOT EXISTS FOR (d:Disease) REQUIRE d.id IS UNIQUE;

// @title: S2 – Chỉ mục toàn văn trên tài liệu (tìm theo từ khóa, chấm điểm BM25)
CREATE FULLTEXT INDEX document_text IF NOT EXISTS FOR (n:Document) ON EACH [n.text, n.title];

// @title: S3 – Chỉ mục vector HNSW trên tài liệu (tìm theo nghĩa, 384 chiều, độ đo cosin)
CREATE VECTOR INDEX document_embedding IF NOT EXISTS FOR (n:Document) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}};

// @title: S4 – Ba chỉ mục mà bước truy hồi của RAG dùng tới
SHOW INDEXES YIELD name, type, labelsOrTypes, properties, state
WHERE name IN ['document_text', 'document_embedding', 'concept_names']
RETURN name AS ten, type AS loai, labelsOrTypes AS nhan, properties AS thuoc_tinh, state AS trang_thai
ORDER BY ten;
