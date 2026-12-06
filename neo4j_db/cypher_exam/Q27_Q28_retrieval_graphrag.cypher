// =====================================================================================================
// Câu 27: So sánh truy hồi theo từ khóa, theo vector và theo Knowledge Graph.
// Câu 28: Tích hợp Neo4j KG với RAG cho trợ lý tiểu đường: truy hồi tri thức rồi sinh câu trả lời có căn cứ.
//
// Tham số (chương trình chạy tự điền, trong Neo4j Browser gõ :param trước):
//   $question         câu hỏi dạng chữ, ví dụ 'Which test is used to diagnose gestational diabetes?'
//   $question_vector  384 số của câu hỏi do mô hình MiniLM tính (neo4j_db/embed.py)
// =====================================================================================================

// @title: Q27a – Truy hồi theo từ khóa (full-text, Lucene BM25)
// @explain: Khớp đúng từ trong câu hỏi. Nhanh, dễ giải thích; nhưng hỏi "đường huyết" mà tài liệu viết "glucose" thì trượt.
CALL db.index.fulltext.queryNodes('document_text', $question) YIELD node, score
RETURN node.corpus AS kho, coalesce(node.title, '') AS tieu_de, round(score, 3) AS diem, left(node.text, 110) AS trich_doan
LIMIT 5;

// @title: Q27b – Truy hồi theo vector (độ tương đồng nghĩa)
// @explain: Tìm đoạn có vector gần vector câu hỏi nhất. Hiểu được từ đồng nghĩa; nhưng khó giải thích vì sao chọn.
CALL db.index.vector.queryNodes('document_embedding', 5, $question_vector) YIELD node, score
RETURN node.corpus AS kho, coalesce(node.title, '') AS tieu_de, round(score, 3) AS diem, left(node.text, 110) AS trich_doan;

// @title: Q27c – Truy hồi theo KG: tìm khái niệm trong câu hỏi rồi đi theo cạnh tới tài liệu
// @explain: Bước 1 tìm khái niệm (full-text trên tên khái niệm); bước 2 đi theo MENTIONS/SUPPORTED_BY tới đoạn tài liệu.
CALL db.index.fulltext.queryNodes('concept_names', $question) YIELD node AS c, score
WITH c, score ORDER BY score DESC LIMIT 3
MATCH (c)<-[m:MENTIONS]-(p:Passage)
RETURN c.name AS khai_niem, p.title AS tieu_de, m.count AS so_lan_nhac, left(p.text, 110) AS trich_doan
ORDER BY so_lan_nhac DESC LIMIT 5;

// @title: Q28 – Graph-RAG trong MỘT câu Cypher: vector tìm đoạn, đồ thị bổ sung khái niệm và nguồn
// @explain: Đây là ngữ cảnh đưa cho mô hình ngôn ngữ: đoạn văn + nguồn (để trích dẫn) + khái niệm liên quan (để mở rộng).
CALL db.index.vector.queryNodes('document_embedding', 5, $question_vector) YIELD node AS doc, score
OPTIONAL MATCH (doc)-[:MENTIONS]->(c:Concept)
OPTIONAL MATCH (c)-[rel:DIAGNOSED_BY|HAS_SYMPTOM|HAS_COMPLICATION|MANAGED_BY]->(related:Concept)
OPTIONAL MATCH (src:Source)-[:HAS_PASSAGE]->(doc)
RETURN coalesce(doc.title, '') AS doan, round(score, 3) AS diem, coalesce(src.url, doc.url) AS nguon,
       collect(DISTINCT c.name_vi)[..4] AS khai_niem_nhac_toi,
       collect(DISTINCT type(rel) + ' → ' + related.name_vi)[..4] AS tri_thuc_mo_rong;
