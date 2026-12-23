// =====================================================================================================
// Câu 28, 46, 47: cơ sở tri thức (KB) nối với RAG như thế nào?
//
// Bốn bước, mỗi bước một câu Cypher. $question là câu hỏi, $question_vector là vector MiniLM của câu hỏi.
//   B1 câu hỏi → khái niệm trong KB      B2 khái niệm → sự kiện (bộ ba) có nguồn
//   B3 khái niệm → đoạn văn làm bằng chứng B4 gộp tất cả thành ngữ cảnh đưa cho mô hình ngôn ngữ
// =====================================================================================================

// @title: B1 – Liên kết câu hỏi với khái niệm trong KB bằng chỉ mục full-text
CALL db.index.fulltext.queryNodes('concept_names', $question) YIELD node, score
WHERE node:Concept
RETURN node.id AS ma, node.name AS ten, node.name_vi AS ten_vi, round(score, 2) AS diem
ORDER BY score DESC LIMIT 5;

// @title: B2 – Sự kiện trong KB: các bộ ba quanh khái niệm, kèm tiêu chí ghi trên cạnh
MATCH (d:Concept {id: 'disease:gestational'})-[r]->(x:Concept)
RETURN d.name AS chu_ngu, type(r) AS vi_ngu, x.name AS tan_ngu, r.criterion AS tieu_chi;

// @title: B3 – Bằng chứng: đoạn văn nhắc tới khái niệm, xếp theo độ gần nghĩa với câu hỏi
MATCH (s:Source)-[:HAS_PASSAGE]->(p:Passage)-[:MENTIONS]->(:Concept {id: 'disease:gestational'})
WITH s, p, vector.similarity.cosine(p.embedding, $question_vector) AS diem
RETURN p.id AS doan, p.title AS tieu_de, round(diem, 3) AS diem, s.url AS nguon
ORDER BY diem DESC LIMIT 3;

// @title: B4 – Gộp: một câu Cypher trả về sự kiện và bằng chứng cho RAG
MATCH (d:Concept {id: 'disease:gestational'})
CALL (d) {
  MATCH (d)-[r]->(x:Concept)
  RETURN collect(d.name + ' ' + type(r) + ' ' + x.name + coalesce(' (' + r.criterion + ')', '')) AS su_kien
}
CALL (d) {
  MATCH (s:Source)-[:HAS_PASSAGE]->(p:Passage)-[:MENTIONS]->(d)
  WITH s, p, vector.similarity.cosine(p.embedding, $question_vector) AS diem ORDER BY diem DESC LIMIT 3
  RETURN collect({doan: p.id, tieu_de: p.title, nguon: s.url}) AS bang_chung
}
RETURN d.name AS khai_niem, su_kien, bang_chung;
