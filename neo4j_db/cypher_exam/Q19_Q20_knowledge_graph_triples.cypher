// =====================================================================================================
// Câu 19: Knowledge Graph là gì? Thực thể, quan hệ, thuộc tính – ví dụ trong miền tiểu đường.
// Câu 20: Biểu diễn tri thức bằng bộ ba (chủ ngữ – vị ngữ – tân ngữ); dựng ít nhất 5 bộ ba.
//
// Cách đọc: mỗi khối bắt đầu bằng "// @title" là một truy vấn. Chạy trong Neo4j Browser (http://localhost:7474)
// hoặc bằng: python -m neo4j_db.exam_queries
// =====================================================================================================

// @title: Q19a – Một thực thể và các thuộc tính của nó
// @explain: Nút "Tiểu đường típ 2" có nhãn Disease và các thuộc tính name, name_vi, description.
MATCH (d:Disease {id: 'disease:type2'})
RETURN d.name AS ten_tieng_anh, d.name_vi AS ten_tieng_viet, d.description AS mo_ta, labels(d) AS nhan;

// @title: Q19b – Các loại quan hệ quanh "Tiểu đường típ 2"
// @explain: Đếm số quan hệ theo từng loại và loại nút ở đầu bên kia: thấy ngay KG nối bệnh với gen, thuốc, triệu chứng, bài báo, bệnh nhân.
MATCH (d:Disease {id: 'disease:type2'})-[r]-(x)
RETURN type(r) AS quan_he, labels(x)[0] AS loai_nut_ben_kia, count(*) AS so_luong
ORDER BY so_luong DESC;

// @title: Q20 – Mười bốn bộ ba (chủ ngữ, vị ngữ, tân ngữ) trong lõi tri thức, hai bộ ba cho mỗi loại quan hệ
// @explain: Mỗi cạnh giữa hai khái niệm chính là một bộ ba. Ví dụ (Thừa cân, INCREASES_RISK_OF, Tiểu đường típ 2).
// Lấy tối đa 2 bộ ba cho mỗi loại quan hệ để thấy đủ các kiểu tri thức.
MATCH (s:Concept)-[r]->(o:Concept)
WHERE type(r) IN ['INCREASES_RISK_OF', 'HAS_SYMPTOM', 'DIAGNOSED_BY', 'HAS_COMPLICATION', 'MANAGED_BY', 'IS_A', 'MEASURES']
WITH type(r) AS vi_ngu, s, o ORDER BY s.name_vi, o.name_vi
WITH vi_ngu, collect([s.name_vi, o.name_vi])[..2] AS cap
UNWIND cap AS c
RETURN c[0] AS chu_ngu, vi_ngu, c[1] AS tan_ngu
ORDER BY vi_ngu;
