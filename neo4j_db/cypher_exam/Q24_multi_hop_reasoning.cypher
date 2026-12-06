// =====================================================================================================
// Câu 24: Neo4j hỗ trợ truy xuất và suy luận tri thức thế nào? Ví dụ đi qua NHIỀU quan hệ liên tiếp.
//
// Ý chính: SQL phải JOIN nhiều bảng; Neo4j chỉ cần "đi theo cạnh". Mỗi bước đi là một bước suy luận.
// =====================================================================================================

// @title: Q24a – 3 bước: bệnh nhân → yếu tố nguy cơ → bệnh → lời khuyên
// @explain: Từ yếu tố nguy cơ của bệnh nhân, suy ra bệnh mà yếu tố đó làm tăng nguy cơ và lời khuyên tương ứng.
MATCH (p:Patient {id: 'patient:nhanes:135957'})-[:HAS_RISK_FACTOR]->(r:RiskFactor)-[:INCREASES_RISK_OF]->(d:Disease)
OPTIONAL MATCH (rec:Recommendation) WHERE (r)-[:MANAGED_BY]->(rec) OR (d)-[:PREVENTED_BY]->(rec)
RETURN r.name_vi AS yeu_to_nguy_co, d.name_vi AS lam_tang_nguy_co, collect(DISTINCT rec.name_vi) AS loi_khuyen;

// @title: Q24b – 4 bước: yếu tố nguy cơ → bệnh → (là một dạng của) → biến chứng
// @explain: "Hút thuốc làm tăng nguy cơ tiểu đường típ 2; típ 2 là một dạng tiểu đường; tiểu đường gây biến chứng mắt."
MATCH path = (r:RiskFactor {id: 'risk:smoking'})-[:INCREASES_RISK_OF]->(:Disease)-[:IS_A]->(:Disease)-[:HAS_COMPLICATION]->(c:Complication)
RETURN [n IN nodes(path) | n.name_vi] AS chuoi_suy_luan, c.name_vi AS bien_chung;

// @title: Q24c – Suy luận an toàn thuốc: thuốc điều trị và thuốc CHỐNG CHỈ ĐỊNH cho tiểu đường típ 2 (PrimeKG)
// @explain: Một agent an toàn có thể hỏi: thuốc nào điều trị, thuốc nào cần tránh, và thuốc điều trị nhắm vào gen nào.
MATCH (d:Disease {id: 'disease:type2'})
CALL (d) {
  MATCH (c:Compound)-[:TREATS]->(d) RETURN 'điều trị' AS vai_tro, c
  UNION
  MATCH (c:Compound)-[:CONTRAINDICATED_FOR]->(d) RETURN 'chống chỉ định' AS vai_tro, c
}
OPTIONAL MATCH (c)-[:TARGETS]->(g:Gene)
RETURN vai_tro, count(DISTINCT c) AS so_thuoc, collect(DISTINCT c.name)[..8] AS vi_du_thuoc, count(DISTINCT g) AS so_gen_dich
ORDER BY vai_tro;

// @title: Q24d – Tổng hợp trên dữ liệu lớn: tỉ lệ tiểu đường theo số yếu tố nguy cơ (BRFSS 2025)
// @explain: Truy vấn đếm trên 91.591 người của BRFSS 2025 (mẫu phân tầng): càng nhiều yếu tố nguy cơ, tỉ lệ càng cao.
MATCH (p:Patient) WHERE p.dataset STARTS WITH 'BRFSS'
WITH p, COUNT { (p)-[:HAS_RISK_FACTOR]->() } AS so_yeu_to,
     EXISTS { (p)-[:DIAGNOSED_WITH]->(d:Disease) WHERE d.id IN ['disease:diabetes', 'disease:type1', 'disease:type2'] } AS co_benh
RETURN so_yeu_to, count(*) AS so_nguoi, round(100.0 * sum(CASE WHEN co_benh THEN 1 ELSE 0 END) / count(*), 1) AS ti_le_tieu_duong_phan_tram
ORDER BY so_yeu_to;

// @title: Q24e – Đường ngắn nhất giữa hai khái niệm (chỉ đi qua quan hệ tri thức, không qua tài liệu)
MATCH path = shortestPath((a:RiskFactor {id: 'risk:inactivity'})-[:INCREASES_RISK_OF|IS_A|HAS_COMPLICATION|CAUSES*..5]->(b:Complication {id: 'complication:foot'}))
RETURN [n IN nodes(path) | n.name_vi] AS duong_di, length(path) AS so_buoc;

// @title: Q24f – Truy vết bằng chứng: khái niệm ← đoạn tài liệu nhắc tới nó ← nguồn
MATCH (c:Concept {id: 'complication:eye'})<-[m:MENTIONS]-(p:Passage)<-[:HAS_PASSAGE]-(s:Source)
RETURN s.publisher AS nguon, s.title AS trang, m.count AS so_lan_nhac, left(p.text, 120) AS trich_doan
ORDER BY so_lan_nhac DESC LIMIT 5;

// @title: Q24g – Phát hiện người MẮC TIỂU ĐƯỜNG CHƯA ĐƯỢC CHẨN ĐOÁN (NHANES): kết hợp số đo với ngưỡng trong KG
// @explain: KG biết "tiểu đường được chẩn đoán bằng A1C ≥ 6,5%". Áp ngưỡng đó lên kết quả xét nghiệm thật của bệnh nhân
//           chưa có cạnh DIAGNOSED_WITH: đây là suy luận mà mô hình học máy thông thường không giải thích được.
MATCH (d:Disease {id: 'disease:diabetes'})-[c:DIAGNOSED_BY]->(:Test)-[:MEASURES]->(m:Measurement {id: 'measure:hba1c'})
MATCH (p:Patient {dataset: 'NHANES 2021-2023'})-[v:HAS_MEASUREMENT]->(m)
WHERE v.value >= 6.5 AND NOT EXISTS { (p)-[:DIAGNOSED_WITH]->() }
RETURN c.criterion AS nguong_trong_KG, count(p) AS so_nguoi_chua_chan_doan,
       round(avg(v.value), 2) AS hba1c_trung_binh, round(100.0 * avg(CASE WHEN p.age >= 45 THEN 1.0 ELSE 0 END), 1) AS ti_le_tren_45_tuoi;
