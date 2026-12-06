// =====================================================================================================
// Câu 21: Neo4j là gì? Mô hình property graph: nút, quan hệ, thuộc tính được lưu và biểu diễn thế nào?
//
// Ý chính: trong property graph, CẢ NÚT LẪN QUAN HỆ đều có thể mang thuộc tính (cặp khóa – giá trị).
// Nút có một hoặc nhiều nhãn (label); quan hệ luôn có đúng một loại (type) và một chiều.
// =====================================================================================================

// @title: Q21a – Nút có nhãn và thuộc tính, quan hệ cũng có thuộc tính
// @explain: Bệnh nhân NHANES (nút :Patient) có thuộc tính tuổi, giới; mỗi cạnh HAS_MEASUREMENT mang thuộc tính value = kết quả xét nghiệm.
MATCH (p:Patient {id: 'patient:nhanes:135957'})-[m:HAS_MEASUREMENT]->(x:Measurement)
RETURN p.id AS benh_nhan, p.age AS tuoi, p.sex AS gioi, type(m) AS quan_he,
       m.value AS gia_tri_tren_canh, x.name_vi AS chi_so, x.unit AS don_vi
ORDER BY chi_so;

// @title: Q21b – Số nút theo nhãn trong cơ sở dữ liệu
// @explain: Một nút có thể mang nhiều nhãn (ví dụ :Document:Passage); nhãn phụ Concept, Document được bỏ qua khi đếm.
MATCH (n)
UNWIND [l IN labels(n) WHERE NOT l IN ['Concept', 'Document']] AS nhan
RETURN nhan, count(*) AS so_nut
ORDER BY so_nut DESC;

// @title: Q21c – Số quan hệ theo loại
MATCH ()-[r]->()
RETURN type(r) AS loai_quan_he, count(*) AS so_canh
ORDER BY so_canh DESC;

// @title: Q21d – Lược đồ (schema) do Neo4j tự rút ra
// @explain: Neo4j vẽ mỗi nhãn thành một nút và mỗi loại quan hệ thành một mũi tên (xem ảnh chụp trong báo cáo).
CALL db.schema.visualization();
