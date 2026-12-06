// =====================================================================================================
// Câu 23: Thiết kế KG cho bệnh tiểu đường: thực thể và quan hệ giữa bệnh nhân, triệu chứng, yếu tố nguy cơ,
//         chỉ số đo, bệnh và lời khuyên.
//
// Thiết kế đã cài (7 nhóm thực thể chính):
//   (Patient)-[:HAS_RISK_FACTOR]->(RiskFactor)-[:INCREASES_RISK_OF]->(Disease)
//   (Patient)-[:HAS_MEASUREMENT {value}]->(Measurement)<-[:MEASURES]-(Test)<-[:DIAGNOSED_BY {criterion}]-(Disease)
//   (Patient)-[:DIAGNOSED_WITH]->(Disease)-[:HAS_SYMPTOM]->(Symptom)
//   (Disease)-[:HAS_COMPLICATION]->(Complication)      (Disease)-[:MANAGED_BY|PREVENTED_BY]->(Recommendation)
//   (Recommendation)-[:REDUCES]->(RiskFactor)          (Recommendation)-[:USES_DRUG]->(Compound)-[:TREATS]->(Disease)
// =====================================================================================================

// @title: Q23a – Số lượng của 7 nhóm thực thể chính
MATCH (n)
WHERE any(l IN labels(n) WHERE l IN ['Patient', 'Symptom', 'RiskFactor', 'Measurement', 'Disease', 'Recommendation', 'Complication', 'Test'])
RETURN [l IN labels(n) WHERE l IN ['Patient', 'Symptom', 'RiskFactor', 'Measurement', 'Disease', 'Recommendation', 'Complication', 'Test']][0] AS nhom,
       count(*) AS so_nut
ORDER BY so_nut DESC;

// @title: Q23b – Các loại quan hệ nối 7 nhóm thực thể với nhau
MATCH (a)-[r]->(b)
WHERE any(l IN labels(a) WHERE l IN ['Patient', 'RiskFactor', 'Disease', 'Test', 'Recommendation'])
  AND any(l IN labels(b) WHERE l IN ['Symptom', 'RiskFactor', 'Measurement', 'Disease', 'Recommendation', 'Complication', 'Test'])
RETURN [l IN labels(a) WHERE l <> 'Concept'][0] AS tu, type(r) AS quan_he,
       [l IN labels(b) WHERE l <> 'Concept'][0] AS den, count(*) AS so_canh
ORDER BY so_canh DESC;

// @title: Q23c – Lát cắt quanh MỘT bệnh nhân thật (dùng để chụp hình đồ thị)
// @explain: Bệnh nhân nữ 53 tuổi trong NHANES 2021–2023: yếu tố nguy cơ, kết quả xét nghiệm và các khái niệm
//           mà KG đi tiếp tới (bệnh bị tăng nguy cơ, lời khuyên, xét nghiệm chẩn đoán).
MATCH (p:Patient {id: 'patient:nhanes:135957'})-[r1]->(x)
OPTIONAL MATCH (x)-[r2:MANAGED_BY|INCREASES_RISK_OF|DIAGNOSED_BY]->(y:Concept)
RETURN p.id AS benh_nhan, type(r1) AS quan_he, coalesce(x.name_vi, x.name) AS doi_tuong,
       r1.value AS gia_tri, collect(DISTINCT type(r2) + ' → ' + y.name_vi) AS di_tiep;
