// =====================================================================================================
// Câu 22: Cypher cơ bản. Tạo một Patient, một Disease và quan hệ giữa chúng, rồi truy vấn lại.
//
// Từ khóa chính của Cypher:
//   CREATE  tạo mới            MERGE   tạo nếu chưa có (không tạo trùng)
//   MATCH   tìm theo mẫu       WHERE   lọc điều kiện        RETURN  trả kết quả
//   SET     sửa thuộc tính     DELETE / DETACH DELETE  xóa nút (DETACH = xóa cả cạnh dính vào nút)
// Mẫu đồ thị viết bằng "hình vẽ ASCII": (nút)-[:QUAN_HE]->(nút)
// Các nút minh họa mang thêm nhãn :Demo để xóa sạch ở bước cuối, không ảnh hưởng dữ liệu thật.
// =====================================================================================================

// @title: Q22a – CREATE: tạo bệnh nhân, bệnh và quan hệ trong một câu lệnh
CREATE (p:Patient:Demo {id: 'demo:patient:an', name: 'Bệnh nhân An', age: 52, sex: 'male'})
CREATE (d:Disease:Demo {id: 'demo:disease:t2', name: 'Type 2 diabetes (demo)', name_vi: 'Tiểu đường típ 2 (minh họa)'})
CREATE (p)-[r:DIAGNOSED_WITH {year: 2026, by_test: 'A1C 7,1%'}]->(d)
RETURN p.name AS benh_nhan, type(r) AS quan_he, r.by_test AS bang_chung, d.name_vi AS benh;

// @title: Q22b – MATCH: truy vấn lại thông tin vừa tạo
MATCH (p:Patient:Demo)-[r:DIAGNOSED_WITH]->(d:Disease:Demo)
RETURN p.name AS benh_nhan, p.age AS tuoi, r.year AS nam_chan_doan, d.name_vi AS benh;

// @title: Q22c – MERGE: nối bệnh nhân minh họa vào nút bệnh THẬT trong KG (không tạo bản trùng)
MATCH (p:Patient:Demo {id: 'demo:patient:an'})
MATCH (real:Disease {id: 'disease:type2'})
MERGE (p)-[:DIAGNOSED_WITH]->(real)
RETURN p.name AS benh_nhan, real.name_vi AS benh_trong_KG, COUNT { (real)--() } AS so_quan_he_da_co,
       COUNT { (real)<-[:TREATS]-() } AS so_thuoc_dieu_tri, COUNT { (real)<-[:ABOUT]-() } AS so_bai_bao;

// @title: Q22d – SET và WHERE: cập nhật thuộc tính rồi lọc
MATCH (p:Patient:Demo {id: 'demo:patient:an'})
SET p.bmi = 29.4
WITH p WHERE p.bmi >= 25
RETURN p.name AS benh_nhan, p.bmi AS bmi, 'thừa cân' AS nhan_xet;

// @title: Q22e – DETACH DELETE: dọn các nút minh họa
MATCH (n:Demo) DETACH DELETE n
RETURN count(n) AS so_nut_minh_hoa_da_xoa;
