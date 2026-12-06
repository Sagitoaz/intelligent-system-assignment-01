# neo4j_db – Knowledge Graph bệnh tiểu đường trên Neo4j

Dùng chung cho **Chương 5** của tiểu luận và **Project 01**. Toàn bộ dữ liệu là dữ liệu công khai, ưu tiên bản mới nhất.

## Chạy nhanh (3 lệnh)

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d   # 1. bật Neo4j (Docker)
.\.venv\Scripts\python.exe -m neo4j_db.build_all                        # 2. dựng + nạp KG, tạo chỉ mục, chạy truy vấn thi
# 3. mở http://localhost:7474  (tài khoản neo4j / mật khẩu tieuluan-local-2026)
```

Lần đầu bước 2 mất khoảng 15–40 phút (tải dữ liệu, tính vector); các lần sau dùng bộ đệm, khoảng 3 phút.
Dùng xong, tắt và **xóa sạch** khỏi Docker (container + dữ liệu + image):

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j down -v --rmi all
```

## Quy mô (bản hiện tại)

121.056 nút, 1.066.611 cạnh, 20.557 đoạn tài liệu có vector 384 chiều.

| Nguồn | Năm | Vào KG |
|---|---|---|
| Lõi tri thức nhóm biên soạn + 720 đoạn NIDDK/CDC/MedlinePlus/PDF | truy cập 11/2026 | khái niệm, ngưỡng ADA, đoạn có nguồn |
| PrimeKG (Harvard) | 2023 | thuốc điều trị / chống chỉ định, gen, pathway, phơi nhiễm |
| PubMed + NIH iCite | 2024–2026 | 19.492 bài báo, MeSH, 24.420 trích dẫn |
| MedQuAD (NIH) | 2019 | 345 cặp hỏi–đáp (đánh giá RAG) |
| CDC BRFSS | 2025 | 91.591 người (mẫu phân tầng từ 319.444) |
| CDC NHANES | 08/2021–08/2023 | 6.002 người có xét nghiệm máu |

## Các file

| File | Vai trò |
|---|---|
| `docker-compose.yml` | Neo4j 5.26 Community trong Docker |
| `connect.py` | kết nối (Docker hoặc Aura), hàm `run()` chạy Cypher |
| `graph.py` | `GraphBundle`: gom nút/cạnh của một nguồn rồi ghi `data/graph/*.jsonl` |
| `sources/core_kb.py` | lõi tri thức 51 khái niệm + 720 đoạn tài liệu |
| `sources/primekg.py` | đồ thị con PrimeKG quanh 4 bệnh tiểu đường |
| `sources/pubmed.py` | bài báo PubMed 2024–2026 + trích dẫn iCite |
| `sources/medquad.py` | cặp hỏi–đáp MedQuAD về tiểu đường |
| `sources/patients.py` | bệnh nhân BRFSS 2025, NHANES 2021–2023 |
| `sources/links.py` | cạnh nối chéo: lời khuyên → thuốc, đoạn → khái niệm (MENTIONS) |
| `load.py` | nạp vào Neo4j theo lô, ràng buộc khóa, chỉ mục full-text |
| `embed.py` | vector MiniLM cho mọi đoạn + chỉ mục vector trong Neo4j |
| `exam_queries.py` | chạy mọi truy vấn trong `cypher_exam/`, lưu kết quả |
| `screenshots.py` | chụp đồ thị bằng Neo4j Browser → `figures/neo4j/` |
| `build_all.py` | một lệnh làm tất cả các bước trên |
| `cypher_exam/` | truy vấn mẫu theo câu hỏi thi 19–24, 27–28 (mỗi khối có `@title`, `@explain`) |

## Lược đồ chính

```
(Patient)-[:HAS_RISK_FACTOR]->(RiskFactor)-[:INCREASES_RISK_OF]->(Disease)
(Patient)-[:HAS_MEASUREMENT {value}]->(Measurement)<-[:MEASURES]-(Test)<-[:DIAGNOSED_BY {criterion}]-(Disease)
(Patient)-[:DIAGNOSED_WITH]->(Disease)-[:HAS_SYMPTOM|HAS_COMPLICATION]->(Symptom|Complication)
(Disease)-[:MANAGED_BY|PREVENTED_BY]->(Recommendation)-[:USES_DRUG]->(Compound)-[:TREATS|CONTRAINDICATED_FOR]->(Disease)
(Compound)-[:TARGETS]->(Gene)-[:PARTICIPATES_IN]->(Pathway)
(Article)-[:ABOUT]->(Disease)   (Article)-[:CITES]->(Article)   (Passage)-[:MENTIONS]->(Concept)   (Source)-[:HAS_PASSAGE]->(Passage)
```
