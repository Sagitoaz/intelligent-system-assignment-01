# CHƯƠNG 5. KNOWLEDGE GRAPH, NEO4J VÀ RAG CHO BỆNH TIỂU ĐƯỜNG

## 5.1. Mở đầu

Các chương trước dạy máy học từ **số liệu**: bảng khảo sát, ảnh, chuỗi giá. Nhưng rất nhiều hiểu biết của con người không nằm ở dạng bảng mà ở dạng **tri thức**: "thừa cân làm tăng nguy cơ tiểu đường típ 2", "tiểu đường được chẩn đoán khi A1C từ 6,5% trở lên", "metformin điều trị tiểu đường típ 2". Chương này trình bày hai công cụ để máy dùng được loại tri thức đó:

- **Knowledge Graph (KG)**: lưu tri thức thành các nút (thực thể) nối với nhau bằng cạnh (quan hệ), lưu trong cơ sở dữ liệu đồ thị **Neo4j** và truy vấn bằng ngôn ngữ **Cypher**.
- **Retrieval-Augmented Generation (RAG, sinh có truy hồi)**: trước khi mô hình ngôn ngữ trả lời, hệ thống đi tìm các đoạn tài liệu liên quan rồi đưa cho mô hình đọc, để câu trả lời bám vào nguồn thay vì dựa vào trí nhớ.

Toàn bộ chương dùng **một bài toán xuyên suốt**: trợ lý tri thức về bệnh tiểu đường, cũng là nền tảng tri thức của Project 01. Đặc điểm của KG là quy mô và độ mới của dữ liệu: KG gồm {{v:kg.nodes}} nút và {{v:kg.edges}} cạnh, dựng từ sáu nguồn công khai, trong đó có khảo sát CDC BRFSS 2025, khám và xét nghiệm NHANES 2021–2023 và {{v:kg.Article}} bài báo PubMed xuất bản 2024–2026.

Có thể hình dung KG như một bản đồ khái niệm: mỗi khái niệm là một điểm, mỗi mối quan hệ là một mũi tên có tên. RAG giống người được phép mở tài liệu khi làm bài: trước khi viết, tìm đúng trang cần đọc, rồi trả lời và ghi rõ nguồn.

**Neo4j được dùng ở đâu.** Chỉ ba nơi trong tiểu luận và Project 01 đọc Neo4j; Chương 2, 3, 4 và 7 không dùng.

Bảng 5.1. Các nơi dùng Neo4j.
| Nơi dùng | Dùng để làm gì | Mã nguồn |
|---|---|---|
| Chương 5 | dựng KG, suy luận nhiều bước, truy hồi và cung cấp sự kiện cho RAG | `neo4j_db/`, `tieuluan/ch5_kg_rag/` |
| Chương 6 | lấy đồ thị trích dẫn bài báo bằng hai câu Cypher chỉ đọc | `tieuluan/ch6_gnn/data.py` |
| Project 01, chỉ agent Thủ thư tri thức | nạp lõi khái niệm, mở rộng láng giềng, lấy đoạn bằng chứng | `project01/mas/neo4j_kb.py` |

## 5.2. Knowledge Graph: thực thể, quan hệ, thuộc tính và bộ ba

### 5.2.1. Khái niệm

Theo Hogan và cộng sự, Knowledge Graph là một đồ thị dữ liệu dùng để tích lũy và truyền đạt tri thức về thế giới thực, trong đó **nút** biểu diễn các thực thể quan tâm và **cạnh** biểu diễn quan hệ giữa chúng [@hogan2021kg]. Ba thành phần cơ bản:

- **Thực thể (entity)**: một đối tượng có thể gọi tên, ví dụ bệnh "Tiểu đường típ 2", xét nghiệm "A1C", thuốc "Metformin", một bệnh nhân cụ thể.
- **Quan hệ (relationship)**: mối liên hệ có hướng và có tên giữa hai thực thể, ví dụ *Metformin* `TREATS` *Tiểu đường típ 2*.
- **Thuộc tính (property / attribute)**: thông tin mô tả gắn vào thực thể hoặc quan hệ, ví dụ bệnh nhân có `age = 53`; cạnh `DIAGNOSED_BY` có `criterion = "A1C ≥ 6,5%"`.

Khác với cơ sở dữ liệu quan hệ (bảng và khóa ngoại), KG coi **quan hệ là công dân hạng nhất**: quan hệ được lưu trực tiếp, có tên, có thuộc tính, và có thể đi theo từ nút này sang nút khác mà không cần phép nối bảng (JOIN).

### 5.2.2. Biểu diễn bằng bộ ba chủ ngữ – vị ngữ – tân ngữ

Cách biểu diễn tri thức nguyên thủy nhất là **bộ ba (triple)** *(chủ ngữ, vị ngữ, tân ngữ)*, chuẩn hóa trong mô hình RDF của W3C. Mỗi bộ ba là một câu khẳng định tối giản; một tập bộ ba chính là một đồ thị: chủ ngữ và tân ngữ là nút, vị ngữ là cạnh có hướng. Bảng 5.2 là các bộ ba (hai bộ ba cho mỗi loại quan hệ) lấy trực tiếp từ KG của chương bằng truy vấn Cypher trong tệp `neo4j_db/cypher_exam/Q19_Q20_knowledge_graph_triples.cypher`.

Bảng 5.2. Các bộ ba trong lõi tri thức tiểu đường, hai bộ ba cho mỗi loại quan hệ (kết quả truy vấn Cypher trên KG).
{{t:q20}}

Bộ ba thuần túy (RDF) có một hạn chế: muốn ghi thêm "tiêu chuẩn A1C ≥ 6,5%" cho quan hệ chẩn đoán, phải biến chính quan hệ đó thành một nút trung gian (kỹ thuật *reification*), làm đồ thị phình to và khó đọc. Mô hình **property graph** mà Neo4j dùng giải quyết điều này bằng cách cho phép quan hệ mang thuộc tính.

:::question 19
What is a Knowledge Graph? Explain entities, relationships, properties, and attributes. Give an example from the diabetes domain. (Knowledge Graph là gì? Giải thích thực thể, quan hệ, thuộc tính. Cho ví dụ trong miền tiểu đường.)
:::
:::answer
**Trả lời ngắn.** Knowledge Graph là cách lưu tri thức dưới dạng đồ thị: **thực thể** là nút, **quan hệ** là cạnh có hướng và có tên, **thuộc tính** là cặp khóa – giá trị gắn trên nút hoặc cạnh.

**Giải thích.** Thực thể là thứ gọi tên được (bệnh "Tiểu đường típ 2", thuốc "Metformin", một bệnh nhân). Quan hệ nói hai thực thể liên quan thế nào (*Metformin* `TREATS` *Tiểu đường típ 2*). Thuộc tính mô tả chi tiết: nút bệnh nhân có `age = 53`, cạnh `DIAGNOSED_BY` có `criterion = "A1C ≥ 6,5%"`. "Attribute" và "property" thường dùng như nhau; trong Neo4j gọi là property.

**Ví dụ từ KG của đề tài.** KG của chương có {{v:kg.nodes}} nút. Câu `MATCH (d:Disease {id:'disease:type2'})-[r]-(x) RETURN type(r), labels(x)[0], count(*)` (tệp `Q19_Q20_knowledge_graph_triples.cypher`) cho thấy nút típ 2 nối với bệnh nhân (DIAGNOSED_WITH), bài báo (ABOUT), gen (ASSOCIATES), thuốc điều trị (TREATS), thuốc chống chỉ định (CONTRAINDICATED_FOR), yếu tố phơi nhiễm (LINKED_TO), yếu tố nguy cơ (INCREASES_RISK_OF) và kiểu hình (HAS_PHENOTYPE): mười sáu loại quan hệ từ năm nguồn khác nhau. Xem mục 5.2 và Hình 5.3.
:::

:::question 20
Explain the graph representation of knowledge using subject–predicate–object triples. Construct at least five triples for a simple diabetes Knowledge Graph. (Biểu diễn tri thức bằng bộ ba chủ ngữ – vị ngữ – tân ngữ; dựng ít nhất 5 bộ ba.)
:::
:::answer
**Trả lời ngắn.** Mỗi mẩu tri thức là một câu tối giản *(chủ ngữ, vị ngữ, tân ngữ)*: chủ ngữ và tân ngữ thành hai nút, vị ngữ thành cạnh có hướng nối chúng. Tập hợp nhiều bộ ba chính là một đồ thị.

**Các bộ ba lấy từ KG của đề tài (Bảng 5.2):**
- (Thừa cân, `INCREASES_RISK_OF`, Tiểu đường típ 2)
- (Tiểu đường, `HAS_SYMPTOM`, Khát nước nhiều)
- (Tiểu đường, `DIAGNOSED_BY`, Xét nghiệm A1C)
- (Tiểu đường, `HAS_COMPLICATION`, Tổn thương mắt)
- (Tiểu đường típ 2, `MANAGED_BY`, Vận động đều đặn)
- (Metformin, `TREATS`, Tiểu đường típ 2) – từ PrimeKG

**Hạn chế của bộ ba thuần.** Bộ ba thuần (RDF) không gắn được thuộc tính lên quan hệ; muốn ghi "A1C ≥ 6,5%" phải thêm nút trung gian. Neo4j dùng property graph nên ghi thẳng `criterion` lên cạnh `DIAGNOSED_BY`.
:::

## 5.3. Neo4j và mô hình property graph

### 5.3.1. Property graph gồm những gì

Neo4j là hệ quản trị cơ sở dữ liệu đồ thị phổ biến nhất hiện nay [@robinson2015graphdb]. Mô hình dữ liệu của nó, **labeled property graph**, có bốn thành phần:

1. **Nút (node)**: một thực thể. Mỗi nút có thể có **một hoặc nhiều nhãn (label)** cho biết loại, ví dụ `:Patient`, `:Disease`, hoặc `:Passage:Document` (vừa là đoạn tài liệu, vừa thuộc nhóm tài liệu).
2. **Quan hệ (relationship)**: luôn có **đúng một loại (type)**, ví dụ `HAS_RISK_FACTOR`, và **một chiều**, đi từ nút đầu đến nút cuối.
3. **Thuộc tính (property)**: cặp khóa – giá trị gắn trên **cả nút lẫn quan hệ**. Giá trị có thể là số, chuỗi, ngày, danh sách, thậm chí vector số thực (dùng cho tìm kiếm theo nghĩa ở mục 5.7).
4. **Chỉ mục và ràng buộc (index, constraint)**: giúp tìm nút bắt đầu nhanh và đảm bảo không trùng khóa.

Bảng 5.3 minh họa ý (3): một bệnh nhân trong NHANES 2021–2023 (nữ, 53 tuổi) là **một** nút `:Patient`; mười kết quả xét nghiệm của bà **không** được lưu thành mười cột như trong bảng tính mà thành mười cạnh `HAS_MEASUREMENT` tới các nút chỉ số dùng chung, mỗi cạnh mang thuộc tính `value`.

Bảng 5.3. Thuộc tính nằm trên quan hệ: kết quả xét nghiệm của bệnh nhân NHANES 135957.
{{t:q21a}}

### 5.3.2. Neo4j lưu trữ đồ thị thế nào

Neo4j là cơ sở dữ liệu **đồ thị gốc (native graph)**: trên đĩa, mỗi nút lưu con trỏ trực tiếp tới danh sách quan hệ của nó, mỗi quan hệ lưu con trỏ tới nút đầu, nút cuối và quan hệ kế tiếp. Tính chất này gọi là **index-free adjacency** (kề cận không cần chỉ mục) [@robinson2015graphdb]. Hệ quả thực tế:

- Đi từ một nút sang láng giềng tốn **thời gian gần như không đổi**, không phụ thuộc tổng kích thước đồ thị; trong khi cơ sở dữ liệu quan hệ phải tra chỉ mục cho mỗi phép JOIN, chi phí tăng theo kích thước bảng.
- Truy vấn càng nhiều bước (bệnh nhân → yếu tố nguy cơ → bệnh → lời khuyên) thì lợi thế của đồ thị càng rõ.
- Chỉ mục chỉ cần để **tìm điểm xuất phát** (ví dụ nút có `id = 'disease:type2'`); từ đó trở đi là đi theo con trỏ.

Thuộc tính được lưu riêng trong kho thuộc tính, nhãn và tên quan hệ được mã hóa thành số nguyên (token) để tiết kiệm bộ nhớ. Bảng 5.4 là số nút theo nhãn của cơ sở dữ liệu đã dựng.

Bảng 5.4. Số nút theo nhãn trong Neo4j (truy vấn `Q21b`).
{{t:q21b}}

![Hình 5.1. Một lát cắt của KG quanh bệnh nhân NHANES 135957, chụp từ Neo4j Browser: nút bệnh nhân (nâu) nối tới 10 chỉ số xét nghiệm (xanh lam), 5 yếu tố nguy cơ (xanh ngọc); từ yếu tố nguy cơ, KG đi tiếp tới bệnh bị tăng nguy cơ và lời khuyên (hồng).](../../../figures/neo4j/02_patient_slice.png){w=16}

:::question 21
What is Neo4j? Explain the property graph model. How are nodes, relationships, and properties stored and represented? (Neo4j là gì? Mô hình property graph; nút, quan hệ, thuộc tính được lưu và biểu diễn thế nào?)
:::
:::answer
**Trả lời ngắn.** Neo4j là cơ sở dữ liệu đồ thị gốc. Mô hình property graph có: **nút** mang một hoặc nhiều **nhãn** (`:Patient`, `:Passage:Document`); **quan hệ** có đúng một **loại** và một **chiều**; **thuộc tính** (khóa – giá trị) gắn trên cả nút lẫn quan hệ.

**Lưu trữ.** Mỗi nút lưu con trỏ tới danh sách quan hệ của nó, mỗi quan hệ trỏ tới nút đầu, nút cuối và quan hệ kế tiếp (index-free adjacency). Vì vậy đi từ nút sang láng giềng tốn thời gian gần như không đổi, không cần tra chỉ mục cho từng bước như phép JOIN. Chỉ mục chỉ dùng để tìm điểm xuất phát. Thuộc tính lưu trong kho riêng; nhãn và tên quan hệ được mã hóa thành số.

**Ví dụ.** Bệnh nhân NHANES 135957 là một nút `:Patient {age: 53, sex: 'female'}`; mười kết quả xét nghiệm là mười cạnh `HAS_MEASUREMENT {value: ...}` tới các nút chỉ số dùng chung (Bảng 5.3, Hình 5.1). Trong Neo4j Browser, nút được tô màu theo nhãn, cạnh ghi tên loại quan hệ.
:::

## 5.4. Cypher: ngôn ngữ truy vấn đồ thị

Cypher là ngôn ngữ truy vấn khai báo của Neo4j, nay là cơ sở của chuẩn ISO GQL [@francis2018cypher]. Điểm đặc trưng là **mẫu đồ thị được viết như hình vẽ ASCII**: nút trong ngoặc tròn `(p:Patient)`, quan hệ trong ngoặc vuông có mũi tên `-[:DIAGNOSED_WITH]->`. Bảng 5.5 tóm tắt các mệnh đề cơ bản.

Bảng 5.5. Các mệnh đề Cypher cơ bản.
| Mệnh đề | Ý nghĩa | Ví dụ ngắn |
|---|---|---|
| `CREATE` | tạo nút / quan hệ mới | `CREATE (p:Patient {name: 'An'})` |
| `MATCH` | tìm theo mẫu đồ thị | `MATCH (p:Patient)-[:DIAGNOSED_WITH]->(d)` |
| `WHERE` | lọc điều kiện | `WHERE p.age >= 45` |
| `RETURN` | trả kết quả | `RETURN p.name, d.name_vi` |
| `MERGE` | tìm, nếu chưa có thì tạo (không tạo trùng) | `MERGE (d:Disease {id: 'disease:type2'})` |
| `SET` / `REMOVE` | sửa / xóa thuộc tính hoặc nhãn | `SET p.bmi = 29.4` |
| `DELETE`, `DETACH DELETE` | xóa nút (DETACH: xóa cả cạnh dính vào) | `MATCH (n:Demo) DETACH DELETE n` |
| `WITH`, `ORDER BY`, `LIMIT` | nối các bước, sắp xếp, giới hạn | `WITH p ORDER BY p.age LIMIT 5` |
| `CALL ... YIELD` | gọi thủ tục / chỉ mục | `CALL db.index.vector.queryNodes(...)` |

Đoạn mã dưới (tệp `Q22_cypher_create_patient_disease.cypher`) tạo một bệnh nhân, một bệnh và quan hệ giữa chúng, truy vấn lại, rồi nối bệnh nhân vào nút bệnh đã có trong KG bằng `MERGE`:

```
// 1. Tạo bệnh nhân, bệnh và quan hệ có thuộc tính
CREATE (p:Patient:Demo {id: 'demo:patient:an', name: 'Bệnh nhân An', age: 52, sex: 'male'})
CREATE (d:Disease:Demo {id: 'demo:disease:t2', name_vi: 'Tiểu đường típ 2 (minh họa)'})
CREATE (p)-[:DIAGNOSED_WITH {year: 2026, by_test: 'A1C 7,1%'}]->(d);

// 2. Truy vấn lại
MATCH (p:Patient:Demo)-[r:DIAGNOSED_WITH]->(d:Disease:Demo)
RETURN p.name, p.age, r.year, d.name_vi;

// 3. Nối vào nút bệnh có sẵn trong KG, không tạo bản trùng
MATCH (p:Patient:Demo {id: 'demo:patient:an'}), (real:Disease {id: 'disease:type2'})
MERGE (p)-[:DIAGNOSED_WITH]->(real)
RETURN p.name, real.name_vi, COUNT { (real)--() } AS so_quan_he, COUNT { (real)<-[:TREATS]-() } AS so_thuoc;

// 4. Dọn dữ liệu minh họa
MATCH (n:Demo) DETACH DELETE n;
```

Kết quả thực thi: bước 2 trả "Bệnh nhân An – 52 – 2026 – Tiểu đường típ 2 (minh họa)"; bước 3 cho biết nút típ 2 của KG đã nối với {{v:q22c.rels}} quan hệ, trong đó {{v:q22c.drugs}} thuốc điều trị (PrimeKG) và {{v:q22c.papers}} bài báo (PubMed), nên bệnh nhân mới "thừa hưởng" ngay toàn bộ tri thức đó chỉ bằng một cạnh. Hình 5.2 là kết quả bước 1 trong Neo4j Browser.

![Hình 5.2. Kết quả câu lệnh CREATE trong Neo4j Browser: hai nút và một quan hệ có thuộc tính year.](../../../figures/neo4j/09_create_demo.png){w=13}

:::question 22
Explain the basic Cypher query language. Write Cypher queries to create a Patient, a Disease, and a relationship between them. Then retrieve the corresponding information. (Cypher cơ bản; tạo Patient, Disease và quan hệ, rồi truy vấn lại.)
:::
:::answer
**Trả lời ngắn.** Cypher là ngôn ngữ truy vấn khai báo của Neo4j, viết mẫu đồ thị như hình vẽ: `(nút:Nhãn {thuộc_tính})-[:QUAN_HE]->(nút)`. Các mệnh đề chính: `CREATE`, `MATCH`, `WHERE`, `RETURN`, `MERGE`, `SET`, `DELETE`.

```
CREATE (p:Patient {id: 'p1', name: 'Bệnh nhân An', age: 52})
CREATE (d:Disease {id: 'd1', name: 'Type 2 diabetes'})
CREATE (p)-[:DIAGNOSED_WITH {year: 2026, by_test: 'A1C 7,1%'}]->(d);

MATCH (p:Patient {id: 'p1'})-[r:DIAGNOSED_WITH]->(d:Disease)
RETURN p.name, p.age, r.year, r.by_test, d.name;
```

**Giải thích.** `CREATE` tạo hai nút và một cạnh có thuộc tính; `MATCH` tìm đúng mẫu "bệnh nhân p1 được chẩn đoán bệnh gì" và `RETURN` lấy thuộc tính. Nếu muốn không tạo trùng khi chạy lại thì dùng `MERGE` thay cho `CREATE`. Kết quả thực thi và ảnh Neo4j Browser ở mục 5.4, Hình 5.2; tệp `Q22_cypher_create_patient_disease.cypher`.
:::

## 5.5. Thiết kế Knowledge Graph cho bệnh tiểu đường

### 5.5.1. Lược đồ thực thể và quan hệ

Thiết kế xuất phát từ câu hỏi mà trợ lý cần trả lời: một người có những yếu tố nguy cơ nào, chỉ số nào bất thường, bệnh nào có thể mắc, cần xét nghiệm gì và nên làm gì. Từ đó có bảy nhóm thực thể chính và các quan hệ trên Hình 5.3:

- **Patient**: người bệnh, nối tới `RiskFactor` (HAS_RISK_FACTOR), `Measurement` (HAS_MEASUREMENT, cạnh mang `value`), `Disease` (DIAGNOSED_WITH), `Complication` (HAS_CONDITION).
- **RiskFactor**: thừa cân, huyết áp cao, hút thuốc, ít vận động...; `INCREASES_RISK_OF` → `Disease`; `DEFINED_BY` → `Measurement` (ví dụ thừa cân = BMI ≥ 25).
- **Disease**: tiểu đường, típ 1, típ 2, thai kỳ, tiền tiểu đường; `HAS_SYMPTOM` → `Symptom`, `HAS_COMPLICATION` → `Complication`, `DIAGNOSED_BY {criterion}` → `Test`.
- **Measurement và Test**: xét nghiệm A1C `MEASURES` chỉ số HbA1c; ngưỡng chẩn đoán theo ADA nằm trên cạnh [@ada2025standards].
- **Recommendation**: lời khuyên lối sống và điều trị; `MANAGED_BY`, `PREVENTED_BY` từ bệnh; `REDUCES` yếu tố nguy cơ; `USES_DRUG` → `Compound`.
- **Compound, Gene**: thuốc và gen từ PrimeKG; `TREATS`, `CONTRAINDICATED_FOR` → bệnh; `TARGETS` → gen.
- **Tài liệu**: `Passage` (đoạn văn), `Article` (bài báo), `Source` (nguồn), `Question` (câu hỏi MedQuAD); nối vào khái niệm bằng `MENTIONS`, `SUPPORTED_BY`, `ABOUT`.

![Hình 5.3. Lược đồ KG tiểu đường: các nhóm thực thể chính (số trong vòng tròn là số nút) và các loại quan hệ.](../../../figures/tieuluan/ch5_kg_rag/ch5_schema.png){w=16}

### 5.5.2. Sáu nguồn dữ liệu, ưu tiên bản mới nhất

Bảng 5.6. Sáu nguồn dữ liệu của KG.
| Nguồn | Năm | Nội dung đưa vào KG | Quy mô |
|---|---|---|---|
| Lõi tri thức do nhóm biên soạn + 28 trang NIDDK/CDC/MedlinePlus và 3 PDF NIDDK | truy cập 11/2026 | khái niệm, ngưỡng chẩn đoán ADA, đoạn tài liệu có nguồn | {{v:kg.Concept}} khái niệm, 720 đoạn |
| PrimeKG, Harvard [@chandak2023primekg] | 2023 | thuốc điều trị / chống chỉ định, gen, pathway, phơi nhiễm, tác dụng phụ | {{v:kg.Compound}} thuốc, {{v:kg.Gene}} gen |
| PubMed (NLM) + NIH iCite [@hutchins2019icite] | 2024–2026 | bài báo, chủ đề, từ khóa MeSH, trích dẫn | {{v:kg.Article}} bài, {{v:kg.MeshTerm}} MeSH |
| MedQuAD, NIH [@benabacha2019medquad] | 2019 | cặp hỏi–đáp về tiểu đường (dùng để đánh giá RAG) | {{v:kg.Question}} câu hỏi |
| CDC BRFSS [@cdc_brfss2025] | **2025** | người trả lời khảo sát: yếu tố nguy cơ, chẩn đoán, bang | {{v:brfss.valid}} người hợp lệ (mẫu 91,6 nghìn vào KG) |
| CDC NHANES [@cdc_nhanes2023] | **08/2021–08/2023** | người được khám và xét nghiệm máu | {{v:nhanes.rows}} người lớn |

Các bộ dữ liệu phổ biến nhưng cũ (Hetionet 2017, bệnh án 130 bệnh viện Hoa Kỳ 1999–2008) không được dùng; PrimeKG và NHANES được chọn vì mới hơn và giàu thông tin hơn: PrimeKG có đủ các thuốc thế hệ mới như semaglutide, empagliflozin; NHANES có kết quả xét nghiệm máu thay vì chỉ có mã chẩn đoán. BRFSS 2025 được chọn thay vì 2024 vì câu hỏi về huyết áp cao và cholesterol cao chỉ được hỏi vào năm lẻ. Tỉ lệ tiểu đường có trọng số khảo sát tính trên BRFSS 2025 là {{v:brfss.prevalence}}, khớp với số liệu công bố của CDC.

**Mẫu và phân bố.** Liên kết tải: PrimeKG ([dataverse.harvard.edu](https://doi.org/10.7910/DVN/IXA7BM)), PubMed ([pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov/)), MedQuAD ([github.com/abachaa/MedQuAD](https://github.com/abachaa/MedQuAD)); mẫu của BRFSS và NHANES ở mục 1.9.1.

Bảng 5.7. Một số mẫu của ba nguồn tri thức và cách chúng đi vào KG.
{{t:d5.samples}}

![Hình 5.4. Phân bố của ba nguồn: (a) số cạnh theo quan hệ trong phần PrimeKG quanh bệnh tiểu đường; (b) số bài PubMed theo chủ đề; (c) độ dài câu trả lời MedQuAD.](../../../figures/tieuluan/ch5_kg_rag/ch5_datasets.png){w=16}

**Nhận xét.** Phần PrimeKG có {{v:d5.pk_nodes}} nút, {{v:d5.pk_edges}} cạnh thuộc {{v:d5.pk_rel}} loại; đa số là tương tác thuốc – thuốc, protein – protein và tác dụng phụ, còn `TREATS` và `CONTRAINDICATED_FOR` chỉ vài chục cạnh nhưng quan trọng nhất cho tư vấn. Bậc nút rất lệch: trung vị {{v:d5.pk_med}}, trong khi nút típ 2 có {{v:d5.pk_hubdeg}} cạnh. Câu trả lời MedQuAD dài trung vị {{v:d5.mq_words}} từ, một phần rất dài, nên cần chia đoạn trước khi truy hồi (mục 5.8.3).

### 5.5.3. Quy trình dựng và quản lý nguồn gốc

Mỗi nguồn được dịch về cùng một dạng "túi đồ thị" (`GraphBundle`): danh sách nút `{id, labels, props}` và cạnh `{src, type, dst, props}` ghi ra tệp JSON Lines. **Mã nút thống nhất** (ví dụ `disease:type2`) là chìa khóa để các nguồn nối vào nhau: nút "type 2 diabetes mellitus" của PrimeKG, chủ đề MeSH "Diabetes Mellitus, Type 2" của PubMed và câu trả lời khảo sát "đã được chẩn đoán típ 2" của BRFSS đều trỏ vào **cùng một** nút. Mỗi nút và cạnh lấy từ nguồn ngoài giữ thuộc tính `source` để truy vết. Bước nạp (`neo4j_db/load.py`) đọc các túi, tạo ràng buộc khóa, nạp theo lô 10.000 bằng `UNWIND` và tạo chỉ mục; toàn bộ {{v:kg.nodes}} nút và {{v:kg.edges}} cạnh nạp xong trong khoảng một phút trên máy cá nhân.

![Hình 5.5. Quy trình dựng KG: sáu nguồn → túi đồ thị có mã nút thống nhất → Neo4j (ràng buộc khóa, chỉ mục full-text và vector) → truy vấn Cypher, Graph-RAG và các agent của Project 01.](../../../figures/tieuluan/ch5_kg_rag/ch5_pipeline.png){w=16}

### 5.5.4. Các tệp Cypher của cơ sở tri thức

Toàn bộ truy vấn được lưu thành tệp `.cypher` trong `neo4j_db/cypher_exam/`, chạy được trực tiếp trong Neo4j Browser hoặc bằng lệnh `python -m neo4j_db.exam_queries`; kết quả từng truy vấn được ghi ra JSON và đưa vào các bảng của chương.

Bảng 5.8. Các tệp Cypher.
| Tệp | Nội dung | Mục |
|---|---|---|
| `Q00_constraints_indexes` | ràng buộc khóa, chỉ mục full-text và vector | 5.5.4 |
| `Q19_Q20_knowledge_graph_triples` | thực thể, thuộc tính, bộ ba | 5.2 |
| `Q21_property_graph` | nhãn, thuộc tính trên cạnh, đếm nút và cạnh, lược đồ | 5.3 |
| `Q22_cypher_create_patient_disease` | CREATE, MATCH, MERGE, SET, DETACH DELETE | 5.4 |
| `Q23_schema_design` | bảy nhóm thực thể và quan hệ giữa chúng | 5.5 |
| `Q24_multi_hop_reasoning` | suy luận nhiều bước, an toàn thuốc, người chưa chẩn đoán | 5.6 |
| `Q27_Q28_retrieval_graphrag` | ba cách truy hồi và Graph-RAG | 5.8, 5.9 |
| `Q28_Q47_kb_to_rag` | nối cơ sở tri thức với RAG theo bốn bước | 5.9.3 |

Ba lệnh dưới đây chuẩn bị cơ sở dữ liệu trước khi truy vấn. Ràng buộc `UNIQUE` bảo đảm mỗi thực thể chỉ có một nút; hai chỉ mục còn lại là "cửa vào" mà RAG dùng để tìm tài liệu:

```
CREATE CONSTRAINT disease_id IF NOT EXISTS FOR (d:Disease) REQUIRE d.id IS UNIQUE;
CREATE FULLTEXT INDEX document_text IF NOT EXISTS FOR (n:Document) ON EACH [n.text, n.title];
CREATE VECTOR INDEX document_embedding IF NOT EXISTS FOR (n:Document) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}};
```

Khi nạp, mỗi lô 10.000 dòng được gửi trong một câu lệnh; `UNWIND` biến danh sách thành từng dòng, `MERGE` chỉ tạo nút khi mã đó chưa có:

```
UNWIND $rows AS r MERGE (n:Entity {id: r.id}) SET n += r.props;
UNWIND $rows AS r MATCH (a:Entity {id: r.src}) MATCH (b:Entity {id: r.dst}) CREATE (a)-[e:TREATS]->(b) SET e += r.props;
```

:::question 23
Design a simple Knowledge Graph for diabetes. Identify appropriate entities and relationships among patients, symptoms, risk factors, measurements, diseases, and recommendations. (Thiết kế KG tiểu đường gồm bệnh nhân, triệu chứng, yếu tố nguy cơ, chỉ số, bệnh, lời khuyên.)
:::
:::answer
**Trả lời ngắn.** Sáu nhóm thực thể nối quanh nút **Disease**:

- `(Patient)-[:HAS_RISK_FACTOR]->(RiskFactor)-[:INCREASES_RISK_OF]->(Disease)`
- `(Patient)-[:HAS_MEASUREMENT {value}]->(Measurement)<-[:MEASURES]-(Test)<-[:DIAGNOSED_BY {criterion}]-(Disease)`
- `(Patient)-[:DIAGNOSED_WITH]->(Disease)-[:HAS_SYMPTOM]->(Symptom)`
- `(Disease)-[:MANAGED_BY|PREVENTED_BY]->(Recommendation)-[:REDUCES]->(RiskFactor)`

Mở rộng thêm `Complication`, `Compound` (thuốc), `Gene`, và tài liệu `Passage`/`Article` để RAG trích dẫn (Hình 5.3).

**Lý do thiết kế.** Chỉ số đo là nút dùng chung, giá trị nằm trên cạnh, nên một truy vấn nối được số đo của bệnh nhân với ngưỡng chẩn đoán. Lời khuyên nối vào cả bệnh lẫn yếu tố nguy cơ, nên từ hồ sơ một người đi được tới lời khuyên phù hợp (Bảng 5.9).

**Bản đã cài.** {{v:kg.Patient}} bệnh nhân (BRFSS 2025 và NHANES 2021–2023), {{v:kg.Measurement}} loại chỉ số, {{v:kg.Compound}} thuốc, {{v:kg.Gene}} gen, {{v:kg.Article}} bài báo; mã nút thống nhất (`disease:type2`) giúp sáu nguồn nối vào nhau.
:::

## 5.6. Truy xuất và suy luận trên Neo4j

Suy luận trên KG nghĩa là **đi theo nhiều cạnh liên tiếp** để rút ra điều không được ghi trực tiếp ở một nút nào. Tệp `Q24_multi_hop_reasoning.cypher` gồm bảy truy vấn; dưới đây là bốn truy vấn tiêu biểu, thực thi trên KG đã dựng.

**(a) Ba bước: bệnh nhân → yếu tố nguy cơ → bệnh → lời khuyên.**

```
MATCH (p:Patient {id: 'patient:nhanes:135957'})-[:HAS_RISK_FACTOR]->(r:RiskFactor)
      -[:INCREASES_RISK_OF]->(d:Disease)
OPTIONAL MATCH (rec:Recommendation) WHERE (r)-[:MANAGED_BY]->(rec) OR (d)-[:PREVENTED_BY]->(rec)
RETURN r.name_vi, d.name_vi, collect(DISTINCT rec.name_vi);
```

Bảng 5.9. Kết quả truy vấn (a): lời khuyên được suy ra từ yếu tố nguy cơ của bệnh nhân.
{{t:q24a}}

**(b) Phát hiện người mắc tiểu đường chưa được chẩn đoán.** KG biết "tiểu đường được chẩn đoán khi A1C ≥ 6,5%" (thuộc tính trên cạnh `DIAGNOSED_BY`). Truy vấn áp chính ngưỡng đó lên kết quả xét nghiệm của những bệnh nhân NHANES **chưa có** cạnh `DIAGNOSED_WITH`:

```
MATCH (d:Disease {id:'disease:diabetes'})-[c:DIAGNOSED_BY]->(:Test)-[:MEASURES]->(m:Measurement {id:'measure:hba1c'})
MATCH (p:Patient {dataset:'NHANES 2021-2023'})-[v:HAS_MEASUREMENT]->(m)
WHERE v.value >= 6.5 AND NOT EXISTS { (p)-[:DIAGNOSED_WITH]->() }
RETURN c.criterion, count(p), avg(v.value);
```

Kết quả: {{v:q24g.count}} người có A1C trung bình {{v:q24g.a1c}}% nhưng chưa từng được bác sĩ nói là bị tiểu đường; {{v:q24g.over45}} trong số họ từ 45 tuổi trở lên. Truy vấn chạy trong {{v:q24g.ms}} ms. Điểm đáng chú ý là ngưỡng không nằm trong câu truy vấn mà được **đọc từ KG**: nếu hướng dẫn chẩn đoán thay đổi, chỉ cần sửa thuộc tính trên một cạnh.

**(c) An toàn thuốc.** PrimeKG cho biết {{v:q24c.treat}} thuốc điều trị tiểu đường típ 2 (ví dụ {{v:q24c.treat_examples}}) và {{v:q24c.contra}} thuốc **chống chỉ định** (ví dụ {{v:q24c.contra_examples}}). Một agent an toàn có thể dùng truy vấn này để cảnh báo trước khi gợi ý.

**(d) Tổng hợp trên dữ liệu lớn.** Đếm trên 91,6 nghìn người BRFSS 2025: người không có yếu tố nguy cơ nào có tỉ lệ tiểu đường {{v:q24d.zero}}, người có năm yếu tố là {{v:q24d.five}} (Hình 5.6). Truy vấn duyệt hàng trăm nghìn cạnh trong {{v:q24d.ms}} ms.

![Hình 5.6. Tỉ lệ đã được chẩn đoán tiểu đường theo số yếu tố nguy cơ, tính bằng một câu Cypher trên BRFSS 2025 (mẫu phân tầng, nên tỉ lệ cao hơn dân số chung).](../../../figures/tieuluan/ch5_kg_rag/ch5_risk_count.png){w=13}

![Hình 5.7. Chuỗi suy luận bốn bước trong Neo4j Browser: Hút thuốc → làm tăng nguy cơ típ 2 → típ 2 là một dạng tiểu đường → tiểu đường gây sáu biến chứng.](../../../figures/neo4j/03_reasoning_path.png){w=15}

Cũng cần nói rõ giới hạn: KG chỉ "suy luận" đúng những gì đã được nối; nó không tự phát hiện quan hệ nhân quả mới, và chất lượng phụ thuộc vào nguồn. Về mặt lý thuyết, có thể gắn **độ tin cậy** cho cạnh và suy luận với xác suất dạng khoảng như hướng nghiên cứu về cơ sở tri thức có bất định của Phan Đình Diệu và Trần Đình Quế [@dieu1994kb]; bản cài đặt hiện tại dùng cạnh xác định (đúng/sai) để đơn giản.

:::question 24
Explain how Neo4j can support knowledge retrieval and reasoning. Give an example of traversing multiple relationships to retrieve relevant information. (Neo4j hỗ trợ truy xuất và suy luận thế nào? Ví dụ đi qua nhiều quan hệ.)
:::
:::answer
**Trả lời ngắn.** Suy luận trên KG là đi theo nhiều cạnh liên tiếp để rút ra điều không ghi trực tiếp ở nút nào. Neo4j làm việc này nhanh nhờ index-free adjacency, và Cypher viết được đường đi nhiều bước trong một mẫu.

**Ví dụ 1 (4 bước, Hình 5.7):** Hút thuốc `INCREASES_RISK_OF` típ 2 `IS_A` tiểu đường `HAS_COMPLICATION` tổn thương mắt → hút thuốc gián tiếp làm tăng nguy cơ biến chứng mắt.

**Ví dụ 2 (phát hiện chưa chẩn đoán):**
```
MATCH (:Disease {id:'disease:diabetes'})-[c:DIAGNOSED_BY]->(:Test)-[:MEASURES]->(m:Measurement {id:'measure:hba1c'})
MATCH (p:Patient)-[v:HAS_MEASUREMENT]->(m)
WHERE v.value >= 6.5 AND NOT EXISTS { (p)-[:DIAGNOSED_WITH]->() }
RETURN count(p)
```
Kết quả: {{v:q24g.count}} người NHANES có A1C trung bình {{v:q24g.a1c}}% nhưng chưa được chẩn đoán. Ngưỡng nằm trong KG, không viết cứng trong code.

**Ví dụ 3:** từ yếu tố nguy cơ của một bệnh nhân suy ra lời khuyên (Bảng 5.9); thuốc điều trị và thuốc chống chỉ định cho típ 2 ({{v:q24c.treat}} và {{v:q24c.contra}} thuốc).
:::

## 5.7. RAG: kiến trúc và các bước

### 5.7.1. Vì sao cần kết hợp truy hồi với mô hình ngôn ngữ

Mô hình ngôn ngữ lớn (LLM) học tri thức từ dữ liệu huấn luyện và lưu ngầm trong hàng tỉ tham số. Cách lưu này có ba nhược điểm khi dùng cho y tế: (1) **ảo giác**: mô hình có thể viết ra câu nghe hợp lý nhưng sai, nhất là con số và tên thuốc [@ji2023hallucination]; (2) **cũ**: tri thức dừng ở thời điểm huấn luyện; (3) **không truy vết được**: người dùng không biết câu trả lời dựa vào đâu. RAG do Lewis và cộng sự đề xuất khắc phục cả ba bằng cách tách hai vai trò [@lewis2020rag]: **bộ truy hồi** tìm các đoạn tài liệu liên quan trong một kho có thể cập nhật bất cứ lúc nào; **bộ sinh** chỉ đọc các đoạn đó rồi viết câu trả lời, kèm trích dẫn. Với y khoa, Xiong và cộng sự cho thấy RAG giúp các LLM tăng độ chính xác tới 18% so với suy luận từng bước không có tài liệu [@xiong2024mirage].

### 5.7.2. Kiến trúc đầy đủ

Hình 5.8 tóm tắt hai luồng của một hệ RAG.

![Hình 5.8. Kiến trúc RAG của chương: luồng chuẩn bị chạy một lần, luồng trả lời chạy cho mỗi câu hỏi.](../../../figures/tieuluan/ch5_kg_rag/ch5_rag.png){w=16}

1. **Nạp tài liệu (ingestion)**: thu thập văn bản và **siêu dữ liệu** (nguồn, năm, đường dẫn). Ở đây gồm 720 đoạn web/PDF của NIDDK–CDC, 345 câu trả lời MedQuAD và {{v:kg.Article}} tóm tắt PubMed 2024–2026, tổng {{v:ret.corpus}} đoạn.
2. **Chia đoạn (chunking)**: cắt tài liệu dài thành đoạn vài trăm từ, đoạn sau gối lên đoạn trước khoảng 20% để không cắt đứt một ý ở ranh giới. Đoạn quá dài làm vector bị "loãng"; đoạn quá ngắn mất ngữ cảnh (thí nghiệm ở mục 5.8.3).
3. **Tạo vector (embedding)**: mô hình MiniLM-L6 [@wang2020minilm] theo kiến trúc Sentence-BERT [@reimers2019sbert] đổi mỗi đoạn thành vector 384 chiều, đã chuẩn hóa độ dài bằng 1, nên tích vô hướng của hai vector chính là độ tương đồng cosin.
4. **Lưu trữ vector**: vector được ghi thành thuộc tính `embedding` của nút `:Document` trong Neo4j và đánh **chỉ mục vector HNSW** (đồ thị thế giới nhỏ phân tầng [@malkov2020hnsw]), cho phép tìm k đoạn gần nhất trong vài mili giây thay vì so với cả hai chục nghìn đoạn [@neo4j2026manual]. Nhờ vậy KG và kho vector **là một**, không cần một cơ sở dữ liệu vector riêng.
5. **Truy hồi (retrieval)**: lấy k đoạn liên quan nhất bằng từ khóa, vector, KG hoặc kết hợp (mục 5.8).
6. **Dựng ngữ cảnh**: ghép 3 đoạn tốt nhất, đánh số [1]–[3] kèm nguồn.
7. **Sinh câu trả lời (generation)**: mô hình Qwen2.5-1.5B-Instruct [@qwen2024] chạy trên CPU được dặn "chỉ trả lời dựa trên tài liệu đánh số, trích dẫn [n], nếu tài liệu không có thì nói không đủ thông tin".
8. **Chốt chặn**: nếu đoạn tốt nhất có độ tương đồng cosin dưới 0,45 thì hệ từ chối ngay, không gọi mô hình.

:::question 25
What is Retrieval-Augmented Generation (RAG)? Explain why a RAG system combines information retrieval with a Large Language Model. (RAG là gì? Vì sao kết hợp truy hồi thông tin với LLM?)
:::
:::answer
**Trả lời ngắn.** RAG = trước khi LLM trả lời, hệ thống **tìm** các đoạn tài liệu liên quan rồi đưa cho LLM **đọc**; LLM chỉ viết dựa trên các đoạn đó và trích dẫn nguồn.

**Vì sao kết hợp.** LLM một mình có ba vấn đề: bịa (ảo giác), tri thức cũ, không biết dựa vào đâu. Truy hồi một mình chỉ trả về đoạn văn, chưa trả lời thành câu. Kết hợp lại: truy hồi lo **đúng và mới** (kho cập nhật được), LLM lo **diễn đạt**; trích dẫn giúp **kiểm chứng**.

**Bằng chứng thực nghiệm.** Với cùng Qwen2.5-1.5B, ROUGE-L so với câu trả lời chuẩn là {{v:gen.rouge_l_closed}} khi không có RAG và {{v:gen.rouge_l_rag}} khi có Graph-RAG; câu ngoài phạm vi bị từ chối {{v:gen.refused_out_of_scope}} (Bảng 5.13).
:::

:::question 26
Describe the complete architecture of a RAG system. Explain document ingestion, text chunking, embedding generation, vector storage, retrieval, and response generation. (Kiến trúc đầy đủ của RAG.)
:::
:::answer
**Trả lời theo Hình 5.8.**

1. **Nạp tài liệu:** thu văn bản + nguồn ({{v:ret.corpus}} đoạn: NIDDK/CDC, MedQuAD, PubMed 2024–2026).
2. **Chia đoạn:** cắt thành đoạn vài trăm từ, gối 20%; thí nghiệm Bảng 5.12 cho thấy độ dài đoạn ảnh hưởng rõ tới hit@5.
3. **Tạo vector:** MiniLM đổi mỗi đoạn thành 384 số đã chuẩn hóa.
4. **Lưu vector:** thuộc tính `embedding` của nút `:Document` trong Neo4j, chỉ mục HNSW (tìm gần đúng k láng giềng gần nhất rất nhanh).
5. **Truy hồi:** câu hỏi → vector → lấy k đoạn gần nhất; kết hợp từ khóa (BM25) và KG.
6. **Sinh:** ghép 3 đoạn đánh số vào lời dặn, Qwen trả lời có trích dẫn; chốt chặn từ chối khi cosin tốt nhất < 0,45.

Luồng 1–4 chạy một lần (hoặc khi thêm tài liệu), luồng 5–6 chạy mỗi câu hỏi. Mã: `neo4j_db/embed.py`, `tieuluan/ch5_kg_rag/retrieval.py`, `generate.py`.
:::

## 5.8. So sánh truy hồi theo từ khóa, vector và Knowledge Graph

### 5.8.1. Ba cách truy hồi

**Từ khóa (BM25).** Điểm của đoạn d với câu hỏi q cộng dồn trên các từ t của câu hỏi [@robertson2009bm25]:

$$ \mathrm{BM25}(d,q)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\left(1-b+b\frac{|d|}{\mathrm{avgdl}}\right)} $$ (5.1)

trong đó f(t,d) là số lần t xuất hiện trong d, |d| là độ dài đoạn, avgdl là độ dài trung bình; IDF(t) lớn khi t hiếm. k₁ = 1,5 điều chỉnh mức bão hòa khi một từ lặp lại, b = 0,75 điều chỉnh mức phạt đoạn dài. Chương cài BM25 bằng NumPy (ma trận thưa) và so với chỉ mục full-text của Neo4j, vốn cũng dùng BM25 của Lucene.

**Vector (dense retrieval).** Điểm = cos(v_q, v_d) giữa vector câu hỏi và vector đoạn. Tìm được đoạn cùng nghĩa dù khác từ ("high blood sugar" ↔ "hyperglycemia").

**Knowledge Graph.** Dò các khái niệm KG trong câu hỏi bằng từ điển đồng nghĩa (ví dụ "gestational diabetes" → nút `disease:gestational`), rồi ưu tiên các đoạn nối với khái niệm đó qua cạnh `MENTIONS`, `SUPPORTED_BY`, `ABOUT` hoặc qua từ khóa MeSH `REFERS_TO`. Chương dùng cách **lai**: hợp nhất BM25 và vector bằng Reciprocal Rank Fusion [@cormack2009rrf],

$$ \mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\,\mathrm{vector}\}}\frac{1}{60+\mathrm{rank}_r(d)} $$ (5.2)

rồi cộng thêm β·|Q ∩ C(d)| / |Q| cho đoạn d, với Q là tập khái niệm trong câu hỏi và C(d) là tập khái niệm nối với d. Hệ số β được **chọn trên tập phát triển NIDDK-40** (β = {{v:ret.beta}}) rồi giữ nguyên khi chấm tập kiểm tra MedQuAD, để tham số không được chọn trên chính tập kiểm tra.

### 5.8.2. Kết quả trên 385 câu hỏi có đáp án

Bảng 5.10. So sánh các cách truy hồi trên kho {{v:ret.corpus}} đoạn (khoảng tin cậy 95% bằng bootstrap 2.000 lần theo câu hỏi).
{{t:retrieval}}

![Hình 5.9. hit@5 của các cách truy hồi trên hai bộ câu hỏi; thanh màu cam là cách tốt nhất của mỗi bộ, vạch đen là khoảng tin cậy 95%.](../../../figures/tieuluan/ch5_kg_rag/ch5_retrieval.png){w=16}

{{v:ret.discussion}}

Bảng 5.11 tổng kết ưu nhược điểm, trả lời trực tiếp câu hỏi "khi nào dùng cách nào".

Bảng 5.11. Ưu và nhược điểm của ba cách truy hồi.
| Tiêu chí | Từ khóa (BM25, full-text) | Vector (embedding) | Knowledge Graph |
|---|---|---|---|
| Ý tưởng | đếm từ trùng, ưu tiên từ hiếm | so nghĩa bằng vector | đi theo quan hệ giữa khái niệm |
| Mạnh | nhanh, giải thích được, chính xác với tên riêng, mã thuốc, con số | hiểu từ đồng nghĩa, câu diễn đạt khác | suy luận nhiều bước, truy vết nguồn, kết hợp dữ liệu có cấu trúc |
| Yếu | trượt khi câu hỏi và tài liệu dùng từ khác nhau | khó giải thích, có thể trả đoạn "na ná" nhưng sai trọng tâm; cần mô hình | chỉ biết những gì đã được nối; tốn công dựng và cập nhật đồ thị |
| Chi phí | thấp | trung bình (tính vector một lần) | cao khi dựng, thấp khi truy vấn |
| Dùng tốt khi | câu hỏi chứa thuật ngữ chính xác | câu hỏi tự nhiên, nhiều cách diễn đạt | câu hỏi về quan hệ (thuốc nào, biến chứng gì, bệnh nhân nào) |

### 5.8.3. Ảnh hưởng của độ dài đoạn

Bảng 5.12. hit@5 trên MedQuAD khi cắt câu trả lời thành đoạn có độ dài khác nhau.
{{t:chunking}}

![Hình 5.10. hit@5 theo độ dài đoạn của ba cách truy hồi.](../../../figures/tieuluan/ch5_kg_rag/ch5_chunking.png){w=13}

{{v:chunk.discussion}}

:::question 27
Compare traditional keyword retrieval, vector similarity search, and Knowledge Graph retrieval. What are their advantages and limitations? (So sánh truy hồi từ khóa, vector, KG.)
:::
:::answer
**Tóm tắt (Bảng 5.11).** Từ khóa: nhanh, giải thích được, chính xác với tên riêng, nhưng trượt khi khác từ. Vector: hiểu đồng nghĩa, nhưng khó giải thích và có thể trả đoạn "na ná". KG: suy luận nhiều bước và truy vết nguồn, nhưng chỉ biết những gì đã được nối và tốn công dựng.

**Số liệu thực nghiệm (Bảng 5.10, kho {{v:ret.corpus}} đoạn).** {{v:ret.q27_summary}}

**Kết luận.** Không có cách nào thắng mọi trường hợp; hệ thực tế nên **lai**: từ khóa + vector để tìm đoạn, KG để mở rộng khái niệm, truy vết nguồn và trả lời câu hỏi về quan hệ.
:::

## 5.9. Tích hợp Neo4j KG với RAG cho trợ lý tiểu đường

### 5.9.1. Graph-RAG trong một câu Cypher

Vì chỉ mục vector, chỉ mục full-text và đồ thị cùng nằm trong Neo4j, toàn bộ bước truy hồi của Graph-RAG viết được trong **một** câu Cypher (tệp `Q27_Q28_retrieval_graphrag.cypher`):

```
CALL db.index.vector.queryNodes('document_embedding', 5, $question_vector) YIELD node AS doc, score
OPTIONAL MATCH (doc)-[:MENTIONS]->(c:Concept)                       // khái niệm đoạn nhắc tới
OPTIONAL MATCH (c)-[rel:DIAGNOSED_BY|HAS_SYMPTOM|HAS_COMPLICATION|MANAGED_BY]->(related:Concept)
OPTIONAL MATCH (src:Source)-[:HAS_PASSAGE]->(doc)                  // nguồn để trích dẫn
RETURN doc.title, score, coalesce(src.url, doc.url) AS nguon,
       collect(DISTINCT c.name_vi) AS khai_niem, collect(DISTINCT type(rel) + ' → ' + related.name_vi) AS mo_rong
```

Kết quả gồm ba loại thông tin đưa cho bộ sinh: **đoạn văn** (để trả lời), **nguồn** (để trích dẫn) và **tri thức mở rộng** từ KG (ví dụ "tiểu đường thai kỳ – DIAGNOSED_BY → nghiệm pháp dung nạp glucose") giúp câu trả lời đầy đủ hơn mà vẫn có căn cứ. Câu truy vấn chạy trong khoảng {{v:q28.ms}} ms.

### 5.9.2. Sinh câu trả lời và giảm ảo giác

Thí nghiệm so hai cách trả lời cùng {{v:gen.n_questions}} câu MedQuAD chọn ngẫu nhiên bằng Qwen2.5-1.5B: (A) "sách đóng", chỉ đưa câu hỏi; (B) Graph-RAG, đưa thêm 3 đoạn tìm được và yêu cầu trích dẫn. Thêm {{v:gen.n_out_of_scope}} câu ngoài phạm vi (giá vàng, thời tiết...) để kiểm tra chốt chặn.

Bảng 5.13. Sinh câu trả lời không và có RAG (Qwen2.5-1.5B-Instruct, CPU).
| Thước đo | (A) Sách đóng | (B) Graph-RAG |
|---|---|---|
| ROUGE-L recall so với câu trả lời chuẩn | {{v:gen.rouge_l_closed}} | {{v:gen.rouge_l_rag}} |
| Tỉ lệ từ của câu trả lời có trong 3 đoạn tài liệu (bám tài liệu) | {{v:gen.grounding_closed}} | {{v:gen.grounding_rag}} |
| Câu trả lời có trích dẫn [n] | – | {{v:gen.citation_rate_rag}} |
| Câu ngoài phạm vi bị từ chối đúng | – | {{v:gen.refused_out_of_scope}} |
| Thời gian trung bình mỗi câu (giây) | {{v:gen.seconds_closed}} | {{v:gen.seconds_rag}} |

{{v:gen.discussion}}

Hệ thống dùng bốn lớp để giảm câu trả lời không có căn cứ: (1) **truy hồi tốt** là điều kiện cần, vì bộ sinh không thể trả lời đúng điều không được đưa; (2) **lời dặn** buộc chỉ dùng tài liệu và trích dẫn; (3) **chốt chặn** từ chối khi bằng chứng yếu; (4) **truy vết**: mỗi [n] trỏ về một nút `Source` trong Neo4j nên người dùng (hoặc một agent kiểm tra ở Chương 7) có thể mở nguồn gốc để đối chiếu. Chỉ số "bám tài liệu" đo mức chồng lấp từ ngữ, chưa phải kiểm chứng ngữ nghĩa từng mệnh đề; đây là giới hạn được ghi rõ.

### 5.9.3. Từ cơ sở tri thức tới RAG: sự kiện và bằng chứng

Mục 5.8 cho thấy cộng điểm theo KG không giúp **xếp hạng** đoạn văn. KG có vai trò khác: cung cấp **sự kiện** cho những câu hỏi về quan hệ mà không đoạn văn nào liệt kê đủ, ví dụ "thuốc nào chống chỉ định với tiểu đường típ 2". Một câu hỏi đi qua bốn bước:

1. **Nhận ý định và thực thể.** Mẫu câu cho biết loại quan hệ (`CONTRAINDICATED_FOR`, `TARGETS`, `DIAGNOSED_BY`...); từ điển đồng nghĩa và tên thuốc cho biết nút xuất phát.
2. **Chạy Cypher có tham số** để lấy sự kiện. Câu Cypher là mẫu viết sẵn, câu hỏi chỉ quyết định `$id`, nên người dùng không chèn được lệnh lạ vào cơ sở dữ liệu.
3. **Tìm đoạn văn** bằng truy hồi lai (mục 5.8.1).
4. **Ghép lời dặn**: sự kiện đánh dấu [F] kèm nguồn, đoạn văn đánh số [1]–[3], rồi mô hình ngôn ngữ viết câu trả lời.

Bước 2 và 3 gộp được trong một câu Cypher (tệp `Q28_Q47_kb_to_rag.cypher`):

```
MATCH (d:Concept {id: 'disease:gestational'})
CALL (d) { MATCH (d)-[r]->(x:Concept)                                          // sự kiện từ KB
           RETURN collect(d.name + ' ' + type(r) + ' ' + x.name) AS su_kien }
CALL (d) { MATCH (s:Source)-[:HAS_PASSAGE]->(p:Passage)-[:MENTIONS]->(d)       // bằng chứng cho RAG
           WITH s, p, vector.similarity.cosine(p.embedding, $question_vector) AS diem ORDER BY diem DESC LIMIT 3
           RETURN collect({doan: p.id, nguon: s.url}) AS bang_chung }
RETURN d.name, su_kien, bang_chung;
```

Với câu "Which test is used to diagnose gestational diabetes?", kết quả gồm sự kiện *gestational diabetes DIAGNOSED_BY Oral glucose tolerance test* và ba đoạn của NIDDK kèm URL. Lời dặn gửi cho mô hình có dạng:

```
Knowledge-base facts:
[F] gestational diabetes DIAGNOSED_BY Oral glucose tolerance test (source: NIDDK/CDC)
Documents:
[1] ...  [2] ...  [3] ...
Question: Which test is used to diagnose gestational diabetes?
```

**Thí nghiệm.** {{v:kbl.n}} câu hỏi liệt kê (triệu chứng, biến chứng, xét nghiệm, yếu tố nguy cơ, phòng ngừa, thuốc điều trị và chống chỉ định, gen đích). Đáp án chuẩn là tập thực thể nối với chủ thể trong KB, nên phép đo trả lời câu hỏi "đoạn văn có chứa đủ các mục mà KB biết hay không"; đây không phải phép so xem nguồn nào đúng hơn.

Bảng 5.14. Tỉ lệ thực thể đáp án được nhắc tới, trung bình theo nhóm câu hỏi.
{{t:kbl}}

**Nhận xét.** {{v:kbl.discussion}}

:::question 28
How can Neo4j Knowledge Graphs and RAG be integrated into a diabetes intelligent assistant? Explain how the system retrieves relevant knowledge and generates grounded responses. (Tích hợp Neo4j KG và RAG vào trợ lý tiểu đường.)
:::
:::answer
**Trả lời ngắn.** Đặt cả đồ thị lẫn kho vector trong **Neo4j**. Mỗi câu hỏi đi qua bốn bước:

1. Tìm đoạn gần nghĩa bằng chỉ mục vector.
2. Đi theo cạnh để lấy nguồn (`Source`) và khái niệm liên quan (`MENTIONS` → `DIAGNOSED_BY`...).
3. Ghép thành ngữ cảnh đánh số.
4. LLM trả lời có trích dẫn; chốt chặn từ chối khi bằng chứng yếu.

Bước 1–2 là **một câu Cypher** (mục 5.9.1). Với câu hỏi về quan hệ (thuốc nào, gen nào), hệ thống chạy thêm một câu Cypher mẫu để lấy **sự kiện** và đưa vào lời dặn cùng đoạn văn (mục 5.9.3): ba đoạn văn tốt nhất chỉ chứa {{v:kbl.top3}} số thực thể mà KB biết.

**Vì sao có căn cứ.** LLM chỉ được đọc các đoạn đã truy hồi; mỗi [n] trỏ về một nút `Source` có URL; KG bổ sung tri thức có cấu trúc (ngưỡng chẩn đoán, thuốc chống chỉ định) mà đoạn văn có thể thiếu.

**Trong Project 01.** Agent "Thủ thư tri thức" là agent duy nhất đọc Neo4j: từ khái niệm trong hồ sơ hoặc câu hỏi, nó mở rộng láng giềng và lấy đoạn bằng chứng kèm nguồn, rồi chuyển cho các agent khác. Chi tiết trình bày trong báo cáo Project 01.
:::

## 5.10. Giới hạn

- Lõi tri thức (khái niệm và quan hệ giữa chúng) do nhóm biên soạn từ tài liệu NIDDK/ADA, chưa qua bác sĩ thẩm định; PrimeKG phản ánh các cơ sở dữ liệu tới năm 2023.
- Bệnh nhân BRFSS là **mẫu phân tầng** (lấy hết nhóm hiếm), nên tỉ lệ tính trên KG không đại diện cho dân số; tỉ lệ có trọng số phải tính trên toàn bộ CSV.
- Liên kết đoạn → khái niệm dùng từ điển đồng nghĩa tiếng Anh, chưa xử lý phủ định ("không bị tiểu đường") và chưa có tiếng Việt cho kho tài liệu.
- Bộ sinh 1,5 tỉ tham số chạy trên CPU nên chậm và đôi khi diễn đạt kém; thước đo "bám tài liệu" chưa thay được kiểm chứng ngữ nghĩa.
- Hệ thống phục vụ học tập, **không thay thế chẩn đoán của bác sĩ**.

## 5.11. Tiểu kết chương

Chương đã dựng một KG tiểu đường {{v:kg.nodes}} nút, {{v:kg.edges}} cạnh từ sáu nguồn mới nhất có thể, lưu trên Neo4j với chỉ mục full-text và vector trong cùng một cơ sở dữ liệu; minh họa Cypher từ CREATE/MATCH tới suy luận bốn bước và phát hiện {{v:q24g.count}} người mắc tiểu đường chưa được chẩn đoán trong NHANES; so sánh ba cách truy hồi trên 385 câu hỏi; và nối KG với RAG để sinh câu trả lời có trích dẫn, có chốt chặn. KG không giúp xếp hạng đoạn văn, nhưng cung cấp sự kiện cho câu hỏi về quan hệ mà đoạn văn chỉ chứa một phần. KG này là "bộ nhớ dài hạn" mà các agent của Chương 7 và Project 01 dùng chung.
