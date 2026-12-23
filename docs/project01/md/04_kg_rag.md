# CHƯƠNG 4. KNOWLEDGE GRAPH TRÊN NEO4J VÀ RAG

Mô hình học sâu trả lời câu hỏi "người này có nguy cơ bao nhiêu" nhưng không giải thích được "vì sao" và "nên làm gì". Phần tri thức của hệ thống do agent **Thủ thư tri thức** đảm nhận, dựa trên hai thành phần: một **Knowledge Graph** (KG) tiểu đường lưu trên cơ sở dữ liệu đồ thị Neo4j [@hogan2021kg; @robinson2015graphdb] và cơ chế **Retrieval-Augmented Generation** (RAG) truy hồi đoạn tài liệu có nguồn trước khi trả lời [@lewis2020rag].

## 4.1. Knowledge Graph tiểu đường trên Neo4j

**Nguồn tri thức.** Lõi KG gồm các khái niệm y khoa về tiểu đường do nhóm biên soạn từ tài liệu công khai của NIDDK, CDC, MedlinePlus [@niddk2026], ban đầu lưu ở `project01/artifacts/kg.json` ({{v:p.kg.nodes}} khái niệm, {{v:p.kg.edges}} quan hệ). Khái niệm được nối với kho **{{v:p.corpus}} đoạn tài liệu**: 492 đoạn cắt từ 28 trang web của NIDDK, CDC, MedlinePlus (mỗi đoạn 55–150 từ, giữ tiêu đề mục và danh sách gạch đầu dòng cùng câu dẫn) và 228 đoạn từ ba tệp PDF của NIDDK. Mỗi khái niệm có tối đa ba đoạn bằng chứng, chọn bằng BM25 ({{v:p.kg.evidence}} liên kết bằng chứng).

**Lưu trên Neo4j.** Lõi này được nạp vào KG tiểu đường chung của đề tài trên Neo4j 5.26 chạy trong Docker (thư mục `neo4j_db/`, nguồn `neo4j_db/sources/core_kb.py`), cùng với dữ liệu bệnh nhân BRFSS và NHANES, bài báo PubMed 2024–2026 và đồ thị con thuốc – gen của PrimeKG [@chandak2023primekg]; toàn cơ sở dữ liệu có {{v:p.cy.total_nodes}} nút và {{v:p.cy.total_rels}} quan hệ. Hệ đa agent chỉ đọc phần lõi khái niệm: {{v:p.neo.nodes}} nút và {{v:p.neo.edges}} quan hệ giữa chúng (KG chung bổ sung hai khái niệm "Đột quỵ" và "Uống nhiều rượu bia" so với `kg.json`).

Bảng 4.1. Lược đồ phần KG mà hệ đa agent sử dụng (mô hình property graph của Neo4j).

| Nhãn nút | Ví dụ | Thuộc tính chính |
|---|---|---|
| `Concept:Disease` | Tiểu đường, Tiểu đường típ 2, Tiền tiểu đường | `id`, `name`, `name_vi`, `description`, `aliases` |
| `Concept:Symptom` | Khát nước nhiều, Nhìn mờ | như trên |
| `Concept:RiskFactor` | Thừa cân, Huyết áp cao, Ít vận động | như trên |
| `Concept:Test` | Xét nghiệm A1C, Đường huyết lúc đói (FPG) | như trên |
| `Concept:Complication` | Bệnh thận, Tổn thương mắt | như trên |
| `Concept:Recommendation` | Vận động đều đặn, Ăn uống lành mạnh | như trên, `kind` |
| `Passage:Document` | đoạn `a1c-test:0` | `doc_id`, `text`, `url`, `publisher` |
| `Source` | trang hoặc PDF gốc | `url`, `title`, `publisher` |

Bảng 4.2. Các loại quan hệ.

| Quan hệ | Chiều | Ví dụ |
|---|---|---|
| `IS_A` | bệnh → bệnh | Tiểu đường típ 2 `IS_A` Tiểu đường |
| `INCREASES_RISK_OF` | yếu tố → bệnh | Thừa cân `INCREASES_RISK_OF` Tiểu đường típ 2 |
| `HAS_SYMPTOM` | bệnh → triệu chứng | Tiểu đường `HAS_SYMPTOM` Khát nước nhiều |
| `HAS_COMPLICATION` | bệnh → biến chứng | Tiểu đường `HAS_COMPLICATION` Bệnh thận |
| `DIAGNOSED_BY` (thuộc tính `criterion`) | bệnh → xét nghiệm | Tiểu đường `DIAGNOSED_BY {criterion:'A1C ≥ 6,5%'}` A1C |
| `CAUSES`, `PREVENTED_BY`, `MANAGED_BY`, `MONITORED_BY`, `TRACKS`, `REDUCES` | theo ngữ nghĩa | Tiền tiểu đường `PREVENTED_BY` Vận động đều đặn |
| `SUPPORTED_BY` | khái niệm → đoạn | A1C `SUPPORTED_BY` đoạn `a1c-test:0` |
| `HAS_PASSAGE` | nguồn → đoạn | trang "The A1C Test & Diabetes" `HAS_PASSAGE` đoạn |

![Hình 4.1. Lõi khái niệm tiểu đường trong Neo4j Browser (truy vấn MATCH (a:Concept)-[r]->(b:Concept) RETURN a, r, b).](../../../figures/neo4j/01_core_kg.png){w=15}

**Hệ thống dùng KG như thế nào.** Trong bảy agent, **chỉ Thủ thư tri thức** đọc Neo4j. Agent này được gọi ở hai chỗ: khi hội chẩn (tìm bằng chứng cho hồ sơ) và ở tab Bản đồ tri thức, Hỏi bác sĩ (mở rộng câu hỏi). Mô-đun `project01/mas/neo4j_kb.py` kết nối Neo4j (thứ tự thử: biến môi trường, Docker trên máy, Neo4j Aura), tự nhận ra lược đồ và chạy ba loại truy vấn Cypher [@francis2018cypher]:

1. **Nạp đồ thị** khi khởi động, dịch tên quan hệ về dạng nội bộ ngay trong Cypher:

```
MATCH (a:Concept)-[r]->(b:Concept) WHERE NOT a:Measurement AND NOT b:Measurement
WITH split(a.id, ':')[1] AS a, split(b.id, ':')[1] AS b, type(r) AS t
WITH CASE WHEN t IN ['HAS_SYMPTOM', 'HAS_COMPLICATION'] THEN b ELSE a END AS source,
     CASE WHEN t IN ['HAS_SYMPTOM', 'HAS_COMPLICATION'] THEN a ELSE b END AS target,
     CASE t WHEN 'HAS_SYMPTOM' THEN 'symptom_of' WHEN 'INCREASES_RISK_OF' THEN 'raises_risk'
            ... ELSE toLower(t) END AS rel
RETURN source, target, rel
```

2. **Mở rộng láng giềng** một bước cho mỗi câu hỏi (bước Graph-RAG), có tham số `$ids` để tránh ghép chuỗi:

```
MATCH (n:Concept)--(m:Concept) WHERE n.id IN $ids AND NOT m:Measurement
RETURN DISTINCT split(m.id, ':')[1] AS id ORDER BY id
```

Kết quả với "Tiền tiểu đường" (Bảng 4.3):

Bảng 4.3. Láng giềng một bước của nút Tiền tiểu đường (Cypher chạy trên Neo4j, {{v:p.cy.neighbors.ms}} ms).
{{t:p.cy.neighbors}}

3. **Lấy bằng chứng**: các đoạn tài liệu gắn với nút, nối tiếp tới nguồn để truy vết:

```
MATCH (c:Concept {id:'test:a1c'})-[:SUPPORTED_BY]->(p:Passage)<-[:HAS_PASSAGE]-(s:Source)
RETURN p.doc_id AS doan, s.publisher AS to_chuc, s.url AS url ORDER BY doan
```

Bảng 4.4. Đoạn bằng chứng của nút Xét nghiệm A1C và nguồn gốc ({{v:p.cy.evidence.ms}} ms).
{{t:p.cy.evidence}}

KG còn cho phép **suy luận nhiều bước** mà tìm kiếm văn bản không làm được, ví dụ từ yếu tố nguy cơ của một hồ sơ đi tới bệnh, biến chứng và hướng quản lý:

```
MATCH (r:RiskFactor)-[:INCREASES_RISK_OF]->(d:Disease)-[:IS_A*0..1]->(p:Disease)
      -[:HAS_COMPLICATION]->(c:Complication)
WHERE r.id IN ['risk:overweight', 'risk:high_bp', 'risk:inactivity']
OPTIONAL MATCH (d)-[:IS_A*0..1]->(:Disease)-[:MANAGED_BY]->(m:Recommendation)
RETURN r.name_vi AS yeu_to, d.name_vi AS benh, collect(DISTINCT c.name_vi)[..4] AS bien_chung,
       collect(DISTINCT m.name_vi)[..3] AS quan_ly
```

Bảng 4.5. Kết quả truy vấn suy luận nhiều bước ({{v:p.cy.multihop.ms}} ms).
{{t:p.cy.multihop}}

Trong luồng chạy hiện tại, hệ thống gọi ba loại truy vấn đầu (nạp đồ thị, mở rộng láng giềng, lấy bằng chứng); truy vấn suy luận nhiều bước ở Bảng 4.5 minh họa khả năng của KG và chưa được agent nào gọi. Nếu Neo4j không kết nối được, `KnowledgeBase` tự dùng `kg.json` trong bộ nhớ với cùng giao diện hàm; trên bộ 40 câu hỏi đánh giá, hai cách cho cùng thứ hạng tài liệu ở mọi câu (Mục 6.6).

:::question 46
Explain how the Knowledge Graph and Neo4j are used in your diabetes project. What entities and relationships have you implemented? Demonstrate an example of a Cypher query used by your system. (KG và Neo4j được dùng thế nào trong project? Đã cài đặt những thực thể, quan hệ nào? Minh họa một câu Cypher hệ thống dùng.)
:::

:::answer
**Trả lời ngắn.** KG là "bộ nhớ khái niệm" của agent Thủ thư tri thức. Nó trả lời ba câu hỏi cho hệ thống: câu hỏi/hồ sơ này nói về khái niệm nào, khái niệm đó liên quan tới khái niệm nào, và đoạn tài liệu nào làm bằng chứng. KG lưu trên Neo4j 5.26 (Docker), đọc qua `project01/mas/neo4j_kb.py`; có bản dự phòng `kg.json` khi Neo4j tắt.

**Thực thể** (Bảng 4.1): `Concept` gồm Disease (tiểu đường, típ 1, típ 2, tiền tiểu đường, thai kỳ, kháng insulin), Symptom, RiskFactor, Test, Complication, Recommendation – {{v:p.neo.nodes}} nút; `Passage` (đoạn tài liệu, {{v:p.corpus}} đoạn của kho dự án) và `Source` (trang web/PDF của NIDDK, CDC, MedlinePlus).

**Quan hệ** (Bảng 4.2, {{v:p.neo.edges}} cạnh giữa các khái niệm): `IS_A`, `INCREASES_RISK_OF`, `HAS_SYMPTOM`, `HAS_COMPLICATION`, `DIAGNOSED_BY` (mang thuộc tính `criterion`, ví dụ "A1C ≥ 6,5%"), `CAUSES`, `PREVENTED_BY`, `MANAGED_BY`, `MONITORED_BY`, `TRACKS`, `REDUCES`; cùng `SUPPORTED_BY` (khái niệm → đoạn) và `HAS_PASSAGE` (nguồn → đoạn) để truy vết.

**Câu Cypher hệ thống chạy mỗi khi mở rộng truy vấn (Graph-RAG):**

```
MATCH (n:Concept)--(m:Concept) WHERE n.id IN $ids AND NOT m:Measurement
RETURN DISTINCT split(m.id, ':')[1] AS id ORDER BY id
```

Với `$ids = ['disease:prediabetes']`, kết quả là A1C, FPG (chẩn đoán), Tiểu đường típ 2 (tăng nguy cơ), Vận động đều đặn, Ăn uống lành mạnh (phòng ngừa) (Bảng 4.3). Câu thứ hai lấy bằng chứng `MATCH (c)-[:SUPPORTED_BY]->(p:Passage)<-[:HAS_PASSAGE]-(s:Source)` trả về đoạn `a1c-test:0` kèm URL NIDDK (Bảng 4.4). Trên bộ 40 câu hỏi, Graph-RAG chạy {{v:p.neo.cypher}} câu Cypher, trung vị {{v:p.neo.ms50}} ms mỗi câu hỏi.

**Giới hạn.** Lõi khái niệm do nhóm biên soạn, nhỏ; KG giúp truy vết và suy luận nhiều bước (Bảng 4.5) nhưng điểm cộng từ KG chưa cải thiện thứ hạng tài liệu trên bộ đánh giá (Mục 4.2).
:::

## 4.2. RAG: truy hồi và sinh câu trả lời có nguồn

RAG giải quyết hai vấn đề của mô hình ngôn ngữ dùng đơn lẻ: tri thức cũ hoặc thiếu, và "ảo giác" (hallucination), tức sinh ra câu nghe hợp lý nhưng không có căn cứ [@ji2023hallucination]. Ý tưởng là trước khi trả lời, tìm các đoạn tài liệu liên quan nhất rồi buộc câu trả lời dựa trên chúng [@lewis2020rag; @xiong2024mirage]. Hệ thống cài đặt RAG ở hai nơi: Graph-RAG trong `kb.py` (dùng khi hội chẩn và ở tab Bản đồ tri thức) và truy hồi lai trong `ask.py` (tab Hỏi bác sĩ).

**Graph-RAG.** Với câu hỏi q, bước 1 tìm các nút KG khớp từ khóa (nút hạt giống S), bước 2 mở rộng một bước bằng Cypher được tập N, bước 3 lấy đoạn bằng chứng của các nút, bước 4 chấm điểm mỗi đoạn d bằng BM25 [@robertson2009bm25] cộng điểm thưởng theo KG:

$$ \mathrm{score}(d) = \mathrm{BM25}(q, d) + \sum_{v \in S} \mathbb{1}[d \in E(v)] + 0{,}3 \sum_{v \in N \setminus S} \mathbb{1}[d \in E(v)] $$ (4.1)

với E(v) là tập đoạn bằng chứng của nút v.

**Truy hồi lai.** Tab Hỏi bác sĩ chạy song song hai bộ xếp hạng trên cùng kho: (a) BM25 trên từ khóa (tiếng Việt được đổi sang tiếng Anh bằng bảng thuật ngữ), cộng 1 điểm cho đoạn bằng chứng của nút KG khớp câu hỏi và 0,35 lần điểm BM25 của từ khóa mở rộng từ KG; (b) vector câu MiniLM [@wang2020minilm; @reimers2019sbert] với độ tương đồng cosine. Hai bảng xếp hạng 40 đoạn đầu được hợp nhất bằng Reciprocal Rank Fusion [@cormack2009rrf]:

$$ \mathrm{RRF}(d) = \sum_{j \in \{\text{BM25},\ \text{vector}\}} \frac{1}{60 + \mathrm{rank}_j(d)} $$ (4.2)

**Sinh câu trả lời.** Ba đoạn đầu được đưa cho Qwen2.5-1.5B-Instruct [@qwen2024] (bản lượng tử hóa int8, chạy trên CPU của máy) để viết câu trả lời; nếu không bật, quá 60 giây hoặc không qua kiểm tra, hệ thống dùng chế độ **trích nguyên văn**: chọn hai câu chứa nhiều từ khóa nhất của đoạn [1] và một câu của mỗi đoạn tiếp theo, ghi kèm số trích dẫn.

**Giảm câu trả lời không có căn cứ.** Hệ thống dùng năm lớp chốt chặn, xếp theo thứ tự xử lý:

1. Từ chối ngay câu hỏi cấp cứu và câu hỏi chẩn đoán, liều thuốc cá nhân (không truy hồi, không sinh).
2. Ngưỡng liên quan: cosine của đoạn tốt nhất dưới 0,30 thì từ chối "không đủ tài liệu", không đoán.
3. Chỉ đưa cho mô hình ba đoạn đã truy hồi và yêu cầu trả lời từ chúng.
4. Kiểm tra bám nguồn câu trả lời của Qwen: tối thiểu 70% từ khóa phải có trong các đoạn, mọi con số phải xuất hiện trong tài liệu, không chứa câu xin lỗi chung chung, không quá dài; vi phạm thì thay bằng trích nguyên văn.
5. Luôn hiển thị trích dẫn có URL để người đọc kiểm tra, và lời nhắc không thay thế bác sĩ.

Bảng 4.6 tóm tắt chất lượng truy hồi trên bộ {{v:p.qa}} câu hỏi có đoạn đáp án gắn tay (`data/chapter04/diabetes_qa_demo.json`).

Bảng 4.6. Chất lượng truy hồi (hit@k: tỉ lệ câu có đoạn đúng trong k đoạn đầu; MRR: trung bình nghịch đảo thứ hạng).
{{t:p.retrieval}}

Kết quả cho thấy hai điều. Truy hồi lai (từ khóa + vector) tốt hơn rõ rệt BM25 thuần (hit@3 {{v:p.ret.hy.en_h3}} so với {{v:p.ret.bm25.h3}}), vì vector bắt được cách diễn đạt khác với văn bản gốc. Ngược lại, điểm cộng từ KG trong Graph-RAG **không** cải thiện thứ hạng (MRR {{v:p.ret.grag.mrr}} so với {{v:p.ret.bm25.mrr}} của BM25): các đoạn ứng viên hàng đầu thường đã cùng chủ đề với khái niệm, nên tín hiệu "đoạn này là bằng chứng của khái niệm" không phân biệt được đoạn trả lời đúng; kết quả cùng chiều với thí nghiệm quy mô lớn hơn ở Chương 5 của tiểu luận. Giá trị của KG trong hệ thống nằm ở truy vết nguồn, mở rộng ngữ cảnh và suy luận có cấu trúc. Graph-RAG đọc từ Neo4j chậm hơn bản trong bộ nhớ (trung vị {{v:p.neo.ms50}} ms so với {{v:p.ret.grag.ms}} ms) do mỗi câu hỏi tốn vài lượt gọi mạng tới cơ sở dữ liệu.

:::question 47
Explain how RAG is integrated into your diabetes assistant. How does the system retrieve relevant information and generate a response based on its knowledge base? How do you reduce unsupported or hallucinated answers? (RAG được tích hợp thế nào? Hệ thống truy hồi và sinh câu trả lời từ cơ sở tri thức ra sao? Làm gì để giảm câu trả lời không có căn cứ?)
:::

:::answer
**Trả lời ngắn.** RAG nằm trong agent Thủ thư tri thức (`kb.py`, khi hội chẩn) và bộ hỏi đáp (`ask.py`, tab Hỏi bác sĩ): tìm đoạn tài liệu có nguồn trước, rồi mới trả lời dựa trên đoạn đó, luôn kèm trích dẫn.

**Kho tri thức.** {{v:p.corpus}} đoạn tiếng Anh: 492 đoạn từ 28 trang NIDDK, CDC, MedlinePlus (55–150 từ mỗi đoạn) và 228 đoạn từ 3 PDF NIDDK; vector MiniLM lưu sẵn; KG trên Neo4j nối khái niệm với đoạn bằng chứng.

**Truy hồi.** (1) Đổi thuật ngữ Việt sang Anh; (2) khớp nút KG, mở rộng một bước bằng Cypher, lấy đoạn bằng chứng của nút; (3) BM25 có cộng điểm cho đoạn bằng chứng, song song với vector MiniLM; (4) hợp nhất bằng RRF (4.2), lấy 3 đoạn. Trên {{v:p.qa}} câu tiếng Anh: hit@3 {{v:p.ret.hy.en_h3}} (BM25 thuần {{v:p.ret.bm25.h3}}); {{v:p.ret.hy.n_vi}} câu tiếng Việt: hit@3 {{v:p.ret.hy.vi_h3}} (Bảng 4.6).

**Sinh câu trả lời.** Qwen2.5-1.5B (int8, chạy trên máy) viết lại từ 3 đoạn, giới hạn 60 giây; hoặc chế độ trích nguyên văn các câu liên quan nhất. Mỗi ý có số [n] trỏ tới URL nguồn.

**Giảm ảo giác** – năm chốt chặn:
1. Từ chối câu hỏi cấp cứu và chẩn đoán/liều thuốc cá nhân trước khi truy hồi.
2. Không đủ tài liệu liên quan (cosine dưới 0,30) thì nói "không tìm thấy", không đoán.
3. Mô hình chỉ được đọc 3 đoạn đã truy hồi.
4. Kiểm tra bám nguồn: tối thiểu 70% từ khóa của câu trả lời phải có trong tài liệu, mọi con số phải có trong tài liệu; không đạt thì thay bằng trích nguyên văn.
5. Hiển thị trích dẫn và lời nhắc không thay thế bác sĩ.

**Kết quả.** Bộ câu kiểm tra an toàn: từ chối đúng {{v:p.safe.nohit}} câu ngoài phạm vi, {{v:p.safe.personal}} câu hỏi cá nhân, {{v:p.safe.emergency}} câu cấp cứu; câu trả lời trong phạm vi chứa đáp án ở {{v:p.ans.ref}} số câu (Mục 6.3). Điểm yếu: điểm cộng từ KG chưa cải thiện thứ hạng, và chế độ trích nguyên văn trả lời bằng tiếng Anh.
:::

## 4.3. Đường nối từ cơ sở tri thức tới RAG

Cơ sở tri thức và RAG gặp nhau trong Neo4j: khái niệm và đoạn tài liệu là các nút của **cùng một đồ thị**, nên từ một câu hỏi có thể đi tới cả sự kiện lẫn bằng chứng. Tệp `neo4j_db/cypher_exam/Q28_Q47_kb_to_rag.cypher` viết đường đi này thành bốn bước.

Bảng 4.7. Bốn bước từ câu hỏi tới ngữ cảnh, với câu "Which test is used to diagnose gestational diabetes?".
| Bước | Cypher (rút gọn) | Kết quả |
|---|---|---|
| 1. Câu hỏi → khái niệm | `CALL db.index.fulltext.queryNodes('concept_names', $question)` | `disease:gestational`, `test:a1c`, `test:ogtt` |
| 2. Khái niệm → sự kiện | `MATCH (d:Concept {id: $id})-[r]->(x:Concept) RETURN d.name, type(r), x.name, r.criterion` | gestational diabetes `DIAGNOSED_BY` Oral glucose tolerance test |
| 3. Khái niệm → đoạn văn | `MATCH (s:Source)-[:HAS_PASSAGE]->(p:Passage)-[:MENTIONS]->(:Concept {id: $id})` xếp theo cosin với câu hỏi | 3 đoạn của NIDDK kèm URL |
| 4. Gộp | `collect(...)` hai danh sách | sự kiện và bằng chứng cho mô hình ngôn ngữ |

Hai nguồn bổ sung cho nhau: sự kiện ngắn, chính xác, có tiêu chí trên cạnh; đoạn văn có lời giải thích để trích dẫn. Bản đang chạy của Project 01 dùng bước 1 và 3 cùng việc mở rộng láng giềng (mục 4.1); việc đưa **sự kiện** vào lời dặn của mô hình ngôn ngữ được đo ở mục 5.9.3 của tiểu luận: với Qwen 1,5 tỉ tham số, cách này không giúp mà còn làm câu trả lời kém đi, nên project giữ cách hiện tại là hiển thị sự kiện từ KG riêng, bên cạnh đoạn trích có nguồn.

