# Trả lời các câu hỏi của thầy về Project 01

File này trả lời 8 câu thầy hay hỏi. Mỗi câu có 4 phần:

1. **Nói ngay được** (khoảng 30 giây): câu trả lời ngắn, đọc lên là được.
2. **Giải thích dễ hiểu**: để bạn hiểu thật, thầy hỏi tiếp vẫn trả lời được.
3. **Chỉ vào code**: bảng liên kết, **bấm là mở đúng file, đúng dòng** (Ctrl + nhấp nếu đang ở chế độ soạn thảo).
4. **Thầy có thể hỏi tiếp**: các câu hỏi nối tiếp thường gặp.

Phần nào là **ý kiến, cảm nhận** thì em ghi rõ là "gợi ý" để bạn chọn lời của mình. Phần nào là **sự thật về code** thì em đã đọc và chạy kiểm tra.

| Câu | Nội dung |
|---|---|
| [1](#câu-1-có-mấy-loại-agent-dùng-agent-gì-ở-đâu-trong-code-cảm-nhận) | Có mấy loại agent, dùng agent gì, ở đâu trong code, cảm nhận |
| [2](#câu-2-có-mấy-tập-dữ-liệu-gắn-vào-code-ở-đâu) | Có mấy tập dữ liệu, gắn vào code ở đâu, cách trình bày (đồ thị, Cypher, PDF, link) |
| [3](#câu-3-knowledge-graph-được-xây-dựng-như-thế-nào) | Knowledge graph xây dựng như thế nào |
| [4](#câu-4-điều-tâm-đắc-nhất-trong-dự-án-và-cách-demo) | Điều tâm đắc nhất và cách demo |
| [5](#câu-5-deep-learning-nằm-ở-đâu-trong-code) | Deep learning nằm ở đâu, hàm nào |
| [6](#câu-6-mô-hình-đã-train-là-gì-gọi-ở-đâu-các-agent-khác-nhau-ra-sao) | Mô hình đã train là gì, gọi ở đâu, các agent chia việc và khác nhau thế nào |
| [7](#câu-7-agent-nối-với-rag-và-cypher-như-thế-nào) | Agent nối với RAG và Cypher như thế nào |
| [8](#câu-8-từ-giao-diện-thông-tin-đi-xuống-agent-ở-đâu) | Từ giao diện, thông tin đi xuống agent ở đâu |

Muốn xem toàn bộ các bước của hệ thống theo thứ tự thời gian: [CAC_BUOC_HE_THONG.md](CAC_BUOC_HE_THONG.md). Muốn tra nhanh "hỏi gì mở file nào": [HUONG_DAN_TIM_CODE.md](HUONG_DAN_TIM_CODE.md).

---
## Câu 1. Có mấy loại agent, dùng agent gì, ở đâu trong code, cảm nhận
### Nói ngay được

> "Hệ của em có **7 agent**, mỗi agent một chuyên môn và một kỹ thuật khác nhau: bác sĩ trưởng điều phối, bác sĩ dữ liệu dùng học sâu, thủ thư tri thức dùng đồ thị tri thức kèm RAG, huấn luyện viên dùng học tăng cường, hộ lý an toàn dùng luật, bác sĩ phản biện kiểm tra chéo, và thư ký tự sinh báo cáo. Bác sĩ trưởng mời lần lượt từng agent rồi ghép kết luận. Tất cả nằm trong thư mục `project01/mas/`."

### Giải thích dễ hiểu

**Agent là gì (nói đơn giản):** một "nhân viên" phần mềm làm đúng một việc, nhận thông tin vào, trả kết quả ra. Hệ đa agent là nhiều nhân viên như vậy cùng làm một ca khám, có một người điều phối.

**Hình dung bằng một phòng khám thật:**

| Nhân viên | Việc của người đó | Khác nhau ở chỗ |
|---|---|---|
| Bác sĩ trưởng | Đón bệnh nhân, mời từng chuyên gia, tổng kết | Không chuyên môn riêng, chỉ điều phối |
| Bác sĩ dữ liệu | Nhìn hồ sơ rồi ước lượng nguy cơ bằng con số | Giỏi nhờ **học từ 253.680 hồ sơ** |
| Thủ thư tri thức | Tra sách y khoa, đọc nguyên văn đoạn liên quan | Giỏi nhờ **kho tài liệu có nguồn** |
| Hộ lý an toàn | Thấy dấu hiệu nguy hiểm là báo động ngay | Làm theo **luật cố định**, không học gì |
| Bác sĩ phản biện | Kiểm tra chéo xem bác sĩ dữ liệu có sai không | Dựa trên **số đo thật và luật** |
| Huấn luyện viên | Gợi ý ăn uống, vận động trong ngày | Giỏi nhờ **học bằng thử và sai** trên mô phỏng |
| Thư ký | Vẽ biểu đồ và lập bảng tóm tắt | Không phán đoán, chỉ trình bày |

**Có mấy loại agent: hai cách trả lời.**

*Cách 1, theo project (sự thật về code):* 7 agent, thuộc **5 kỹ thuật khác nhau**: học sâu, tri thức (KB + RAG), học tăng cường, luật, và điều phối (kèm kiểm tra chéo và báo cáo).

*Cách 2, theo lý thuyết chung (gợi ý để đối chiếu, không phải do code tự phân loại):* sách giáo khoa AI (Russell và Norvig) chia agent thành 5 loại. Có thể ghép tương đối như sau:

| Loại trong lý thuyết | Gần với agent nào của em | Vì sao gần |
|---|---|---|
| Phản xạ đơn giản (điều kiện → hành động) | Hộ lý an toàn | Chỉ là chuỗi "nếu đường huyết ≥ 250 thì báo động", không nhớ gì |
| Dựa trên tri thức | Thủ thư tri thức | Có "hiểu biết về thế giới" dưới dạng đồ thị khái niệm và tài liệu |
| Học (learning agent) | Bác sĩ dữ liệu, Huấn luyện viên | Cả hai được huấn luyện từ dữ liệu hoặc trải nghiệm |
| Dựa trên tiện ích (tối đa hóa phần thưởng) | Huấn luyện viên | Chọn hành động để đường huyết nằm trong 70–180 mg/dL (phần thưởng) |
| Điều phối nhiều agent | Bác sĩ trưởng | Mời và ghép kết quả của các agent khác |

Cách ghép trên mang tính giải thích. Nếu thầy hỏi "em chia theo sách nào", hãy nói đây là cách em đối chiếu, còn code không gắn nhãn loại.

**Hai điều cần nói thật để không bị bắt bẻ:**

- **Không agent nào là "agent LLM".** Mô hình ngôn ngữ Qwen chỉ xuất hiện ở tab "Hỏi bác sĩ" để viết lại câu trả lời, không nằm trong 7 agent hội chẩn.
- **Cách phối hợp là tuần tự theo kịch bản**: bác sĩ trưởng gọi từng agent theo thứ tự cố định. Các agent không tự thương lượng với nhau. Phần "tranh luận" của bác sĩ phản biện được dựng từ mẫu câu có sẵn dựa trên bằng chứng đã tính, không phải hai mô hình ngôn ngữ nói chuyện.

### Chỉ vào code

| Muốn chỉ | Mở |
|---|---|
| Danh sách 7 agent (tên, vai trò, màu) | [orchestrator.py, AGENTS](mas/orchestrator.py#L37) |
| Bác sĩ trưởng nạp các agent khi khởi động | [Clinic.__init__](mas/orchestrator.py#L55) |
| Luồng hội chẩn: mời từng agent theo thứ tự | [Clinic.consult](mas/orchestrator.py#L113) |
| Câu "mời" từng agent (nhìn là thấy thứ tự) | [mời bác sĩ dữ liệu](mas/orchestrator.py#L145), [mời thủ thư](mas/orchestrator.py#L150), [mời hộ lý](mas/orchestrator.py#L154), [mời phản biện](mas/orchestrator.py#L160), [mời huấn luyện viên](mas/orchestrator.py#L168), [mời thư ký](mas/orchestrator.py#L177) |
| Bác sĩ dữ liệu (học sâu) | [DLAgent](mas/dl_agent.py#L49) |
| Thủ thư tri thức (KB + RAG) | [KnowledgeBase](mas/kb.py#L147), hỏi đáp: [AskEngine](mas/ask.py#L446) |
| Hộ lý an toàn (luật R1–R10) | [rules.evaluate](mas/rules.py#L33) |
| Bác sĩ phản biện | [critic.review](mas/critic.py#L104), tranh luận: [_debate](mas/critic.py#L182) |
| Huấn luyện viên (học tăng cường) | [QCoach](mas/rl.py#L227), huấn luyện: [rl.train](mas/rl.py#L274) |
| Thư ký báo cáo | [build_report](mas/report.py#L120) |

### Cảm nhận về việc lập trình agent (gợi ý, bạn chọn lời của mình)

Theo ghi chú của bạn, thầy từng làm agent từ năm 1995 mà chưa rõ nên viết thế nào, nên một câu trả lời **tích cực và chân thành** sẽ hợp. Gợi ý:

> "Dạ, em thấy lập trình agent **khá hay ạ**. Hay ở chỗ mình không phải nhồi mọi thứ vào một chương trình khổng lồ, mà **chia việc cho từng agent chuyên một môn**, rồi ghép lại. Agent nào sai thì sửa riêng agent đó. Em thích nhất là các agent **kiềm chế nhau**: bác sĩ dữ liệu ước lượng bằng học sâu, nhưng hộ lý an toàn và bác sĩ phản biện kiểm tra lại bằng luật và số đo thật, nên kết quả đáng tin hơn một mô hình đứng một mình. Cái khó là phải quyết định **thứ tự và cách ghép kết quả**, vì mỗi agent trả lời một kiểu."

Ý trong lời trên đều có thật trong code (phản biện có thể nâng mức nguy cơ, xem câu 4), nên nếu thầy hỏi lại bạn chỉ được ngay.

### Thầy có thể hỏi tiếp

- *"Agent của em có tự quyết định không?"* → Không hoàn toàn. Điều phối theo kịch bản cố định; chỉ huấn luyện viên (học tăng cường) tự học cách chọn hành động.
- *"Sao không dùng LLM cho mọi agent?"* → LLM chậm (40–140 giây trên máy này) và có thể bịa; với y tế, em chọn luật và mô hình nhỏ cho phần quyết định, và chỉ dùng LLM ở chỗ viết lại câu trả lời có kiểm tra bám nguồn.

---
## Câu 2. Có mấy tập dữ liệu, gắn vào code ở đâu
### Nói ngay được

> "Em dùng **3 nguồn dữ liệu chính**: một **file CSV** khảo sát sức khỏe BRFSS 2015 (253.680 người) để huấn luyện mô hình học sâu; **28 trang web** của NIDDK, CDC, MedlinePlus; và **3 file PDF** của NIDDK. Hai nguồn sau được cắt thành 720 đoạn tài liệu để dựng đồ thị tri thức trên Neo4j và để RAG tra cứu."

### Giải thích dễ hiểu

| # | Tập dữ liệu | Loại | Quy mô | Dùng để làm gì |
|---|---|---|---|---|
| 1 | Khảo sát sức khỏe **BRFSS 2015** (CDC) | **File CSV** | 253.680 dòng, 21 chỉ số | Huấn luyện bác sĩ dữ liệu (học sâu) |
| 2 | Trang web NIDDK (20), CDC (7), MedlinePlus (1) | **Link web** | 28 trang → 492 đoạn | Kho tài liệu cho KB và RAG |
| 3 | 3 file PDF của NIDDK: "4 Steps to Manage Your Diabetes for Life", "What I need to know about Eating and Diabetes", "Guiding Principles for the Care of People with or at Risk for Diabetes" | **File PDF** | 155 trang → 228 đoạn (22 + 43 + 163) | Nguồn thứ ba của KB (khớp yêu cầu "3 link + PDF") |
| 4 | Bộ 40 câu hỏi có đáp án | File JSON | 40 câu | **Đo** chất lượng RAG (không dùng để dựng hệ) |

Ngoài ra có **dữ liệu mô phỏng** (không phải số liệu thật): bệnh nhân ảo cho học tăng cường, 5 hồ sơ mẫu trên giao diện, chuỗi 28 ngày ở tab Hàng đợi. Nên nói rõ là mô phỏng.

Thư mục `data/diabetes/` có 3 file CSV BRFSS, nhưng project 01 **chỉ dùng một**: `diabetes_012_...` (nhãn 3 mức: không, tiền tiểu đường, tiểu đường).

### Chỉ vào code: gắn dữ liệu ở đâu

| Dữ liệu | Chỗ gắn trong code | Giải thích |
|---|---|---|
| CSV BRFSS | [train_dl.py, đường dẫn CSV](train/train_dl.py#L47), đọc file: [pd.read_csv](train/train_dl.py#L86) | Đọc CSV, tách 21 cột chỉ số, huấn luyện, lưu trọng số |
| Danh sách 21 chỉ số | [train_dl.py](train/train_dl.py#L49), [data.py](mas/data.py#L25) | Thứ tự phải giống hệt giữa lúc train và lúc chạy |
| Nguồn tải CSV (link gốc) | [Kaggle](train/train_dl.py#L14), [UCI](train/train_dl.py#L15), [CDC](train/train_dl.py#L16) (ghi trong docstring) | Ba địa chỉ công khai của bộ dữ liệu |
| 28 link web | [PAGES](../scripts/chapter04/build_diabetes_corpus.py#L29) (NIDDK: [dòng 20](../scripts/chapter04/build_diabetes_corpus.py#L20), CDC: [dòng 21](../scripts/chapter04/build_diabetes_corpus.py#L21), MedlinePlus: [dòng MedlinePlus](../scripts/chapter04/build_diabetes_corpus.py#L57)) | Danh sách địa chỉ viết cứng trong code |
| File PDF | danh sách 3 file (đường dẫn và link gốc của từng file): [SOURCES](train/build_pdf_corpus.py#L39); file thật: [niddk_4_steps_manage_diabetes.pdf](../data/project01/niddk_4_steps_manage_diabetes.pdf), [niddk_eating_and_diabetes.pdf](../data/project01/niddk_eating_and_diabetes.pdf), [ndep_guiding_principles.pdf](../data/project01/ndep_guiding_principles.pdf) | Tự tải nếu thiếu (hàm [ensure_pdf](train/build_pdf_corpus.py#L67)) |
| Đoạn từ web và PDF vào hệ | [load_rows](mas/kb.py#L85), [load_passages](mas/kb.py#L94) | Đọc hai file jsonl thành kho 720 đoạn |
| Bộ 40 câu hỏi đo RAG | [eval_rag.py](train/eval_rag.py#L1) | Đọc [diabetes_qa_demo.json](../data/chapter04/diabetes_qa_demo.json) |

### Cách "show" khi thầy yêu cầu (theo đúng thứ tự thầy gợi ý)

**① Show KB, cái đồ thị nút**

- Trên giao diện: chạy `python project01/server.py --open`, mở tab **Bản đồ tri thức** (phím 3), xoay đồ thị 3D, bấm vào một nút (ví dụ "Xét nghiệm A1C") để đọc mô tả.
- Code phía sau: trình duyệt gọi `/api/kg` ở [app.js](static/app.js#L525) → [server.py](server.py#L217) → [KnowledgeBase.graph](mas/kb.py#L198).
- Trên Neo4j (Browser hoặc Query của Aura), dán lệnh sau để thấy đúng 41 nút và 54 mũi tên:

```cypher
MATCH (a:KBNode)-[r]->(b:KBNode) RETURN a, r, b
```

**② Show file Cypher**

- Mở thư mục [db_diabet_cypher/](../db_diabet_cypher/): [01_kb_concepts.cypher](../db_diabet_cypher/01_kb_concepts.cypher) (khái niệm và quan hệ), [02_sources_passages.cypher](../db_diabet_cypher/02_sources_passages.cypher) (nguồn và đoạn), [03_evidence_links.cypher](../db_diabet_cypher/03_evidence_links.cypher) (bằng chứng). Hướng dẫn nạp: [README.md](../db_diabet_cypher/README.md).
- Nói: "Các file này do `build_kg.py` sinh ra, không sửa tay; sửa danh sách khái niệm rồi chạy lại là có file mới."

**③ "Để xây file Cypher này, các nguồn ở đâu?"**

- Khái niệm và quan hệ: viết tay trong [N](train/build_kg.py#L51) và [E](train/build_kg.py#L95).
- Đoạn tài liệu: từ 28 trang web và 3 PDF, nạp ở [main()](train/build_kg.py#L116).
- Danh sách nguồn ghi ngay đầu file: [build_kg.py, phần Nguồn](train/build_kg.py#L7-L11).

**④ Show file PDF và link web trong code**

- PDF: mở thư mục [data/project01](../data/project01/) có 3 file PDF gốc, rồi chỉ [SOURCES](train/build_pdf_corpus.py#L39) (đường dẫn và link gốc của từng file) và kết quả [diabetes_pdf_passages.jsonl](artifacts/diabetes_pdf_passages.jsonl) (mỗi dòng có số trang).
- Link web: chỉ [PAGES](../scripts/chapter04/build_diabetes_corpus.py#L29) (28 dòng địa chỉ), rồi [diabetes_corpus.jsonl](../data/chapter04/diabetes_corpus.jsonl).
- Trong Neo4j: `MATCH (s:KBSource) RETURN s.org, s.source_type, s.url` liệt kê đủ 31 nguồn (28 web + 3 PDF) kèm link.

### Thầy có thể hỏi tiếp

- *"Dữ liệu CSV có lên Neo4j không?"* → Không. CSV chỉ dùng để huấn luyện mô hình. Neo4j chỉ chứa KB tài liệu.
- *"Dữ liệu web lấy bằng AI hay code?"* → Bằng code (tải HTML, lọc rác, cắt đoạn), chữ là nguyên văn trang gốc. Chi tiết: [giai đoạn 1](CAC_BUOC_HE_THONG.md#giai-đoạn-1-thu-thập-kho-tài-liệu-offline-một-lần).

---
## Câu 3. Knowledge Graph được xây dựng như thế nào
### Nói ngay được

> "Knowledge graph của em có **hai tầng**. Tầng khái niệm gồm 41 khái niệm y khoa và 54 quan hệ do nhóm em **tự biên soạn** dựa trên tài liệu NIDDK. Tầng tài liệu gồm 720 đoạn văn thật từ 28 trang web và 3 PDF. Hai tầng nối nhau bằng quan hệ MENTIONS: với mỗi khái niệm, em dùng **BM25 tìm 3 đoạn khớp nhất** làm bằng chứng. Script `build_kg.py` sinh ra 3 file Cypher lưu trong `db_diabet_cypher/`, rồi nạp lên Neo4j."

### Giải thích dễ hiểu: 7 bước

Ví von: **mục lục** (khái niệm) + **nội dung** (đoạn tài liệu) + **số trang** (bằng chứng ghi vào mục lục).

| Bước | Làm gì | Ai làm | Code |
|---|---|---|---|
| 1 | Viết 41 khái niệm (mã, tên Việt/Anh, loại, mô tả, từ khóa) | Viết tay | [N](train/build_kg.py#L51) |
| 2 | Viết 54 mũi tên giữa các khái niệm (10 loại quan hệ) | Viết tay | [E](train/build_kg.py#L95) |
| 3 | Kiểm tra mọi mũi tên trỏ tới nút có thật | Code | [assert](train/build_kg.py#L125) |
| 4 | Nạp kho 720 đoạn, lập chỉ mục BM25 | Code | [main()](train/build_kg.py#L116-L117) |
| 5 | Mỗi khái niệm: BM25 lấy từ khóa tiếng Anh, chọn 3 đoạn khớp nhất (**gắn bằng chứng**) | Code | [vòng for](train/build_kg.py#L119-L122) |
| 6 | Ghi bản dự phòng `kg.json` | Code | [ghi kg.json](train/build_kg.py#L128) |
| 7 | Ghi 3 file Cypher | Code | [write_cypher](train/build_kg.py#L145) |
| 8 | Đưa lên Neo4j | Code | [run_cypher_file](../scripts/push_to_neo4j.py#L68), [main](../scripts/push_to_neo4j.py#L147) |

**Hình dung kết quả (ví dụ khái niệm A1C):**

```
(Tiểu đường) ─DIAGNOSED_BY─► (Xét nghiệm A1C) ─MENTIONS {rank:1}─► [đoạn a1c-test:0]   ◄─HAS_PASSAGE─ [trang NIDDK về A1C]
                                              ─MENTIONS {rank:2}─► [đoạn a1c-test:19]
                                              ─MENTIONS {rank:3}─► [đoạn a1c-test:20]
```

**Ba file Cypher**: [01](../db_diabet_cypher/01_kb_concepts.cypher) tạo 41 nút và 54 cạnh; [02](../db_diabet_cypher/02_sources_passages.cypher) tạo 31 nguồn và 720 đoạn; [03](../db_diabet_cypher/03_evidence_links.cypher) tạo 123 liên kết bằng chứng. Chạy theo thứ tự 01 → 02 → 03.

**Cần nói thật:**

- Khái niệm và quan hệ do **nhóm tự biên soạn**, không phải máy tự trích xuất từ văn bản. Chỉ phần gắn bằng chứng là tự động.
- BM25 chỉ khớp **đúng chữ**, không hiểu nghĩa (là top-3 theo từ khóa, không phải KNN vector).
- Mô tả của khái niệm (ví dụ ngưỡng A1C 6,5%) theo chuẩn ADA, ghi là "tri thức bổ sung" vì bảng ngưỡng trên trang NIDDK bị mất khi thu thập.

Giải thích từng bước kèm ví dụ số thật: [giai đoạn 2](CAC_BUOC_HE_THONG.md#giai-đoạn-2-dựng-kb-offline-một-lần).

### Thầy có thể hỏi tiếp

- *"Sao không dùng LLM trích xuất tự động?"* → Cần người kiểm duyệt vì dễ ra quan hệ sai; với KB y tế nhỏ, em chọn viết tay để đúng và kiểm tra được từng cạnh. Hướng phát triển là trích tự động rồi người duyệt.
- *"KG có tốt hơn không dùng KG không?"* → Trên 40 câu đo, Graph-RAG **không hơn** BM25 thuần (hit@1 0,30 so với 0,325; hit@3 đều 0,50). Giá trị của KB là có cấu trúc, truy vết được nguồn. Số liệu: [rag_metrics.json](artifacts/rag_metrics.json).

---
## Câu 4. Điều tâm đắc nhất trong dự án và cách demo
### Nói ngay được (gợi ý, bạn chọn điều bạn thật sự tâm đắc)

"Tâm đắc" là cảm nhận cá nhân nên em chỉ gợi ý bốn điều **có thật trong project**. Bạn chọn một hoặc hai điều mà bạn thấy thật lòng nhất.

| Lựa chọn | Câu nói gợi ý | Bằng chứng trong code |
|---|---|---|
| **A. Các agent kiềm chế nhau** | "Em tâm đắc nhất là bác sĩ phản biện. Mô hình học sâu của em không dùng đường huyết nên có thể bỏ sót. Khi số đo thật mâu thuẫn, phản biện tranh luận và **nâng mức nguy cơ**." | [critic.review](mas/critic.py#L104) |
| **B. Không bịa** | "Câu trả lời luôn có nguồn. Nếu mô hình ngôn ngữ trả lời không bám tài liệu thì hệ **loại bỏ và trích nguyên văn**; câu hỏi cấp cứu hay chẩn đoán cá nhân thì từ chối." | [answer_problem](mas/ask.py#L357), [EMERGENCY_RX](mas/ask.py#L139) |
| **C. Chạy được cả khi mất mạng** | "KB nằm trên Neo4j nhưng có bản dự phòng; rớt mạng giữa chừng demo vẫn chạy, kết quả y hệt." | [_fallback](mas/kb.py#L183), [connect](mas/neo4j_kb.py#L153) |
| **D. Đo thật và nói thật** | "Em đo Graph-RAG so với BM25 thuần và thấy **không hơn**, em ghi đúng vào báo cáo." | [eval_rag.py](train/eval_rag.py#L20) |

### Kịch bản demo gợi ý (khoảng 5 phút)

Chuẩn bị: `python project01/server.py --open`. Muốn chắc chắn đang dùng Neo4j, đặt `KB_BACKEND=neo4j` trước khi chạy (PowerShell: `$env:KB_BACKEND = "neo4j"`). Không có mạng thì dùng `$env:KB_BACKEND = "file"`.

| Phút | Làm gì | Nói gì | Kiểm chứng |
|---|---|---|---|
| 0–1 | Tab **Khám bệnh**, chọn hồ sơ mẫu **Cô Hoa, 41 tuổi**, bấm "Vào khám" | "Bác sĩ trưởng mời lần lượt từng chuyên gia." | Cô Hoa là ca duy nhất trong 5 hồ sơ mẫu có tranh luận |
| 1–2 | Chỉ phần **phản biện** | "Mô hình học sâu đánh giá thấp, nhưng hộ lý báo luật R3 (đường huyết đói ≥ 126). Phản biện tranh luận 2 vòng và nâng mức lên **cao**." | Em đã chạy thử: mô hình *thấp* → cơ sở *trung bình* → cuối *cao*, phản biện *escalated*, 2 vòng |
| 2–3 | Tab **Bản đồ tri thức** | "Đây là đồ thị 41 khái niệm trên Neo4j." Bấm vào "Xét nghiệm A1C" | `MATCH (a:KBNode)-[r]->(b:KBNode) RETURN a, r, b` ra 41 nút, 54 cạnh |
| 3–4 | Tab **Hỏi bác sĩ**: hỏi *"What should my blood glucose be before meals?"* | "Câu trả lời trích nguyên văn, kèm link nguồn; đoạn đứng đầu lấy từ **file PDF 'Eating and Diabetes'**, một trong hai PDF mới thêm." | Em đã kiểm tra: cả tìm bằng BM25 (cách `demo_kb_neo4j.py` dùng) lẫn tìm kết hợp (có vector, như giao diện) đều cho đoạn `niddk-eating-pdf:2` đứng hạng 1. Câu *"What are the screening criteria for prediabetes?"* thì cả 3 đoạn đầu đều từ PDF 'Guiding Principles' |
| 4–5 | Terminal: `python project01/train/demo_kb_neo4j.py` | "Em chạy script demo: số nút trên Neo4j, câu Cypher thật đã chạy, đoạn trích web và PDF." | Thêm `--file` để chạy không cần mạng |

Lời mở sẵn cho phần demo script: [docstring demo_kb_neo4j.py](train/demo_kb_neo4j.py#L12-L16) (đã viết sẵn câu nói theo từng khối in ra).

### Thầy có thể hỏi tiếp

- *"Điểm yếu lớn nhất của hệ?"* → Mô hình học sâu bỏ sót lớp "tiền tiểu đường" (recall 17,5%) và không dùng đường huyết, nên em thêm luật và phản biện để bù. Danh sách đầy đủ: [phụ lục C](CAC_BUOC_HE_THONG.md#phụ-lục-c-điểm-cần-nói-thật-khi-bị-hỏi).

---
## Câu 5. Deep learning nằm ở đâu trong code
### Nói ngay được

> "Phần deep learning là agent **Bác sĩ dữ liệu**: một mạng nơ-ron MLP có **3 lớp ẩn** (21 → 128 → 64 → 32 → 3), huấn luyện bằng PyTorch ở file `train_dl.py` trên 253.680 hồ sơ BRFSS. Khi chạy demo, em suy luận bằng numpy ở `dl_agent.py` nên không cần cài PyTorch."

### Giải thích dễ hiểu

**"Deep" nghĩa là nhiều lớp ẩn.** Mạng của em có 3 lớp ẩn (128, 64, 32 nơ-ron). Đầu vào 21 con số (huyết áp cao, BMI, hút thuốc, tuổi...), đầu ra 3 xác suất: không tiểu đường, tiền tiểu đường, tiểu đường.

**Hai giai đoạn tách biệt:**

```
HUẤN LUYỆN (một lần, cần PyTorch)            CHẠY DEMO (mỗi lần khám, chỉ cần numpy)
train_dl.py  ──ghi──►  dl_model.npz  ──đọc──►  DLAgent  ──predict──►  xác suất 3 lớp
(đọc CSV, học trọng số)  (trọng số)           (nhân ma trận + ReLU + softmax)
```

Vì sao tách: huấn luyện cần thư viện nặng, còn suy luận chỉ là vài phép nhân ma trận nên viết bằng numpy cho nhẹ, máy nào cũng chạy.

**Mô hình còn giải thích được:**
- **Yếu tố đẩy nguy cơ (drivers):** lần lượt thay từng chỉ số bằng giá trị trung bình dân số, xem nguy cơ giảm bao nhiêu → chỉ số nào đang kéo nguy cơ lên.
- **What-if:** đặt một thói quen về mức lành mạnh (ví dụ bỏ thuốc lá) rồi tính nguy cơ giảm bao nhiêu.

**Kết quả thật (50.736 dòng kiểm tra):** accuracy 0,752; macro-F1 0,461; AUC 0,782. **Hạn chế:** lớp "tiền tiểu đường" chỉ ~1,8% dữ liệu nên recall chỉ 17,5%; mô hình không dùng đường huyết nên chỉ ước lượng nguy cơ, **không chẩn đoán**.

### Ví dụ có số thật: hồ sơ mẫu "Anh Minh"

**Một câu để nhớ:** bác sĩ dữ liệu là **một cái máy nhận 21 con số về một người và trả ra 3 con số xác suất**. Nó làm được vậy vì đã "xem" 253.680 người thật và rút ra quy luật *"người có những đặc điểm thế này thì tỉ lệ bị bệnh là bao nhiêu"*. Nó **không hiểu y khoa**, chỉ thuộc quy luật thống kê từ dữ liệu khảo sát.

```
Hồ sơ Anh Minh ──► 21 con số ──► [MẠNG NƠ-RON] ──► 3 xác suất ──► chỉ số nguy cơ ──► mức thấp / trung bình / cao
```

| Bước | Với Anh Minh (số em chạy thật) |
|---|---|
| Hồ sơ nhập | 52 tuổi, nam, 170 cm, 88 kg, huyết áp cao, mỡ máu cao, hút thuốc, ít vận động |
| Đổi thành 21 con số ([to_vector](mas/data.py#L130)) | ví dụ: BMI = 30,4; huyết áp cao = 1; hút thuốc = 1; vận động = 0; nhóm tuổi = 7 ... |
| Mô hình trả về ([DLAgent.predict](mas/dl_agent.py#L78)) | không bệnh **22,5%**, tiền tiểu đường **24,1%**, tiểu đường **53,4%** |
| Chỉ số nguy cơ | 53,4% + một nửa của 24,1% = **0,654**. Số này dùng để chia mức thấp, trung bình, cao |
| Yếu tố đẩy nguy cơ lên (thử "xóa" từng đặc điểm, thay bằng mức của người trung bình, xem nguy cơ giảm bao nhiêu) | tự đánh giá sức khỏe kém (khoảng 18 điểm phần trăm), mỡ máu cao (12), huyết áp cao (5), BMI (3,5) |
| What-if | đưa BMI về 24,5 thì chỉ số nguy cơ giảm khoảng 15,5 điểm phần trăm |

"Deep" (sâu) nghĩa là mạng có nhiều lớp ẩn nối nhau; mỗi lớp rút ra một kiểu quy luật từ lớp trước. Bạn không cần nhớ chi tiết toán, chỉ cần nhớ "vào 21 số, ra 3 xác suất, học từ 253.680 người thật".

### Chỉ vào code

| Muốn chỉ | Mở | Nó làm gì |
|---|---|---|
| Kiến trúc mạng | [build_model](train/train_dl.py#L55) | `Sequential`: Linear 21→128, ReLU, Dropout, Linear 128→64, ReLU, Dropout, Linear 64→32, ReLU, Linear 32→3 |
| Quy trình huấn luyện | [main](train/train_dl.py#L82) | Chia 80/20, chuẩn hóa, baseline Logistic Regression, huấn luyện MLP |
| Vòng lặp học | [for epoch](train/train_dl.py#L124) | 14 epoch, batch 1024, Adam; `loss.backward()` lan truyền ngược, `opt.step()` cập nhật |
| Suy luận bằng numpy (bản huấn luyện) | [numpy_forward](train/train_dl.py#L67) | Kiểm tra bản numpy khớp PyTorch |
| Nạp mô hình khi chạy | [DLAgent.__init__](mas/dl_agent.py#L52) | Đọc trọng số từ [dl_model.npz](artifacts/dl_model.npz) |
| Lan truyền xuôi | [DLAgent._forward](mas/dl_agent.py#L62) | Chuẩn hóa → nhân ma trận từng lớp → ReLU → softmax |
| Dự đoán một hồ sơ | [DLAgent.predict](mas/dl_agent.py#L78) | Trả xác suất, nhãn, chỉ số nguy cơ, yếu tố tác động, what-if |
| Yếu tố tác động | [drivers](mas/dl_agent.py#L86) | Thay từng chỉ số bằng trung bình dân số, đo nguy cơ giảm |
| What-if | [what_if](mas/dl_agent.py#L98) | Đặt chỉ số về mức lành mạnh |
| Chỗ hệ thống gọi mô hình | [Clinic.patient](mas/orchestrator.py#L73) | Trong mỗi lượt khám |
| Hồ sơ → 21 con số | [normalize](mas/data.py#L97), [to_vector](mas/data.py#L130) | Làm sạch hồ sơ rồi đổi thành vector đầu vào |

### Thầy có thể hỏi tiếp

- *"Sao chọn MLP mà không phải mô hình khác?"* → Dữ liệu dạng bảng 21 cột; MLP đơn giản, nhẹ, và em so với Logistic Regression làm mốc để chứng minh nó có giá trị (`train_dl.py` bước 3).
- *"Chống overfitting thế nào?"* → Dropout 0,15 và 0,1, weight decay nhẹ, dừng sớm theo AUC trên tập validation riêng, và tập test không được "nhìn trộm".
- *"Accuracy 75% có tốt không?"* → Luôn đoán "không bệnh" cũng đúng khoảng 84%, nên em báo thêm recall từng lớp và độ tin cậy ở tab Độ tin cậy.

---
## Câu 6. Mô hình đã train là gì, gọi ở đâu, các agent khác nhau ra sao
### Nói ngay được

> "Em **tự huấn luyện hai mô hình**: mạng nơ-ron MLP (học sâu, cho bác sĩ dữ liệu) và Q-learning dạng bảng (học tăng cường, cho huấn luyện viên). Em còn **dùng hai mô hình có sẵn, không tự huấn luyện**: MiniLM để so nghĩa câu hỏi với tài liệu, và Qwen2.5 để viết lại câu trả lời. Hai agent còn lại là luật và điều phối nên không có mô hình."

### Giải thích dễ hiểu

**Bốn mô hình AI trong project, phân biệt "tự train" và "dùng sẵn":**

| Mô hình | Tự huấn luyện? | Dùng cho | Học từ gì |
|---|---|---|---|
| **MLP** (mạng nơ-ron 3 lớp ẩn) | **Có** | Bác sĩ dữ liệu | 253.680 hồ sơ BRFSS |
| **Q-learning** (bảng Q) | **Có** | Huấn luyện viên | 60.000 ngày mô phỏng, thử và sai |
| **MiniLM** (`all-MiniLM-L6-v2`) | Không (dùng sẵn) | Tìm đoạn theo nghĩa ở "Hỏi bác sĩ" | Đã huấn luyện sẵn bởi tác giả mô hình |
| **Qwen2.5-1.5B-Instruct** (int8) | Không (dùng sẵn) | Viết lại câu trả lời ở "Hỏi bác sĩ" | Đã huấn luyện sẵn |

**Học tăng cường nói đơn giản:** huấn luyện viên là một "chú tập sự" thử rất nhiều ngày mô phỏng; mỗi giờ chọn một hành động (ăn nhẹ, đi bộ, tập, nghỉ). Đường huyết nằm trong 70–180 mg/dL thì được thưởng, tụt hoặc vọt thì bị phạt. Học xong, nó ghi **bảng Q** (trạng thái nào thì hành động nào tốt) và dùng bảng đó để gợi ý.

**Các agent chia việc thế nào (theo thứ tự trong một ca khám):**

| Thứ tự | Agent | Nhận vào | Trả ra | Học từ dữ liệu? |
|---|---|---|---|---|
| 1 | Bác sĩ dữ liệu | Hồ sơ → 21 chỉ số | Xác suất 3 lớp, yếu tố tác động | Có (MLP) |
| 2 | Thủ thư tri thức | Các khái niệm liên quan hồ sơ | 3 đoạn tài liệu có nguồn, các quan hệ | Không (tra kho) |
| 3 | Hộ lý an toàn | Hồ sơ, đường huyết, xác suất | Cờ cảnh báo R1–R10 | Không (luật) |
| 4 | Bác sĩ phản biện | Kết quả của 1 và 3 | Nâng hoặc giữ mức nguy cơ, kèm tranh luận | Không (4 phép kiểm tra) |
| 5 | Huấn luyện viên | Bệnh nhân ảo dựng từ chỉ số nguy cơ | Kế hoạch một ngày, so sánh 3 kiểu | Có (Q-learning) |
| 6 | Thư ký báo cáo | Kết quả của tất cả | 3 hình, 7 bảng | Không |
| 7 | Bác sĩ trưởng | Kết quả của tất cả | Kết luận cuối | Không |

**Các agent khác nhau ở đâu:**

- **Nguồn hiểu biết khác nhau:** dữ liệu khảo sát (bác sĩ dữ liệu), tài liệu y khoa (thủ thư), ngưỡng chuẩn ADA (hộ lý), số đo trực tiếp (phản biện), mô phỏng (huấn luyện viên).
- **Mức độ chắc chắn khác nhau:** luật chắc chắn nhưng cứng; mô hình học linh hoạt nhưng có thể sai; vì vậy luật luôn được **ưu tiên hơn** mô hình khi mâu thuẫn.
- **Cầu nối giữa agent:** chỉ số nguy cơ của bác sĩ dữ liệu quyết định "độ nhạy insulin" của bệnh nhân ảo mà huấn luyện viên dùng. Đây là chỗ học sâu nối với học tăng cường.

### Hai mô hình dùng sẵn (MiniLM và Qwen) có tác dụng gì

Cả hai đều do người khác huấn luyện xong, mình chỉ **dùng**. Cả hai chỉ xuất hiện ở tab "Hỏi bác sĩ".

**MiniLM: tìm đoạn theo nghĩa, không chỉ theo chữ.**
- Nó biến mỗi câu thành một dãy 384 con số (gọi là vector) sao cho **hai câu cùng ý thì dãy số gần nhau**, dù dùng chữ khác nhau ([Encoder](../src/chapter04/retrieval.py#L64)).
- Vector của 720 đoạn tính sẵn một lần, lưu ở file `ask_embeddings.npy`. Mỗi câu hỏi chỉ mã hóa một câu rồi so với 720 vector ([nhánh vector trong Retriever.search](mas/ask.py#L265-L271)).
- Nó bù cho điểm yếu của BM25 (BM25 chỉ khớp đúng chữ, không biết `thirst` và `thirsty` là một). Nó còn làm ngưỡng chặn câu ngoài chủ đề: độ giống thấp hơn 0,30 thì coi là không liên quan ([DENSE_MIN](mas/ask.py#L192)).

**Qwen2.5-1.5B: viết câu trả lời từ các đoạn tìm được.**
- Nó là mô hình ngôn ngữ nhỏ biết đọc và viết. Nó đọc 3 đoạn tìm được, viết 2–3 câu dễ hiểu, rồi dịch sang tiếng Việt nếu cần ([generate_full](../src/chapter04/rag.py#L167)).
- Nó bị dặn rõ: *"chỉ dùng các đoạn được đưa, không dùng kiến thức ngoài, không bịa số"* ([lời dặn cho Qwen](../src/chapter04/rag.py#L157)). Sau đó [answer_problem](mas/ask.py#L357) kiểm tra; không bám nguồn thì bỏ và trích nguyên văn.

**Vì sao không tự train:** mỗi mô hình cần hàng trăm triệu mẫu để học ngôn ngữ, mà mình chỉ có 720 đoạn. Dùng mô hình học sẵn rồi ràng buộc bằng tài liệu và có kiểm tra là cách làm thông thường của RAG. Khi trình bày, nói rõ hai mô hình này **dùng sẵn**; mô hình **tự huấn luyện** chỉ có MLP và Q-learning.

### Q-learning làm sao biết làm gì thì đường huyết đổi thế nào

**Nó không biết trước. Nó học bằng cách thử, trong một "thế giới giả" do nhóm tự viết.** Thế giới giả đó là hàm [rl.step](mas/rl.py#L135-L170): mỗi giờ nó tính đường huyết mới theo công thức

```
đường huyết mới = đường huyết cũ + (tinh bột hấp thu làm tăng) − (vận động làm giảm)
                  − (cơ thể tự kéo về mức nền) − (thuốc làm giảm) + nhiễu ngẫu nhiên
```

Huấn luyện viên **không thấy công thức**. Mỗi lần thử một hành động nó chỉ nhận lại hai thứ: đường huyết mới và điểm thưởng ([zone_reward](mas/rl.py#L92): trong 70–140 được +1, vọt trên 250 bị −2,5, tụt dưới 55 bị −3). Sau 60.000 ngày thử, nó ghi vào bảng Q "ở tình huống này, làm gì thì tổng điểm về lâu dài cao nhất" ([công thức cập nhật bảng Q](mas/rl.py#L291-L293)).

**"Luật" của thế giới giả mà nó phải học** (em chạy thật hàm `step` với bệnh nhân nhạy insulin vừa, đường huyết 110 lúc 8 giờ sáng):

| Hành động | Đường huyết đổi | Đường huyết mới | Điểm thưởng |
|---|---|---|---|
| Nghỉ ngơi | +3,1 | 113 | 1,00 |
| Bữa nhẹ | +17,7 | 128 | 1,00 |
| Bữa chính | +32,3 | 142 | 0,30 |
| Bữa nhiều tinh bột | +51,7 | 162 | 0,30 |
| Đi bộ nhanh | −7,5 | 103 | **1,25** |
| Tập thể dục | −18,1 | 92 | **1,25** |

Nó học ra: ăn nhiều tinh bột làm đường huyết vọt (điểm thưởng giảm), vận động làm hạ (điểm thưởng cao). Rồi bảng Q lúc chạy thật dùng điều đã học ([QCoach.advise](mas/rl.py#L254)).

**Hai điều phải nói thật:**
1. **Công thức do nhóm tự đặt** (các hệ số 1,35; 14; 0,16...), không lấy từ số liệu y khoa. Huấn luyện viên học đúng quy luật của mô phỏng, không phải của cơ thể thật.
2. **Bảng Q học chưa kỹ ở tình huống hiếm.** Em thử bệnh nhân kháng insulin nặng, đang dùng thuốc, đường huyết 210: trạng thái này có trong bảng nhưng gần như mọi giá trị đều 0,0 (chỉ "bữa nhẹ" có 0,14), tức lúc huấn luyện hầu như không gặp. Lời khuyên "bữa nhẹ" ở đó chỉ vì nó là giá trị khác 0 duy nhất, còn nhìn bảng số thì tập thể dục mới tốt hơn. Khi demo, dùng các hồ sơ mẫu có sẵn, đừng nhập ca quá cực đoan.

### Ví dụ nối học sâu với học tăng cường: Anh Minh

**Chú tập sự nhận bệnh nhân giả từ kết quả của bác sĩ dữ liệu.** Chỉ số nguy cơ càng cao thì bệnh nhân giả càng "kháng insulin" (cơ thể khó hạ đường huyết) ([patient_from_risk](mas/rl.py#L109), gọi ở [Clinic.patient](mas/orchestrator.py#L69)).

| Bước | Với Anh Minh (số em chạy thật) |
|---|---|
| Chỉ số nguy cơ từ bác sĩ dữ liệu | 0,654 |
| Bệnh nhân giả dựng ra | độ nhạy insulin = 0,3 (mức thấp nhất), đường huyết nền ≈ 137, có dùng thuốc |
| Kế hoạch chú gợi ý ([rl.plan_for](mas/rl.py#L347)) | 7h đi bộ nhanh, 8h tập thể dục, 9h bữa nhẹ, 10h tập thể dục, 11h đi bộ nhanh, 12h bữa nhẹ ... |
| So sánh 20 ngày mô phỏng ([rl.compare](mas/rl.py#L324)) | có huấn luyện viên RL: **100%** thời gian đường huyết trong ngưỡng; theo luật cố định: 86,7%; không có huấn luyện viên: 9,4% |

Phải nói thật: kế hoạch này tập luyện nhiều lần liên tiếp. Đó là cách chú tập sự **lấy điểm cao trong thế giới giả** (công thức giả cho vận động hạ đường huyết rất mạnh), không phải lời khuyên y khoa thực tế. Con số 100% chỉ đúng trong mô phỏng.

### Chỉ vào code

| Muốn chỉ | Mở |
|---|---|
| MLP: huấn luyện / chạy / gọi | [build_model](train/train_dl.py#L55) / [DLAgent.predict](mas/dl_agent.py#L78) / [gọi trong Clinic.patient](mas/orchestrator.py#L73) |
| Q-learning: môi trường mô phỏng | [rl.step](mas/rl.py#L135) (mỗi bước là 1 giờ) |
| Q-learning: danh sách 7 hành động | [ACTIONS](mas/rl.py#L52) |
| Q-learning: phần thưởng | [zone_reward](mas/rl.py#L92) |
| Q-learning: công thức cập nhật bảng Q | [rl.train](mas/rl.py#L293) (trong [train](mas/rl.py#L274); siêu tham số alpha 0,15, gamma 0,97) |
| Q-learning: nạp bảng Q khi chạy | [QCoach.load](mas/rl.py#L234), dùng trong [Clinic.__init__](mas/orchestrator.py#L55) |
| Q-learning: gọi trong hội chẩn | [rl.plan_for](mas/orchestrator.py#L134), [rl.compare](mas/orchestrator.py#L135) |
| Cầu nối học sâu → học tăng cường | [patient_from_risk](mas/rl.py#L109), gọi ở [Clinic.patient](mas/orchestrator.py#L69) |
| MiniLM: nạp và dùng | [Retriever._load_dense](mas/ask.py#L210), [Encoder](../src/chapter04/retrieval.py#L64) |
| Qwen: nạp và dùng | [QwenRunner](mas/ask.py#L292), [QwenRunner._gen](mas/ask.py#L306) |
| Luật R1–R10 | [rules.evaluate](mas/rules.py#L33) |
| Phản biện C1–C4 | [critic.review](mas/critic.py#L104) |

### Thầy có thể hỏi tiếp

- *"Tại sao huấn luyện viên dùng Q-learning bảng mà không dùng mạng nơ-ron?"* → Trạng thái đã rời rạc hóa còn 1.535 trạng thái nên bảng đủ dùng, đơn giản, nhìn bảng là biết nó chọn gì. Em viết tay thuật toán, không dùng thư viện.
- *"Học tăng cường có chạy trên bệnh nhân thật không?"* → Không. Bệnh nhân là **mô phỏng đồ chơi**; con số "99,9% trong ngưỡng" chỉ đúng trong mô phỏng đó.

---
## Câu 7. Agent nối với RAG và Cypher như thế nào
### Nói ngay được

> "Có hai đường. Agent **Thủ thư tri thức** dùng lớp `KnowledgeBase`: lúc khởi động nó kết nối Neo4j và kéo đồ thị về bộ nhớ bằng Cypher. Tab **Hỏi bác sĩ** (RAG) thì mỗi câu hỏi gọi thêm **một câu Cypher** hỏi Neo4j 'khái niệm khớp câu hỏi có bằng chứng ở đoạn nào', rồi cộng điểm cho các đoạn đó khi xếp hạng. Em có thể chỉ từng dòng code."

### Giải thích dễ hiểu

**Sơ đồ nối:**

```
Clinic.__init__ ──► KnowledgeBase() ──► connect() ──► Neo4jKB  (kết nối Neo4j, kiểm tra có dữ liệu)
                          │
                          ├─ load_graph():  2 câu Cypher kéo 41 nút + 54 cạnh về RAM   (khi khởi động)
                          │
   ┌──────────────────────┴─────────────────────────────────────────────┐
   │ Đường 1: Hỏi bác sĩ (RAG)          │ Đường 2: Khám bệnh (agent Thủ thư)│
   │ Retriever.search                   │ Clinic.consult                    │
   │   → match_nodes (trong RAM)        │   → kb_nodes (chọn khái niệm)     │
   │   → kb.evidence → Neo4jKB.evidence │   → kb.passages_for               │
   │        = 1 CÂU CYPHER MỖI LẦN HỎI  │        (đọc bản đã nạp trong RAM)  │
   └────────────────────────────────────┴───────────────────────────────────┘
```

**Điểm cần nói chính xác (dễ bị hỏi vặn):**

- **Câu Cypher chạy trực tiếp mỗi lần hỏi** nằm ở đường 1 (Hỏi bác sĩ) và ở API tra đồ thị (`kg_search`).
- Ở đường 2 (khám bệnh), agent Thủ thư dùng **bản đồ thị đã kéo từ Neo4j về RAM lúc khởi động**; nó không gọi Cypher ngay lúc khám. Nếu thầy hỏi "agent gọi Neo4j chỗ nào", câu trả lời đúng là: gọi ở lúc khởi động (`load_graph`) và ở mỗi câu hỏi RAG (`evidence`).

**Bốn câu Cypher của hệ thống** (nguồn: `neo4j_kb.py`):

```cypher
-- (1) Khi khởi động: lấy 41 nút kèm mã đoạn bằng chứng
MATCH (n:KBNode) OPTIONAL MATCH (n)-[m:MENTIONS]->(p:KBPassage) ...

-- (2) Khi khởi động: lấy 54 cạnh
MATCH (a:KBNode)-[r]->(b:KBNode) RETURN a.id AS source, b.id AS target, toLower(type(r)) AS rel

-- (3) Mỗi câu hỏi RAG: bằng chứng của các khái niệm khớp câu hỏi   <-- DÂY NỐI RAG VỚI KB
MATCH (n:KBNode)-[m:MENTIONS]->(p:KBPassage) WHERE n.id IN $ids RETURN n.id AS nid, p.id AS pid ORDER BY nid, m.rank

-- (4) Khi tra đồ thị (Graph-RAG đầy đủ): láng giềng 1 bước
MATCH (n:KBNode)--(m:KBNode) WHERE n.id IN $ids RETURN DISTINCT m.id AS id ORDER BY id
```

**Cộng điểm cho RAG** (chỗ KB thật sự giúp RAG): đoạn nào là bằng chứng của khái niệm khớp câu hỏi được **cộng 1,0 điểm** BM25 trước khi xếp hạng.

**Chứng minh bằng mắt:** chạy `python project01/train/demo_kb_neo4j.py`, mỗi câu hỏi in ra "số câu Cypher đã chạy" và câu Cypher gần nhất kèm thời gian (ms). Trên giao diện, câu trả lời có dòng "Đồ thị tri thức được truy vấn từ Neo4j bằng Cypher".

### Nói đơn giản: KB và RAG khác nhau thế nào

- **RAG** là *cách tra cứu*: tìm đoạn tài liệu liên quan trước, rồi mới trả lời dựa trên đoạn đó.
- **KB** là *kho kiến thức*, gồm hai thứ gắn với nhau: **đồ thị 41 khái niệm** (như mục lục) và **kho 720 đoạn tài liệu** (nội dung), nối bằng "bằng chứng".
- Ví von: RAG là người đi tìm sách trong thư viện 720 cuốn. KB là cuốn sổ tay ghi "nói về A1C thì xem sách số này, số kia". Người tìm sách vẫn tự lục kệ, nhưng thấy sách có tên trong sổ tay thì nhấc lên trước một chút.

### Sau khi khởi động xong, cái gì nằm ở đâu

| Chỗ | Có gì | Dùng để làm gì |
|---|---|---|
| **RAM, "mục lục"** | 41 khái niệm kèm từ khóa (kéo từ Neo4j về lúc khởi động) | Nhận ra câu hỏi nói về khái niệm nào |
| **RAM, "kho chữ"** | 720 đoạn văn, bảng đếm từ BM25, vector của 720 đoạn | Tìm đoạn và chấm điểm |
| **Neo4j, "sổ ghi số trang"** | Khái niệm nào được nhắc ở đoạn nào (liên kết MENTIONS) | **Được hỏi mỗi khi có câu hỏi** |

Câu "kéo Neo4j về RAM rồi nó kết nối thế nào": thứ kéo về RAM chỉ là **mục lục**. Bộ tìm kiếm được trao giữ đối tượng KB ([AskEngine giữ KB](mas/ask.py#L451)), nên khi có câu hỏi nó gọi hai hàm của KB: một hàm tra mục lục trong RAM, một hàm hỏi Neo4j.

### Một câu hỏi đi qua 5 bước (số em chạy thật): "Xét nghiệm A1C dùng để làm gì?"

**Bước 1. Dịch sang từ khóa tiếng Anh** (vì tài liệu bằng tiếng Anh): ra "A1C test what should do".

**Bước 2. Hỏi mục lục trong RAM: câu này nói về khái niệm nào?** ([ask.py, dòng gọi match_nodes](mas/ask.py#L232), hàm [KnowledgeBase.match_nodes](mas/kb.py#L202)). Code đếm từ trong câu hỏi trùng bao nhiêu từ khóa của từng khái niệm:

| Khái niệm | Từ trùng | Kết luận |
|---|---|---|
| Xét nghiệm A1C | a1c, nghiem, test, xet (4 từ) | Khớp nhất |
| OGTT (nghiệm pháp dung nạp glucose) | dung, nghiem, test (3 từ) | Khớp lỏng vì trùng chữ "nghiệm", "dùng" |
| Tầm soát định kỳ | nghiem, xet (2 từ) | Khớp lỏng vì trùng chữ "xét nghiệm" |

Lấy 3 khái niệm cao nhất. Hai cái sau hơi lạc đề vì cách khớp này chỉ so chữ.

**Bước 3. Hỏi Neo4j: các khái niệm này được ghi là nằm ở đoạn nào?** ([dòng gọi evidence (dòng 2 trong 3 dòng)](mas/ask.py#L258)). Neo4j không tìm gì mới, nó chỉ trả lại cuốn sổ đã ghi sẵn lúc dựng KB:

```
a1c       → a1c-test:0, a1c-test:19, a1c-test:20
ogtt      → tests-diagnosis:13, gestational-diabetes:10, prediabetes:10
screening → prediabetes:7, tests-diagnosis:4, tests-diagnosis:3
```
Tổng 9 đoạn "được ghi danh".

**Bước 4. Chấm điểm 720 đoạn.** Mỗi đoạn có điểm BM25 theo từ khóa. Rồi 9 đoạn ở bước 3 được **cộng thêm 1,0 điểm**; từ khóa của các khái niệm (average, blood, glucose, oral, tolerance...) được thêm vào truy vấn với trọng số 0,35 ([mở rộng từ khóa](mas/ask.py#L260-L261)); mô hình vector chấm riêng theo nghĩa rồi trộn hai bảng xếp hạng.

**Bước 5. Trả về** 3 đoạn tốt nhất kèm link nguồn, cùng danh sách khái niệm khớp để giao diện sáng các nút trên đồ thị 3D.

**KB không tự tìm đoạn.** RAG vẫn tự chấm điểm 720 đoạn như thường. KB chỉ làm hai việc: nhận ra câu hỏi nói về khái niệm nào, và chỉ cho RAG "các đoạn này có liên quan, hãy ưu tiên nhẹ".

### 3 dòng code dịch ra tiếng thường ([3 dòng trong ask.py](mas/ask.py#L257-L259))

```python
if self.kb and seeds:
    ev = {pid for pids in self.kb.evidence([n for n in seeds if n != "diabetes"]).values() for pid in pids}
    sc = [a + (1.0 if p["id"] in ev else 0.0) for a, p in zip(sc, self.passages)]
```

| Dòng | Nói đơn giản |
|---|---|
| 1 | "Nếu có KB và đã nhận ra khái niệm nào đó thì làm tiếp." (`seeds` là danh sách khái niệm khớp câu hỏi, ví dụ `['a1c', 'ogtt', 'screening']`) |
| 2 | "Hỏi KB các khái niệm đó có bằng chứng ở đoạn nào, rồi đổ hết mã đoạn vào một túi chung `ev`." Đây là **dòng duy nhất gọi xuống Neo4j**. Phần `n != "diabetes"` chỉ loại khái niệm quá chung chung |
| 3 | "Đoạn nào có tên trong túi `ev` thì cộng thêm 1 điểm." `sc` là danh sách điểm của cả 720 đoạn |

Ví dụ nhỏ: 3 đoạn A, B, C có điểm cũ `[10,2; 8,5; 12,0]`, túi `ev` chỉ có B. Sau dòng 3: `[10,2; 9,5; 12,0]`. Chỉ B được nhích lên 1 điểm.

### Điểm cộng nhỏ đến đâu (số đo thật)

| Câu hỏi | Điểm BM25 cao nhất | 1,0 điểm là bao nhiêu |
|---|---|---|
| "Xét nghiệm A1C dùng để làm gì?" | 25,5 | khoảng 3,9% |
| "What are the symptoms of type 1 diabetes?" | 13,8 | khoảng 7,2% |

Điểm cộng chỉ như "chút ưu tiên khi hai đoạn gần bằng nhau". Em xem thử (chỉ nhánh BM25, chưa tính nhánh vector, nên hệ thật có thể khác):
- **Câu A1C:** đoạn định nghĩa `a1c-test:0` (có trong danh sách bằng chứng) vẫn không vào được top 5.
- **Câu triệu chứng típ 1:** các đoạn bằng chứng của khái niệm `type1` leo lên top 3, còn đoạn `type-1-diabetes:10` (tiêu đề đúng là "What are the symptoms of type 1 diabetes?") từ hạng 5 bị đẩy ra khỏi top 5.

Nghĩa là KB có lúc giúp, có lúc làm xếp hạng tệ hơn, khớp với số đo đã có: Graph-RAG không hơn BM25 thuần (hit@1 0,30 so với 0,325). Khi trình bày, đừng nói KB "làm RAG chính xác hơn"; nói KB làm RAG **có cấu trúc và truy vết được nguồn**.

### Câu Cypher dịch ra tiếng thường

```cypher
MATCH (n:KBNode)-[m:MENTIONS]->(p:KBPassage)   -- tìm các cặp "khái niệm n được nhắc ở đoạn p"
WHERE n.id IN $ids                              -- chỉ lấy những khái niệm vừa khớp câu hỏi
RETURN n.id AS nid, p.id AS pid ORDER BY nid, m.rank   -- trả mã khái niệm và mã đoạn, hạng 1 trước
```
Code: [Neo4jKB.evidence](mas/neo4j_kb.py#L137-L146). Kết quả y hệt nếu đọc từ `kg.json` trong RAM; gọi Neo4j là để KB trên Neo4j là nguồn thật, đúng yêu cầu của thầy.

**RAG nối với KB không chỉ qua 3 dòng.** Có 4 điểm nối (bảng bên dưới, các hàng 8a–8e): nhận ra khái niệm, mở rộng từ khóa, cộng điểm bằng chứng, trả khái niệm cho giao diện. "3 dòng" trong chú thích code chỉ là điểm thứ 3, nơi code gọi Cypher. Thiếu hai điểm đầu thì điểm thứ 3 không chạy được. KB chỉ làm đổi **thứ hạng** đoạn tài liệu (cộng điểm), không quyết định đoạn nào được tìm ra; đo trên 40 câu thì không hơn BM25 thuần.

### Chỉ vào code (theo thứ tự đi từ khởi động đến một câu hỏi)

| Bước | Mở | Ý nghĩa |
|---|---|---|
| 1 | [Clinic.__init__](mas/orchestrator.py#L55) | Tạo `KnowledgeBase()` dùng chung cho cả hệ |
| 2 | [KnowledgeBase.__init__](mas/kb.py#L157-L176) | Kết nối Neo4j, kéo đồ thị về, dựng cấu trúc tra cứu trong RAM, có dự phòng `kg.json` |
| 3 | [connect](mas/neo4j_kb.py#L153) | Đọc `KB_BACKEND`, mở kết nối, kiểm tra có dữ liệu |
| 4 | [Neo4jKB.load_graph](mas/neo4j_kb.py#L120) | Câu Cypher (1) và (2) |
| 5 | [ask.routes](mas/ask.py#L553) | Khi khởi động: dựng bộ máy hỏi đáp ở luồng nền |
| 6 | [Retriever.search](mas/ask.py#L239) | Một câu hỏi vào bộ tìm kiếm |
| 7 | [KnowledgeBase.match_nodes](mas/kb.py#L202) | Nhận ra câu hỏi nói về khái niệm nào (trong RAM) |
| 8a | [AskEngine nhận KB](mas/ask.py#L450-L451), [Retriever giữ KB](mas/ask.py#L200) | "Dây điện": `clinic.kb` được đưa vào bộ tìm kiếm |
| 8b | [match_nodes được gọi trong build_query](mas/ask.py#L232) | **Điểm nối 1**: nhận ra câu hỏi nói về khái niệm nào |
| 8c | [mở rộng từ khóa](mas/ask.py#L233-L236), [cộng điểm 0,35](mas/ask.py#L260-L261) | **Điểm nối 2**: thêm từ khóa tiếng Anh của khái niệm vào truy vấn |
| 8d | [gọi evidence rồi cộng 1,0 điểm](mas/ask.py#L257-L259) | **Điểm nối 3, chỗ duy nhất gọi Cypher lên Neo4j** (chú thích trong code gọi là "3 dòng") |
| 8e | [trả khái niệm khớp cho giao diện](mas/ask.py#L546) | **Điểm nối 4**: giao diện sáng các nút trên đồ thị 3D |
| 9 | [KnowledgeBase.evidence](mas/kb.py#L189) | Neo4j thì chạy Cypher, không thì đọc `kg.json` |
| 10 | [Neo4jKB.evidence](mas/neo4j_kb.py#L137) | Câu Cypher (3) |
| 11 | [Neo4jKB.neighbors](mas/neo4j_kb.py#L130) | Câu Cypher (4), dùng trong [expand](mas/kb.py#L219) và [KnowledgeBase.search](mas/kb.py#L240) |
| 12 | [KnowledgeBase.passages_for](mas/kb.py#L268) | Agent Thủ thư lúc khám bệnh (đọc bản trong RAM), gọi ở [consult](mas/orchestrator.py#L128) |

### Thầy có thể hỏi tiếp

- *"Neo4j sập thì sao?"* → Tự chuyển sang `kg.json` ([`_fallback`](mas/kb.py#L183)), kết quả y hệt, chỉ khác là không có dòng Cypher.
- *"Sao không hỏi Neo4j cho mọi thứ?"* → Đồ thị chỉ 41 nút nên kéo về một lần rồi so khớp trong RAM nhanh hơn; Neo4j được hỏi cho phần bằng chứng mỗi câu hỏi.
- *"Chứng minh dữ liệu trong Neo4j khớp trong code?"* → Truy vấn đếm ra 41 nút, 54 cạnh với đúng số lượng từng loại quan hệ (RAISES_RISK 11, CAUSES 10, DIAGNOSED_BY 8...).

---
## Câu 8. Từ giao diện, thông tin đi xuống agent ở đâu
### Nói ngay được

> "Người dùng nhập hồ sơ ở form. Khi bấm 'Vào khám', hàm `buildProfile` trong `app.js` gom các ô thành một đối tượng JSON, hàm `api` gửi nó bằng POST tới `/api/consult`. Máy chủ `server.py` tra bảng route rồi gọi `Clinic.consult`, đây là bác sĩ trưởng; từ đó hồ sơ đi lần lượt xuống các agent. Với 'Hỏi bác sĩ' thì câu hỏi đi qua `/api/ask` tới `AskEngine.ask`."

### Giải thích dễ hiểu

**Hình dung bằng đường đi của một lá thư:** form là phong bì, `fetch` là bưu tá, `server.py` là phòng thường trực (đọc địa chỉ `/api/...` rồi chuyển đúng phòng), `Clinic.consult` là bác sĩ trưởng mở thư và phát cho từng chuyên gia.

```
 TRÌNH DUYỆT (project01/static)                         MÁY CHỦ (Python)
 ┌────────────────────────────────┐                     ┌─────────────────────────────────────────────┐
 │ form nhập hồ sơ                │                     │ server.py                                   │
 │   → S.values  (các ô đã nhập)  │                     │   Handler.do_POST: tra ROUTES_POST[path]    │
 │ bấm "Vào khám" → startConsult  │   POST /api/consult │      "/api/consult" → CLINIC.consult(...)   │
 │   → buildProfile() gom thành   │ ──────────────────► │                                             │
 │     {profile: {...}}           │      (JSON)         │ orchestrator.py: Clinic.consult             │
 │   → api('/api/consult', ...)   │                     │   patient(): normalize → to_vector          │
 │                                │   JSON kết quả      │     → dl.predict (bác sĩ dữ liệu)          │
 │ playConsult: phát từng lượt    │ ◄────────────────── │   rules.evaluate (hộ lý)                    │
 │ nói của từng agent             │  {events, summary,  │   critic.review (phản biện)                 │
 └────────────────────────────────┘   report}           │   kb.passages_for (thủ thư)                 │
                                                        │   rl.plan_for (huấn luyện viên)             │
                                                        │   build_report (thư ký)                     │
                                                        └─────────────────────────────────────────────┘
```

**Chiều đi (giao diện → agent), từng chặng:**

| Chặng | Chuyện gì xảy ra | Code |
|---|---|---|
| 1 | Các ô của form được dựng từ danh sách trường mà server gửi lên lúc mở trang (`/api/meta`) | [data.fields](mas/data.py#L61), [Clinic.meta](mas/orchestrator.py#L60), [buildForm](static/app.js#L103) |
| 2 | Giá trị người dùng nhập được giữ trong `S.values` | [S](static/app.js#L11) |
| 3 | Bấm "Vào khám" gọi `startConsult` | [startConsult](static/app.js#L218) |
| 4 | Gom các ô thành hồ sơ (bỏ ô trống) | [buildProfile](static/app.js#L184) |
| 5 | Gửi POST kèm JSON tới `/api/consult` | [dòng gọi api](static/app.js#L223), hàm gửi: [api](static/app.js#L26) |
| 6 | Máy chủ nhận POST, đọc JSON, tra bảng route | [Handler.do_POST](server.py#L256-L271) |
| 7 | Bảng route: đường dẫn nào gọi hàm nào | [ROUTES_POST](server.py#L158-L163) |
| 8 | Hàm bác sĩ trưởng nhận hồ sơ | [Clinic.consult](mas/orchestrator.py#L113) |
| 9 | Làm sạch hồ sơ rồi đổi thành 21 con số | [Clinic.patient](mas/orchestrator.py#L69) → [normalize](mas/data.py#L97) → [to_vector](mas/data.py#L130) |
| 10 | Từng agent được gọi | [bác sĩ dữ liệu](mas/orchestrator.py#L73), [hộ lý](mas/orchestrator.py#L121), [phản biện](mas/orchestrator.py#L124), [thủ thư](mas/orchestrator.py#L128), [huấn luyện viên](mas/orchestrator.py#L134), [thư ký](mas/orchestrator.py#L199) |
| 11 | Máy chủ trả JSON về, giao diện phát lại từng lượt nói | [playConsult](static/app.js#L283) |

**Với tab "Hỏi bác sĩ"** (câu hỏi đi xuống bộ RAG):

| Chặng | Code |
|---|---|
| Ô nhập câu hỏi, gom thành `{question, mode, profile?}` rồi gửi POST `/api/ask` | [ask.js, ask](static/ask.js#L42), dòng gom body: [body](static/ask.js#L56), dòng gửi: [A.api](static/ask.js#L58) |
| Route `/api/ask` do module `ask` tự đăng ký khi khởi động | [load_extensions](server.py#L137), [post_ask](mas/ask.py#L564) |
| Bộ máy hỏi đáp nhận câu hỏi | [AskEngine.ask](mas/ask.py#L467) |

**Nếu nhìn từ phía mô hình học sâu:** nút "Vào khám" → ... → [`Clinic.patient`](mas/orchestrator.py#L69) → `DLAgent.predict`. Hồ sơ phải qua `normalize` để chắc chắn tuổi, cân nặng, đường huyết nằm trong khoảng hợp lệ (ví dụ tuổi 18–95) trước khi vào mô hình.

### Thầy có thể hỏi tiếp

- *"Dữ liệu gửi bằng giao thức gì, định dạng gì?"* → HTTP POST, nội dung JSON; máy chủ viết bằng thư viện chuẩn `http.server` của Python.
- *"Nhập sai dữ liệu thì sao?"* → `normalize` kẹp giá trị vào khoảng hợp lệ; máy chủ trả mã 400 nếu dữ liệu không hợp lệ ([do_POST](server.py#L256) có các nhánh lỗi 400/503/500).
- *"Giao diện có chứa thuật toán AI không?"* → Không. Giao diện chỉ gửi và hiển thị; toàn bộ AI nằm trong `project01/mas/`.

---

## Bảng tra nhanh khi thầy hỏi bất ngờ

| Thầy hỏi | Mở ngay |
|---|---|
| "Chỉ code chỗ X" bất kỳ | [HUONG_DAN_TIM_CODE.md](HUONG_DAN_TIM_CODE.md) |
| "Hệ thống chạy từng bước thế nào" | [CAC_BUOC_HE_THONG.md](CAC_BUOC_HE_THONG.md) |
| "Điểm yếu của em là gì" | [CAC_BUOC_HE_THONG.md, phụ lục C](CAC_BUOC_HE_THONG.md#phụ-lục-c-điểm-cần-nói-thật-khi-bị-hỏi) |
| "Chạy thử cho thầy xem" | `python project01/server.py --open` và `python project01/train/demo_kb_neo4j.py` |
