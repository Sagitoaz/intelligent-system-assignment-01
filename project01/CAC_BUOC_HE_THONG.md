# Project 01: các bước của hệ thống, từ đầu đến cuối

File này kể **theo thứ tự thời gian** hệ thống Project 01 (Phòng khám AI về tiểu đường) làm những gì, từ lúc thu thập tài liệu đến lúc người dùng nhận kết quả. Mỗi giai đoạn là một bảng; cột "Nói đơn giản" là cách giải thích cho người chưa biết gì về KB hay RAG.

**Mọi tên file và hàm đều là liên kết bấm được**: nhấp vào là mở đúng file, đúng dòng (Ctrl + nhấp nếu đang xem ở chế độ soạn thảo). Số dòng đúng tại thời điểm viết; nếu bạn sửa code làm lệch dòng thì tìm theo tên hàm.

## 0. Bức tranh tổng

```
GIAI ĐOẠN CHUẨN BỊ (chạy một lần, offline)
  1 Thu thập kho tài liệu ─► 2 Dựng KB (khái niệm + bằng chứng) ─► 3 Đưa KB lên Neo4j
  4 Huấn luyện Deep Learning và Reinforcement Learning

GIAI ĐOẠN CHẠY (mỗi lần bật server)
  5 Khởi động: nạp mô hình, kéo KB từ Neo4j về RAM, chuẩn bị RAG
  6 Hỏi bác sĩ  (một câu hỏi ─► RAG ─► câu trả lời có nguồn)
  7 Khám bệnh   (một hồ sơ ─► 7 agent hội chẩn ─► kết luận + báo cáo)
  8 Các chức năng mở rộng (what-if, sống 24 giờ, hàng đợi, theo dõi, độ tin cậy, PDF, giọng nói)
  9 Giao diện web 3D

KIỂM CHỨNG
  10 Đo chất lượng   11 Kiểm thử, notebook, báo cáo
```

**Ba thuật ngữ cần nắm trước:**

| Thuật ngữ | Nói đơn giản |
|---|---|
| **KB** (Knowledge Base) | Kho kiến thức có cấu trúc. Ở đây là đồ thị 41 khái niệm y khoa, 54 quan hệ, kèm 720 đoạn tài liệu làm bằng chứng. |
| **RAG** | Quy trình trả lời: tìm đoạn tài liệu liên quan trước, rồi mới trả lời dựa trên đoạn đó (có nguồn). KB là kho, RAG là cách tìm trong kho. |
| **Neo4j / Cypher** | Neo4j là cơ sở dữ liệu lưu đồ thị (chạy trên Aura, đám mây). Cypher là ngôn ngữ hỏi nó, giống SQL. File `.cypher` chỉ là chữ trên đĩa, Neo4j mới là nơi dữ liệu nằm. |

---

## Giai đoạn 1. Thu thập kho tài liệu (offline, một lần)

Mục đích: có 720 đoạn văn thật, có nguồn, làm nguyên liệu cho KB và RAG. **Toàn bộ do code làm, không có AI**, chữ là nguyên văn trang gốc.

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu | Vào → Ra |
|---|---|---|---|---|
| 1.1 | Chọn nguồn | Nhóm tự chọn 28 trang web (20 NIDDK, 7 CDC, 1 MedlinePlus) và 3 file PDF của NIDDK | biến [`PAGES`](../scripts/chapter04/build_diabetes_corpus.py#L29) trong [`build_diabetes_corpus.py`](../scripts/chapter04/build_diabetes_corpus.py) | (con người chọn) |
| 1.2 | Tải HTML | Tải trang về như trình duyệt, lưu bản thô để đối chiếu | [`fetch()`](../scripts/chapter04/build_diabetes_corpus.py#L61) | URL → [`data/chapter04/raw_pages/`](../data/chapter04/raw_pages/) |
| 1.3 | Lọc rác | Bỏ menu, chân trang, nút bấm, mục "References"; giữ tiêu đề, đoạn văn, danh sách | [`extract_blocks()`](../src/chapter04/corpus.py#L40) trong [`corpus.py`](../src/chapter04/corpus.py) | HTML → các khối chữ sạch |
| 1.4 | Cắt đoạn | Cắt thành đoạn 55–150 từ, gộp danh sách gạch đầu dòng với câu dẫn, chèn tiêu đề trang và mục vào đầu đoạn | [`chunk_page()`](../src/chapter04/corpus.py#L175) cùng file (độ dài đoạn đặt ở [`MIN_WORDS`](../src/chapter04/corpus.py#L19)) | khối → đoạn có `id` dạng `a1c-test:0` |
| 1.5 | Ghi kho web | Mỗi dòng file là một đoạn; kèm file hồ sơ nguồn (mã băm sha256 từng trang) | cuối [`main()`](../scripts/chapter04/build_diabetes_corpus.py#L75) (dòng ghi file: [`ghi jsonl`](../scripts/chapter04/build_diabetes_corpus.py#L91)) | → [`diabetes_corpus.jsonl`](../data/chapter04/diabetes_corpus.jsonl) (**492 đoạn**) + [`diabetes_corpus_manifest.json`](../data/chapter04/diabetes_corpus_manifest.json) |
| 1.6 | Xử lý PDF | Với từng file trong danh sách 3 PDF: lấy chữ từng trang, bỏ số trang, số điện thoại, tiêu đề chạy, **trang tài liệu tham khảo** và trang bìa sau, gom khối chữ thành đoạn 40–150 từ, ghi kèm số trang | [`build_pdf_corpus.py`](train/build_pdf_corpus.py) ([SOURCES](train/build_pdf_corpus.py#L39), [`page_paragraphs`](train/build_pdf_corpus.py#L94), [`is_skipped_page`](train/build_pdf_corpus.py#L88), [`flush`](train/build_pdf_corpus.py#L117)) | 3 PDF → [`diabetes_pdf_passages.jsonl`](artifacts/diabetes_pdf_passages.jsonl) (**228 đoạn** = 22 + 43 + 163) |
| 1.7 | Nạp chung | Hai file jsonl có cùng định dạng nên đọc chung; lọc đoạn ngắn hơn 60 ký tự | [`load_rows()`](mas/kb.py#L85), [`load_passages()`](mas/kb.py#L94) trong [`kb.py`](mas/kb.py) | → **720 đoạn** trong RAM |

**Lưu ý:**
- Bộ lọc 60 ký tự ở bước 1.7 hiện **không loại đoạn nào** (đoạn ngắn nhất dài 127 ký tự, vì bước 1.4 đã bảo đảm). Nó là lớp kiểm tra phòng hờ.
- Phần web kế thừa từ phần Knowledge Base và RAG đã làm trước đó (thư mục `chapter04`); phần PDF làm mới cho Project 01.

---

## Giai đoạn 2. Dựng KB (offline, một lần)

Script: `python project01/train/build_kg.py` ([`main()`](train/build_kg.py#L114)). Kết quả: đồ thị 2 tầng gồm tầng khái niệm và tầng tài liệu, nối nhau bằng "bằng chứng".

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu | Ai làm |
|---|---|---|---|---|
| 2.1 | Định nghĩa **41 khái niệm** (nút) | Danh sách "mục lục": mỗi khái niệm có mã, tên Việt, tên Anh, loại, mô tả, từ khóa tiếng Việt (để nhận ra câu hỏi), từ khóa tiếng Anh (để tìm đoạn) | biến [`N`](train/build_kg.py#L51) | **Viết tay** |
| 2.2 | Định nghĩa **54 quan hệ** (cạnh) | Mũi tên có hướng: "Khát nước nhiều → là triệu chứng của → Tiểu đường". 10 loại quan hệ | biến [`E`](train/build_kg.py#L95) | **Viết tay** |
| 2.3 | Kiểm tra | Mọi mũi tên phải trỏ tới nút có thật, gõ sai mã là dừng ngay | [`dòng assert`](train/build_kg.py#L125) trong `main()` | Code |
| 2.4 | Nạp kho và lập chỉ mục | Nạp 720 đoạn, đếm từ để BM25 chấm điểm được | [`load_passages()`](mas/kb.py#L94), [`BM25`](mas/kb.py#L106) (gọi ở [`build_kg.py`](train/build_kg.py#L117)) | Code |
| 2.5 | **Gắn bằng chứng** | Mỗi khái niệm lấy từ khóa tiếng Anh, BM25 tìm **3 đoạn khớp nhất**, ghi hạng 1, 2, 3 | [`vòng for trong main()`](train/build_kg.py#L119-L122) | Code |
| 2.6 | Ghi bản dự phòng | Chép đồ thị ra JSON (nút kèm **mã** 3 đoạn bằng chứng; không chứa nội dung chữ của đoạn) | [`main()`](train/build_kg.py#L128) | Code; ra [`kg.json`](artifacts/kg.json) |
| 2.7 | Ghi 3 file Cypher | "Dịch" dữ liệu thành câu lệnh Neo4j hiểu | [`write_cypher()`](train/build_kg.py#L145), phụ trợ [`q()`](train/build_kg.py#L134) | Code; ra thư mục [`db_diabet_cypher/`](../db_diabet_cypher/) |

**Ba file Cypher** (chạy theo thứ tự 01 → 02 → 03 vì tầng trên cần tầng dưới):

| File | Số lệnh | Tạo gì | Dùng riêng được không |
|---|---|---|---|
| [`01_kb_concepts.cypher`](../db_diabet_cypher/01_kb_concepts.cypher) | 97 | 41 nút `KBNode` và 54 cạnh | Có: ra đúng đồ thị khái niệm sạch |
| [`02_sources_passages.cypher`](../db_diabet_cypher/02_sources_passages.cypher) | 65 | 31 `KBSource` (nguồn) và 720 `KBPassage` (đoạn), nối `HAS_PASSAGE` | Có: kho tài liệu có nguồn |
| [`03_evidence_links.cypher`](../db_diabet_cypher/03_evidence_links.cypher) | 3 | 123 liên kết `MENTIONS {rank}` từ khái niệm tới đoạn | Không: cần 01 và 02 trước |

**Hình dung đồ thị sau khi dựng:**

```
TẦNG KHÁI NIỆM                        TẦNG TÀI LIỆU
(Tiểu đường) ─DIAGNOSED_BY─► (Xét nghiệm A1C) ─MENTIONS {rank:1}─► [đoạn a1c-test:0]  ◄─HAS_PASSAGE─ [trang NIDDK A1C]
                                              ─MENTIONS {rank:2}─► [đoạn a1c-test:19]
                                              ─MENTIONS {rank:3}─► [đoạn a1c-test:20]
```

**Điều cần biết về bước 2.5:**
- [`BM25`](mas/kb.py#L106) **chỉ khớp đúng chữ**, không hiểu nghĩa (không biết `thirst` và `thirsty` là một). Vì vậy nhóm viết cả hai dạng vào từ khóa.
- Số 3 là lựa chọn của nhóm, không phải kết quả tối ưu. Gọi chính xác là "top-3 theo BM25", không phải KNN (KNN dùng khoảng cách vector).
- Ngưỡng điểm [`> 2.0`](train/build_kg.py#L122) thực tế không loại gì (điểm thấp nhất được giữ là 5,4). Cả 41 nút đều đủ 3 đoạn, nên 41 × 3 = 123 liên kết.
- Khái niệm và quan hệ do **nhóm biên soạn**, không phải máy tự trích xuất; chỉ phần gắn bằng chứng là tự động.

---

## Giai đoạn 3. Đưa KB lên Neo4j (một lần, hoặc khi sửa KB)

Lệnh: `python scripts/push_to_neo4j.py --only kb` (hàm [`main()`](../scripts/push_to_neo4j.py#L147)). Giống chạy file `.sql` lên database; khác Flyway ở chỗ không theo dõi phiên bản, mà **dựng lại từ đầu** mỗi lần chạy.

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu |
|---|---|---|---|
| 3.1 | Tìm thông tin đăng nhập | Địa chỉ, tài khoản, mật khẩu lấy từ file `Neo4j-*.txt` (Aura cho tải về, đã chặn khỏi git). File mới nhất thắng; biến môi trường ghi đè cuối cùng | [`load_config()`](../scripts/push_to_neo4j.py#L49) |
| 3.2 | Mở kết nối an toàn | Dùng bộ chứng chỉ của `certifi` vì Windows thiếu chứng chỉ gốc của Aura; vẫn kiểm tra đầy đủ | [`make_driver()`](mas/neo4j_kb.py#L68) trong [`neo4j_kb.py`](mas/neo4j_kb.py) |
| 3.3 | Gõ cửa thử | Sai mật khẩu hoặc instance bị xóa thì dừng ngay | [`driver.verify_connectivity()`](../scripts/push_to_neo4j.py#L155) |
| 3.4 | Gửi 3 file Cypher | Đọc từng dòng (bỏ dòng trống và dòng `//`), gửi từng lệnh; tổng 165 lệnh | [`run_cypher_file()`](../scripts/push_to_neo4j.py#L68) |
| 3.5 | Đếm lại để xác nhận | Phải ra: 41 `KBNode`, 31 `KBSource`, 720 `KBPassage`, 123 `MENTIONS` | [`report()`](../scripts/push_to_neo4j.py#L128) |

**Tự kiểm tra trên Neo4j (Browser hoặc Query của Aura):**

```cypher
MATCH (a:KBNode)-[r]->(b:KBNode) RETURN a, r, b
```
Kết quả đúng: 41 nút, 54 cạnh, liền một khối (đã xác nhận khớp từng loại quan hệ với code).

**Lưu ý:**
- Mỗi lệnh chạy riêng, không gói trong một giao dịch: đứt mạng giữa chừng thì database dở dang. Chạy lại từ đầu là sửa được.
- File 01 và 02 tự xóa dữ liệu cũ trước khi tạo; **file 03 không có lệnh xóa**. Chạy đủ ba file thì an toàn; chạy riêng file 03 hai lần sẽ tạo liên kết trùng.
- Aura của bạn còn chứa dữ liệu khác (`DSNode` gần 90 nghìn nút, `Ch4Node`, `AssignmentEntity`), nên **Bloom hiện lẫn nhiều thứ và trông rời rạc**. Muốn xem riêng KB, dùng câu truy vấn trên.

---

## Giai đoạn 4. Huấn luyện hai mô hình (offline, một lần)

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu | Kết quả |
|---|---|---|---|---|
| 4.1 | Huấn luyện **Deep Learning** | Mạng MLP 17→128→64→32→3 học từ 219.759 hồ sơ đầy đủ của khảo sát CDC BRFSS 2025 (kiểm định thêm trên BRFSS 2024) để ước lượng nguy cơ 3 mức (không bệnh, tiền tiểu đường, tiểu đường). Chia 80/20, chuẩn hóa, so với Logistic Regression, chọn epoch tốt nhất theo AUC validation | [`train_dl.py`](train/train_dl.py#L82) (kiến trúc ở [`build_model`](train/train_dl.py#L55); cần PyTorch) | [`dl_model.npz`](artifacts/dl_model.npz), [`dl_metrics.json`](artifacts/dl_metrics.json) |
| 4.2 | Huấn luyện **Reinforcement Learning** | Huấn luyện viên Q-learning dạng bảng học chọn hành động (ăn, đi bộ, tập, nghỉ) để giữ đường huyết trong 70–180 mg/dL; 60.000 ngày mô phỏng, mỗi ngày 24 bước | [`train_rl.py`](train/train_rl.py#L39) + môi trường trong [`rl.step`](mas/rl.py#L135), thuật toán [`rl.train`](mas/rl.py#L274) | [`rl_qtable.json`](artifacts/rl_qtable.json), [`rl_metrics.json`](artifacts/rl_metrics.json) |

**Kết quả thật và giới hạn:**

| Mô hình | Số liệu | Giới hạn nên nói thật |
|---|---|---|
| MLP (50.736 dòng test) | accuracy 0,752; macro-F1 0,461; AUC 0,782 | Lớp "tiền tiểu đường" chỉ ~1,8% dữ liệu nên recall chỉ 17,5%. Mô hình **không dùng đường huyết** làm đầu vào, nên chỉ ước lượng nguy cơ từ lối sống, không chẩn đoán |
| Q-learning (210 bệnh nhân ảo chưa thấy) | Trong mô phỏng: ~99,9% thời gian trong ngưỡng nếu độ nhạy insulin tốt; không có huấn luyện viên thì ~72% | Bệnh nhân là **mô phỏng đồ chơi**, không phải sinh lý y khoa thật |

Khi chạy demo, MLP suy luận bằng **numpy** (không cần PyTorch), nạp từ `dl_model.npz` (xem [`DLAgent._forward`](mas/dl_agent.py#L62)).

---

## Giai đoạn 5. Khởi động server

Lệnh: `python project01/server.py --open` (cổng 8200). Biến `KB_BACKEND` ([`đọc ở connect()`](mas/neo4j_kb.py#L153)) chọn nguồn KB: `auto` (mặc định), `neo4j` (bắt buộc), `file` (không cần mạng).

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu |
|---|---|---|---|
| 5.1 | Tạo `Clinic()` | "Phòng khám" giữ sẵn các agent dùng chung cho cả server | [`server.py`](server.py#L297) → [`Clinic.__init__`](mas/orchestrator.py#L55) |
| 5.2 | Nạp mô hình DL | Đọc trọng số MLP vào RAM | [`DLAgent`](mas/dl_agent.py#L49) trong [`dl_agent.py`](mas/dl_agent.py) |
| 5.3 | Nạp huấn luyện viên RL | Đọc bảng Q | [`rl.QCoach.load()`](mas/rl.py#L234) |
| 5.4 | **Kết nối Neo4j** | Mở kết nối (chờ tối đa 6 giây), kiểm tra database đã có `KBNode` chưa. Lỗi thì **âm thầm dùng `kg.json`** | [`connect()`](mas/neo4j_kb.py#L153), [`Neo4jKB.ping()`](mas/neo4j_kb.py#L114); dự phòng: [`KnowledgeBase.__init__`](mas/kb.py#L157-L170), [`_fallback`](mas/kb.py#L183) |
| 5.5 | **Kéo đồ thị về RAM** | 2 câu Cypher: lấy 41 nút (kèm mã đoạn bằng chứng) và 54 cạnh | [`Neo4jKB.load_graph()`](mas/neo4j_kb.py#L120) |
| 5.6 | Dựng cấu trúc tra cứu | `nodes` (từ điển theo mã), `edges`, `adj` (danh bạ hàng xóm, hai chiều), `alias_tokens` (tập từ khóa mỗi nút) | [`KnowledgeBase.__init__ (phần dựng cấu trúc)`](mas/kb.py#L170-L176) |
| 5.7 | Nạp các chức năng mở rộng | `ask`, `trust`, `followup`, `pdf_report`, `stt`, `whatif` tự đăng ký route | [`load_extensions()`](server.py#L137), danh sách [`EXTENSIONS`](server.py#L133) |
| 5.8 | Dựng bộ máy hỏi đáp ở luồng nền | Nạp 720 đoạn, lập chỉ mục BM25; nạp mô hình vector MiniLM cùng vector đã tính sẵn ở luồng nền; **Qwen nạp lười** (chỉ khi có câu hỏi cần) | [`ask.routes()`](mas/ask.py#L553) → [`AskEngine`](mas/ask.py#L446) → [`Retriever.__init__`](mas/ask.py#L195) (vector nền: [`_load_dense`](mas/ask.py#L210)), [`QwenRunner`](mas/ask.py#L292) |
| 5.9 | Phục vụ | Trả file giao diện, chờ yêu cầu. Xem trạng thái ở `GET /api/ask/status` ([`get_status`](mas/ask.py#L569)) | [`Handler`](server.py#L182) trong [`server.py`](server.py) |

**Điều cần biết:**
- Các cấu trúc ở bước 5.6 là **biến trong RAM**, không phải cache, không ghi ra đĩa; tắt server là mất, bật lại thì dựng lại. Sửa dữ liệu trên Neo4j khi server đang chạy thì server **không biết**, phải khởi động lại.
- Cache thật duy nhất ở đây là [`results/project01/ask_embeddings.npy`](../results/project01/ask_embeddings.npy) (vector 720 đoạn, tính một lần để khỏi tính lại).
- Trong lúc vector chưa nạp xong, tìm kiếm tạm chỉ dùng BM25; giao diện có ghi chú.
- Hệ có hai chỉ mục BM25 riêng: một trong `KnowledgeBase`, một trong `Retriever`, cùng đọc 720 đoạn.

---

## Giai đoạn 6. Hỏi bác sĩ (một câu hỏi qua RAG)

Endpoint `POST /api/ask`, xử lý trong [`AskEngine.ask`](mas/ask.py#L467) ([`mas/ask.py`](mas/ask.py)). Giao diện mặc định **trích đoạn**; bật ô "Cho Qwen viết lại" mới dùng Qwen.

### 6A. Cổng vào

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu |
|---|---|---|---|
| 6.1 | Làm sạch câu hỏi | Gộp khoảng trắng, tối đa 400 ký tự, tối thiểu 3 ký tự | đầu [`AskEngine.ask`](mas/ask.py#L467) |
| 6.2 | **Cổng an toàn: cấp cứu** | Có dấu hiệu như "đau ngực", "co giật", "khó thở" thì khuyên gọi 115, **không** tìm tài liệu | [`EMERGENCY_RX`](mas/ask.py#L139), chỗ dùng: [`kiểm tra`](mas/ask.py#L478) |
| 6.3 | **Cổng an toàn: câu hỏi cá nhân** | Hỏi chẩn đoán cho riêng mình hoặc liều thuốc ("tôi có bị tiểu đường không", "bao nhiêu mg") thì từ chối, khuyên đi khám | [`PERSONAL_RX`](mas/ask.py#L137) (mẫu chữ: [`PERSONAL_PATTERNS`](mas/ask.py#L129)), chỗ dùng: [`kiểm tra`](mas/ask.py#L480) |

Hai cổng dùng **mẫu chữ (regex)**, không phải AI, kiểm tra trước mọi truy hồi. Hạn chế đã gặp: câu "Bỏ thuốc lá có giảm nguy cơ tiểu đường không?" bị chặn nhầm là câu cá nhân vì cụm "bo thuoc".

### 6B. Truy hồi: nơi RAG nối với KB

Hàm [`Retriever.search`](mas/ask.py#L239). Ví dụ câu "Xét nghiệm A1C là gì?":

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu |
|---|---|---|---|
| 6.4 | Dịch sang từ khóa tiếng Anh | Tài liệu bằng tiếng Anh nên tra bảng thuật ngữ [`TERMS`](mas/ask.py#L75) (không dùng Qwen để dịch vì từng dịch sai) → "A1C test" | [`detect_vi`](mas/ask.py#L142), [`vi_to_en_terms`](mas/ask.py#L150), [`build_query`](mas/ask.py#L224) |
| 6.5 | **Hỏi KB: câu này nói về khái niệm nào** | So từ trong câu với từ khóa của 41 nút (**tính trong RAM, không gọi Neo4j**) → nút `a1c`. Tối đa 3 nút; bỏ nút chung chung `diabetes` | [`KnowledgeBase.match_nodes`](mas/kb.py#L202) |
| 6.6 | **Hỏi Neo4j: bằng chứng của nút là đoạn nào** | **1 câu Cypher** trên Neo4j (`MATCH (n:KBNode)-[m:MENTIONS]->(p:KBPassage) ...`) → các đoạn gắn với nút | [`KnowledgeBase.evidence`](mas/kb.py#L189) → [`Neo4jKB.evidence`](mas/neo4j_kb.py#L137); chỗ RAG gọi: [`Retriever.search`](mas/ask.py#L257) |
| 6.7 | Chấm điểm từ khóa | BM25 chấm 720 đoạn; đoạn nằm trong tập bằng chứng ở 6.6 **được cộng 1,0 điểm**; từ khóa gợi ý từ nút cộng thêm với trọng số 0,35 | [`Retriever.search (cộng điểm)`](mas/ask.py#L253-L262) |
| 6.8 | Chấm điểm ý nghĩa | Mô hình vector so nghĩa, lấy top 40 | [`Retriever.search (nhánh vector)`](mas/ask.py#L265-L271) |
| 6.9 | Gộp hai bảng xếp hạng | RRF (điểm = tổng 1/(60 + hạng)) rồi lấy **top 3**. Điểm quá thấp thì coi là không liên quan | [`Retriever.search (RRF)`](mas/ask.py#L272-L279) |

Bước 6.6 là chỗ **duy nhất RAG gọi Cypher xuống Neo4j**, nhưng "RAG nối KB" gồm cả bước 6.4–6.7: nhận ra khái niệm (6.5, [ask.py dòng 232](mas/ask.py#L232)), mở rộng từ khóa bằng khái niệm đó ([dòng 233-236](mas/ask.py#L233-L236), cộng 0,35 ở bước 6.7), cộng điểm bằng chứng ([dòng 257-259](mas/ask.py#L257-L259), 6.6 và 6.7), và trả khái niệm khớp cho giao diện ([dòng 546](mas/ask.py#L546)). "3 dòng" trong chú thích code chỉ là phần cộng điểm bằng chứng. Nếu mất mạng thì bước 6.6 đọc mã đoạn từ bản `kg.json` trong RAM, kết quả y hệt.

### 6C. Tạo câu trả lời

| Bước | Làm gì | Nói đơn giản | Nằm ở đâu |
|---|---|---|---|
| 6.10a | **Nhánh Qwen** (nếu bật) | Chạy mô hình Qwen2.5-1.5B (int8) ở luồng riêng, chờ tối đa 60 giây, viết lại câu trả lời **chỉ từ 3 đoạn tìm được** | [`QwenRunner.run`](mas/ask.py#L318); ngân sách thời gian: [`QWEN_BUDGET`](mas/ask.py#L58) |
| 6.10b | **Kiểm tra bám nguồn** (chống bịa) | Loại câu trả lời nếu: có câu xin lỗi/chung chung; quá dài; dưới 70% từ khóa có trong đoạn; có con số không xuất hiện trong đoạn | [`answer_problem`](mas/ask.py#L357) |
| 6.10c | **Nhánh trích đoạn** (dự phòng, luôn có) | Không đủ liên quan thì từ chối ("nohit"). Đủ thì trích nguyên văn: 2 câu từ đoạn 1, 1 câu từ mỗi đoạn sau | [`extractive_answer`](mas/ask.py#L430); từ chối "nohit": [`kiểm tra relevant`](mas/ask.py#L334) |
| 6.11 | Đóng gói | Thêm câu mở đầu cá nhân hóa nhẹ (nếu có hồ sơ), cảnh báo "chỉ để học tập", danh sách trích dẫn kèm link nguồn (web hoặc PDF) | [`cuối AskEngine.ask`](mas/ask.py#L537-L546) |
| 6.12 | Ghi chú cho người xem | Có dòng "Đồ thị tri thức được truy vấn từ Neo4j bằng Cypher" khi đang dùng Neo4j | [`ghi chú Neo4j`](mas/ask.py#L535-L536) |

**Cơ chế rơi dự phòng:** Qwen bận, quá giờ, lỗi, hoặc trả lời không bám nguồn → tự chuyển sang trích đoạn nguyên văn. Hệ thống không bao giờ trả lời mà không có nguồn.

**Điều cần biết:** luồng này **không** dùng bước mở rộng sang nút láng giềng ([`expand`](mas/kb.py#L219), câu Cypher [`neighbors`](mas/neo4j_kb.py#L130)). Phần đó nằm trong [`KnowledgeBase.search`](mas/kb.py#L240) (dùng cho tab "Bản đồ tri thức" và bài đo [`eval_rag.py`](train/eval_rag.py#L38)).

---

## Giai đoạn 7. Khám bệnh (một hồ sơ qua 7 agent)

Endpoint `POST /api/consult`, hàm [`Clinic.consult`](mas/orchestrator.py#L113) ([`mas/orchestrator.py`](mas/orchestrator.py)); danh sách agent ở [`AGENTS`](mas/orchestrator.py#L37). Đầu vào là hồ sơ bệnh nhân; đầu ra gồm `events` (kịch bản lượt nói để giao diện phát lại), `summary` (kết luận), `report` (hình và bảng).

**Bảy agent:**

| Agent | Kỹ thuật | Việc làm | File |
|---|---|---|---|
| Bác sĩ trưởng | Điều phối | Chào, mời từng agent theo thứ tự, ghép kết luận | [`orchestrator.py`](mas/orchestrator.py#L53) |
| Bác sĩ dữ liệu | Deep Learning | Ước lượng xác suất 3 lớp, yếu tố đẩy nguy cơ, what-if | [`dl_agent.py`](mas/dl_agent.py#L49) |
| Thủ thư tri thức | KB + RAG | Chọn khái niệm liên quan hồ sơ, trích đoạn tài liệu, nêu quan hệ | [`kb.py`](mas/kb.py#L147) |
| Hộ lý an toàn | Luật (if/elif) | Cờ đỏ theo 10 luật R1–R10, luôn được ưu tiên | [`rules.py`](mas/rules.py#L33) |
| Bác sĩ phản biện | Kiểm tra chéo | 4 phép kiểm tra, tranh luận tối đa 2 vòng, có thể **nâng** mức nguy cơ | [`critic.py`](mas/critic.py#L104) |
| Huấn luyện viên | Reinforcement Learning | Gợi ý kế hoạch một ngày | [`rl.py`](mas/rl.py#L227) |
| Thư ký báo cáo | Sinh hình và bảng | 3 hình matplotlib và 7 bảng | [`report.py`](mas/report.py#L120) |

**Luồng từng bước:**

| Bước | Làm gì | Nói đơn giản | Hàm |
|---|---|---|---|
| 7.1 | Chuẩn hóa hồ sơ | Đưa về dạng 21 chỉ số | [`normalize`](mas/data.py#L97) trong [`data.py`](mas/data.py) |
| 7.2 | MLP dự đoán | Xác suất 3 lớp; `risk_index = P(tiểu đường) + 0,5 × P(tiền tiểu đường)` | [`DLAgent.predict`](mas/dl_agent.py#L78) (chỉ số nguy cơ: [`index`](mas/dl_agent.py#L75)) |
| 7.3 | Dựng bệnh nhân ảo cho RL | Chỉ số nguy cơ của MLP chọn độ nhạy insulin của bệnh nhân ảo (cầu nối DL → RL) | [`Clinic.patient`](mas/orchestrator.py#L69), [`rl.patient_from_risk`](mas/rl.py#L109) |
| 7.4 | Chạy luật an toàn | Kích hoạt các luật R1–R10 theo ngưỡng ADA | [`rules.evaluate`](mas/rules.py#L33) (gọi ở [`consult`](mas/orchestrator.py#L121)) |
| 7.5 | Tính mức cơ sở | `risk_index` dưới 0,10 là thấp, dưới 0,25 là trung bình, còn lại cao. Luật `danger` luôn kéo lên "cao"; luật `warn` kéo "thấp" lên "trung bình" | [`Clinic.level`](mas/orchestrator.py#L101) (luật ưu tiên: [`rules.top_level`](mas/rules.py#L76)) |
| 7.6 | **Phản biện** | Kiểm tra đường huyết đo trực tiếp, triệu chứng điển hình, độ chắc chắn, độ nhạy ±5 kg. Có **xung đột thật** thì nâng mức, ưu tiên số đo trực tiếp | [`critic.review`](mas/critic.py#L104) (gọi ở [`consult`](mas/orchestrator.py#L124); tranh luận: [`_debate`](mas/critic.py#L182)) |
| 7.7 | **KB chọn khái niệm** | Từ hồ sơ (huyết áp, mỡ máu, BMI, vận động, hút thuốc, tuổi, triệu chứng...) suy ra các nút liên quan | [`Clinic.kb_nodes`](mas/orchestrator.py#L78) |
| 7.8 | KB trích đoạn | Lấy 3 đoạn: ưu tiên đoạn đã gắn với nút (tính trong RAM, không gọi Neo4j trực tiếp lúc này), rồi BM25 | [`KnowledgeBase.passages_for`](mas/kb.py#L268) (gọi ở [`consult`](mas/orchestrator.py#L128)) |
| 7.9 | KB nêu quan hệ | Các cạnh `raises_risk`, `symptom_of`, `diagnosed_by` giữa các nút đã chọn | [`vòng for trong consult`](mas/orchestrator.py#L130-L132) |
| 7.10 | RL lập kế hoạch ngày | Kế hoạch theo giờ, và so sánh 3 kiểu (RL, luật, không có huấn luyện viên) trên 20 ngày mô phỏng | [`rl.plan_for`](mas/rl.py#L347), [`rl.compare`](mas/rl.py#L324) (gọi ở [`consult`](mas/orchestrator.py#L134)) |
| 7.11 | Dựng kịch bản | Mỗi lượt nói là một sự kiện `{agent, loại, nội dung, thời lượng}`; giao diện chỉ việc phát lại | [`add(...) trong consult`](mas/orchestrator.py#L141-L142) |
| 7.12 | Kết luận | Tiêu đề theo mức nguy cơ, lời khuyên (luật, what-if, kế hoạch RL, nhắc xét nghiệm A1C) | [`cuối consult`](mas/orchestrator.py#L181-L196) |
| 7.13 | Thư ký báo cáo | 3 hình (xác suất, yếu tố tác động, một ngày mô phỏng) và 7 bảng | [`build_report`](mas/report.py#L120); hình: [`fig_risk`](mas/report.py#L48), [`fig_factors`](mas/report.py#L71), [`fig_day`](mas/report.py#L98) |

Thứ tự **phát lại** trên giao diện: Bác sĩ trưởng chào → Bác sĩ dữ liệu → Thủ thư → Hộ lý → Phản biện → Huấn luyện viên → Thư ký → Bác sĩ trưởng kết luận.

---

## Giai đoạn 8. Các chức năng mở rộng

Mỗi chức năng là một module tự khai báo route trong `routes()` ở cuối file.

| Chức năng | Endpoint | Làm gì | Nói đơn giản | File |
|---|---|---|---|---|
| **What-if** | `POST /api/whatif`, `/api/whatif/curve` | Đổi một chỉ số (cân nặng, hút thuốc, vận động...) rồi xem nguy cơ đổi bao nhiêu | Chạy lại **chính MLP** hai lần (trước và sau khi sửa), lấy hiệu. Đường cong BMI quét từ 18 đến 40 | [`what_if`](mas/whatif.py#L35), [`bmi_curve`](mas/whatif.py#L56), [`routes`](mas/whatif.py#L68) |
| **Sống 24 giờ** | `POST /api/life/start`, `/step`, `/compare` | Người dùng chơi một ngày mô phỏng, chọn hành động từng giờ | Môi trường Q-learning cho chơi trực tiếp, so với huấn luyện viên RL | [`life_start`](server.py#L73), [`life_step`](server.py#L86), [`life_compare`](server.py#L119); môi trường [`rl.step`](mas/rl.py#L135) |
| **Bản đồ tri thức** | `GET /api/kg`, `POST /api/kg/search` | Vẽ đồ thị 41 nút, tra khái niệm và đoạn trích | Đây là nơi dùng **Graph-RAG đầy đủ** (mở rộng sang láng giềng bằng Cypher) | [`kg_search`](server.py#L167) → [`KnowledgeBase.search`](mas/kb.py#L240); vẽ đồ thị: [`KnowledgeBase.graph`](mas/kb.py#L198) |
| **Hàng đợi bệnh nhân** | `POST /api/queue` | Xếp thứ tự khám tối đa 12 hồ sơ | Cờ đỏ `danger` khám trước, còn lại theo `risk_index` giảm dần; mỗi người có câu giải thích | [`followup.triage`](mas/followup.py#L40) |
| **Theo dõi 4 tuần** | `POST /api/followup` | Phân tích chuỗi 28 ngày, RL điều chỉnh gợi ý từng tuần | **Dữ liệu là mẫu mô phỏng** (seed cố định), không phải số đo thật; giao diện có ghi chú bắt buộc | [`followup.analyze`](mas/followup.py#L208); dữ liệu mô phỏng: [`sample_series`](mas/followup.py#L80) |
| **Độ tin cậy** | `GET /api/trust`, `/api/trust/fairness` | Hiển thị độ chính xác, hiệu chuẩn, công bằng theo tuổi/giới/thu nhập | Chỉ **đọc** kết quả đã tính sẵn ở `eval_trust.py` | [`trust._trust`](mas/trust.py#L34), [`load`](mas/trust.py#L26) |
| **PDF** | `POST /api/report/pdf` | Xuất báo cáo khám thành PDF | Dùng `reportlab`, nhúng font DejaVu để đủ dấu tiếng Việt, kiểm tra kích thước đầu vào | [`build_pdf`](mas/pdf_report.py#L171), [`routes`](mas/pdf_report.py#L283) |
| **Nhập bằng giọng nói** | `POST /api/stt`, `/api/stt/parse` | Nói hồ sơ thay vì gõ | Azure nhận dạng giọng nói, rồi bộ luật regex tách tuổi, cân nặng, triệu chứng (hiểu cả số bằng chữ). Phần regex chạy offline | [`parse_speech`](mas/stt.py#L193), [`recognize`](mas/stt.py#L340), [`routes`](mas/stt.py#L370) |
| **Đọc thành tiếng** | `POST /api/tts` | Mỗi agent có giọng riêng | Azure TTS, tùy chọn; không có khóa thì chỉ còn chữ | [`Speaker`](mas/tts.py#L68), [`synthesize`](mas/tts.py#L95) |

---

## Giai đoạn 9. Giao diện web

Thư mục `project01/static/`. Server chỉ dùng thư viện chuẩn của Python và **không chứa thuật toán AI**; toàn bộ AI nằm trong `mas/`.

| Tab (phím) | Làm gì | Gọi |
|---|---|---|
| 1. Khám bệnh | Phòng khám 3D (Three.js), phát lại hội chẩn, biểu đồ, what-if kéo thả, tải PDF, nhập giọng nói | `/api/consult`, `/api/whatif`, `/api/report/pdf`, `/api/stt` |
| 2. Sống 24 giờ | Chơi một ngày mô phỏng cùng huấn luyện viên RL | `/api/life/*` |
| 3. Bản đồ tri thức | Xem đồ thị 41 khái niệm, tra cứu | `/api/kg`, `/api/kg/search` |
| 4. Hỏi bác sĩ | Hỏi đáp có trích dẫn nguồn | `/api/ask` |
| 5. Độ tin cậy | Độ chính xác, hiệu chuẩn, công bằng | `/api/trust*` |
| 6. Hàng đợi | Phân loại ưu tiên và xu hướng 4 tuần | `/api/queue`, `/api/followup` |

File giao diện chính: [`index.html`](static/index.html), [`app.js`](static/app.js), [`scene.js`](static/scene.js); mỗi tab phụ có cặp `.js`/`.css` riêng: [`ask.js`](static/ask.js), [`trust.js`](static/trust.js), [`queue.js`](static/queue.js), [`explain.js`](static/explain.js), [`voice.js`](static/voice.js). Muốn biết chức năng nào gọi API nào, tìm đường dẫn `/api/...` trong các file `.js`, rồi tra [`bảng endpoint ở đầu server.py`](server.py#L21-L42).

---

## Giai đoạn 10. Đo chất lượng (offline)

| Bước | Đo gì | Cách đo | Kết quả | File |
|---|---|---|---|---|
| 10.1 | Truy hồi: Graph-RAG có hơn BM25 thuần không | 40 câu hỏi có đoạn đáp án biết trước; đo hit@1, hit@3, MRR | BM25: 0,325 / 0,50 / 0,427. Graph-RAG: 0,30 / 0,50 / 0,411. **Graph-RAG không hơn BM25** (kho 720 đoạn; trước khi thêm 2 PDF, kho 514 đoạn: 0,35 / 0,525 / 0,457 và 0,35 / 0,50 / 0,451) | [`eval_rag.py`](train/eval_rag.py#L38) → [`rag_metrics.json`](artifacts/rag_metrics.json) |
| 10.2 | Hỏi đáp đầy đủ (BM25 + vector + KB) | 40 câu tiếng Anh và 12 câu tiếng Việt | Anh: 19/40 hit@1, 29/40 hit@3. Việt: 2/12 và 7/12. Gộp: 21/52 và 36/52 (kho 720 đoạn; trước đó 17/40, 30/40 và 19/52, 37/52) | [`ask_eval.json`](artifacts/ask_eval.json) |
| 10.3 | Độ tin cậy của MLP | Đúng tập test 50.736 dòng: ma trận nhầm lẫn, hiệu chuẩn (ECE, Brier), báo động giả, công bằng theo nhóm | accuracy 0,75 dễ gây hiểu lầm vì luôn đoán "không bệnh" cũng đúng ~84%; nên xem recall từng lớp | [`eval_trust.py`](train/eval_trust.py#L158) (hiệu chuẩn: [`reliability`](train/eval_trust.py#L87)) → [`trust_metrics.json`](artifacts/trust_metrics.json) |
| 10.4 | So sánh RL với luật và không có huấn luyện viên | 210 bệnh nhân ảo chưa thấy, mỗi người 5 ngày | Xem Giai đoạn 4 | [`train_rl.py`](train/train_rl.py#L39) → [`rl_metrics.json`](artifacts/rl_metrics.json) |
| 10.5 | Demo KB trên Neo4j | In số nút/đoạn trên Neo4j, câu Cypher đã chạy, trích dẫn web và PDF | Dùng khi trình bày với thầy | [`demo_kb_neo4j.py`](train/demo_kb_neo4j.py#L35) → [`demo_kb_neo4j.json`](artifacts/demo_kb_neo4j.json) |

---

## Giai đoạn 11. Kiểm thử, notebook, báo cáo, lệnh chạy

| Hạng mục | Nội dung | Ở đâu |
|---|---|---|
| Kiểm thử tự động | 74 kiểm thử, gồm mô hình, hỏi đáp, phản biện, theo dõi, Neo4j, PDF, giọng nói, độ tin cậy. Mặc định chạy với `KB_BACKEND=file` | [`test_project01.py`](../tests/test_project01.py), [`test_project01_ask.py`](../tests/test_project01_ask.py), [`test_project01_critic.py`](../tests/test_project01_critic.py), [`test_project01_followup.py`](../tests/test_project01_followup.py), [`test_project01_neo4j.py`](../tests/test_project01_neo4j.py), [`test_project01_pdf.py`](../tests/test_project01_pdf.py), [`test_project01_stt.py`](../tests/test_project01_stt.py), [`test_project01_trust.py`](../tests/test_project01_trust.py), [`conftest.py`](../tests/conftest.py) |
| Notebook | 1 notebook, 66 ô, đã chạy sẵn, có giải thích từng ô | [`01_diabetes_multi_agent.ipynb`](../notebooks/project01/01_diabetes_multi_agent.ipynb) (dựng bằng [`build_project01_notebook.py`](../scripts/build_project01_notebook.py)) |
| Báo cáo | Báo cáo Word 43 trang | [`project01_CT_07_TrungNT.861.docx`](../docs/project01/project01_CT_07_TrungNT.861.docx) |
| Bản đồ "thầy hỏi gì mở file nào" | Bảng tra nhanh | [`HUONG_DAN_TIM_CODE.md`](HUONG_DAN_TIM_CODE.md) |
| Cypher của KB | 3 file và hướng dẫn nạp | [`db_diabet_cypher/`](../db_diabet_cypher/), hướng dẫn: [`README.md`](../db_diabet_cypher/README.md) |

**Các lệnh chính:**

```powershell
python project01/server.py --open                       # chạy phòng khám (cổng 8200)
python -m pytest tests/test_project01*.py -q            # kiểm thử
python project01/train/build_pdf_corpus.py              # 3 PDF -> 228 đoạn
python project01/train/build_kg.py                      # dựng KB: kg.json + 3 file Cypher
python scripts/push_to_neo4j.py --only kb               # đưa KB lên Neo4j
python project01/train/demo_kb_neo4j.py                 # demo cho thầy (thêm --file để không cần Neo4j)
python project01/train/train_dl.py                      # huấn luyện lại MLP (tùy chọn)
python project01/train/train_rl.py                      # huấn luyện lại RL (tùy chọn)
$env:KB_BACKEND = "file"                                # chạy không cần Neo4j
```

---

## Phụ lục A. Ai (hoặc cái gì) làm phần nào

| Thành phần | Do ai tạo ra | Xem code |
|---|---|---|
| Danh sách 28 URL và 3 PDF | Nhóm chọn | [`PAGES`](../scripts/chapter04/build_diabetes_corpus.py#L29) |
| Nội dung 720 đoạn tài liệu | Code tải và cắt; chữ nguyên văn từ nguồn gốc | [`main`](../scripts/chapter04/build_diabetes_corpus.py#L75), [`build_pdf_corpus`](train/build_pdf_corpus.py#L135) |
| 41 khái niệm và 54 quan hệ của KB | **Viết tay** (không phải máy tự trích xuất) | [`N`](train/build_kg.py#L51), [`E`](train/build_kg.py#L95) |
| 123 liên kết khái niệm ↔ đoạn (`MENTIONS`) | Code (BM25) | [`vòng gắn bằng chứng`](train/build_kg.py#L119-L122) |
| 3 file Cypher và `kg.json` | Code sinh ra từ `build_kg.py` | [`write_cypher`](train/build_kg.py#L145) |
| Cổng an toàn (cấp cứu, câu hỏi cá nhân) và 10 luật R1–R10 | Viết tay (regex và if/elif) | [`PERSONAL_PATTERNS`](mas/ask.py#L129), [`rules.evaluate`](mas/rules.py#L33) |
| Dự đoán nguy cơ | Mô hình MLP đã huấn luyện | [`DLAgent.predict`](mas/dl_agent.py#L78) |
| Kế hoạch ăn uống, vận động | Mô hình Q-learning đã huấn luyện | [`rl.plan_for`](mas/rl.py#L347) |
| Câu trả lời ở "Hỏi bác sĩ" | Trích đoạn nguyên văn (mặc định) hoặc Qwen viết lại có kiểm tra bám nguồn | [`AskEngine.ask`](mas/ask.py#L467) |

## Phụ lục B. Số liệu cần nhớ

| Hạng mục | Con số | Xem code |
|---|---|---|
| Kho tài liệu | **720 đoạn** = 492 web (28 trang) + 228 PDF (3 file, 155 trang) | [`load_rows`](mas/kb.py#L85) |
| KB | **41** nút, **54** cạnh (10 loại quan hệ), **31** nguồn, **123** liên kết MENTIONS | [`N`](train/build_kg.py#L51), [`E`](train/build_kg.py#L95) |
| Cypher | 3 file: 97 + 65 + 3 = 165 lệnh | [`db_diabet_cypher/`](../db_diabet_cypher/) |
| Truy vấn Neo4j | Khi khởi động: 1 câu kiểm tra + 2 câu nạp đồ thị. Mỗi lần tìm ở "Hỏi bác sĩ": 1 câu (`evidence`) | [`ping`](mas/neo4j_kb.py#L114), [`load_graph`](mas/neo4j_kb.py#L120), [`evidence`](mas/neo4j_kb.py#L137) |
| Cộng điểm bằng chứng | +1,0 cho đoạn gắn với nút khớp câu hỏi; từ khóa gợi ý của nút nhân 0,35 | [`Retriever.search`](mas/ask.py#L257-L261) |
| Mô hình DL | MLP 17→128→64→32→3, BRFSS 2025 (219.759 hồ sơ), accuracy 0,787, AUC 0,767 | [`train_dl`](train/train_dl.py#L82), [`dl_metrics.json`](artifacts/dl_metrics.json) |
| Mô hình RL | Q-learning 60.000 ngày mô phỏng, 1.535 trạng thái, 7 hành động | [`train_rl`](train/train_rl.py#L39), [`rl_metrics.json`](artifacts/rl_metrics.json) |
| Kiểm thử | 74 | [`tests/`](../tests/) |

## Phụ lục C. Điểm cần nói thật khi bị hỏi

| Chủ đề | Sự thật | Xem code |
|---|---|---|
| KG có tự động không? | Khái niệm và quan hệ do nhóm tự biên soạn; chỉ phần gắn bằng chứng là tự động | [`N`](train/build_kg.py#L51), [`E`](train/build_kg.py#L95), [`ghi chú đầu file`](train/build_kg.py#L33) |
| BM25 có hiểu nghĩa không? | Không. Khớp đúng chữ, không biết từ đồng nghĩa hay dạng từ khác (`thirst` và `thirsty`) | [`BM25`](mas/kb.py#L106), [`tokens`](mas/kb.py#L80) |
| Gắn bằng chứng có phải KNN không? | Không. Là top-3 theo BM25; KNN dùng khoảng cách vector | [`dòng gắn top-3`](train/build_kg.py#L121) |
| Graph-RAG có tốt hơn BM25 không? | **Không** trên 40 câu đo (kho 720 đoạn: hit@1 0,30 so với 0,325 của BM25 thuần, hit@3 bằng nhau 0,50, MRR 0,411 so với 0,427). Giá trị của KB là có cấu trúc, truy vết được nguồn, đáp ứng yêu cầu Neo4j | [`kết luận đo`](train/eval_rag.py#L20), [`rag_metrics.json`](artifacts/rag_metrics.json) |
| MLP có chẩn đoán được không? | Không. Không dùng đường huyết làm đầu vào, recall lớp "tiền tiểu đường" chỉ 17,5% | [`hạn chế ghi trong train_dl.py`](train/train_dl.py#L29) |
| RL có phải y khoa thật không? | Không. Bệnh nhân là mô phỏng đồ chơi; "99,9% trong ngưỡng" chỉ đúng trong mô phỏng đó | [`lưu ý trong rl.py`](mas/rl.py#L36) |
| Dữ liệu theo dõi 4 tuần, hàng đợi | Mẫu mô phỏng, giao diện có ghi chú | [`SIM_NOTE`](mas/followup.py#L33) |
| Sửa Neo4j khi server đang chạy | Server không biết; phải khởi động lại để nạp lại đồ thị | [`nơi dựng bản sao trong RAM`](mas/kb.py#L170-L176) |
| Hỏi tiếng Việt | Kém hơn tiếng Anh (hit@1 2/12) vì tài liệu bằng tiếng Anh và dịch bằng bảng thuật ngữ | [`vi_to_en_terms`](mas/ask.py#L150), [`ask_eval.json`](artifacts/ask_eval.json) |
| Điểm cộng bằng chứng của KB mạnh đến đâu | Rất nhỏ: +1,0 so với điểm BM25 cao nhất 12–25 (khoảng 4–7%). Có lúc giúp, có lúc đẩy đoạn tốt ra khỏi top (đã gặp ở câu "symptoms of type 1 diabetes", chạy riêng nhánh BM25) | [`ask.py`](mas/ask.py#L257-L259) |
| Bảng Q của huấn luyện viên có học đủ mọi tình huống không | Không. Ca hiếm (kháng insulin nặng, đường huyết cao, đang dùng thuốc) gần như chưa học: chỉ 1 hành động có giá trị 0,14, còn lại 0,0. Nên dùng hồ sơ mẫu có sẵn để demo | [`QCoach.advise`](mas/rl.py#L254) |

## Phụ lục D. Chỗ lệch giữa chú thích cũ và thực tế (các chỗ còn lại, chưa sửa)

| Ở đâu | Đang ghi | Thực tế |
|---|---|---|
| [`chú thích write_cypher`](train/build_kg.py#L153) | "mỗi file mở đầu bằng DETACH DELETE" | File 03 không có lệnh xóa |
| [`hàm eval_rag.main`](train/eval_rag.py#L39) | docstring nói "16 câu hỏi" | Thực đo 40 câu |
| Thư mục [`data/chapter04/raw_pages/`](../data/chapter04/raw_pages/) | Có 29 tệp HTML | `PAGES` chỉ có 28 trang; có vẻ còn một tệp thừa (`cdc-healthy-eating.html`) |
| Cổng an toàn [`mẫu có "bo thuoc"`](mas/ask.py#L132) | Nhằm chặn "bỏ thuốc" (tự ngừng thuốc) | Cũng chặn nhầm "bỏ thuốc lá" |
