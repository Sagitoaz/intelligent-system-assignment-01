# Cách chạy demo và dựng báo cáo (localhost)

Mọi thứ chạy **trên máy cá nhân**, giao diện nền sáng, không cần tài khoản đám mây. Mở **PowerShell tại thư mục gốc dự án**; dừng ứng dụng bằng `Ctrl + C`.
Nếu chưa kích hoạt môi trường ảo, thay `python` bằng `.\.venv\Scripts\python.exe`.

| Demo | Mở trên trình duyệt | Cổng | Mục |
|---|---|---|---|
| Project 01: Phòng khám AI 3D (hệ đa agent tiểu đường) | http://localhost:8200 | 8200 | 2 |
| Demo tiểu luận: sáu tab ứng với Chương 2–7 | http://localhost:8300 | 8300 | 4 |
| Neo4j Browser (đồ thị tri thức, Cypher) | http://localhost:7474 | 7474 / 7687 | 1 |
| API dự báo tiểu đường và giá nhà (Chương 2) | http://localhost:8765/docs | 8765 | 3 |
| Assignment 06: dự báo RNN (Streamlit) | http://localhost:8501 | 8501 | 6 |

## 0. Chuẩn bị một lần

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-tieuluan.txt     # chỉ khi thiếu thư viện
```

Docker Desktop phải đang chạy nếu cần Neo4j (mục 1).

## 1. Neo4j: đồ thị tri thức tiểu đường (Câu 19–28, 46)

Chỉ ba nơi cần Neo4j: **Chương 5**, **Chương 6** (chỉ lúc lấy đồ thị trích dẫn) và agent **Thủ thư tri thức** của Project 01 (không có Neo4j thì tự dùng tệp). Các chương 2, 3, 4, 7 không cần bật Docker.

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d      # bật Neo4j, chờ khoảng 1 phút
```

Mở http://localhost:7474, đăng nhập `neo4j` / `tieuluan-local-2026`. Gõ thử:

```cypher
CALL db.schema.visualization()                                         // sơ đồ lược đồ
MATCH p = (:RiskFactor {id:'risk:smoking'})-[*1..3]->() RETURN p LIMIT 25   // đi nhiều bước từ một yếu tố nguy cơ
```

Các truy vấn mẫu của báo cáo nằm ở `neo4j_db/cypher_exam/*.cypher` (Q00: ràng buộc và chỉ mục; Q19–Q28: truy vấn theo câu hỏi; Q28_Q47: nối cơ sở tri thức với RAG; mỗi khối có tiêu đề và giải thích); kết quả đã lưu ở `neo4j_db/cypher_exam/results/`. Chạy lại tất cả: `python -m neo4j_db.exam_queries`.

**Nếu Docker đã được dọn sạch** (container, dữ liệu và image đã xóa), dựng lại từ dữ liệu có sẵn trong `data/graph/` (đã kiểm chứng: bước nạp mất khoảng 2 phút; cần mạng để tải image Neo4j khoảng 1 GB một lần, và chờ Neo4j khởi động khoảng 1 phút trước khi nạp):

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d
python -m neo4j_db.build_all --only-load                                    # nạp 121.056 nút, 1.066.611 cạnh, chỉ mục và vector
```

Nếu cả `data/graph/` cũng mất: `python -m neo4j_db.build_all` (không có `--only-load`) tải và dựng lại từ đầu, mất 15–40 phút.

## 2. Project 01: Phòng khám AI 3D (Câu 39–51)

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d      # tùy chọn: để agent tri thức dùng Neo4j
python project01/server.py --open                                          # mở http://localhost:8200
python project01/server.py --open --port 8210                              # đổi cổng nếu bị trùng
```

Biến môi trường `KB_BACKEND` chọn nguồn tri thức: `auto` (mặc định: thử Neo4j trong Docker, lỗi thì dùng `project01/artifacts/kg.json`), `neo4j` (bắt buộc), `file` (không cần Neo4j):

```powershell
$env:KB_BACKEND = "file"                       # chạy phòng khám khi không có Neo4j
```

Tab *Hỏi bác sĩ* dịch tài liệu sang tiếng Việt bằng bộ nhớ dịch sẵn nên chạy được ngay. Để dịch cả câu hỏi và câu Qwen viết (tìm tài liệu chính xác hơn), tải thêm mô hình dịch một lần:

```powershell
python -m project01.train.build_translations --download   # VietAI/envit5-translation: tải 1,1 GB, sau khi nén còn 270 MB ở models/project01/
```

Nút **Trình diễn** (phím `T`) tự chạy qua các phần chính kèm lời dẫn, bấm *Phần tiếp* để sang phần sau.

Bảy tab (phím 1–7): **Khám bệnh** (bác sĩ phản biện tranh luận tối đa 2 vòng, biểu đồ yếu tố tác động, what-if, tải PDF; có thể nhập bằng giọng nói), **Sống 24 giờ** (đua điểm với huấn luyện viên RL và hộ lý theo luật trên cùng bệnh nhân, cùng ngày; phòng khám chuyển ngày sang đêm theo giờ), **Bản đồ tri thức** (547 nút gồm thuốc và gen; tắt *Thêm thuốc và gen* để chỉ xem 41 khái niệm lõi), **Hỏi bác sĩ** (RAG có trích dẫn trên kho 720 đoạn; hỏi tiếng Việt trả lời tiếng Việt, hỏi tiếng Anh trả lời tiếng Anh, không rõ thì tiếng Việt, hoặc chọn cố định; câu hỏi liệt kê về thuốc và gen thì đi theo quan hệ trong đồ thị), **Độ tin cậy** (độ chính xác, hiệu chuẩn, công bằng theo tuổi, giới, thu nhập), **Hàng đợi**, **Xét nghiệm** (LSTM dự báo đường huyết sau 30 phút: kéo các điểm hoặc lấy đoạn đo thật; CNN xem ảnh đáy mắt kèm Grad-CAM: tô chuột để che ảnh, tải ảnh riêng). Thêm `?mock=1` vào địa chỉ để xem dữ liệu mẫu khi chưa chạy máy chủ.

Ghi chú:
- Giọng nói (TTS) và nhận dạng giọng (STT) dùng khóa Azure trong `.env` (`API_MODEL_TTS`, `TTS_ENDPOINT`); không có khóa thì vẫn chạy bằng chữ. Phím tắt: Dấu cách tạm dừng, `V` bật/tắt tiếng.
- Tab *Hỏi bác sĩ* mặc định trả trích đoạn có nguồn; ô "Cho Qwen viết lại" dùng Qwen2.5-1.5B trên CPU, mất khoảng 30–60 giây mỗi câu và chỉ nên chạy một lần một lúc.
- Tab *Xét nghiệm* dùng mô hình của tiểu luận: `models/tieuluan/ch4_rnn/deep_cgm_numpy.npz` và `models/tieuluan/ch3_cnn/large/retina_classifier.pt`. Thiếu mô hình thì chỉ tab này báo lỗi.
- Bản dịch tiếng Việt là máy dịch, được kiểm tra tự động về con số, thuật ngữ và câu phủ định; câu không đạt được dịch tay trong `project01/artifacts/translations_manual.json`. Bấm vào trích dẫn để xem bản gốc.
- Demo truy vấn Cypher của project (Câu 46): `python project01/train/demo_kb_neo4j.py`.
- Lớp thuốc và gen (`project01/mas/drugs.py`) đọc từ `data/processed/primekg_diabetes_subgraph.csv`, không cần Neo4j. Buổi hội chẩn chỉ dùng phần lõi 41 khái niệm.
- Hình 3D nặng hơn trước: đóng game hoặc ứng dụng đồ họa khác khi trình bày. Máy chậm thì phòng khám tự giảm độ nét.
- Kiểm thử: `python -m pytest tests -q`. Notebook: `python -m jupyter lab notebooks/project01`.
- Huấn luyện và đánh giá lại (tùy chọn): `python project01/train/train_dl.py`, `eval_trust.py`, `build_kg.py`, `build_pdf_corpus.py`, `train_rl.py`, `eval_rag.py`; kết quả lưu ở `project01/artifacts/`.

## 3. API dự báo của Chương 2 (Câu 10, 40, 42)

```powershell
python -m uvicorn tieuluan.ch2_ml.api:app --port 8765                      # mở http://localhost:8765/docs
```

Ba điểm cuối: `GET /health`, `POST /predict/diabetes` (xác suất mắc tiểu đường từ hồ sơ khảo sát), `POST /predict/house` (giá nhà). Dùng trang `/docs` để gửi thử một mẫu và xem kết quả. Cần các mô hình đã lưu ở `models/tieuluan/ch2_ml/`; nếu thiếu, chạy `python -m tieuluan.ch2_ml.exp_house` và `python -m tieuluan.ch2_ml.exp_diabetes`.

## 4. Demo và notebook của tiểu luận

```powershell
python -m tieuluan.demo.server --open                                      # mở http://localhost:8300
python -m tieuluan.demo.server --open --port 8310                          # đổi cổng nếu bị trùng
```

Một trang web, phím 2–7 để chuyển chương, phím 0 về trang đầu. Mọi kết quả tính trực tiếp từ mô hình và dữ liệu của tiểu luận, trừ câu trả lời của Qwen (Chương 5) và tọa độ t-SNE (Chương 6) là kết quả đã lưu. **Không cần bật Neo4j**; nếu Neo4j đang chạy thì Chương 5 lấy sự kiện bằng Cypher. Mô hình được nạp dần ở nền, nên khi trình bày hãy mở trước khoảng một phút, chờ dòng "Đã nạp xong mô hình của mọi chương".

| Tab | Nội dung | Phần nổi bật |
|---|---|---|
| 2 | Nguy cơ tiểu đường, giá nhà | bản đồ nguy cơ theo tuổi và BMI, bấm để đổi hồ sơ |
| 3 | Nhận dạng bốn bộ ảnh, Grad-CAM, tải ảnh lên | tô che ảnh xem mạng có đổi ý; nhìn xuyên từng tầng |
| 4 | Dự báo đường huyết, PM2.5, cổ phiếu; nhớ ký hiệu đầu | kéo thả đường huyết, LSTM dự báo tức thì; bản đồ trí nhớ |
| 5 | Bốn cách truy hồi, sự kiện từ Knowledge Graph | đồ thị 3D bay tới các nút dùng để trả lời |
| 6 | Đoán chủ đề bài báo, thử cắt cạnh trích dẫn | thiên hà 3.414 bài báo chuyển từ văn bản gốc sang GCN |
| 7 | Ba kiến trúc đa agent, MDP, mô hình tin cậy | cuộc đua trực tiếp của ba kiến trúc khi có agent hỏng |

Mã nguồn: `tieuluan/demo/` (mỗi chương một tệp `chN.py`). Kiểm thử: `python -m pytest tests/test_tieuluan_demo.py -q`.

Notebook:

```powershell
python -m jupyter lab notebooks/tieuluan
```

| Notebook | Chương | Cần Neo4j |
|---|---|---|
| `ch2_hoc_may.ipynb` | Học máy: giá nhà, tiểu đường, mạng sáu lớp viết ba cách | không |
| `ch3_cnn.ipynb` | CNN sáu lớp viết ba cách, CIFAR-10, MedMNIST, Grad-CAM | không |
| `ch4_rnn_lstm.ipynb` | RNN, LSTM sáu lớp viết ba cách; đường huyết, PM2.5, cổ phiếu | không |
| `ch5_kg_neo4j_rag.ipynb` | Knowledge Graph, Cypher, RAG | có |
| `ch6_gnn.ipynb` | Mạng nơ-ron đồ thị trên đồ thị trích dẫn PubMed | có |
| `ch7_agent_mas.ipynb` | MDP, học tăng cường, ba kiến trúc MAS, mô hình tin cậy | không |

Mỗi ô mã có ô giải thích đứng trước; chọn **Kernel → Restart Kernel and Run All**.

## 5. Dựng lại hai báo cáo nộp thi

```powershell
python -m tieuluan.report.build                                             # điền số liệu vào chương, dựng tiểu luận
python -m reporting.finalize docs/tieuluan/tieuluanThi_CT_07_TrungNT.docx    # cập nhật mục lục (cần Microsoft Word)
python -m project01.report.build                                            # dựng báo cáo Project
python -m reporting.finalize docs/project01/projectThi_CT_07_TrungNT.docx
python -m reporting.to_markdown tieuluan                                   # và: project01; bản Markdown để đọc và học: docs/*/…Thi_CT_07_TrungNT.md
```

Chạy lại thực nghiệm của từng chương: xem Phụ lục B của tiểu luận (`python -m tieuluan.chN_*.experiments`). Số liệu trong báo cáo luôn đọc từ `results/`, không nhập tay.

Mạng sáu lớp viết ba cách (NumPy, Keras, PyTorch), mỗi lệnh một bộ dữ liệu, 1–7 phút:

```powershell
python -m tieuluan.ch2_ml.exp_deep brfss        # hoặc nhanes, house
python -m tieuluan.ch3_cnn.exp_deep fashion     # hoặc cifar, derma
python -m tieuluan.ch4_rnn.exp_deep cgm         # hoặc pm25, stocks
python -m tieuluan.ch6_gnn.exp_deep primekg     # hoặc pubmed (cần Neo4j)
python -m tieuluan.ch5_kg_rag.kb_link --generate   # cơ sở tri thức nối RAG (cần Neo4j, khoảng 20 phút)
python -m project01.report.cases                # vết chạy ba ca của Project 01
python -m project01.report.compare_models       # số liệu so sánh mô hình (Hình 2.5–2.7, Bảng 2.9), khoảng 20 giây; sau đó chạy project01.report.figures
python -m project01.report.depth_experiment mlp 42   # đổi số lớp MLP/LSTM (Bảng 2.10, Hình 2.8); cách chạy đủ 3 hạt giống: đầu file
```

Khi chèn thêm hình hoặc bảng vào chương, chạy `python -m reporting.renumber tieuluan` để đánh lại số.

## 6. Các bài tập cũ

```powershell
python -m streamlit run deployment/assignment06/app.py --server.port 8501   # Assignment 06: dự báo RNN giá AAPL và vàng
python -m jupyter lab notebooks/assignment03                                # mạng nơ-ron (MLP)
python -m jupyter lab notebooks/assignment04                                # CNN NumPy, PyTorch, TensorFlow
python -m jupyter lab notebooks/assignment05                                # bốn kiến trúc CNN
```

## 7. Dọn dẹp

Dữ liệu của Docker nằm ở `F:\Docker` (không ở ổ C).

Dừng Neo4j nhưng giữ dữ liệu: `docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j stop`.
Dọn sạch hoàn toàn (container, dữ liệu, image):

```powershell
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j down -v --rmi all
```

Tắt các ứng dụng đang giữ cổng:

```powershell
8200,8300,8765,8501,7474 | ForEach-Object { Get-NetTCPConnection -LocalPort $_ -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force } }
```

Lưu ý khi chạy: Windows có thể in lỗi mã hóa tiếng Việt; đặt `$env:PYTHONUTF8 = "1"` trước khi chạy script.
