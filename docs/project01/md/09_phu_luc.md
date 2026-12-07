# PHỤ LỤC

## Phụ lục A. Cấu trúc mã nguồn

Mã nguồn của Project 01 nằm trong kho mã của môn học ([github.com/Sagitoaz/intelligent-system-assignment-01](https://github.com/Sagitoaz/intelligent-system-assignment-01)). Các thư mục chính:

```text
project01/
  server.py              máy chủ HTTP (127.0.0.1:8200), bảng định tuyến /api/...
  mas/                   các agent và dịch vụ: orchestrator, dl_agent, kb, neo4j_kb, rules, critic, rl,
                         report, ask, whatif, followup, pdf_report, trust, tts, stt
  train/                 huấn luyện và đánh giá ngoại tuyến: brfss, train_dl, build_kg, build_pdf_corpus,
                         train_rl, eval_rag, eval_trust, demo_kb_neo4j
  artifacts/             sản phẩm huấn luyện: dl_model.npz, dl_metrics.json, trust_metrics.json, kg.json,
                         rl_qtable.json, các đoạn tài liệu PDF
  static/                giao diện web: index.html, app.js, scene.js (cảnh 3D), ask.js, trust.js, queue.js
  report/                đo đánh giá (measure.py), hình (figures.py), ảnh giao diện (screenshots.py),
                         số liệu (values.py), dựng Word (build.py)
neo4j_db/                dựng Knowledge Graph dùng chung trên Neo4j (Docker)
data_sources/            tải và làm sạch dữ liệu BRFSS -> data/processed/*.csv
tests/                   kiểm thử pytest: test_project01.py, test_project01_neo4j.py
notebooks/project01/     notebook minh họa từng thành phần
results/project01/       kết quả đo (JSON) dùng để điền số liệu vào báo cáo
figures/project01/       hình của báo cáo
```

## Phụ lục B. Hướng dẫn chạy

Môi trường: Python 3.12 với các thư viện trong `requirements.txt`; Neo4j 5.26 chạy bằng Docker. Các lệnh chạy từ thư mục gốc của kho mã trong PowerShell, với môi trường ảo `.venv` đã kích hoạt.

**1. Chạy ứng dụng.**

```text
docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d     # bật Neo4j (tùy chọn)
python -m neo4j_db.build_all                                              # dựng và nạp Knowledge Graph
python project01/server.py --open                                         # mở http://localhost:8200
```

Biến môi trường `KB_BACKEND` chọn nguồn tri thức: `auto` (mặc định, thử Neo4j rồi dùng tệp `kg.json` nếu lỗi), `neo4j` (bắt buộc dùng Neo4j) hoặc `file` (không cần Neo4j). Mật khẩu Neo4j cục bộ đọc từ biến `NEO4J_LOCAL_PASSWORD`. Giọng đọc và nhận dạng giọng nói (Azure Speech) chỉ bật khi có khóa trong tệp `.env`; không có khóa thì giao diện vẫn chạy bằng chữ.

**2. Huấn luyện và đánh giá lại.**

```text
python project01/train/train_dl.py          # mô hình MLP trên BRFSS 2025 (khoảng 1 phút trên CPU)
python project01/train/eval_trust.py        # hiệu chuẩn, công bằng theo tuổi, giới, thu nhập
python project01/train/build_kg.py          # đồ thị tri thức kg.json
python project01/train/build_pdf_corpus.py  # đoạn tài liệu từ các tệp PDF
python project01/train/train_rl.py          # Q-learning cho huấn luyện viên lối sống
python project01/train/eval_rag.py          # chất lượng truy hồi
```

**3. Kiểm thử và dựng báo cáo.**

```text
python -m pytest tests/test_project01.py tests/test_project01_neo4j.py -q
python -m project01.report.measure          # đo lại toàn bộ số liệu đánh giá (khoảng 10 phút)
python -m project01.report.figures          # vẽ hình kiến trúc, biểu đồ mô hình
python -m project01.report.screenshots      # chụp ảnh giao diện
python -m project01.report.build            # điền số liệu, dựng tệp Word
```

## Phụ lục C. Notebook

Tệp `notebooks/project01/01_diabetes_multi_agent.ipynb` chạy lại từng thành phần của hệ thống theo thứ tự của báo cáo: dữ liệu và mô hình học sâu, đồ thị tri thức và RAG, huấn luyện viên học tăng cường, luật an toàn, bộ điều phối, agent phản biện, hỏi đáp và độ tin cậy. Mỗi ô mã có một ô giải thích đi trước và notebook chạy được bằng lệnh *Restart Kernel and Run All*.
