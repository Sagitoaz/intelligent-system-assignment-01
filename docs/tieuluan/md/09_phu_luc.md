# PHỤ LỤC

## Phụ lục A. Tổ chức mã nguồn

Mã nguồn, notebook và kết quả thực nghiệm nằm trong kho mã của tiểu luận ([github.com/Sagitoaz/intelligent-system-assignment-01](https://github.com/Sagitoaz/intelligent-system-assignment-01)). Mỗi thư mục có một vai trò rõ ràng:

```text
common/paths.py          đường dẫn dữ liệu, kết quả, hình, mô hình dùng chung
data_sources/            tải và làm sạch dữ liệu bảng (BRFSS, NHANES) -> data/processed/*.csv
data/processed/          dữ liệu đã làm sạch (chỉ CSV) và README danh mục
neo4j_db/                Knowledge Graph trên Neo4j: nguồn, nạp, chỉ mục vector, truy vấn Cypher mẫu
tieuluan/ch1_overview/   Chương 1: hình dòng thời gian
tieuluan/ch2_ml/         Chương 2: hồi quy giá nhà, phân loại tiểu đường, MLP ba cách, API
tieuluan/ch3_cnn/        Chương 3: CNN ba cách, CIFAR-10, MedMNIST, Grad-CAM
tieuluan/ch4_rnn/        Chương 4: RNN, LSTM, GRU, CNN-1D, Transformer; gradient biến mất
tieuluan/ch5_kg_rag/     Chương 5: truy hồi, chia đoạn, sinh câu trả lời
tieuluan/ch6_gnn/        Chương 6: GCN, GraphSAGE trên đồ thị trích dẫn
tieuluan/ch7_agents/     Chương 7: MDP và học tăng cường, ba kiến trúc hệ đa agent, mô hình tin cậy
tieuluan/common/         bảng màu hình vẽ, mô hình ngôn ngữ cục bộ, dựng notebook
tieuluan/report/         điền số liệu vào chương và dựng tệp Word
reporting/               bộ dựng Word dùng chung (bìa, mục lục, câu hỏi – trả lời)
notebooks/tieuluan/      một notebook cho mỗi chương thực nghiệm
results/tieuluan/        kết quả thực nghiệm (JSON)
figures/tieuluan/        hình vẽ của báo cáo
```

## Phụ lục B. Tái lập thực nghiệm

Môi trường: Python 3.12, các thư viện trong `requirements-tieuluan.txt`; Neo4j 5.26 chạy bằng Docker. Các lệnh chạy từ thư mục gốc của kho mã (Windows PowerShell, môi trường ảo `.venv`).

{{v:appendix.commands}}

Sau khi chạy, `python -m tieuluan.report.build` điền lại toàn bộ số liệu vào báo cáo; không có con số thực nghiệm nào được nhập tay.

## Phụ lục C. Danh sách notebook

{{v:appendix.notebooks}}

Mỗi notebook có ô giải thích trước mỗi ô mã và chạy được bằng lệnh *Restart Kernel and Run All*.

## Phụ lục D. Đối chiếu yêu cầu của môn học

Bảng D.1. Vị trí đáp ứng từng yêu cầu trong tiểu luận.
| Yêu cầu | Chương 2 | Chương 3 | Chương 4 | Chương 5–7 |
|---|---|---|---|---|
| Khảo sát 2–3 bộ dữ liệu (liên kết, kích cỡ, mẫu, phân bố, nhận xét) | mục 2.1.1 | mục 3.1.1 | mục 4.1.3 | mục 5.5.2; 6.2.3; 7.1.1 (Chương 1: mục 1.9.1) |
| Mô hình trên 5 lớp | MLP sáu lớp | CNN sáu lớp | LSTM sáu lớp | GNN sáu lớp (mục 6.9) |
| Giải thích bằng hợp các hàm, từng hàm riêng | mục 2.6.4 | mục 3.6.2 | mục 4.8.3 | mục 6.9 |
| Mã tự viết (NumPy) | `models.py` | `numpy_cnn.py` | `numpy_lstm.py` | – |
| Mã Keras và PyTorch | `exp_deep.py` | `exp_deep.py` | `exp_deep.py` | PyTorch: `ch6_gnn/` |
| Đánh giá ba bản trên ba bộ dữ liệu | Bảng 2.10 | Bảng 3.8 | Bảng 4.13 | – |
| Triển khai trên máy cá nhân | mục 2.11.2 | mục 3.9 | – | Project 01 |
| Cơ sở tri thức, Neo4j, tệp Cypher | – | – | – | mục 5.3–5.6, Bảng 5.8 |
| Nối RAG với cơ sở tri thức | – | – | – | mục 5.9 |
| Notebook | `ch2_hoc_may` | `ch3_cnn` | `ch4_rnn_lstm` | `ch5_…`, `ch6_gnn`, `ch7_agent_mas` |
| Câu hỏi thi | câu 1–10 | câu 11–14 | câu 15–18 | câu 19–28 (Chương 5), 29–38 (Chương 7) |
