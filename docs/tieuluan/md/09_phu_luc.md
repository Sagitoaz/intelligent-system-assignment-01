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
tieuluan/ch7_agents/     Chương 7: MDP và học tăng cường, ba kiến trúc hệ đa tác tử, mô hình tin cậy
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
