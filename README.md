# Intelligent System Development: bài tập, tiểu luận và Project

Kho mã của môn Phát triển Hệ thống Thông minh (PTIT), Nguyễn Thành Trung (B23DCCN861, D23CTPM01-B, CT – Nhóm 07).
Mọi ứng dụng chạy **trên máy cá nhân (localhost)**. **Muốn mở demo hoặc dựng lại báo cáo, xem [RUN.md](RUN.md).**

## Hai bản nộp thi vấn đáp

| Bản nộp | Nội dung | Câu hỏi thi | Báo cáo (Word) | Mã nguồn |
|---|---|---|---|---|
| Tiểu luận | Phát triển hệ thống thông minh: từ học máy đến hệ đa agent, ứng dụng trong y tế (bệnh tiểu đường) và tài chính; Mở đầu, 7 chương, Kết luận, Phụ lục | 1–38 | `docs/tieuluan/tieuluanThi_CT_07_TrungNT.docx` | `tieuluan/`, `neo4j_db/`, `notebooks/tieuluan/` |
| Project 01 | Multi-Agent Development for Diabetes: học sâu, Knowledge Graph trên Neo4j, RAG, học tăng cường, luật an toàn, phòng khám 3D | 39–51 | `docs/project01/projectThi_CT_07_TrungNT.docx` | `project01/`, `notebooks/project01/` |

Câu hỏi và câu trả lời nằm trong chương tương ứng của hai báo cáo. File PDF nộp bài do tác giả tự xuất từ file Word.

## Các bài tập trước (giữ lại)

| Phần | Nội dung | Báo cáo |
|---|---|---|
| Assignment 03 | Mạng nơ-ron (MLP) trên ba bài toán | `docs/report_assignment_03/` |
| Assignment 04 | CNN NumPy, PyTorch, TensorFlow | `docs/report_assignment_04/` |
| Assignment 05 | Bốn kiến trúc CNN trên MNIST, Fashion-MNIST, Diabetes | `docs/report_assignment_05/` |
| Assignment 06 | RNN dự báo giá AAPL và vàng (Streamlit) | `docs/report_assignment_06/` |

## Cấu trúc thư mục

```text
common/        đường dẫn dùng chung
data_sources/  tải và làm sạch dữ liệu bảng (BRFSS, NHANES) -> data/processed
neo4j_db/      Knowledge Graph tiểu đường trên Neo4j (Docker), truy vấn Cypher mẫu
tieuluan/      mã từng chương của tiểu luận (ch1..ch7), web demo (demo/) và bộ dựng báo cáo
project01/     hệ đa agent tiểu đường: agent, máy chủ, giao diện 3D, huấn luyện, đo đánh giá, dựng báo cáo
reporting/     bộ dựng Word dùng chung (bìa, mục lục, câu hỏi – trả lời)
notebooks/     notebook theo chương/bài (tieuluan, project01, assignment03..06)
data/          dữ liệu (data/processed: CSV đã làm sạch kèm README)
models/        mô hình đã huấn luyện
results/       kết quả thực nghiệm (JSON, CSV); số liệu trong báo cáo đọc từ đây
figures/       hình của báo cáo
docs/          báo cáo Word và nguồn Markdown (docs/tieuluan/md, docs/project01/md)
src/  scripts/ mã dùng chung của các bài tập trước và Project 01
deployment/    ứng dụng Streamlit của Assignment 06
tests/         kiểm thử tự động (pytest)
RUN.md         lệnh chạy demo và dựng báo cáo
```

## Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

## Giới hạn cần nhớ

Các mô hình dự đoán tiểu đường chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán và theo dõi của nhân viên y tế; các mô hình dự báo giá nhà và giá cổ phiếu chỉ minh họa kỹ thuật, không phải khuyến nghị đầu tư. Bộ tiền xử lý chỉ được fit trên tập huấn luyện, tập kiểm tra không dùng để chỉnh tham số.
