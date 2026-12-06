"""Mọi đường dẫn thư mục DỮ LIỆU của repo đặt ở một chỗ, để các file khác không phải tự ghép đường dẫn.

Nói đơn giản: muốn biết dữ liệu gốc nằm đâu, dữ liệu đã làm sạch nằm đâu, chỉ cần mở file này.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # thư mục gốc của repo

DATA = ROOT / "data"
RAW = DATA / "raw"                                   # dữ liệu tải từ Internet, giữ nguyên như gốc
PRIMEKG = RAW / "primekg"                            # đồ thị y khoa PrimeKG (Harvard, 2023)
PUBMED = RAW / "pubmed_recent"                       # bài báo PubMed về tiểu đường 2024–2026 + trích dẫn (iCite)
MEDQUAD = RAW / "medquad" / "MedQuAD-master"         # bộ hỏi đáp y khoa của NIH (benchmark)
BRFSS = RAW / "brfss"                                # khảo sát sức khỏe CDC BRFSS 2024, 2025
NHANES = RAW / "nhanes"                              # khám và xét nghiệm CDC NHANES 08/2021–08/2023
PROCESSED = DATA / "processed"                       # dữ liệu bảng đã làm sạch, dùng chung cho các chương
GRAPH = DATA / "graph"                               # đồ thị đã chuẩn hóa: <nguồn>_nodes.jsonl, <nguồn>_edges.jsonl

RESULTS = ROOT / "results"                           # kết quả thực nghiệm (json, csv)
FIGURES = ROOT / "figures"                           # hình vẽ dùng trong báo cáo
MODELS = ROOT / "models"                             # mô hình đã huấn luyện

for folder in (PROCESSED, GRAPH):
    folder.mkdir(parents=True, exist_ok=True)
