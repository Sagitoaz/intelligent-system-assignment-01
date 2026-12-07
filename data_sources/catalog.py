"""Sinh data/processed/README.md: danh mục mọi bộ dữ liệu CSV (nguồn, năm, giấy phép, số dòng, các cột).

Chạy lại sau khi thêm hoặc cập nhật một bộ dữ liệu:  python -m data_sources.catalog
"""

from __future__ import annotations

import pandas as pd

from common.paths import PROCESSED

# tên file -> (mô tả, nguồn và năm, giấy phép, script tạo ra)
CATALOG = {
    "brfss2025.csv": ("Khảo sát sức khỏe qua điện thoại, mỗi dòng một người trả lời hợp lệ",
                      "CDC BRFSS 2025 (bản mới nhất)", "Công khai (chính phủ Hoa Kỳ)", "data_sources/brfss.py"),
    "brfss2024.csv": ("Như trên, năm 2024 (thiếu câu hỏi huyết áp cao, cholesterol cao); dùng kiểm định theo thời gian",
                      "CDC BRFSS 2024", "Công khai (chính phủ Hoa Kỳ)", "data_sources/brfss.py"),
    "nhanes_2021_2023.csv": ("Người lớn được khám và xét nghiệm máu: HbA1c, đường huyết đói, insulin, huyết áp, mỡ máu",
                             "CDC NHANES 08/2021–08/2023 (chu kỳ mới nhất)", "Công khai (chính phủ Hoa Kỳ)", "data_sources/nhanes.py"),
    "pubmed_diabetes_2024_2026.csv": ("Bài báo khoa học về tiểu đường (tiêu đề, tóm tắt, chủ đề, MeSH)",
                                      "PubMed (NLM), xuất bản 2024–2026", "Siêu dữ liệu công khai của NLM", "neo4j_db/sources/pubmed.py"),
    "pubmed_citations_2024_2026.csv": ("Cặp trích dẫn giữa các bài báo trong tập trên", "NIH iCite (2026)",
                                       "Công khai (CC0)", "neo4j_db/sources/pubmed.py"),
    "medquad_diabetes_qa.csv": ("Cặp hỏi–đáp về tiểu đường từ các trang NIH (dùng đánh giá RAG)", "MedQuAD (2019)",
                                "CC BY 4.0", "neo4j_db/sources/medquad.py"),
    "primekg_diabetes_subgraph.csv": ("Đồ thị con quanh 4 bệnh tiểu đường: thuốc, gen, chống chỉ định, pathway...",
                                      "PrimeKG, Harvard (2023)", "CC BY 4.0", "neo4j_db/sources/primekg.py"),
    "stocks_daily_2015_2026.csv": ("Giá ngày (mở, cao, thấp, đóng, đóng điều chỉnh, khối lượng) và lợi suất log của 14 cổ phiếu "
                                   "lớn Mỹ, chỉ số S&P 500 và 4 cổ phiếu HOSE; cờ bước nhảy vượt biên độ ±7%",
                                   "Yahoo Finance qua yfinance, 01/2015 – 12/2026", "Dữ liệu công khai, chỉ dùng cho học tập",
                                   "tieuluan/ch4_rnn/data.py"),
}


def main() -> None:
    lines = ["# Dữ liệu đã làm sạch (data/processed)", "",
             "Mọi file ở đây là CSV, dùng chung cho các chương tiểu luận và Project 01. Dữ liệu gốc (định dạng XPT của CDC,",
             "XML của MedQuAD, TSV của PrimeKG) chỉ là bộ đệm tạm trong `data/raw/`: các script tự tải lại khi cần nên có thể xóa.",
             "", "| File | Nội dung | Nguồn, năm | Giấy phép | Số dòng | Số cột | Tạo bởi |", "|---|---|---|---|---|---|---|"]
    for name, (what, source, license_, script) in CATALOG.items():
        path = PROCESSED / name
        if path.exists():
            df = pd.read_csv(path, nrows=None, low_memory=False)
            rows = f"{len(df):,}".replace(",", ".")          # số kiểu Việt Nam: 319.444
            lines.append(f"| `{name}` | {what} | {source} | {license_} | {rows} | {df.shape[1]} | `{script}` |")
    lines += ["", "## Các cột", ""]
    for name in CATALOG:
        path = PROCESSED / name
        if path.exists():
            lines.append(f"- **{name}**: " + ", ".join(f"`{c}`" for c in pd.read_csv(path, nrows=0).columns))
    (PROCESSED / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
