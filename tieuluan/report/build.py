"""Dựng file Word bản nộp thi của tiểu luận: docs/tieuluan/tieuluanThi_CT_07_TrungNT.docx

Thứ tự: bìa PTIT (khung hoa văn) -> mục lục, danh mục hình, bảng, từ viết tắt (trang số La Mã)
        -> các chương trong docs/tieuluan/md/*.md (trang số Ả Rập) -> tài liệu tham khảo -> phụ lục.
Mọi {{v:...}} / {{t:...}} trong Markdown được thay bằng số liệu thật từ tieuluan/report/values.py.

Chạy:  python -m tieuluan.report.build
Sau đó cập nhật mục lục và số trang:  python -m reporting.finalize docs/tieuluan/tieuluanThi_CT_07_TrungNT.docx
"""

from __future__ import annotations

import json
import re

from docx.enum.section import WD_SECTION

from common.paths import ROOT
from reporting.cover import TEMPLATE
from reporting.docx_writer import Writer, footer_page_number, page_number_format
from tieuluan.report.values import all_values

DOCS = ROOT / "docs" / "tieuluan"
CHAPTERS = DOCS / "md"
REFERENCES = DOCS / "references.json"                # danh mục chung
EXTRA_REFERENCES = DOCS / "refs"                     # mỗi chương có thể thêm tệp refs/chN.json riêng
OUTPUT = DOCS / "tieuluanThi_CT_07_TrungNT.docx"     # tên theo yêu cầu: tieuluanThi_lớp_nhóm_tên

COVER = {
    "kind": "TIỂU LUẬN",
    "subject": "PHÁT TRIỂN HỆ THỐNG THÔNG MINH",
    "title": "Đề tài: Phát triển hệ thống thông minh – từ học máy đến hệ đa agent, "
             "ứng dụng trong y tế (bệnh tiểu đường) và tài chính",
    "title_size": 15,
    "rows": [("Giảng viên hướng dẫn:", "PGS.TS. Trần Đình Quế"), ("Sinh viên thực hiện:", "Nguyễn Thành Trung"),
             ("Mã sinh viên:", "B23DCCN861"), ("Lớp:", "D23CTPM01-B"), ("Nhóm lớp – nhóm:", "CT – Nhóm 07")],
    "bottom": ["", "", "", "Hà Nội, tháng 12 năm 2026"],
}
META = {"title": "Phát triển hệ thống thông minh: từ học máy đến hệ đa agent", "author": "Nguyễn Thành Trung",
        "subject": "Tiểu luận môn Phát triển Hệ thống Thông minh",
        "keywords": "AI, học máy, CNN, RNN, LSTM, Knowledge Graph, Neo4j, RAG, agent, tiểu đường"}
ABBREVIATIONS = [
    ["AI", "Artificial Intelligence", "Trí tuệ nhân tạo"], ["ML", "Machine Learning", "Học máy"],
    ["DL", "Deep Learning", "Học sâu"], ["CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"],
    ["RNN", "Recurrent Neural Network", "Mạng nơ-ron hồi quy"], ["LSTM", "Long Short-Term Memory", "Bộ nhớ dài–ngắn hạn"],
    ["KG", "Knowledge Graph", "Đồ thị tri thức"], ["KB", "Knowledge Base", "Cơ sở tri thức"],
    ["RAG", "Retrieval-Augmented Generation", "Sinh có truy hồi"], ["LLM", "Large Language Model", "Mô hình ngôn ngữ lớn"],
    ["BM25", "Best Matching 25", "Hàm xếp hạng theo từ khóa"], ["RRF", "Reciprocal Rank Fusion", "Hợp nhất thứ hạng nghịch đảo"],
    ["HNSW", "Hierarchical Navigable Small World", "Đồ thị thế giới nhỏ phân tầng (chỉ mục vector)"],
    ["MeSH", "Medical Subject Headings", "Bộ từ khóa y khoa chuẩn của NLM"],
    ["BRFSS", "Behavioral Risk Factor Surveillance System", "Hệ thống giám sát yếu tố nguy cơ hành vi (CDC)"],
    ["NHANES", "National Health and Nutrition Examination Survey", "Khảo sát khám sức khỏe và dinh dưỡng quốc gia (CDC)"],
    ["MAS", "Multi-Agent System", "Hệ đa agent"], ["MDP", "Markov Decision Process", "Quá trình quyết định Markov"],
    ["RL", "Reinforcement Learning", "Học tăng cường"], ["GNN / GCN", "Graph (Convolutional) Neural Network", "Mạng nơ-ron đồ thị (tích chập)"],
]


def substitute(text: str, values: dict, tables: dict) -> str:
    """Thay {{v:tên}} bằng số và {{t:tên}} bằng bảng; báo lỗi nếu còn chỗ giữ chỗ chưa có dữ liệu."""
    def value(m):
        if m.group(1) not in values:
            raise KeyError(f"Thiếu số liệu {{{{v:{m.group(1)}}}}}")
        return str(values[m.group(1)])

    def table(m):
        if m.group(1) not in tables:
            raise KeyError(f"Thiếu bảng {{{{t:{m.group(1)}}}}}")
        return tables[m.group(1)]

    text = re.sub(r"\{\{t:([\w.]+)\}\}", table, text)
    return re.sub(r"\{\{v:([\w.\-]+)\}\}", value, text)


def load_references() -> dict:
    """Ghép danh mục chung với các tệp refs/*.json của từng chương (khóa trùng thì giữ bản trong danh mục chung)."""
    references = json.loads(REFERENCES.read_text(encoding="utf-8"))
    for path in sorted(EXTRA_REFERENCES.glob("*.json")):
        for key, text in json.loads(path.read_text(encoding="utf-8")).items():
            references.setdefault(key, text)
    return references


def build() -> None:
    values, tables = all_values()
    references = load_references()
    files = sorted(CHAPTERS.glob("*.md"))
    w = Writer(references, base_dir=CHAPTERS, meta=META, template=TEMPLATE)
    w.cover(COVER)
    w.front_matter(ABBREVIATIONS)
    main = w.doc.add_section(WD_SECTION.NEW_PAGE)
    footer_page_number(w.doc.sections[0])
    page_number_format(w.doc.sections[0], "lowerRoman", 1)
    footer_page_number(main)
    page_number_format(main, "decimal", 1)
    appendix = ""
    for k, path in enumerate(files):
        text = substitute(path.read_text(encoding="utf-8"), values, tables)
        if "phu_luc" in path.name:
            appendix = text
            continue
        w.markdown(text, first_heading_new_page=k > 0)
    w.references_section(appendix)
    if appendix:
        w.markdown(appendix)
    w.doc.save(OUTPUT)
    print(json.dumps({"docx": str(OUTPUT), "chapters": [p.name for p in files], "references_cited": len(w.cited)},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    build()
