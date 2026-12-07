"""Dựng file Word báo cáo Project 01: docs/project01/projectThi_CT_07_TrungNT.docx

Thứ tự: bìa PTIT (khung hoa văn) -> mục lục, danh mục hình, bảng, từ viết tắt (trang số La Mã)
        -> các chương trong docs/project01/md/*.md (trang số Ả Rập) -> tài liệu tham khảo -> phụ lục.
Mọi {{v:p....}} / {{t:p....}} trong Markdown được thay bằng số liệu đọc từ project01/report/values.py.

Chạy:  python -m project01.report.build
Sau đó cập nhật mục lục và số trang:  python -m reporting.finalize docs/project01/projectThi_CT_07_TrungNT.docx
"""

from __future__ import annotations

import json
import re

from docx.enum.section import WD_SECTION

from common.paths import ROOT
from project01.report.values import values
from reporting.cover import TEMPLATE
from reporting.docx_writer import Writer, footer_page_number, page_number_format

DOCS = ROOT / "docs" / "project01"
TIEULUAN = ROOT / "docs" / "tieuluan"
CHAPTERS = DOCS / "md"
OUTPUT = DOCS / "projectThi_CT_07_TrungNT.docx"     # tên theo yêu cầu: projectThi_lớp_nhóm_tên

COVER = {
    "kind": "BÁO CÁO PROJECT",
    "subject": "PHÁT TRIỂN HỆ THỐNG THÔNG MINH",
    "title": "Đề tài: Multi-Agent Development for Diabetes – hệ đa agent hỗ trợ sàng lọc và tư vấn bệnh tiểu đường",
    "title_size": 15,
    "rows": [("Giảng viên hướng dẫn:", "PGS.TS. Trần Đình Quế"), ("Sinh viên thực hiện:", "Nguyễn Thành Trung"),
             ("Mã sinh viên:", "B23DCCN861"), ("Lớp:", "D23CTPM01-B"), ("Nhóm lớp – nhóm:", "CT – Nhóm 07")],
    "bottom": ["", "", "", "Hà Nội, tháng 12 năm 2026"],
}
META = {"title": "Multi-Agent Development for Diabetes", "author": "Nguyễn Thành Trung",
        "subject": "Báo cáo Project môn Phát triển Hệ thống Thông minh",
        "keywords": "hệ đa agent, học sâu, Knowledge Graph, Neo4j, RAG, bệnh tiểu đường"}
EXTRA_ABBREVIATIONS = [
    ["MLP", "Multi-Layer Perceptron", "Mạng nơ-ron nhiều lớp"],
    ["AUC", "Area Under the ROC Curve", "Diện tích dưới đường cong ROC"],
    ["ROC", "Receiver Operating Characteristic", "Đường cong đặc trưng hoạt động của bộ phân loại"],
    ["ECE", "Expected Calibration Error", "Sai số hiệu chuẩn kỳ vọng"],
    ["HbA1c", "Glycated hemoglobin A1c", "Huyết sắc tố glycat hóa (đường huyết trung bình 2–3 tháng)"],
    ["NIDDK", "National Institute of Diabetes and Digestive and Kidney Diseases", "Viện Quốc gia về Đái tháo đường, Tiêu hóa và Thận (Hoa Kỳ)"],
    ["API", "Application Programming Interface", "Giao diện lập trình ứng dụng"],
    ["PDF", "Portable Document Format", "Định dạng tài liệu di động"],
]
BASE_ABBREVIATIONS = [
    ["AI", "Artificial Intelligence", "Trí tuệ nhân tạo"], ["DL", "Deep Learning", "Học sâu"],
    ["KG", "Knowledge Graph", "Đồ thị tri thức"], ["KB", "Knowledge Base", "Cơ sở tri thức"],
    ["RAG", "Retrieval-Augmented Generation", "Sinh có truy hồi"], ["LLM", "Large Language Model", "Mô hình ngôn ngữ lớn"],
    ["BM25", "Best Matching 25", "Hàm xếp hạng theo từ khóa"], ["RRF", "Reciprocal Rank Fusion", "Hợp nhất thứ hạng nghịch đảo"],
    ["BRFSS", "Behavioral Risk Factor Surveillance System", "Hệ thống giám sát yếu tố nguy cơ hành vi (CDC)"],
    ["NHANES", "National Health and Nutrition Examination Survey", "Khảo sát khám sức khỏe và dinh dưỡng quốc gia (CDC)"],
    ["MAS", "Multi-Agent System", "Hệ đa agent"], ["RL", "Reinforcement Learning", "Học tăng cường"],
]
ABBREVIATIONS = BASE_ABBREVIATIONS + EXTRA_ABBREVIATIONS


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
    """Ghép danh mục chung của tiểu luận, các tệp refs/*.json của từng chương và (nếu có) danh mục riêng của Project."""
    references = json.loads((TIEULUAN / "references.json").read_text(encoding="utf-8"))
    extra = sorted((TIEULUAN / "refs").glob("*.json")) + [DOCS / "references.json"]
    for path in extra:
        if path.exists():
            for key, text in json.loads(path.read_text(encoding="utf-8")).items():
                references.setdefault(key, text)
    return references


def build() -> None:
    v, t = values()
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
        text = substitute(path.read_text(encoding="utf-8"), v, t)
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
