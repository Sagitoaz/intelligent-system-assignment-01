"""Trang bìa chuẩn PTIT (khung hoa văn + logo) dùng cho tiểu luận và Project.

Khuôn bìa reporting/templates/bia_ptit.docx được tạo MỘT LẦN từ bìa mẫu của sinh viên (môn PTTK) bằng hàm
make_template(): giữ khung viền hoa văn (ảnh neo cả trang), logo PTIT, đường kẻ và bảng thông tin;
xóa toàn bộ nội dung phía sau bìa. Mỗi lần dựng báo cáo, fill_cover() điền chữ mới vào khuôn này.

Tạo lại khuôn (chỉ khi cần):  python -m reporting.cover "<đường dẫn bìa mẫu.docx>"
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from docx import Document
from docx.opc.packuri import PackURI
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

TEMPLATE = Path(__file__).resolve().parent / "templates" / "bia_ptit.docx"

# Vị trí các đoạn chữ trên bìa mẫu (thứ tự đoạn văn trong file)
P_KIND, P_SUBJECT, P_TITLE, P_BOTTOM = 10, 11, 13, 27
COVER_END = 36          # đoạn đầu tiên KHÔNG thuộc bìa (tiêu đề chương đầu của báo cáo mẫu)


def make_template(source: Path) -> None:
    """Cắt bìa mẫu: giữ phần tử thân văn bản trước đoạn COVER_END, xóa phần còn lại (trừ thiết lập trang)."""
    doc = Document(str(source))
    body = doc.element.body
    first_after = doc.paragraphs[COVER_END]._p
    remove, seen = [], False
    for el in list(body):
        if el is first_after:
            seen = True
        if seen and not el.tag.endswith("}sectPr"):
            remove.append(el)
    for el in remove:
        body.remove(el)
    TEMPLATE.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(TEMPLATE))
    print("Đã tạo khuôn bìa", TEMPLATE)


def insert_cover(doc, template: Path = TEMPLATE) -> None:
    """Chép toàn bộ phần bìa (đoạn văn, bảng, ảnh khung và logo) từ khuôn vào đầu tài liệu `doc`.

    Ảnh trong Word được tham chiếu bằng mã quan hệ (r:embed="rId5"); khi chép sang tài liệu khác phải thêm
    ảnh vào tài liệu đích và đổi mã cho khớp, nếu không ảnh sẽ bị mất.
    """
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml.ns import qn
    source = Document(str(template))
    body = doc.element.body
    anchor = body[0] if len(body) else None
    paragraph_index = -1
    for el in list(source.element.body):
        if el.tag.endswith("}sectPr") or el.tag.endswith("}sdt"):   # bỏ thiết lập trang và khối mục lục cũ của file mẫu
            continue
        if el.tag.endswith("}p"):
            paragraph_index += 1
            if paragraph_index >= P_BOTTOM + 5:              # đoạn trống và dấu ngắt trang thừa sau khối chữ cuối bìa
                continue
        el = copy.deepcopy(el)
        for blip in el.iter(qn("a:blip")):                  # ảnh: khung hoa văn, logo
            old = blip.get(qn("r:embed"))
            part = source.part.related_parts[old]
            if not str(part.partname).startswith("/word/media/image9"):
                # Ảnh của bìa mang số 901, 902... để không trùng với ảnh báo cáo (image1.png, image2.png...),
                # và được đăng ký vào danh sách ảnh của tài liệu đích để lần đánh số sau biết là đã dùng.
                image_parts = doc.part.package.image_parts
                part.partname = PackURI(f"/word/media/image{901 + len(image_parts)}.{part.partname.ext}")
                image_parts.append(part)
            blip.set(qn("r:embed"), doc.part.relate_to(part, RT.IMAGE))
        for node in el.iter():
            for attr in (qn("r:id"), qn("r:link")):
                if node.get(attr) and node.get(attr) in source.part.rels:
                    rel = source.part.rels[node.get(attr)]
                    if rel.is_external:
                        node.set(attr, doc.part.relate_to(rel.target_ref, rel.reltype, is_external=True))
        if anchor is not None:
            anchor.addprevious(el)
        else:
            body.append(el)


def set_text(paragraph, text: str, size: float | None = None, bold: bool | None = None) -> None:
    """Thay chữ của một đoạn nhưng giữ định dạng (phông, cỡ, đậm) của lượt chữ đầu tiên."""
    runs = paragraph.runs
    if not runs:
        run = paragraph.add_run(text)
    else:
        run = runs[0]
        run.text = text
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def fill_cover(doc, info: dict) -> None:
    """Điền bìa. info: kind (TIỂU LUẬN...), subject, title, rows [(nhãn, giá trị)], bottom [dòng cuối bìa]."""
    ps = doc.paragraphs
    set_text(ps[P_KIND], info["kind"])
    set_text(ps[P_SUBJECT], info["subject"])
    set_text(ps[P_TITLE], info["title"], size=info.get("title_size"))
    # Bảng thông tin: dùng hàng đầu tiên làm mẫu định dạng, dựng lại đủ số hàng cần thiết
    table = doc.tables[0]
    template_row = copy.deepcopy(table.rows[0]._tr)
    for row in list(table.rows):
        row._tr.getparent().remove(row._tr)
    for label, value in info["rows"]:
        tr = copy.deepcopy(template_row)
        table._tbl.append(tr)
        cells = table.rows[-1].cells
        set_text(cells[0].paragraphs[0], label, bold=True)
        set_text(cells[1].paragraphs[0], value, bold=False)
        for cell, width in zip(cells, (Cm(6.0), Cm(6.5))):     # căn trái, cột đủ rộng để nhãn không xuống dòng
            cell.width = width
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
    # Các dòng cuối bìa (5 đoạn của bìa mẫu): điền lần lượt, đoạn thừa để trống
    for k in range(5):
        set_text(ps[P_BOTTOM + k], info["bottom"][k] if k < len(info["bottom"]) else "")


if __name__ == "__main__":
    make_template(Path(sys.argv[1]))
