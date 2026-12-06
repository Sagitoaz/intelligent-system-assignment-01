"""Chuyển các chương viết bằng Markdown thành báo cáo Word (.docx) đúng thể thức, dùng chung cho tiểu luận và Project.

Cú pháp Markdown được hỗ trợ (mỗi khối một dòng hoặc một đoạn):
    # Chương   ## Mục   ### Tiểu mục                    tiêu đề (chương mới sang trang)
    ![Hình 5.1. Chú thích.](đường/dẫn.png){w=14}         hình, chú thích đặt dưới, rộng 14 cm
    Bảng 5.1. Chú thích.  (dòng ngay trên bảng |...|)    bảng có chú thích đặt trên
    $$ công thức LaTeX $$ (5.1)                          công thức có đánh số
    > dòng ...                                           khung "Hiểu nhanh" nền xanh nhạt
    ```                                                  khối mã nguồn
    [@khoa]                                              trích dẫn tài liệu tham khảo (đánh số theo thứ tự xuất hiện)
    :::question 19                                       câu hỏi thi: TÔ NỀN XANH
    :::answer                                            câu trả lời: CHỮ ĐỎ (bên trong viết Markdown bình thường)
    :::                                                  đóng khối
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from common.paths import FIGURES

EQUATIONS = FIGURES / "equations"
ANSWER_RED = "C00000"                     # màu chữ của câu trả lời thi
QUESTION_HIGHLIGHT = WD_COLOR_INDEX.TURQUOISE  # màu nền của câu hỏi thi


def render_equation(latex: str, folder: Path = EQUATIONS) -> Path:
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"eq_{hashlib.sha256(latex.encode()).hexdigest()[:12]}.png"
    if not target.exists():
        math_to_image(f"${latex}$", str(target), prop=FontProperties(family="DejaVu Serif", size=13), dpi=300, format="png")
    return target


# =============================================================================================
# Ghi Word
# =============================================================================================
def set_font(target, name="Times New Roman", size=None, bold=None, italic=None, color=None):
    font = target.font
    font.name = name
    if size is not None:
        font.size = Pt(size)
    if bold is not None:
        font.bold = bold
    if italic is not None:
        font.italic = italic
    if color is not None:
        font.color.rgb = RGBColor.from_string(color)
    rpr = target.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


def shade(element_pr, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    element_pr.append(shd)


def add_field(paragraph, instruction, placeholder=""):
    def run_with(child):
        r = OxmlElement("w:r")
        r.append(child)
        paragraph._p.append(r)

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    run_with(begin)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run_with(instr)
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run_with(sep)
    text = OxmlElement("w:t")
    text.text = placeholder
    run_with(text)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run_with(end)


def page_number_format(section, fmt, start=1):
    sectpr = section._sectPr
    pg = sectpr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectpr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def footer_page_number(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    add_field(p, "PAGE", "1")
    for r in p.runs:
        set_font(r, size=11)


class Writer:
    """Bộ ghi Word. base_dir: thư mục gốc để tìm ảnh trong Markdown; meta: tiêu đề, tác giả... của file."""

    def __init__(self, references: dict, base_dir: Path, meta: dict, template: Path | None = None):
        # Tài liệu tạo từ khuôn mặc định (đủ style); bìa PTIT (khung hoa văn + logo) được chép vào đầu nếu có.
        self.doc = Document()
        self.template = template
        self.references = references
        self.base_dir = Path(base_dir)
        self.meta = meta
        self.cited: list[str] = []
        self.color: str | None = None          # khi viết câu trả lời thi, mọi chữ được tô màu này
        self._setup()

    # ---------------------------------------------------------------- styles & page
    def _setup(self):
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Cm(2), Cm(2), Cm(3), Cm(2)
        sec.header_distance, sec.footer_distance = Cm(1.0), Cm(1.0)
        styles = self.doc.styles
        normal = styles["Normal"]
        set_font(normal, size=13)
        pf = normal.paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = 1.3, Pt(6), Pt(0)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.first_line_indent = Cm(1.0)
        pf.widow_control = True
        for name, size, align, before, after, italic in [("Heading 1", 15, WD_ALIGN_PARAGRAPH.CENTER, 0, 18, False),
                                                         ("Heading 2", 13.5, WD_ALIGN_PARAGRAPH.LEFT, 12, 6, False),
                                                         ("Heading 3", 13, WD_ALIGN_PARAGRAPH.LEFT, 8, 4, True)]:
            st = styles[name]
            set_font(st, size=size, bold=True, italic=italic, color="000000")
            st.paragraph_format.alignment = align
            st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
            st.paragraph_format.first_line_indent = Cm(0)
            st.paragraph_format.line_spacing = 1.15
            st.paragraph_format.keep_with_next = True
        for name, italic in (("CaptionFigure", True), ("CaptionTable", False)):
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = normal
            set_font(st, size=12, italic=italic)
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.paragraph_format.first_line_indent = Cm(0)
            st.paragraph_format.line_spacing = 1.1
            st.paragraph_format.space_before = Pt(3) if name == "CaptionFigure" else Pt(8)
            st.paragraph_format.space_after = Pt(10) if name == "CaptionFigure" else Pt(4)
            if name == "CaptionTable":
                st.paragraph_format.keep_with_next = True
        code = styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
        code.base_style = normal
        set_font(code, name="Consolas", size=9)
        code.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        code.paragraph_format.first_line_indent = Cm(0)
        code.paragraph_format.left_indent = Cm(0.2)
        code.paragraph_format.line_spacing = 1.0
        code.paragraph_format.space_before, code.paragraph_format.space_after = Pt(2), Pt(8)
        front = styles.add_style("FrontTitle", WD_STYLE_TYPE.PARAGRAPH)
        front.base_style = normal
        set_font(front, size=14, bold=True)
        front.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        front.paragraph_format.first_line_indent = Cm(0)
        front.paragraph_format.space_after = Pt(12)
        lb = styles["List Bullet"]
        set_font(lb, size=13)
        lb.paragraph_format.first_line_indent = Cm(-0.5)
        lb.paragraph_format.left_indent = Cm(1.0)
        lb.paragraph_format.line_spacing = 1.3
        lb.paragraph_format.space_after = Pt(3)
        for toc_level in (1, 2, 3):
            try:
                st = styles[f"TOC {toc_level}"]
            except KeyError:
                st = styles.add_style(f"TOC {toc_level}", WD_STYLE_TYPE.PARAGRAPH)
            set_font(st, size=13, bold=(toc_level == 1))
            st.paragraph_format.first_line_indent = Cm(0)
            st.paragraph_format.left_indent = Cm(0.6 * (toc_level - 1))
            st.paragraph_format.space_after = Pt(2)
            st.paragraph_format.line_spacing = 1.15
        for key in ("title", "author", "subject", "keywords"):
            setattr(self.doc.core_properties, key, self.meta.get(key, ""))

    # ---------------------------------------------------------------- inline text
    def cite(self, keys: list[str]) -> str:
        numbers = []
        for key in keys:
            key = key.strip().lstrip("@")
            if key not in self.references:
                raise KeyError(f"Thiếu tài liệu tham khảo: {key}")
            if key not in self.cited:
                self.cited.append(key)
            numbers.append(self.cited.index(key) + 1)
        numbers = sorted(set(numbers))
        parts, start = [], None
        for i, n in enumerate(numbers):           # gộp dãy liên tiếp thành [3]–[5]
            if start is None:
                start = n
            if i == len(numbers) - 1 or numbers[i + 1] != n + 1:
                parts.append(f"[{start}]" if start == n else (f"[{start}], [{n}]" if n == start + 1 else f"[{start}]–[{n}]"))
                start = None
        return ", ".join(parts)

    def resolve_citations(self, text: str) -> str:
        return re.sub(r"\[(@[^\]]+)\]", lambda m: self.cite(re.split(r"[;,]\s*", m.group(1))), text)

    def inline(self, paragraph, text, size=None, italic=None):
        text = self.resolve_citations(text)
        pattern = r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|\*[^*\s][^*]*?\*|`[^`]+`)"
        for piece in re.split(pattern, text):
            if not piece:
                continue
            if piece.startswith("[") and "](" in piece:
                m = re.match(r"\[([^\]]+)\]\((.+)\)", piece)
                self.hyperlink(paragraph, m[1], m[2], size)
                continue
            if piece.startswith("**") and piece.endswith("**"):
                run = paragraph.add_run(piece[2:-2])
                run.bold = True
            elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
                run = paragraph.add_run(piece[1:-1])
                run.italic = True
            elif piece.startswith("`") and piece.endswith("`"):
                run = paragraph.add_run(piece[1:-1])
                set_font(run, name="Consolas", size=(size or 13) - 2.5, color=self.color)
                continue
            else:
                run = paragraph.add_run(piece)
            if size:
                run.font.size = Pt(size)
            if italic:
                run.italic = True
            if self.color:
                run.font.color.rgb = RGBColor.from_string(self.color)

    def hyperlink(self, paragraph, label, url, size=None):
        from docx.opc.constants import RELATIONSHIP_TYPE as RT

        rel = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
        link = OxmlElement("w:hyperlink")
        link.set(qn("r:id"), rel)
        run = OxmlElement("w:r")
        props = OxmlElement("w:rPr")
        color = OxmlElement("w:color")
        color.set(qn("w:val"), "1F4E79")
        props.append(color)
        if size:
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), str(int(size * 2)))
            props.append(sz)
        run.append(props)
        t = OxmlElement("w:t")
        t.text = label
        t.set(qn("xml:space"), "preserve")
        run.append(t)
        link.append(run)
        paragraph._p.append(link)

    # ---------------------------------------------------------------- blocks
    def paragraph(self, text, style=None, align=None, indent=True):
        p = self.doc.add_paragraph(style=style)
        if align is not None:
            p.alignment = align
        if not indent:
            p.paragraph_format.first_line_indent = Cm(0)
        self.inline(p, text)
        return p

    def heading(self, text, level, new_page=False):
        p = self.doc.add_heading(level=level)
        p.paragraph_format.page_break_before = new_page
        run = p.add_run(text)
        set_font(run, size={1: 15, 2: 13.5, 3: 13}[level], bold=True, italic=(level == 3), color="000000")
        return p

    def picture(self, path: Path, caption: str, width_cm: float = 15.5):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self.caption(caption, "CaptionFigure")

    def caption(self, text, style):
        p = self.doc.add_paragraph(style=style)
        m = re.match(r"^((?:Hình|Bảng)\s+[\dA-Z]+\.\d+\.)\s*(.*)$", text)
        if m:
            label = p.add_run(m[1] + " ")
            label.bold = True
            label.italic = False
            self.inline(p, m[2])
        else:
            self.inline(p, text)
        return p

    def equation(self, latex: str, number: str | None):
        path = render_equation(latex)
        from PIL import Image

        with Image.open(path) as im:
            width_in, height_in = im.width / 300, im.height / 300
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.space_before, pf.space_after, pf.line_spacing = Pt(4), Pt(6), 1.0
        pf.tab_stops.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        # Giới hạn bề rộng để công thức (căn giữa tại 8 cm) không đè lên số thứ tự căn phải tại 16 cm
        p.add_run().add_picture(str(path), width=Inches(min(width_in, 5.2)))
        if number:
            p.add_run(f"\t({number})")

    def code(self, lines):
        p = self.doc.add_paragraph(style="CodeBlock")
        shade(p._p.get_or_add_pPr(), "F3F3F1")
        for i, line in enumerate(lines):
            if i:
                p.add_run().add_break()
            run = p.add_run(line)
            set_font(run, name="Consolas", size=9, color=self.color)

    def callout(self, lines):
        table = self.doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = table.cell(0, 0)
        tcpr = cell._tc.get_or_add_tcPr()
        shade(tcpr, "EEF4FC")
        borders = OxmlElement("w:tcBorders")
        for edge, val, size, color in (("left", "single", "24", "2A78D6"), ("top", "nil", "0", "auto"),
                                       ("bottom", "nil", "0", "auto"), ("right", "nil", "0", "auto")):
            b = OxmlElement(f"w:{edge}")
            b.set(qn("w:val"), val)
            b.set(qn("w:sz"), size)
            b.set(qn("w:color"), color)
            borders.append(b)
        tcpr.append(borders)
        cell.width = Cm(16)
        first = True
        for line in lines:
            p = cell.paragraphs[0] if first else cell.add_paragraph()
            first = False
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.space_after = Pt(3)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            self.inline(p, line, size=12)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)
        spacer.paragraph_format.line_spacing = 0.6

    def table(self, rows, caption=None):
        if caption:
            self.caption(caption, "CaptionTable")
        ncols = max(len(r) for r in rows)
        table = self.doc.add_table(rows=len(rows), cols=ncols)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        lengths = np.array([[len(re.sub(r"\[@[^\]]+\]|\*", "", c)) for c in (r + [""] * (ncols - len(r)))] for r in rows])
        weights = np.clip(np.sqrt(lengths.max(axis=0) + 4), 2.2, None)
        widths = weights / weights.sum() * 16.0
        numeric = re.compile(r"^[−\-+]?[\d.,]+%?( ± [\d.,]+%?)?( \[[−\d.,; ]+\])?$|^—$|^[\d/]+$")
        for i, row in enumerate(rows):
            for j in range(ncols):
                value = row[j] if j < len(row) else ""
                cell = table.cell(i, j)
                cell.width = Cm(widths[j])
                p = cell.paragraphs[0]
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(1), Pt(1)
                p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if (i == 0 or (j > 0 and numeric.match(value.strip())))
                               else WD_ALIGN_PARAGRAPH.LEFT)
                self.inline(p, value, size=10.5)
                if i == 0:
                    for run in p.runs:
                        run.bold = True
                    shade(cell._tc.get_or_add_tcPr(), "DCE6F2")
            tr_pr = table.rows[i]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
        header = OxmlElement("w:tblHeader")
        table.rows[0]._tr.get_or_add_trPr().append(header)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = 0.8

    # ---------------------------------------------------------------- câu hỏi thi
    def exam_question(self, number: str, text: str) -> None:
        """Câu hỏi thi: in đậm "Câu N." và TÔ NỀN XANH toàn bộ câu hỏi, đúng yêu cầu của thầy."""
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(10), Pt(4)
        p.paragraph_format.keep_with_next = True
        label = p.add_run(f"Câu {number}. " if number else "")
        label.bold = True
        self.inline(p, text)
        for run in p.runs:
            run.font.highlight_color = QUESTION_HIGHLIGHT

    def exam_answer(self, markdown_text: str) -> None:
        """Câu trả lời thi: viết Markdown bình thường nhưng mọi chữ màu ĐỎ."""
        self.color = ANSWER_RED
        try:
            self.markdown(markdown_text)
        finally:
            self.color = None

    # ---------------------------------------------------------------- markdown body
    def markdown(self, text, first_heading_new_page=True):
        lines = text.splitlines()
        i, first_h1 = 0, True
        while i < len(lines):
            line = lines[i].rstrip()
            s = line.strip()
            if not s or s.startswith("<!--"):
                i += 1
                continue
            if s.startswith("```"):
                i += 1
                block = []
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    block.append(lines[i].rstrip("\n"))
                    i += 1
                self.code(block)
                i += 1
                continue
            if s.startswith(":::question") or s.startswith(":::answer"):
                kind, label = s[3:].split(" ", 1)[0], s[3:].partition(" ")[2].strip()
                i += 1
                block = []
                while i < len(lines) and lines[i].strip() != ":::":
                    block.append(lines[i])
                    i += 1
                i += 1
                self.exam_question(label, " ".join(b.strip() for b in block if b.strip())) if kind == "question" \
                    else self.exam_answer("\n".join(block))
                continue
            m = re.match(r"^\$\$(.+)\$\$\s*(?:\((\d+\.\d+)\))?\s*$", s)
            if m:
                self.equation(m[1].strip(), m[2])
                i += 1
                continue
            m = re.match(r"^!\[(.+?)\]\((.+?)\)(?:\{w=([\d.]+)\})?\s*$", s)
            if m:
                path = (self.base_dir / m[2]).resolve()
                if not path.exists():
                    raise FileNotFoundError(path)
                self.picture(path, m[1], float(m[3]) if m[3] else 15.5)
                i += 1
                continue
            if re.match(r"^Bảng\s+[\dA-Z]+\.\d+\.", s) and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
                caption = s
                i += 1
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                        rows.append(cells)
                    i += 1
                self.table(rows, caption)
                continue
            if s.startswith("|"):
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                        rows.append(cells)
                    i += 1
                self.table(rows)
                continue
            if s.startswith(">"):
                block = []
                while i < len(lines) and lines[i].strip().startswith(">"):
                    block.append(lines[i].strip()[1:].strip())
                    i += 1
                self.callout([b for b in block if b])
                continue
            m = re.match(r"^(#{1,3})\s+(.*)$", s)
            if m:
                level = len(m[1])
                new_page = level == 1 and (not first_h1 or first_heading_new_page)
                if level == 1:
                    first_h1 = False
                self.heading(m[2], level, new_page=new_page)
                i += 1
                continue
            if re.match(r"^[-*]\s+", s):
                p = self.doc.add_paragraph(style="List Bullet")
                self.inline(p, re.sub(r"^[-*]\s+", "", s))
                i += 1
                continue
            m = re.match(r"^(\d+)\.\s+(.*)$", s)
            if m:
                p = self.doc.add_paragraph()
                p.paragraph_format.first_line_indent = Cm(-0.6)
                p.paragraph_format.left_indent = Cm(1.1)
                p.paragraph_format.space_after = Pt(3)
                self.inline(p, f"{m[1]}. {m[2]}")
                i += 1
                continue
            block = [s]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||```|!\[|[-*]\s|>|\$\$|\d+\.\s|Bảng\s+\d|:::)", lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            self.paragraph(" ".join(block))

    # ---------------------------------------------------------------- front & back matter
    def cover(self, info: dict):
        """Điền trang bìa vào khuôn PTIT (xem reporting/cover.py để biết các trường của info)."""
        from reporting.cover import fill_cover, insert_cover
        self.doc.sections[0].different_first_page_header_footer = True     # trang bìa không đánh số
        insert_cover(self.doc, self.template)
        fill_cover(self.doc, info)
        # Style Normal của báo cáo (thụt 1 cm, căn đều) không được áp lên bìa: chữ bìa căn giữa, bảng căn trái.
        for p in self.doc.paragraphs:
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        table = self.doc.tables[0]
        table.autofit = False
        grid = table._tbl.tblGrid
        for col, width in zip(grid.findall(qn("w:gridCol")), (Cm(6.0), Cm(6.5))):
            col.set(qn("w:w"), str(int(width.twips)))
        for row in table.rows:
            for cell, width in zip(row.cells, (Cm(6.0), Cm(6.5))):
                cell.width = width
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.space_after = Pt(3)
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def front_matter(self, abbreviations):
        for title, instruction in (("MỤC LỤC", 'TOC \\o "1-3" \\h \\z \\u'),
                                   ("DANH MỤC HÌNH VẼ", 'TOC \\h \\z \\t "CaptionFigure,1"'),
                                   ("DANH MỤC BẢNG BIỂU", 'TOC \\h \\z \\t "CaptionTable,1"')):
            p = self.doc.add_paragraph(title, style="FrontTitle")
            p.paragraph_format.page_break_before = True
            field = self.doc.add_paragraph()
            field.paragraph_format.first_line_indent = Cm(0)
            add_field(field, instruction, "Mở file bằng Microsoft Word và nhấn F9 để cập nhật.")
        p = self.doc.add_paragraph("DANH MỤC TỪ VIẾT TẮT", style="FrontTitle")
        p.paragraph_format.page_break_before = True
        self.table([["Viết tắt", "Tiếng Anh", "Nghĩa tiếng Việt"]] + abbreviations)

    def references_section(self, following_text=""):
        # Phụ lục nằm sau danh mục nhưng nguồn của nó vẫn cần có trong danh mục.
        self.resolve_citations(following_text)
        self.heading("TÀI LIỆU THAM KHẢO", 1, new_page=True)
        for n, key in enumerate(self.cited, 1):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = Cm(-1.0)
            pf.left_indent = Cm(1.0)
            pf.line_spacing = 1.15
            pf.space_after = Pt(4)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.add_run(f"[{n}]\t").font.size = Pt(12)
            pf.tab_stops.add_tab_stop(Cm(1.0))
            self.inline(p, self.references[key], size=12)
