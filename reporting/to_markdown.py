"""Xuất bản Markdown đọc được (để học) của một báo cáo, từ cùng nguồn với file Word.

Nói đơn giản: file Word được dựng từ các chương Markdown có chỗ giữ chỗ ({{v:...}}, {{t:...}}) và trích dẫn [@khóa].
Mô-đun này làm đúng các bước điền số liệu và đánh số trích dẫn như bộ dựng Word, rồi ghép tất cả thành MỘT file .md:
số liệu và bảng đã điền, trích dẫn thành [n] kèm danh mục tài liệu tham khảo, câu hỏi thi và câu trả lời có đánh dấu.

Chạy:
    python -m reporting.to_markdown tieuluan      # -> docs/tieuluan/tieuluanThi_CT_07_TrungNT.md
    python -m reporting.to_markdown project01     # -> docs/project01/projectThi_CT_07_TrungNT.md
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from common.paths import ROOT

QUESTION_MARK, ANSWER_MARK = "🔵", "🔴"        # thay cho "tô xanh" và "chữ đỏ" của bản Word


def load(kind: str):
    """Trả về (tên file, thư mục chương, hàm điền số liệu, danh mục tài liệu) của báo cáo `kind`."""
    if kind == "tieuluan":
        from tieuluan.report.build import CHAPTERS, OUTPUT, load_references, substitute
        from tieuluan.report.values import all_values
        v, t = all_values()
        return OUTPUT.with_suffix(".md"), CHAPTERS, (lambda text: substitute(text, v, t)), load_references()
    if kind == "project01":
        from project01.report.build import CHAPTERS, OUTPUT, load_references, substitute
        from project01.report.values import values
        v, t = values()
        return OUTPUT.with_suffix(".md"), CHAPTERS, (lambda text: substitute(text, v, t)), load_references()
    raise SystemExit("Dùng: python -m reporting.to_markdown tieuluan | project01")


class Citations:
    """Đánh số trích dẫn theo thứ tự xuất hiện đầu tiên, giống bộ dựng Word."""

    def __init__(self, references: dict):
        self.references, self.order = references, []

    def number(self, key: str) -> int:
        key = key.strip().lstrip("@")
        if key not in self.references:
            raise KeyError(f"Thiếu tài liệu tham khảo: {key}")
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1

    def resolve(self, text: str) -> str:
        def one(match):
            numbers = sorted({self.number(k) for k in re.split(r"[;,]\s*", match.group(1))})
            return ", ".join(f"[{n}]" for n in numbers)
        return re.sub(r"\[(@[^\]]+)\]", one, text)


def convert(text: str, base: Path, cites: Citations, out_dir: Path) -> str:
    """Đổi cú pháp riêng của bộ dựng Word sang Markdown thông thường."""
    text = cites.resolve(text)

    def block(kind):
        return re.compile(rf"^:::{kind}[ \t]*(\d*)[ \t]*\n(.*?)\n:::[ \t]*$", re.S | re.M)

    text = block("question").sub(
        lambda m: f"> {QUESTION_MARK} **Câu {m.group(1)}.** " + " ".join(s.strip() for s in m.group(2).splitlines() if s.strip()),
        text)
    text = block("answer").sub(lambda m: f"**{ANSWER_MARK} Trả lời**\n\n{m.group(2).strip()}\n\n---", text)

    def image(m):                                           # đường dẫn hình tính lại theo vị trí file .md đầu ra
        target = (base / m.group(2)).resolve()
        rel = Path(__import__("os").path.relpath(target, out_dir)).as_posix()
        return f"![{m.group(1)}]({rel})"
    text = re.sub(r"!\[(.+?)\]\((.+?)\)(?:\{w=[\d.]+\})?", image, text)
    text = re.sub(r"^\$\$(.+?)\$\$\s*\((\d+\.\d+)\)\s*$", r"$$ \1 \\tag{\2} $$", text, flags=re.M)   # số công thức
    text = re.sub(r"^(Bảng\s+[\dA-Z]+\.\d+\..*)\n(?=\|)", r"**\1**\n\n", text, flags=re.M)        # chú thích bảng
    return text


def build(kind: str) -> Path:
    output, chapters, fill, references = load(kind)
    cites = Citations(references)
    body, appendix, contents = [], "", []
    for path in sorted(chapters.glob("*.md")):
        text = convert(fill(path.read_text(encoding="utf-8")), chapters, cites, output.parent)
        if "phu_luc" in path.name:
            appendix = text
            continue
        body.append(text)
    appendix = appendix and cites.resolve(appendix)
    for text in body + [appendix]:
        contents += [f"- {m.group(2)}" if len(m.group(1)) == 1 else f"    - {m.group(2)}"
                     for m in re.finditer(r"^(#{1,2}) (.+)$", text, re.M)]
    refs = "\n\n".join(f"[{i}] {cites.references[k]}" for i, k in enumerate(cites.order, 1))
    title = "Tiểu luận – Phát triển hệ thống thông minh" if kind == "tieuluan" else "Báo cáo Project 01 – Multi-Agent Development for Diabetes"
    head = (f"# {title}\n\nNguyễn Thành Trung – B23DCCN861 – D23CTPM01-B – CT, Nhóm 07 – GVHD: PGS.TS. Trần Đình Quế\n\n"
            f"> Bản Markdown để đọc và học, tạo từ cùng nguồn với file Word. {QUESTION_MARK} = câu hỏi thi, "
            f"{ANSWER_MARK} = câu trả lời.\n\n## Mục lục\n\n" + "\n".join(contents) + "\n\n---\n\n")
    parts = body + ["# TÀI LIỆU THAM KHẢO\n\n" + refs] + ([appendix] if appendix else [])
    output.write_text(head + "\n\n".join(parts) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    for target in sys.argv[1:] or ["tieuluan", "project01"]:
        print(build(target))
