"""Đánh lại số thứ tự hình và bảng trong các chương Markdown sau khi chèn nội dung mới.

Nói đơn giản: khi thêm một hình ở giữa chương, mọi hình phía sau phải lùi một số và mọi chỗ nhắc tới chúng phải đổi theo.
Mô-đun đọc chú thích theo thứ tự xuất hiện, lập bảng "số cũ → số mới" rồi thay đồng thời ở mọi chương
và trong các đoạn nhận xét do mã sinh ra. Khi chèn hình mới, đặt tạm một số chưa dùng (ví dụ Hình 2.91) rồi chạy lệnh này.

Chạy:  python -m reporting.renumber tieuluan | project01
"""

from __future__ import annotations

import re
import sys

from common.paths import ROOT

SCOPE = {"tieuluan": (ROOT / "docs/tieuluan/md", [ROOT / "tieuluan"]), "project01": (ROOT / "docs/project01/md", [ROOT / "project01/report"])}
CAPTION = re.compile(r"^(?:!\[)?(Hình|Bảng) (\d)\.(\d+)\. ", re.M)


def main(kind: str) -> None:
    folder, code = SCOPE[kind]
    chapters = {p: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}
    new, count = {}, {}
    for text in chapters.values():
        for label, chapter, number in CAPTION.findall(text):
            key = (label, chapter, number)
            if key in new:
                raise SystemExit(f"Trùng chú thích {label} {chapter}.{number}")
            count[label, chapter] = count.get((label, chapter), 0) + 1
            new[key] = str(count[label, chapter])

    def one(m):
        first = new.get((m[1], m[2], m[3]), m[3])
        tail = re.sub(r"(\d)\.(\d+)", lambda t: f"{t[1]}.{new.get((m[1], t[1], t[2]), t[2])}", m[4] or "")
        return f"{m[1]} {m[2]}.{first}{tail}"

    ref = re.compile(r"(Hình|Bảng) (\d)\.(\d+)((?:–\d\.\d+)?)")
    files = list(chapters) + [p for root in code for p in root.rglob("*.py")]
    for p in files:
        old = p.read_text(encoding="utf-8")
        text = ref.sub(one, old)
        if text != old:
            p.write_text(text, encoding="utf-8", newline="\n")
    print({f"{k[0]} {k[1]}.x": n for k, n in sorted(count.items())})
    known = {(k[0], k[1], v) for k, v in new.items()}
    for p in chapters:
        for m in ref.finditer(p.read_text(encoding="utf-8")):
            if (m[1], m[2], m[3]) not in known:
                print("Không có chú thích cho", m[0], "trong", p.name)


if __name__ == "__main__":
    main(sys.argv[1])
