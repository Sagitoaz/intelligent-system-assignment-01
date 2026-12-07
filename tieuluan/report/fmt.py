"""Định dạng số kiểu Việt Nam và dựng bảng Markdown, dùng chung cho mọi chương (tieuluan/chN_*/values.py).

Ví dụ: vn(0.3254) -> "0,325";  vn_int(121056) -> "121.056";  vn_pct(0.032) -> "3,2%".
"""

from __future__ import annotations


def vn(x: float, nd: int = 3) -> str:
    """Số thập phân kiểu Việt Nam: 0,325 (dấu phẩy thập phân)."""
    return f"{x:.{nd}f}".replace(".", ",")


def vn_int(n: int) -> str:
    """Số nguyên kiểu Việt Nam: 121.056 (dấu chấm ngăn cách hàng nghìn)."""
    return f"{int(n):,}".replace(",", ".")


def vn_pct(x: float, nd: int = 1) -> str:
    """Tỉ lệ (0..1) thành phần trăm kiểu Việt Nam: 0,032 -> 3,2%."""
    return f"{100 * x:.{nd}f}%".replace(".", ",")


def md_table(header: list[str], rows: list[list]) -> str:
    """Bảng Markdown từ tiêu đề cột và danh sách dòng; Writer sẽ đổi thành bảng Word."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)
