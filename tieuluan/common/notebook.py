"""Tiện ích dựng notebook từ danh sách ô (giải thích + mã) rồi chạy Run All, dùng cho mọi chương.

Mỗi notebook được sinh bằng script (không sửa tay) để luôn khớp với mã nguồn thật trong repo.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def build_notebook(cells: list[tuple[str, str]], path: Path, timeout: int = 1800, run: bool = True) -> Path:
    """cells: danh sách ("md" | "code", nội dung). Ghi notebook ra `path` và (tùy chọn) chạy toàn bộ."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, source in cells:
        source = source.strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source))
    path.parent.mkdir(parents=True, exist_ok=True)
    if run:
        root = Path(__file__).resolve().parents[2]
        NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(root)}}).execute()
    nbformat.write(nb, str(path))
    return path
