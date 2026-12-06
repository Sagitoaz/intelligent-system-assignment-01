"""Mở báo cáo bằng Microsoft Word để cập nhật mục lục, danh mục hình/bảng và số trang (Word mới tính được trang).

Chạy:  python -m reporting.finalize <file.docx> [--pdf]
       --pdf  xuất thêm bản PDF cùng tên, cùng thư mục (ví dụ tieuluanThi_CT_07_TrungNT.pdf)
Luôn đóng Word sau khi chạy (kể cả khi lỗi) để không để lại tiến trình Word chạy ngầm.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def finalize(path: Path, pdf: bool = False) -> None:
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(path.resolve()))
        doc.Fields.Update()
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Repaginate()
        pages = doc.ComputeStatistics(2)               # 2 = số trang
        doc.Save()
        if pdf:
            doc.ExportAsFixedFormat(str(path.with_suffix(".pdf").resolve()), 17)   # 17 = PDF
        doc.Close(False)
        print(f"Đã cập nhật {path.name}: {pages} trang" + (" (+ PDF)" if pdf else ""))
    finally:
        word.Quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docx", type=Path)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    finalize(args.docx, args.pdf)
