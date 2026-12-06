"""Biến các file PDF nguồn của KB tiểu đường thành các đoạn (passage) để RAG và Neo4j dùng chung với kho 492 đoạn từ web.

NÓI ĐƠN GIẢN (đây là chỗ trả lời ý "tạo nguồn từ 3 link + PDF" của thầy):
  - RAG không đọc được cả cuốn PDF một lần; phải cắt thành các đoạn ngắn (~50-150 từ), mỗi đoạn là một "mảnh tri thức" có thể trích dẫn.
  - Script này: mở từng PDF -> lấy chữ từng trang -> bỏ rác (số trang, số điện thoại, mục lục, trang danh mục tài liệu tham khảo) -> gom thành đoạn
    -> ghi ra file jsonl (mỗi dòng một đoạn).
  - Các đoạn PDF có cùng định dạng với đoạn từ web nên được đối xử như nhau; chỉ khác trường "source_type": "pdf" và "page" (số trang) để biết trích từ đâu.
  - Có thể kiểm tra: mở artifacts/diabetes_pdf_passages.jsonl, so với PDF gốc.

Chạy: python project01/train/build_pdf_corpus.py   (không cần mạng nếu các PDF đã nằm trong data/project01/)

Ba nguồn PDF (đều là tài liệu công khai của chính phủ Hoa Kỳ, tải từ niddk.nih.gov; danh sách ở biến SOURCES bên dưới):
    1. "4 Steps to Manage Your Diabetes for Life"                              (NIDDK, 20 trang)   data/project01/niddk_4_steps_manage_diabetes.pdf
    2. "What I need to know about Eating and Diabetes"                         (NIDDK, 52 trang)   data/project01/niddk_eating_and_diabetes.pdf
    3. "Guiding Principles for the Care of People with or at Risk for Diabetes" (NDEP/NIDDK, 83 trang) data/project01/ndep_guiding_principles.pdf
Nếu một file thiếu, script tự tải từ địa chỉ trong SOURCES (User-Agent chung, không gửi thông tin cá nhân).

Đọc : các file PDF ở trên (PyMuPDF trích chữ từng trang).
Ghi : project01/artifacts/diabetes_pdf_passages.jsonl - mỗi dòng 1 đoạn, cùng lược đồ với data/chapter04/diabetes_corpus.jsonl
      (id, text, title, section, source_url, source_org, domain, language, accessed) cộng thêm "source_type": "pdf" và "page": số trang.
      id có dạng "<tiền tố nguồn>:<số thứ tự>", ví dụ "niddk-4steps-pdf:0". Nguồn 1 luôn đứng đầu file nên id của nó không đổi khi thêm nguồn mới.
Tách đoạn: gom các khối chữ của mỗi trang thành đoạn ~40-150 từ, không cắt ngang khối; bỏ đầu/chân trang lặp lại, trang tài liệu tham khảo và đoạn quá ngắn.
Được dùng bởi: mas/kb.py (load_rows), mas/ask.py (load_corpus), train/build_kg.py (xuất Cypher có nút nguồn PDF).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data", "project01")
OUT = os.path.join(ROOT, "project01", "artifacts", "diabetes_pdf_passages.jsonl")
# Mỗi nguồn: prefix = tiền tố id đoạn; title = tên hiển thị; url = địa chỉ gốc (cũng là link nguồn của đoạn); path = nơi lưu file PDF; org = tổ chức phát hành.
# THỨ TỰ QUAN TRỌNG: nguồn đầu tiên phải giữ nguyên để id "niddk-4steps-pdf:N" (đã được liên kết bằng chứng trong KB) không bị đổi.
SOURCES = [
    dict(prefix="niddk-4steps-pdf", org="NIDDK", title="4 Steps to Manage Your Diabetes for Life",
         url=("https://www.niddk.nih.gov/-/media/Files/Health-Information/Health-Professionals/Diabetes/"
              "health-care-professionals/4StepsToManageDiabetes-English_508.pdf"),
         path=os.path.join(DATA, "niddk_4_steps_manage_diabetes.pdf")),
    dict(prefix="niddk-eating-pdf", org="NIDDK", title="What I need to know about Eating and Diabetes",
         url="https://www.niddk.nih.gov/-/media/Files/Diabetes/Eating_Diabetes_508.pdf",
         path=os.path.join(DATA, "niddk_eating_and_diabetes.pdf")),
    dict(prefix="ndep-principles-pdf", org="NIDDK", title="Guiding Principles for the Care of People with or at Risk for Diabetes",
         url=("https://www.niddk.nih.gov/-/media/Files/Health-Information/Health-Professionals/Diabetes/"
              "health-care-professionals/Guiding-Principles.pdf"),
         path=os.path.join(DATA, "ndep_guiding_principles.pdf")),
]
MIN_WORDS, MAX_WORDS = 40, 150
# Đoạn bị bỏ cả đoạn: chân trang nhà xuất bản và mục lục (nguồn 1); trang bìa sau "...is a service of the National Institute..." chỉ có địa chỉ liên hệ (nguồn 2).
# Cụm "service of the National Institute" cũng là mẫu kb.load_passages đang lọc, nên bỏ ngay từ đây để mọi nơi đọc kho cùng ra một số đoạn.
SKIP_TEXT = re.compile(r"(provided as a service|service of the National Institute|Step 1: Learn about diabetes \d+ Step 2)", re.I)
# Dòng "rác" bị bỏ: số trang, hotline, địa chỉ web, tên tổ chức in lặp ở đầu/chân trang, tiêu đề chạy ở đầu mỗi trang của nguồn 3.
NOISE = re.compile(r"(^\d+$|^national diabetes education program|^1-800|^www\.|^ndep|^niddk|^nih publication|^\W+$|"
                   r"^guiding principles for the care of people)", re.I)
# Tiêu đề chạy "6 GUIDING PRINCIPLES FOR THE CARE OF ... DIABETES |" nằm dính ở ĐẦU khối chữ đầu tiên của mỗi trang (nguồn 3): cắt riêng phần này, giữ phần chữ phía sau.
HEADER = re.compile(r"^\d*\s*GUIDING PRINCIPLES FOR THE CARE OF PEOPLE WITH OR AT RISK FOR DIABETES\s*\|?\s*", re.I)
# Trang "tài liệu tham khảo": nhiều dòng dạng "12.  Tên TÁC GIẢ AB, Tên Khác CD, et al." -> không phải kiến thức nên bỏ cả trang.
CITATION = re.compile(r"^\s*\d{1,3}\.\s+[A-ZÀ-Ý][\w'’-]+(?: [A-Z][\w'’-]+)?\s+[A-Z]{1,3}\b[,.]", re.M)
# Trang mở đầu của nguồn 3 (đơn vị bảo trợ, cảm ơn, mục lục): không phải nội dung chuyên môn.
SKIP_HEAD = re.compile(r"^\s*\d*\s*(supporting organizations|acknowledgments|references)\b", re.I)


def ensure_pdf(src: dict) -> None:
    """Tải PDF về nếu chưa có (kiểm tra đúng là PDF bằng 4 byte đầu: mọi file PDF thật đều bắt đầu bằng "%PDF")."""
    if os.path.isfile(src["path"]):
        return
    os.makedirs(os.path.dirname(src["path"]), exist_ok=True)
    req = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0 (educational coursework)"})
    data = urllib.request.urlopen(req, timeout=90).read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError("URL không trả về file PDF: " + src["url"])
    with open(src["path"], "wb") as f:
        f.write(data)


def clean(text: str) -> str:
    """Gộp khoảng trắng, đổi ký tự gạch đầu dòng lạ của PDF (thường thành �) thành dấu gạch ngang, nối từ bị ngắt dòng.
    Nói đơn giản: chữ lấy từ PDF hay bị xuống dòng giữa chừng và có ký tự lạ; hàm này "làm sạch" để thành câu liền mạch."""
    text = text.replace("�", "-").replace("•", "-").replace("\xa0", " ")
    text = re.sub(r"-\s*\n\s*", "", text) if re.search(r"[a-z]-\n[a-z]", text) else text
    return re.sub(r"\s+", " ", text).strip()


def is_skipped_page(page) -> bool:
    """True nếu cả trang là trang tham khảo/cảm ơn (không có kiến thức để trích). Nói đơn giản: trang chỉ liệt kê tên tác giả bài báo thì bỏ."""
    raw = page.get_text()
    return bool(SKIP_HEAD.search(raw.strip()[:80])) or len(CITATION.findall(raw)) >= 3


def page_paragraphs(page) -> list[str]:
    """Trả về các khối chữ của một trang theo thứ tự đọc (PyMuPDF 'blocks'), bỏ khối nhiễu.
    Nói đơn giản: PyMuPDF chia trang thành các "khối chữ" (mỗi khối ~ một đoạn văn). Ta sắp theo vị trí từ trên xuống, trái sang phải."""
    out = []
    for b in sorted(page.get_text("blocks"), key=lambda b: (round(b[1] / 8), b[0])):
        t = HEADER.sub("", clean(b[4])) if b[6] == 0 else ""   # b[4] = chữ của khối; b[6] == 0 nghĩa là khối chữ (khác 1 = ảnh) nên bỏ ảnh; cắt tiêu đề chạy
        if t and not NOISE.search(t) and len(t.split()) >= 3:
            out.append(t)
    return out


def build_source(src: dict, accessed: str) -> list[dict]:
    """Cắt MỘT file PDF thành danh sách đoạn (mỗi đoạn là dict cùng lược đồ với kho web). id đếm riêng cho từng nguồn."""
    import pymupdf

    ensure_pdf(src)
    doc = pymupdf.open(src["path"])
    rows: list[dict] = []
    for pno, page in enumerate(doc, 1):   # pno = số trang (từ 1)
        if is_skipped_page(page):
            continue
        buf: list[str] = []              # "giỏ" gom các khối chữ cho tới khi đủ dài thì đóng thành một đoạn

        def flush():
            """Đóng giỏ hiện tại thành MỘT đoạn (nếu đủ dài và không phải mục lục/chân trang) rồi đổ giỏ."""
            text = " ".join(buf).strip()
            if len(text.split()) >= MIN_WORDS and not SKIP_TEXT.search(text):
                rows.append(dict(id=f"{src['prefix']}:{len(rows)}", text=f"{src['title']} - trang {pno}: {text}", title=src["title"], section=f"Trang {pno}",
                                 source_url=src["url"], domain="diabetes", language="en", accessed=accessed, source_org=src["org"],
                                 source_type="pdf", page=pno))
            buf.clear()

        for para in page_paragraphs(page):
            if len(" ".join(buf + [para]).split()) > MAX_WORDS:   # thêm khối này sẽ vượt 150 từ -> đóng đoạn cũ trước, khối này sang đoạn mới
                flush()
            buf.append(para)
        flush()
    print(f"  {src['prefix']:22s} {len(doc):3d} trang PDF -> {len(rows):3d} đoạn  ({src['title']})")
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    accessed = time.strftime("%Y-%m-%d")
    rows: list[dict] = []
    for src in SOURCES:   # theo thứ tự trong SOURCES; nguồn 1 đứng đầu nên id của nó không đổi
        rows.extend(build_source(src, accessed))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = [len(r["text"].split()) for r in rows]
    print(f"Tổng {len(SOURCES)} PDF -> {len(rows)} đoạn ({min(words)}-{max(words)} từ), ghi {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
