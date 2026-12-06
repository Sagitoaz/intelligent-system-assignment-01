"""Nguồn 3: MedQuAD, bộ 47.457 cặp hỏi–đáp y khoa lấy từ 12 trang web của Viện Y tế Quốc gia Hoa Kỳ (NIH).

Ta giữ các tài liệu nói về bệnh tiểu đường và CÓ câu trả lời (3 thư mục MedlinePlus đã bị NIH gỡ phần trả lời
vì bản quyền nên bị bỏ qua). Mỗi cặp hỏi–đáp trở thành:
    (Question {text}) -ANSWERED_BY-> (Passage {text = câu trả lời})  <-HAS_PASSAGE- (Source {url})
Câu hỏi dùng để ĐÁNH GIÁ RAG (biết trước đoạn đúng), câu trả lời dùng làm tài liệu để RAG tìm kiếm.

Giấy phép: CC BY 4.0 (Ben Abacha & Demner-Fushman, BMC Bioinformatics 2019).
Chạy:  python -m neo4j_db.sources.medquad
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pandas as pd

from neo4j_db.graph import GraphBundle
from neo4j_db.paths import MEDQUAD, PROCESSED

QA_CSV = PROCESSED / "medquad_diabetes_qa.csv"

NO_ANSWERS = {"10_MPlus_ADAM_QA", "11_MPlusDrugs_QA", "12_MPlusHerbsSupplements_QA"}
# Một tài liệu được coi là "về tiểu đường" nếu chủ đề (Focus) hoặc một câu hỏi chứa các từ sau.
DIABETES = re.compile(r"diabet|insulin|hypoglyc|hyperglyc|prediabet|a1c|glucose", re.IGNORECASE)


def download() -> None:
    """Tải bộ MedQuAD từ GitHub (khoảng 16 MB) và giải nén nếu chưa có."""
    if MEDQUAD.exists():
        return
    import io
    import urllib.request
    import zipfile
    data = urllib.request.urlopen("https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip", timeout=120).read()
    zipfile.ZipFile(io.BytesIO(data)).extractall(MEDQUAD.parent)


def iter_documents():
    """Duyệt mọi file XML của MedQuAD, trả về từng tài liệu đã đọc."""
    for folder in sorted(p for p in MEDQUAD.iterdir() if p.is_dir() and p.name not in NO_ANSWERS):
        for path in sorted(folder.glob("*.xml")):
            root = ET.parse(path).getroot()
            pairs = []
            for qa in root.iter("QAPair"):
                q, a = qa.find("Question"), qa.find("Answer")
                answer = " ".join((a.text or "").split()) if a is not None else ""
                if q is not None and answer:
                    pairs.append(dict(qid=q.get("qid"), qtype=q.get("qtype"), question=" ".join(q.text.split()), answer=answer))
            yield dict(doc_id=root.get("id"), folder=folder.name, publisher=root.get("source"),
                       url=root.get("url"), focus=root.findtext("Focus", default=""), pairs=pairs)


def is_about_diabetes(doc: dict) -> bool:
    return bool(DIABETES.search(doc["focus"])) or any(DIABETES.search(p["question"]) for p in doc["pairs"])


def export_csv() -> None:
    """Đọc các file XML gốc, giữ cặp hỏi–đáp về tiểu đường, lưu thành data/processed/medquad_diabetes_qa.csv."""
    download()
    rows = [dict(qid=p["qid"], question=p["question"], qtype=p["qtype"], focus=doc["focus"], answer=p["answer"],
                 publisher=doc["publisher"], url=doc["url"])
            for doc in iter_documents() if doc["pairs"] and is_about_diabetes(doc) for p in doc["pairs"]]
    pd.DataFrame(rows).to_csv(QA_CSV, index=False)


def build() -> GraphBundle:
    if not QA_CSV.exists():
        export_csv()
    g = GraphBundle("medquad")
    for r in pd.read_csv(QA_CSV, dtype=str).itertuples(index=False):
        src = g.node(f"source:{r.url}", "Source", url=r.url, title=r.focus, publisher=r.publisher, kind="medquad")
        pid = g.node(f"passage:medquad:{r.qid}", "Passage", "Document", doc_id=f"medquad:{r.qid}", text=r.answer,
                     title=r.focus, url=r.url, publisher=r.publisher, corpus="medquad")
        g.edge(src, "HAS_PASSAGE", pid)
        qid = g.node(f"question:{r.qid}", "Question", text=r.question, qtype=r.qtype, focus=r.focus, publisher=r.publisher)
        g.edge(qid, "ANSWERED_BY", pid)
    return g


if __name__ == "__main__":
    bundle = build()
    bundle.save()
    print(bundle.summary())
