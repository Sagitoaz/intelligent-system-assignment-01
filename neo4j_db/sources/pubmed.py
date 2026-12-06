"""Nguồn 3: bài báo khoa học MỚI NHẤT về bệnh tiểu đường trên PubMed (xuất bản 2024–2026).

Cách lấy:
  1. Hỏi PubMed (E-utilities) danh sách bài theo 4 chủ đề chính (MeSH Major Topic), có tóm tắt, tiếng Anh:
        típ 1 (lấy hết ~6.900 bài), thai kỳ (~3.700), tiền tiểu đường (~1.700), típ 2 (8.000 bài mới nhất / ~24.500).
  2. Tải tiêu đề, tóm tắt, năm, tạp chí, từ khóa MeSH của từng bài.
  3. Hỏi NIH iCite danh sách tài liệu tham khảo của từng bài -> cạnh trích dẫn giữa các bài trong tập.

Đồ thị tạo ra:
    (Article)-[:ABOUT]->(Disease)          chủ đề chính của bài
    (Article)-[:TAGGED_WITH]->(MeshTerm)   từ khóa y khoa chuẩn
    (Article)-[:CITES]->(Article)          trích dẫn
    (MeshTerm)-[:REFERS_TO]->(khái niệm)   ví dụ MeSH "Diabetic Retinopathy" = biến chứng mắt trong lõi

Chạy:  python -m neo4j_db.sources.pubmed     (lần đầu ~5 phút; chạy lại dùng bộ đệm, chỉ tải phần còn thiếu)
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

from neo4j_db.graph import GraphBundle
from neo4j_db.paths import PROCESSED, PUBMED

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ICITE = "https://icite.od.nih.gov/api/pubs"
PERIOD = "2024:2026[dp]"
# chủ đề -> (truy vấn MeSH, số bài tối đa, nút bệnh trong lõi tri thức)
TOPICS = {
    "Gestational": ('"Diabetes, Gestational"[Majr]', 9999, "disease:gestational"),
    "Prediabetes": ('"Prediabetic State"[Majr]', 9999, "disease:prediabetes"),
    "Type 1": ('"Diabetes Mellitus, Type 1"[Majr]', 9999, "disease:type1"),
    "Type 2": ('"Diabetes Mellitus, Type 2"[Majr]', 8000, "disease:type2"),
}
ARTICLES = PUBMED / "articles.jsonl"        # bộ đệm tạm khi đang tải (xóa sau khi xuất CSV)
CITATIONS = PUBMED / "icite.jsonl"
ARTICLES_CSV = PROCESSED / "pubmed_diabetes_2024_2026.csv"      # kết quả: mỗi dòng một bài báo
CITATIONS_CSV = PROCESSED / "pubmed_citations_2024_2026.csv"    # kết quả: mỗi dòng một cặp (bài trích, bài được trích)


def get(url: str, params: dict, retries: int = 4) -> bytes:
    """Gọi một địa chỉ web, thử lại khi mạng lỗi."""
    full = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(full, timeout=90) as resp:
                return resp.read()
        except Exception as err:
            print(f"  lỗi mạng lần {attempt + 1}: {err}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Không tải được {url}")


def search(topic_query: str, limit: int) -> list[str]:
    """Trả về danh sách PMID mới nhất cho một chủ đề."""
    term = f"{topic_query} AND {PERIOD} AND hasabstract AND english[la]"
    xml = get(f"{EUTILS}/esearch.fcgi", dict(db="pubmed", term=term, retmax=limit, sort="pub_date", tool="tieuluan_kg"))
    return [e.text for e in ET.fromstring(xml).iter("Id")]


def parse_article(node: ET.Element) -> dict:
    """Lấy các trường cần dùng từ một thẻ <PubmedArticle>."""
    art = node.find("MedlineCitation/Article")
    parts = []
    for p in art.findall("Abstract/AbstractText"):
        text = "".join(p.itertext()).strip()
        if text:
            parts.append(f"{p.get('Label')}: {text}" if p.get("Label") else text)
    year = node.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year") or \
        (node.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
    title = art.find("ArticleTitle")
    return dict(pmid=node.findtext("MedlineCitation/PMID"),
                title="".join(title.itertext()).strip() if title is not None else "",
                abstract=" ".join(parts), year=int(year) if year.isdigit() else None,
                journal=node.findtext("MedlineCitation/Article/Journal/Title", default=""),
                mesh=[m.findtext("DescriptorName") for m in node.findall("MedlineCitation/MeshHeadingList/MeshHeading")])


def fetch_articles(pmids: list[str]) -> list[dict]:
    xml = get(f"{EUTILS}/efetch.fcgi", dict(db="pubmed", id=",".join(pmids), retmode="xml", tool="tieuluan_kg"))
    return [parse_article(a) for a in ET.fromstring(xml).findall("PubmedArticle")]


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def download() -> None:
    """Bước 1–3: tìm PMID theo chủ đề, tải bài, tải tài liệu tham khảo, rồi xuất ra 2 file CSV.

    Nếu 2 file CSV đã có thì bỏ qua. Bộ đệm .jsonl chỉ dùng để tải tiếp khi mạng ngắt giữa chừng.
    """
    if ARTICLES_CSV.exists() and CITATIONS_CSV.exists():
        return
    PUBMED.mkdir(parents=True, exist_ok=True)
    topic_of: dict[str, str] = {}
    for topic, (query, limit, _) in TOPICS.items():      # bài thuộc nhiều chủ đề: giữ chủ đề hiếm hơn (đứng trước)
        ids = search(query, limit)
        print(f"{topic:12s} {len(ids):6,} bài")
        for pmid in ids:
            topic_of.setdefault(pmid, topic)
        time.sleep(0.4)
    (PUBMED / "topics.json").write_text(json.dumps(topic_of), encoding="utf-8")

    have = {a["pmid"] for a in read_jsonl(ARTICLES)}
    todo = [p for p in topic_of if p not in have]
    with ARTICLES.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), 200):
            for a in fetch_articles(todo[start:start + 200]):
                out.write(json.dumps(a, ensure_ascii=False) + "\n")
            print(f"  bài báo {min(start + 200, len(todo)):,}/{len(todo):,}")
            time.sleep(0.4)                              # PubMed cho tối đa 3 lần gọi/giây khi không có khóa API

    have = {c["pmid"] for c in read_jsonl(CITATIONS)}
    todo = [p for p in topic_of if int(p) not in have]
    with CITATIONS.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), 200):
            data = json.loads(get(ICITE, dict(pmids=",".join(todo[start:start + 200]), fl="pmid,references,cited_by")))
            for row in data.get("data", []):
                out.write(json.dumps({"pmid": row["pmid"], "references": row.get("references") or [],
                                      "cited_by": row.get("cited_by") or []}) + "\n")
            print(f"  trích dẫn {min(start + 200, len(todo)):,}/{len(todo):,}")
    export_csv(topic_of)


def export_csv(topic_of: dict[str, str]) -> None:
    """Gom bộ đệm thành 2 bảng CSV dễ đọc, rồi xóa bộ đệm."""
    rows = [{**a, "topic": topic_of[a["pmid"]], "mesh": "; ".join(a["mesh"])}
            for a in read_jsonl(ARTICLES) if a["pmid"] in topic_of and a["abstract"]]
    cols = ["pmid", "topic", "year", "journal", "title", "abstract", "mesh"]
    pd.DataFrame(rows)[cols].to_csv(ARTICLES_CSV, index=False)
    known = {r["pmid"] for r in rows}
    pairs = [(str(c["pmid"]), str(ref)) for c in read_jsonl(CITATIONS) if str(c["pmid"]) in known
             for ref in c["references"] if str(ref) in known]
    pd.DataFrame(pairs, columns=["citing_pmid", "cited_pmid"]).drop_duplicates().to_csv(CITATIONS_CSV, index=False)
    for cache in (ARTICLES, CITATIONS, PUBMED / "topics.json"):
        cache.unlink(missing_ok=True)


# Thẻ MeSH quá chung (giới, tuổi, loài) không đưa vào đồ thị.
CHECK_TAGS = {"Humans", "Male", "Female", "Animals", "Adult", "Middle Aged", "Aged", "Adolescent", "Child",
              "Child, Preschool", "Infant", "Young Adult", "Aged, 80 and over", "Rats", "Mice", "Infant, Newborn",
              "Pregnancy", "Retrospective Studies", "Prospective Studies", "Cross-Sectional Studies",
              "Cohort Studies", "Risk Factors", "Treatment Outcome", "Case-Control Studies"}
MIN_ARTICLES = 20                                     # chỉ giữ MeSH xuất hiện ở ít nhất 20 bài
MESH_TO_CONCEPT = {
    "Diabetes Mellitus, Type 1": "disease:type1", "Diabetes Mellitus, Type 2": "disease:type2",
    "Diabetes Mellitus": "disease:diabetes", "Diabetes, Gestational": "disease:gestational",
    "Prediabetic State": "disease:prediabetes", "Insulin Resistance": "disease:insulin_res",
    "Obesity": "risk:overweight", "Overweight": "risk:overweight", "Hypertension": "risk:high_bp",
    "Hypercholesterolemia": "risk:high_chol", "Smoking": "risk:smoking", "Sedentary Behavior": "risk:inactivity",
    "Glycated Hemoglobin": "measure:hba1c", "Blood Glucose": "measure:glucose_fasting", "Body Mass Index": "measure:bmi",
    "Blood Pressure": "measure:blood_pressure", "Glucose Tolerance Test": "test:ogtt",
    "Diabetic Retinopathy": "complication:eye", "Diabetic Nephropathies": "complication:kidney",
    "Diabetic Neuropathies": "complication:nerve", "Diabetic Foot": "complication:foot",
    "Diabetic Ketoacidosis": "complication:dka", "Hypoglycemia": "complication:hypo",
    "Hyperglycemia": "complication:hyper", "Cardiovascular Diseases": "complication:heart", "Stroke": "complication:stroke",
    "Exercise": "rec:activity", "Diet": "rec:healthy_eating", "Weight Loss": "rec:weight_mgmt",
    "Blood Glucose Self-Monitoring": "rec:glucose_monitor", "Continuous Glucose Monitoring": "rec:glucose_monitor",
    "Insulin": "rec:insulin_tx", "Hypoglycemic Agents": "rec:medicines",
}


def build() -> GraphBundle:
    table = pd.read_csv(ARTICLES_CSV, dtype={"pmid": str}).fillna("")
    articles = [{**r, "mesh": [m for m in r["mesh"].split("; ") if m],
                 "year": int(r["year"]) if str(r["year"]).strip() else None} for r in table.to_dict("records")]
    topic_of = {a["pmid"]: a["topic"] for a in articles}
    counts: dict[str, int] = {}
    for a in articles:
        for term in a["mesh"]:
            counts[term] = counts.get(term, 0) + 1
    kept = {t for t, c in counts.items() if c >= MIN_ARTICLES and t not in CHECK_TAGS}

    g = GraphBundle("pubmed")
    for a in articles:
        topic = topic_of[a["pmid"]]
        aid = g.node(f"article:{a['pmid']}", "Article", "Document", pmid=a["pmid"], title=a["title"], name=a["title"][:60],
                     text=f"{a['title']} {a['abstract']}", year=a["year"], journal=a["journal"], topic=topic,
                     url=f"https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/", corpus="pubmed_2024_2026")
        g.edge(aid, "ABOUT", TOPICS[topic][2])
        for term in a["mesh"]:
            if term in kept:
                g.edge(aid, "TAGGED_WITH", g.node(f"mesh:{term}", "MeshTerm", name=term, articles=counts[term]))
    known = {a["pmid"] for a in articles}
    for citing, cited in pd.read_csv(CITATIONS_CSV, dtype=str).itertuples(index=False):
        if citing in known and cited in known:
            g.edge(f"article:{citing}", "CITES", f"article:{cited}")
    for term, concept in MESH_TO_CONCEPT.items():
        if term in kept:
            g.edge(f"mesh:{term}", "REFERS_TO", concept)
    return g


if __name__ == "__main__":
    download()
    bundle = build()
    bundle.save()
    print(bundle.summary())
