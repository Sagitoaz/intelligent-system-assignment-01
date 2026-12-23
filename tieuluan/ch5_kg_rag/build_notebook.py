"""Sinh và chạy notebook Chương 5: notebooks/tieuluan/ch5_kg_neo4j_rag.ipynb

Cần Neo4j Docker đang chạy và đã nạp dữ liệu (python -m neo4j_db.build_all).
Chạy:  python -m tieuluan.ch5_kg_rag.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch5_kg_neo4j_rag.ipynb"

CELLS = [
    ("md", """
# Chương 5 – Knowledge Graph, Neo4j và RAG cho bệnh tiểu đường

Notebook này chạy lại từng bước của Chương 5 trên dữ liệu thật, theo đúng thứ tự trong báo cáo:

| Phần | Nội dung | Câu hỏi thi |
|---|---|---|
| 1 | Kết nối Neo4j, xem KG có gì | 19, 21 |
| 2 | Bộ ba chủ ngữ – vị ngữ – tân ngữ | 20 |
| 3 | Property graph: thuộc tính trên nút và cạnh | 21 |
| 4 | Cypher cơ bản: CREATE, MATCH, MERGE, DELETE | 22 |
| 5 | Lược đồ KG và suy luận nhiều bước | 23, 24 |
| 6 | Bốn cách truy hồi trên cùng một câu hỏi | 26, 27 |
| 7 | Kết quả đánh giá trên 385 câu hỏi | 27 |
| 8 | Graph-RAG trong một câu Cypher và sinh câu trả lời | 25, 28 |

**Cách chạy:** bật Neo4j (`docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d`), nạp dữ liệu
(`python -m neo4j_db.build_all`), rồi chọn *Kernel → Restart Kernel and Run All*.
"""),
    ("md", """
## 1. Kết nối Neo4j và xem KG có gì

`open_driver("local")` mở kết nối tới Neo4j trong Docker; `run(driver, cypher)` chạy một câu Cypher và trả về danh sách dòng.
Câu đầu tiên đếm số nút theo **nhãn** (loại nút) để thấy quy mô của KG.
"""),
    ("code", """
import pandas as pd
from neo4j_db.connect import open_driver, run

driver = open_driver("local")          # kết nối Neo4j trên máy (Docker)
pd.set_option("display.max_colwidth", 90)

# Đếm nút theo nhãn chính (bỏ qua nhãn phụ Concept, Document)
labels = run(driver, '''
    MATCH (n)
    UNWIND [l IN labels(n) WHERE NOT l IN ['Concept', 'Document']] AS nhan
    RETURN nhan, count(*) AS so_nut ORDER BY so_nut DESC''')
total = run(driver, "MATCH (n) WITH count(n) AS nut MATCH ()-[r]->() RETURN nut, count(r) AS canh")[0]
print(f"Tổng cộng: {total['nut']:,} nút, {total['canh']:,} cạnh")
pd.DataFrame(labels)
"""),
    ("md", """
## 2. Bộ ba (chủ ngữ, vị ngữ, tân ngữ) – câu 20

Mỗi cạnh giữa hai khái niệm là một **bộ ba**: chủ ngữ = nút đầu, vị ngữ = tên quan hệ, tân ngữ = nút cuối.
Ví dụ *(Thừa cân, INCREASES_RISK_OF, Tiểu đường típ 2)* nghĩa là "thừa cân làm tăng nguy cơ tiểu đường típ 2".
"""),
    ("code", """
triples = run(driver, '''
    MATCH (s:Concept)-[r]->(o:Concept)
    WHERE type(r) IN ['INCREASES_RISK_OF', 'HAS_SYMPTOM', 'DIAGNOSED_BY', 'HAS_COMPLICATION', 'MANAGED_BY']
    RETURN s.name_vi AS chu_ngu, type(r) AS vi_ngu, o.name_vi AS tan_ngu
    ORDER BY vi_ngu LIMIT 12''')
pd.DataFrame(triples)
"""),
    ("md", """
## 3. Property graph: thuộc tính nằm trên cả nút lẫn cạnh – câu 21

Bệnh nhân NHANES 135957 (nữ, 53 tuổi) là **một nút** `:Patient`. Kết quả xét nghiệm của bà không phải cột của bảng
mà là các **cạnh** `HAS_MEASUREMENT`, mỗi cạnh mang thuộc tính `value`. Ô sau còn vẽ lát cắt này bằng `networkx`
để thấy hình dạng đồ thị ngay trong notebook (ảnh chụp Neo4j Browser có trong báo cáo, Hình 5.1).
"""),
    ("code", """
import matplotlib.pyplot as plt
import networkx as nx

PATIENT = "patient:nhanes:135957"
rows = run(driver, '''
    MATCH (p:Patient {id: $pid})-[r]->(x) WHERE NOT x:State
    RETURN type(r) AS quan_he, coalesce(x.name_vi, x.name) AS doi_tuong, r.value AS gia_tri, labels(x)[0] AS loai''',
    pid=PATIENT)
display(pd.DataFrame(rows))

# Vẽ: tâm là bệnh nhân, xung quanh là yếu tố nguy cơ (xanh ngọc) và chỉ số xét nghiệm (xanh lam)
G = nx.Graph()
for r in rows:
    label = r["doi_tuong"] + (f"\\n{r['gia_tri']:g}" if r["gia_tri"] is not None else "")
    G.add_edge("Bệnh nhân\\n135957", label, kind=r["loai"])
color = {"RiskFactor": "#8fd8c0", "Measurement": "#8ec5f7"}
node_colors = ["#c9a46b" if n.startswith("Bệnh nhân") else color.get(G.edges["Bệnh nhân\\n135957", n]["kind"], "#ddd") for n in G]
plt.figure(figsize=(10, 7))
nx.draw(G, nx.spring_layout(G, seed=3), with_labels=True, node_color=node_colors, node_size=2600, font_size=7)
plt.show()
"""),
    ("md", """
## 4. Cypher cơ bản – câu 22

Bốn bước: `CREATE` tạo bệnh nhân + bệnh + quan hệ; `MATCH` đọc lại; `MERGE` nối vào nút bệnh **thật** của KG mà
không tạo bản trùng; `DETACH DELETE` dọn dữ liệu minh họa (gắn nhãn `:Demo` để xóa an toàn).
"""),
    ("code", """
run(driver, '''
    CREATE (p:Patient:Demo {id: 'demo:patient:an', name: 'Bệnh nhân An', age: 52})
    CREATE (d:Disease:Demo {id: 'demo:disease:t2', name_vi: 'Tiểu đường típ 2 (minh họa)'})
    CREATE (p)-[:DIAGNOSED_WITH {year: 2026, by_test: 'A1C 7,1%'}]->(d)''')

print(run(driver, '''
    MATCH (p:Patient:Demo)-[r:DIAGNOSED_WITH]->(d:Disease:Demo)
    RETURN p.name AS benh_nhan, p.age AS tuoi, r.by_test AS bang_chung, d.name_vi AS benh'''))

print(run(driver, '''
    MATCH (p:Patient:Demo {id: 'demo:patient:an'}), (real:Disease {id: 'disease:type2'})
    MERGE (p)-[:DIAGNOSED_WITH]->(real)
    RETURN real.name_vi AS benh_that, COUNT { (real)--() } AS so_quan_he_da_co,
           COUNT { (real)<-[:TREATS]-() } AS so_thuoc_dieu_tri'''))

print(run(driver, "MATCH (n:Demo) DETACH DELETE n RETURN count(n) AS da_xoa"))
"""),
    ("md", """
## 5. Suy luận nhiều bước – câu 23, 24

**(a)** Bệnh nhân → yếu tố nguy cơ → bệnh → lời khuyên.  **(b)** Phát hiện người mắc tiểu đường *chưa được chẩn đoán*:
áp ngưỡng chẩn đoán A1C ≥ 6,5% (lưu trên cạnh `DIAGNOSED_BY` của KG) lên kết quả xét nghiệm thật.
**(c)** Thuốc điều trị và thuốc chống chỉ định cho típ 2 (từ PrimeKG).
"""),
    ("code", """
a = run(driver, '''
    MATCH (p:Patient {id: $pid})-[:HAS_RISK_FACTOR]->(r:RiskFactor)-[:INCREASES_RISK_OF]->(d:Disease)
    OPTIONAL MATCH (rec:Recommendation) WHERE (r)-[:MANAGED_BY]->(rec) OR (d)-[:PREVENTED_BY]->(rec)
    RETURN r.name_vi AS yeu_to, d.name_vi AS benh, collect(DISTINCT rec.name_vi) AS loi_khuyen''', pid=PATIENT)
display(pd.DataFrame(a))

b = run(driver, '''
    MATCH (:Disease {id:'disease:diabetes'})-[c:DIAGNOSED_BY]->(:Test)-[:MEASURES]->(m:Measurement {id:'measure:hba1c'})
    MATCH (p:Patient {dataset:'NHANES 2021-2023'})-[v:HAS_MEASUREMENT]->(m)
    WHERE v.value >= 6.5 AND NOT EXISTS { (p)-[:DIAGNOSED_WITH]->() }
    RETURN c.criterion AS nguong_trong_KG, count(p) AS so_nguoi_chua_chan_doan, round(avg(v.value), 2) AS a1c_tb''')
print(b)

c = run(driver, '''
    MATCH (c:Compound)-[r:TREATS|CONTRAINDICATED_FOR]->(:Disease {id: 'disease:type2'})
    RETURN type(r) AS vai_tro, count(c) AS so_thuoc, collect(c.name)[..6] AS vi_du''')
pd.DataFrame(c)
"""),
    ("md", """
## 6. Bốn cách truy hồi trên cùng một câu hỏi – câu 26, 27

Kho gồm khoảng 20 nghìn đoạn (web/PDF NIDDK–CDC, câu trả lời MedQuAD, bài báo PubMed 2024–2026).
- **BM25**: tìm theo từ khóa (đoạn chứa nhiều từ hiếm của câu hỏi thì điểm cao).
- **Vector**: MiniLM đổi câu hỏi và đoạn thành 384 số, so độ tương đồng cosin.
- **Lai (RRF)**: gộp hai danh sách theo thứ hạng.
- **Graph-RAG**: thêm điểm cho đoạn nói về đúng khái niệm KG có trong câu hỏi.
"""),
    ("code", """
import json
import numpy as np
from neo4j_db.embed import CACHE, CACHE_IDS, Encoder
from tieuluan.ch5_kg_rag.retrieval import (BM25Retriever, DenseRetriever, HybridRetriever, GraphRetriever,
                                           graph_index, load_documents)

docs = load_documents()
text = {d["id"]: d for d in docs}
encoder = Encoder()
bm25 = BM25Retriever(docs)
dense = DenseRetriever(json.loads(CACHE_IDS.read_text()), np.load(CACHE), encoder)
hybrid = HybridRetriever(bm25, dense)
beta = json.loads(open("results/tieuluan/ch5_kg_rag/retrieval.json", encoding="utf-8").read())["graph_beta"]
graph = GraphRetriever(hybrid, *graph_index(), beta=beta)
print(f"Kho tài liệu: {len(docs):,} đoạn; beta của Graph-RAG (chọn trên tập phát triển) = {beta}")

question = "Which test is used to diagnose gestational diabetes?"
print("Khái niệm KG tìm thấy trong câu hỏi:", graph.concepts_in(question))
for r in (bm25, dense, hybrid, graph):
    print(f"\\n== {r.name}")
    for doc_id, score in r.search(question, 3):
        print(f"  {score:7.3f}  [{text[doc_id]['corpus']}] {text[doc_id]['title'][:70]}")
"""),
    ("md", """
## 7. Kết quả đánh giá – câu 27

Đánh giá trên hai bộ có đáp án: **MedQuAD** (345 câu, tập kiểm tra) và **NIDDK-40** (tập phát triển, dùng chọn beta).
`hit@5` = tỉ lệ câu có đoạn đúng trong 5 kết quả đầu; `MRR@10` = trung bình 1/thứ hạng của đoạn đúng.
"""),
    ("code", """
res = json.loads(open("results/tieuluan/ch5_kg_rag/retrieval.json", encoding="utf-8").read())
table = [{"bộ câu hỏi": s, "cách truy hồi": m, "hit@1": v["hit@1"], "hit@5": v["hit@5"], "MRR@10": v["mrr@10"],
          "ms/câu": v["ms_per_query"]} for s, ms in res["sets"].items() for m, v in ms.items()]
pd.DataFrame(table)
"""),
    ("md", """
## 8. Graph-RAG trong một câu Cypher và sinh câu trả lời – câu 25, 28

Chỉ mục vector nằm ngay trong Neo4j, nên **một câu Cypher** vừa tìm đoạn gần nghĩa nhất, vừa đi theo cạnh để lấy
nguồn (trích dẫn) và khái niệm liên quan. Đây chính là ngữ cảnh đưa cho mô hình ngôn ngữ. Phần sinh câu trả lời bằng
Qwen mất khoảng 30–60 giây mỗi câu trên CPU nên ô cuối đọc kết quả đã chạy sẵn (`tieuluan/ch5_kg_rag/generate.py`).
"""),
    ("code", """
qv = encoder.encode([question])[0].tolist()
ctx = run(driver, '''
    CALL db.index.vector.queryNodes('document_embedding', 3, $qv) YIELD node AS doc, score
    OPTIONAL MATCH (doc)-[:MENTIONS]->(c:Concept)
    OPTIONAL MATCH (src:Source)-[:HAS_PASSAGE]->(doc)
    RETURN doc.title AS doan, round(score, 3) AS diem, coalesce(src.url, doc.url) AS nguon,
           collect(DISTINCT c.name_vi) AS khai_niem''', qv=qv)
display(pd.DataFrame(ctx))

gen = json.loads(open("results/tieuluan/ch5_kg_rag/generation.json", encoding="utf-8").read())
print(json.dumps(gen["summary"], ensure_ascii=False, indent=1))
example = next(r for r in gen["rows"] if not r["out_of_scope"])
print("\\nCâu hỏi:", example["question"])
print("Không RAG:", example["closed_book"][:400])
print("Có Graph-RAG:", example["rag"][:400])
"""),
    ("md", """
## 9. Từ cơ sở tri thức tới RAG: sự kiện + bằng chứng – câu 28

Lớp `KnowledgeBase` nhận ý định và thực thể trong câu hỏi, chạy đúng câu Cypher mẫu và trả về **sự kiện** (bộ ba có nguồn).
Sự kiện được ghép với đoạn văn để làm ngữ cảnh cho mô hình ngôn ngữ. Bảng cuối là kết quả đo trên 20 câu hỏi liệt kê.
"""),
    ("code", """
from tieuluan.ch5_kg_rag.kb_link import KnowledgeBase, facts_text
kb = KnowledgeBase(driver)
for q in ("Which test is used to diagnose gestational diabetes?", "Which genes does Semaglutide target?"):
    f = kb.facts(q)
    print("Câu hỏi :", q, "\\nÝ định  :", f["intent"], "| thực thể:", f["id"], "\\nCypher  :", f["cypher"].splitlines()[0])
    print(facts_text(f["rows"]), "\\n")
link = json.loads(open("results/tieuluan/ch5_kg_rag/kb_link.json", encoding="utf-8").read())
print(link["summary"])
pd.DataFrame(link["rows"])[["question", "n_facts", "context_passages_top3", "answer_recall_passages", "answer_recall_both"]].round(2)
"""),
    ("md", """
## Tổng kết và câu hỏi thi liên quan

| Câu thi | Xem ô | Ý chính |
|---|---|---|
| 19 | Phần 1 | KG = thực thể (nút) + quan hệ (cạnh) + thuộc tính |
| 20 | Phần 2 | Mỗi cạnh là một bộ ba (chủ ngữ, vị ngữ, tân ngữ) |
| 21 | Phần 1, 3 | Property graph: nhãn trên nút, thuộc tính trên cả nút và cạnh |
| 22 | Phần 4 | CREATE / MATCH / MERGE / DETACH DELETE |
| 23, 24 | Phần 5 | Lược đồ 7 nhóm thực thể; suy luận 3–4 bước, phát hiện người chưa được chẩn đoán |
| 25, 26, 27 | Phần 6, 7 | Từ khóa / vector / lai / KG; đo hit@k, MRR |
| 28 | Phần 8 | Graph-RAG một câu Cypher, sinh có trích dẫn, chốt chặn khi thiếu bằng chứng |
"""),
    ("code", "driver.close()   # đóng kết nối Neo4j"),
]


if __name__ == "__main__":
    print(build_notebook(CELLS, OUT))
