"""Cầu nối cơ sở tri thức (Neo4j) với RAG: sự kiện lấy bằng Cypher có giúp trả lời câu hỏi về QUAN HỆ không?

Đường đi của một câu hỏi:
    câu hỏi → (1) nhận ý định và thực thể → (2) câu Cypher tham số hóa → sự kiện (bộ ba, có nguồn)
            → (3) đoạn văn từ bộ truy hồi lai → (4) lời dặn gồm SỰ KIỆN [F] + ĐOẠN VĂN [1]–[3] → Qwen trả lời

Thí nghiệm trên 20 câu hỏi liệt kê ("thuốc nào chống chỉ định...", "biến chứng nào..."). Đáp án chuẩn là tập thực thể
nối với chủ thể trong KB, nên đây là phép đo "đoạn văn có chứa đủ các mục mà KB biết hay không",
KHÔNG phải phép so công bằng xem nguồn nào đúng hơn (KB luôn chứa đáp án của chính nó).

Chạy (cần Neo4j):  python -m tieuluan.ch5_kg_rag.kb_link            (ngữ cảnh, khoảng 1 phút)
                   python -m tieuluan.ch5_kg_rag.kb_link --generate  (thêm phần Qwen int8 trả lời; lưu sau mỗi câu, chạy lại thì tiếp tục)
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

from common.paths import RAW, RESULTS
from neo4j_db.connect import open_driver, run
from neo4j_db.sources.links import SYNONYMS, pattern

OUT = RESULTS / "tieuluan" / "ch5_kg_rag"
CONTEXT, ANSWERS = RAW / "ch5_kb_link_context.json", RAW / "ch5_kb_link_answers.json"     # tệp trung gian, không đưa lên git

# Ý định: (tên, mẫu nhận trong câu hỏi, đoạn mẫu Cypher). $id là mã nút của thực thể trong câu hỏi, x là đáp án.
INTENTS = [
    ("contraindicated", r"contraindicat|should not (take|use)|avoid", "(x:Compound)-[r:CONTRAINDICATED_FOR]->(s {id: $id})"),
    ("treats", r"(drug|medicine)s?.*(treat|used for)", "(x:Compound)-[r:TREATS]->(s {id: $id})"),
    ("targets", r"\btargets?\b|which genes", "(s {id: $id})-[r:TARGETS]->(x:Gene)"),
    ("symptom", r"symptom|signs", "(s {id: $id})-[r:HAS_SYMPTOM]->(x)"),
    ("complication", r"complication", "(s {id: $id})-[r:HAS_COMPLICATION]->(x)"),
    ("test", r"\btests?\b|diagnos", "(s {id: $id})-[r:DIAGNOSED_BY]->(x)"),
    ("risk", r"risk factor|increases? the risk", "(x:RiskFactor)-[r:INCREASES_RISK_OF]->(s {id: $id})"),
    ("prevent", r"prevent", "(s {id: $id})-[r:PREVENTED_BY]->(x)"),
    ("manage", r"manag", "(s {id: $id})-[r:MANAGED_BY]->(x)"),
]
FACTS = """MATCH {pattern}
RETURN startNode(r).name AS s, type(r) AS p, endNode(r).name AS o, r.criterion AS criterion,
       coalesce(r.source, 'NIDDK/CDC') AS source, x.id AS id, x.name AS name ORDER BY name"""

QUESTIONS = [
    "What are the symptoms of diabetes?", "What are the complications of diabetes?",
    "Which tests are used to diagnose diabetes?", "Which tests are used to diagnose prediabetes?",
    "Which test is used to diagnose gestational diabetes?", "What risk factors increase the risk of type 2 diabetes?",
    "How is diabetes managed?", "How can type 2 diabetes be prevented?", "How can prediabetes be prevented from progressing?",
    "Which drugs are used to treat type 2 diabetes?", "Which drugs are contraindicated for type 2 diabetes?",
    "Which drugs are used to treat type 1 diabetes?", "Which drugs are contraindicated for type 1 diabetes?",
    "Which genes does Semaglutide target?", "Which genes does Metformin target?", "Which genes does Empagliflozin target?",
    "Which genes does Sitagliptin target?", "Which genes does Pioglitazone target?", "Which genes does Glimepiride target?",
    "Which genes does Repaglinide target?"]

SYSTEM = ("You are a careful medical assistant. Answer ONLY using the material given. List every relevant item by name. "
          "Cite documents like [1] and knowledge-base facts as [F]. If the material does not contain the answer, reply exactly: Not enough information.")


class KnowledgeBase:
    """Lớp mỏng quanh Neo4j: nhận ý định, tìm thực thể, chạy đúng câu Cypher mẫu và trả về sự kiện."""

    def __init__(self, driver):
        self.driver = driver
        self.concepts = {cid: pattern(words) for cid, words in SYNONYMS.items()}
        drugs = run(driver, "MATCH (c:Compound) RETURN c.id AS id, c.name AS name")
        self.drugs = {d["id"]: re.compile(rf"\b{re.escape(d['name'])}\b", re.I) for d in drugs}

    def intent(self, question: str) -> tuple[str, str] | None:
        return next(((name, cy) for name, rx, cy in INTENTS if re.search(rx, question, re.I)), None)

    def entity(self, question: str) -> str | None:
        """Thực thể trong câu hỏi: tên thuốc trước, rồi tới loại bệnh cụ thể, cuối cùng là "diabetes" chung."""
        for table in (self.drugs, {c: rx for c, rx in self.concepts.items() if c.startswith("disease:")}):
            for node_id, rx in table.items():
                if rx.search(question):
                    return node_id
        return "disease:diabetes" if "diabetes" in question.lower() else None

    def facts(self, question: str) -> dict:
        """{intent, id, cypher, rows}: rows rỗng nếu không nhận ra ý định hoặc KB không có quan hệ đó."""
        found, node = self.intent(question), self.entity(question)
        if not found or not node:
            return {"intent": None, "id": node, "cypher": None, "rows": [], "ms": 0.0}
        cypher = FACTS.replace("{pattern}", found[1])
        t = time.perf_counter()
        rows = run(self.driver, cypher, id=node)
        return {"intent": found[0], "id": node, "cypher": cypher, "rows": rows, "ms": 1000 * (time.perf_counter() - t)}


def facts_text(rows: list[dict]) -> str:
    """Đổi các bộ ba thành văn bản gọn cho lời dặn, ví dụ: Semaglutide TARGETS GLP1R (PrimeKG 2023)."""
    return "\n".join(f"[F] {r['s']} {r['p']} {r['o']}" + (f" ({r['criterion']})" if r["criterion"] else "") + f" (source: {r['source']})"
                     for r in rows)


def mentioned(text: str, rows: list[dict]) -> float:
    """Tỉ lệ thực thể đáp án được nhắc tới trong văn bản (dò bằng từ đồng nghĩa của khái niệm hoặc bằng tên)."""
    def seen(r):
        rx = pattern(SYNONYMS[r["id"]]) if r["id"] in SYNONYMS else re.compile(rf"\b{re.escape(r['name'])}\b", re.I)
        return bool(rx.search(text)) or r["name"].lower() in text.lower()
    return float(np.mean([seen(r) for r in rows]))


def build_retriever():
    from neo4j_db.embed import CACHE, CACHE_IDS, Encoder
    from tieuluan.ch5_kg_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, load_documents
    docs = load_documents()
    hybrid = HybridRetriever(BM25Retriever(docs), DenseRetriever(json.loads(CACHE_IDS.read_text()), np.load(CACHE), Encoder()))
    return hybrid, {d["id"]: d for d in docs}


def collect() -> list[dict]:
    """Bước cần Neo4j và bộ truy hồi: với mỗi câu hỏi lấy sự kiện và đoạn văn, lưu lại để phần sinh câu trả lời không cần Neo4j."""
    hybrid, docs = build_retriever()
    rows = []
    with open_driver("local") as driver:
        kb = KnowledgeBase(driver)
        for q in QUESTIONS:
            f, top = kb.facts(q), [d for d, _ in hybrid.search(q, 5)]
            rows.append({"question": q, "intent": f["intent"], "entity": f["id"], "cypher_ms": round(f["ms"], 1), "facts": f["rows"],
                         "docs": top, "texts": [docs[d]["text"] for d in top]})
    CONTEXT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def answer_all(contexts: list[dict]) -> dict:
    """Qwen int8 (cùng bản với Project 01) trả lời mỗi câu hai lần: chỉ đọc đoạn văn, và đọc thêm sự kiện. Lưu sau mỗi câu để chạy tiếp được."""
    from scripts.chapter05 import lowmem_llm
    from src.chapter04.rag import ChatGenerator
    from tieuluan.common.llm import QWEN
    lowmem_llm.install()
    llm = ChatGenerator(QWEN, threads=6)
    done = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    for c in contexts:
        q = c["question"]
        if q in done:
            continue
        documents = "Documents:\n" + "\n".join(f"[{i}] {t[:900]}" for i, t in enumerate(c["texts"][:3], 1))
        materials = {"passages": documents, "both": f"Knowledge-base facts:\n{facts_text(c['facts'][:40])}\n\n{documents}"}
        done[q] = {}
        for key, material in materials.items():
            t = time.perf_counter()
            done[q][f"answer_{key}"] = llm.chat(SYSTEM, f"{material}\n\nQuestion: {q}", max_new_tokens=160)
            done[q][f"seconds_{key}"] = round(time.perf_counter() - t, 1)
        ANSWERS.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        print(q, done[q]["seconds_passages"], done[q]["seconds_both"], flush=True)
    return done


def main(generate: bool) -> None:
    contexts = json.loads(CONTEXT.read_text(encoding="utf-8")) if generate and CONTEXT.exists() else collect()
    answers = answer_all(contexts) if generate else {}
    rows = []
    for c in contexts:
        facts = c["facts"]
        row = {"question": c["question"], "intent": c["intent"], "entity": c["entity"], "n_facts": len(facts), "cypher_ms": c["cypher_ms"],
               "facts": [f"{r['s']} {r['p']} {r['o']}" for r in facts], "docs": c["docs"][:3],
               "context_passages_top3": mentioned("\n".join(t[:900] for t in c["texts"][:3]), facts),
               "context_passages_top5": mentioned("\n".join(c["texts"]), facts), **answers.get(c["question"], {})}
        for key in ("passages", "both"):
            if f"answer_{key}" in row:
                row[f"answer_recall_{key}"] = mentioned(row[f"answer_{key}"], facts)
        rows.append(row)
    keys = [k for k in ("context_passages_top3", "context_passages_top5", "answer_recall_passages", "answer_recall_both", "cypher_ms",
                        "seconds_passages", "seconds_both") if k in rows[0]]
    summary = {"n": len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys}}
    (OUT / "kb_link.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main("--generate" in sys.argv)
