"""Thí nghiệm Chương 5: so sánh các cách truy hồi trên hai bộ câu hỏi có đáp án.

Bộ câu hỏi:
    MedQuAD   345 câu hỏi về tiểu đường của NIH, mỗi câu có đúng một đoạn trả lời chuẩn trong kho
    NIDDK-40  40 câu hỏi nhóm tự soạn từ trang NIDDK (bộ cũ của Project 01), đoạn đúng gắn tay
Kho tìm kiếm: toàn bộ 20 nghìn đoạn (web/PDF + MedQuAD + PubMed 2024–2026), nên bài toán khó hơn nhiều so với
chỉ tìm trong vài trăm đoạn.

Thước đo: hit@k (đoạn đúng có nằm trong k kết quả đầu), MRR@10 (1 / thứ hạng của đoạn đúng),
nDCG@10, và thời gian trung bình mỗi câu. Khoảng tin cậy 95% ước lượng bằng bootstrap 2.000 lần theo câu hỏi.

Chạy:  python -m tieuluan.ch5_kg_rag.evaluate     -> results/tieuluan/ch5_kg_rag/retrieval.json
"""

from __future__ import annotations

import json
import re
import time

import numpy as np

from common.paths import RESULTS, ROOT
from neo4j_db.graph import read_bundle
from tieuluan.ch5_kg_rag.retrieval import (BM25Retriever, DenseRetriever, GraphRetriever, HybridRetriever,
                                           graph_index, load_documents, ranks_to_metrics)

OUT = RESULTS / "tieuluan" / "ch5_kg_rag"
METRICS = ["hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10"]


def question_sets() -> dict[str, list[dict]]:
    """Trả về {tên bộ: [{"q": câu hỏi, "gold": {mã đoạn đúng}}]}."""
    nodes, edges = read_bundle("medquad")
    text = {n["id"]: n["props"]["text"] for n in nodes if "Question" in n["labels"]}
    medquad = [{"q": text[e["src"]], "gold": {e["dst"]}} for e in edges if e["type"] == "ANSWERED_BY"]
    old = json.loads((ROOT / "data" / "chapter04" / "diabetes_qa_demo.json").read_text(encoding="utf-8"))
    niddk = [{"q": x["question"], "gold": {f"passage:{g}" for g in x["gold_ids"]}} for x in old]
    return {"MedQuAD (345 câu)": medquad, "NIDDK-40": niddk}


class Neo4jFulltext:
    """Truy hồi theo từ khóa chạy NGAY TRONG Neo4j (chỉ mục full-text, Lucene BM25)."""

    name = "Neo4j full-text (Lucene)"

    def __init__(self):
        from neo4j_db.connect import open_driver
        self.driver = open_driver("local")

    @staticmethod
    def escape(query: str) -> str:
        """Lucene coi các ký tự như ? ( ) : là cú pháp đặc biệt; thêm dấu \\ phía trước để tìm như chữ thường."""
        return re.sub(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)', r"\\\1", query)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        rows, _, _ = self.driver.execute_query(
            "CALL db.index.fulltext.queryNodes('document_text', $q, {limit: $k}) YIELD node, score "
            "RETURN node.id AS id, score", {"q": self.escape(query), "k": k})
        return [(r["id"], r["score"]) for r in rows]


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def evaluate(retriever, questions: list[dict]) -> dict:
    per_question, times = [], []
    for item in questions:
        t0 = time.perf_counter()
        ranked = [d for d, _ in retriever.search(item["q"], 10)]
        times.append((time.perf_counter() - t0) * 1000)
        per_question.append(ranks_to_metrics(ranked, item["gold"]))
    table = {m: np.array([x[m] for x in per_question]) for m in METRICS}
    return {"n": len(questions), "ms_per_query": round(float(np.mean(times)), 1),
            **{m: round(float(v.mean()), 3) for m, v in table.items()},
            "ci95": {m: bootstrap_ci(v) for m, v in table.items()},
            "per_question_hit5": table["hit@5"].tolist()}


def graph_signal(hybrid, doc_concepts, matchers, sets) -> dict:
    """Vì sao điểm cộng theo KG giúp ít? Đo: trong 50 đoạn ứng viên đầu, bao nhiêu phần đã nhắc tới khái niệm của câu hỏi.

    Nếu gần như mọi ứng viên đều có khái niệm đó thì cộng điểm theo khái niệm không phân biệt được đoạn đúng với đoạn sai.
    """
    probe = GraphRetriever(hybrid, doc_concepts, matchers)
    out = {}
    for name, questions in sets.items():
        shares, gold_has = [], []
        for item in questions:
            q = probe.concepts_in(item["q"])
            if not q:
                continue
            candidates = [d for d, _ in hybrid.search(item["q"], 50)]
            shares.append(np.mean([bool(q & doc_concepts.get(d, set())) for d in candidates]))
            gold_has.append(any(q & doc_concepts.get(d, set()) for d in item["gold"]))
        out[name] = {"questions_with_concept": len(shares), "questions": len(questions),
                     "candidate_share": round(float(np.mean(shares)), 3), "gold_has_concept": round(float(np.mean(gold_has)), 3)}
    return out


def main() -> None:
    from neo4j_db.embed import CACHE, CACHE_IDS, Encoder
    docs = load_documents()
    ids = json.loads(CACHE_IDS.read_text())
    vectors = np.load(CACHE)
    assert ids == [d["id"] for d in docs], "Vector chưa khớp kho tài liệu: chạy lại python -m neo4j_db.embed"
    encoder = Encoder()
    bm25 = BM25Retriever(docs)
    dense = DenseRetriever(ids, vectors, encoder)
    hybrid = HybridRetriever(bm25, dense)
    doc_concepts, matchers = graph_index()
    sets = question_sets()
    # Chọn hệ số beta của Graph-RAG trên tập PHÁT TRIỂN NIDDK-40 (theo MRR), rồi giữ nguyên khi chấm MedQuAD.
    grid = {}
    for beta in (0.0, 0.002, 0.005, 0.01, 0.02):
        grid[beta] = evaluate(GraphRetriever(hybrid, doc_concepts, matchers, beta=beta), sets["NIDDK-40"])["mrr@10"]
    best_beta = max(grid, key=grid.get)
    print("beta -> MRR trên NIDDK-40:", grid, "chọn", best_beta)
    graph = GraphRetriever(hybrid, doc_concepts, matchers, beta=best_beta)
    retrievers = [bm25, dense, hybrid, graph]
    try:
        retrievers.insert(1, Neo4jFulltext())
    except Exception as err:                                   # Neo4j chưa bật thì bỏ qua cách này
        print("Bỏ qua Neo4j full-text:", err)

    corpus = {}
    for d in docs:
        corpus[d["corpus"]] = corpus.get(d["corpus"], 0) + 1
    results = {"corpus_size": len(docs), "corpus_by_source": corpus, "graph_beta": best_beta,
               "graph_beta_grid_mrr_niddk40": {str(k): v for k, v in grid.items()}, "sets": {}}
    for set_name, questions in sets.items():
        results["sets"][set_name] = {}
        for r in retrievers:
            res = evaluate(r, questions)
            results["sets"][set_name][r.name] = res
            print(f"{set_name:18s} {r.name:28s} hit@1={res['hit@1']:.3f} hit@5={res['hit@5']:.3f} "
                  f"MRR={res['mrr@10']:.3f} nDCG={res['ndcg@10']:.3f}  {res['ms_per_query']:.0f} ms")
    results["graph_signal"] = graph_signal(hybrid, doc_concepts, matchers, sets)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
