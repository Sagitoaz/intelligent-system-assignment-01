"""Bốn cách TRUY HỒI tài liệu cho RAG, cài trên cùng một kho 20 nghìn đoạn văn về bệnh tiểu đường.

    BM25Retriever     theo TỪ KHÓA: đoạn nào chứa nhiều từ hiếm của câu hỏi thì điểm cao
    DenseRetriever    theo NGHĨA: so vector MiniLM của câu hỏi với vector của từng đoạn (cosin)
    HybridRetriever   GỘP hai cách trên bằng Reciprocal Rank Fusion (RRF)
    GraphRetriever    dùng KNOWLEDGE GRAPH: tìm khái niệm trong câu hỏi, cộng điểm cho đoạn nói về khái niệm đó

Mọi bộ truy hồi có cùng một hàm:  search(câu_hỏi, k) -> danh sách (mã đoạn, điểm) xếp từ cao xuống thấp.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from neo4j_db.graph import read_bundle

WORD = r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-]+\b"   # một "từ" = chuỗi chữ/số dài từ 2 ký tự


def load_documents() -> list[dict]:
    """Đọc mọi nút Document (đoạn web/PDF NIDDK–CDC, câu trả lời MedQuAD, bài báo PubMed 2024–2026)."""
    docs = []
    for name in ("core", "medquad", "pubmed"):
        for n in read_bundle(name)[0]:
            if "Document" in n["labels"]:
                p = n["props"]
                docs.append({"id": n["id"], "text": p["text"], "title": p.get("title", ""), "corpus": p.get("corpus", "")})
    return docs


class BM25Retriever:
    """BM25 (Robertson & Zaragoza, 2009). Điểm của đoạn d với câu hỏi q:

        score(d, q) = Σ_{từ t ∈ q} IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))

    IDF(t) cao khi từ t hiếm (ít đoạn chứa); tf là số lần t xuất hiện trong d; |d| là độ dài đoạn.
    k1 điều chỉnh mức "bão hòa" khi một từ lặp nhiều lần, b điều chỉnh mức phạt đoạn dài.
    """

    name = "BM25"

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.ids = [d["id"] for d in docs]
        self.vectorizer = CountVectorizer(token_pattern=WORD, lowercase=True, stop_words="english")
        # Chỉ mục gồm cả tiêu đề và thân đoạn (giống chỉ mục full-text của Neo4j) để so sánh công bằng.
        tf = self.vectorizer.fit_transform(f"{d['title']} {d['text']}" for d in docs).tocsr().astype(np.float32)
        length = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])                                   # số đoạn chứa mỗi từ
        n = tf.shape[0]
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        # Tính sẵn phần phụ thuộc đoạn để lúc hỏi chỉ cần cộng các cột ứng với từ trong câu hỏi.
        norm = k1 * (1 - b + b * length / length.mean())
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = tf.data * (k1 + 1) / (tf.data + norm[rows])
        self.weights = tf.tocsc()

    def scores(self, query: str) -> np.ndarray:
        terms = self.vectorizer.transform([query]).indices
        if len(terms) == 0:
            return np.zeros(len(self.ids), dtype=np.float32)
        return np.asarray(self.weights[:, terms] @ self.idf[terms]).ravel()

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        s = self.scores(query)
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        top = top[np.argsort(-s[top])]
        return [(self.ids[i], float(s[i])) for i in top if s[i] > 0]


class DenseRetriever:
    """Tìm theo nghĩa: vector câu hỏi · vector đoạn (đã chuẩn hóa nên tích vô hướng = độ tương đồng cosin)."""

    name = "Vector (MiniLM)"

    def __init__(self, ids: list[str], vectors: np.ndarray, encoder):
        self.ids, self.vectors, self.encoder = ids, vectors, encoder

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.encoder.encode([query])[0]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        s = self.scores(query)
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        return [(self.ids[i], float(s[i])) for i in top]


class HybridRetriever:
    """Reciprocal Rank Fusion (Cormack và cộng sự, 2009): điểm = Σ 1 / (60 + thứ hạng trong từng danh sách).

    Ý tưởng: không cần đưa điểm BM25 và điểm cosin về cùng thang đo; chỉ dùng THỨ HẠNG.
    Đoạn đứng cao ở cả hai danh sách sẽ thắng.
    """

    name = "Lai BM25 + vector (RRF)"

    def __init__(self, *retrievers, depth: int = 50, c: int = 60):
        self.retrievers, self.depth, self.c = retrievers, depth, c

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        fused: dict[str, float] = defaultdict(float)
        for r in self.retrievers:
            for rank, (doc_id, _) in enumerate(r.search(query, self.depth), start=1):
                fused[doc_id] += 1 / (self.c + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


class GraphRetriever:
    """Graph-RAG: dùng Knowledge Graph để ưu tiên các đoạn nói về ĐÚNG khái niệm trong câu hỏi.

    Bước 1 (liên kết khái niệm): dò câu hỏi bằng từ điển đồng nghĩa của KG -> tập khái niệm Q.
    Bước 2 (đi theo cạnh): mỗi đoạn d có tập khái niệm C(d) lấy từ các cạnh MENTIONS / SUPPORTED_BY /
            ABOUT / TAGGED_WITH→REFERS_TO trong đồ thị.
    Bước 3 (cộng điểm): điểm = điểm RRF của bộ lai + beta · |Q ∩ C(d)| / |Q|.
    """

    name = "Graph-RAG (lai + KG)"

    def __init__(self, base: HybridRetriever, doc_concepts: dict[str, set[str]], matchers: dict[str, re.Pattern],
                 beta: float = 0.01, depth: int = 50):
        self.base, self.doc_concepts, self.matchers, self.beta, self.depth = base, doc_concepts, matchers, beta, depth

    def concepts_in(self, query: str) -> set[str]:
        return {cid for cid, rx in self.matchers.items() if rx.search(query)}

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = self.concepts_in(query)
        candidates = self.base.search(query, self.depth)
        if not q:
            return candidates[:k]
        rescored = [(d, s + self.beta * len(q & self.doc_concepts.get(d, set())) / len(q)) for d, s in candidates]
        return sorted(rescored, key=lambda x: -x[1])[:k]


def graph_index() -> tuple[dict[str, set[str]], dict[str, re.Pattern]]:
    """Từ các túi đồ thị, dựng (đoạn -> tập khái niệm) và (khái niệm -> biểu thức dò trong câu hỏi)."""
    from neo4j_db.sources.links import SYNONYMS, pattern
    doc_concepts: dict[str, set[str]] = defaultdict(set)
    mesh_concept = {}
    for name in ("core", "links", "pubmed"):
        for e in read_bundle(name)[1]:
            if e["type"] == "REFERS_TO":
                mesh_concept[e["src"]] = e["dst"]
    for name in ("core", "links", "pubmed"):
        for e in read_bundle(name)[1]:
            if e["type"] == "MENTIONS" or e["type"] == "ABOUT":
                doc_concepts[e["src"]].add(e["dst"])
            elif e["type"] == "SUPPORTED_BY":
                doc_concepts[e["dst"]].add(e["src"])
            elif e["type"] == "TAGGED_WITH" and e["dst"] in mesh_concept:
                doc_concepts[e["src"]].add(mesh_concept[e["dst"]])
    # Không dò khái niệm chung "diabetes": gần như mọi đoạn đều nhắc tới nên chỉ gây nhiễu.
    matchers = {cid: pattern(words) for cid, words in SYNONYMS.items()}
    return doc_concepts, matchers


def ranks_to_metrics(ranked: list[str], gold: set[str], k: int = 10) -> dict:
    """Các thước đo cho MỘT câu hỏi. rank = vị trí đầu tiên của đoạn đúng (1 là tốt nhất)."""
    rank = next((i for i, d in enumerate(ranked[:k], start=1) if d in gold), None)
    return {"hit@1": float(rank == 1), "hit@5": float(rank is not None and rank <= 5),
            "hit@10": float(rank is not None), "mrr@10": 1 / rank if rank else 0.0,
            "ndcg@10": 1 / math.log2(rank + 1) if rank else 0.0}
