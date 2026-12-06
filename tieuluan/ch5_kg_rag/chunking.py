"""Thí nghiệm chia đoạn (chunking) cho câu 26: cắt tài liệu dài bao nhiêu thì RAG tìm tốt nhất?

Kho: 345 câu trả lời MedQuAD (dài trung bình vài trăm từ). Mỗi câu trả lời được cắt thành các đoạn
64 / 128 / 256 từ (hai đoạn liền nhau gối lên nhau 20%), hoặc giữ nguyên.
Câu hỏi: 345 câu hỏi MedQuAD; một kết quả được tính là ĐÚNG nếu đoạn tìm được thuộc câu trả lời chuẩn.

Đoạn ngắn: khớp ý chính xác hơn nhưng dễ mất ngữ cảnh; đoạn dài: đủ ngữ cảnh nhưng "loãng", vector bị trung bình hóa
và mô hình MiniLM chỉ đọc 256 token đầu tiên.

Chạy:  python -m tieuluan.ch5_kg_rag.chunking     -> results/tieuluan/ch5_kg_rag/chunking.json
"""

from __future__ import annotations

import json

import numpy as np

from common.paths import RESULTS
from neo4j_db.graph import read_bundle
from tieuluan.ch5_kg_rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, ranks_to_metrics

SIZES = [64, 128, 256, None]          # None = giữ nguyên cả câu trả lời
OVERLAP = 0.2


def split_words(text: str, size: int | None) -> list[str]:
    """Cắt văn bản thành các đoạn `size` từ, đoạn sau lùi lại 20% để không cắt đứt một ý ở ranh giới."""
    words = text.split()
    if size is None or len(words) <= size:
        return [text]
    step = int(size * (1 - OVERLAP))
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - size + step, step)]


def main() -> None:
    from neo4j_db.embed import Encoder
    nodes, edges = read_bundle("medquad")
    answers = {n["id"]: n["props"]["text"] for n in nodes if "Passage" in n["labels"]}
    questions = {n["id"]: n["props"]["text"] for n in nodes if "Question" in n["labels"]}
    pairs = [(questions[e["src"]], e["dst"]) for e in edges if e["type"] == "ANSWERED_BY"]
    encoder = Encoder()
    results = []
    for size in SIZES:
        chunks = [{"id": f"{aid}#{i}", "text": c, "title": "", "parent": aid}
                  for aid, text in answers.items() for i, c in enumerate(split_words(text, size))]
        bm25 = BM25Retriever(chunks)
        dense = DenseRetriever([c["id"] for c in chunks], encoder.encode([c["text"] for c in chunks]), encoder)
        row = {"chunk_words": size or "nguyên câu trả lời", "n_chunks": len(chunks),
               "avg_words": round(float(np.mean([len(c["text"].split()) for c in chunks])), 1)}
        for retriever in (bm25, dense, HybridRetriever(bm25, dense)):
            scores = []
            for q, gold in pairs:
                ranked = [d.split("#")[0] for d, _ in retriever.search(q, 30)]
                ranked = list(dict.fromkeys(ranked))          # nhiều đoạn cùng một câu trả lời: chỉ tính một lần
                scores.append(ranks_to_metrics(ranked, {gold}))
            row[retriever.name] = {m: round(float(np.mean([s[m] for s in scores])), 3) for m in ("hit@1", "hit@5", "mrr@10")}
        results.append(row)
        print(row)
    out = RESULTS / "tieuluan" / "ch5_kg_rag"
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunking.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
