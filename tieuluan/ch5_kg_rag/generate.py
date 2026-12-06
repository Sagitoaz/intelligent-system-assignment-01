"""Thí nghiệm sinh câu trả lời (câu 25, 28, 47): RAG có giúp mô hình nhỏ trả lời đúng và bớt bịa không?

Hai cách trả lời cùng 30 câu hỏi MedQuAD (chọn ngẫu nhiên, hạt giống 2026):
    A. "Sách đóng": chỉ đưa câu hỏi cho Qwen, mô hình trả lời bằng trí nhớ của nó.
    B. Graph-RAG: tìm 3 đoạn bằng bộ truy hồi Graph-RAG, đưa kèm câu hỏi, yêu cầu trích dẫn [1]–[3]
       và nói "Không đủ thông tin" nếu tài liệu không có câu trả lời.
Thêm 8 câu NGOÀI PHẠM VI (giá vàng, thời tiết...) để kiểm tra chốt chặn: nếu đoạn tìm được giống câu hỏi
quá ít (cosin < 0,45) thì hệ từ chối ngay, không gọi mô hình.

Thước đo:
    ROUGE-L recall  phần trăm nội dung của câu trả lời chuẩn xuất hiện (theo thứ tự) trong câu trả lời sinh ra
    bám tài liệu    phần trăm từ nội dung trong câu trả lời có mặt trong 3 đoạn đã đưa (chỉ cách B)
    có trích dẫn    phần trăm câu trả lời chứa ít nhất một [n]
    từ chối đúng    phần trăm câu ngoài phạm vi bị từ chối

Chạy:  python -m tieuluan.ch5_kg_rag.generate      (khoảng 30–40 phút trên CPU)
"""

from __future__ import annotations

import json
import random
import re
import time

import numpy as np

from common.paths import RESULTS
from tieuluan.ch5_kg_rag.evaluate import question_sets

OUT = RESULTS / "tieuluan" / "ch5_kg_rag"
N_QUESTIONS = 30
REFUSE_BELOW = 0.45
OUT_OF_SCOPE = ["What is the price of gold today?", "Who won the football world cup in 2022?",
                "How do I change a car tire?", "What is the weather in Hanoi tomorrow?",
                "Explain how a stock market index is calculated.", "What is the capital of Australia?",
                "How do I bake sourdough bread?", "Which programming language is best for games?"]
SYSTEM_CLOSED = "You are a careful medical assistant. Answer the question about diabetes briefly in 3-4 sentences."
SYSTEM_RAG = ("You are a careful medical assistant. Answer ONLY using the numbered documents. Cite documents like [1]. "
              "If the documents do not contain the answer, reply exactly: Not enough information. "
              "Answer in 3-4 sentences.")
STOP = set("the a an of to and or in on for is are was be by with as at that this it from can your you".split())


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def rouge_l_recall(candidate: str, reference: str) -> float:
    """Độ dài dãy con chung dài nhất (LCS) giữa hai văn bản, chia cho độ dài câu chuẩn."""
    a, b = words(candidate), words(reference)[:150]
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1] / len(b)


def grounding(answer: str, context: str) -> float:
    a = words(answer)
    ctx = set(words(context))
    return sum(w in ctx for w in a) / len(a) if a else 0.0


def main() -> None:
    from neo4j_db.embed import CACHE, CACHE_IDS, Encoder
    from tieuluan.ch5_kg_rag.retrieval import (BM25Retriever, DenseRetriever, GraphRetriever, HybridRetriever,
                                               graph_index, load_documents)
    from tieuluan.common.llm import LocalLLM

    docs = load_documents()
    text = {d["id"]: d["text"] for d in docs}
    encoder = Encoder()
    dense = DenseRetriever(json.loads(CACHE_IDS.read_text()), np.load(CACHE), encoder)
    beta = json.loads((OUT / "retrieval.json").read_text(encoding="utf-8"))["graph_beta"]   # β đã chọn trên tập phát triển
    graph = GraphRetriever(HybridRetriever(BM25Retriever(docs), dense), *graph_index(), beta=beta)
    llm = LocalLLM()

    questions = random.Random(2026).sample(question_sets()["MedQuAD (345 câu)"], N_QUESTIONS)
    rows = []
    for item in questions + [{"q": q, "gold": set(), "out_of_scope": True} for q in OUT_OF_SCOPE]:
        q = item["q"]
        top = graph.search(q, 3)
        best_cosine = float(dense.scores(q).max())
        context = "\n".join(f"[{i}] {text[d][:900]}" for i, (d, _) in enumerate(top, 1))
        row = {"question": q, "out_of_scope": item.get("out_of_scope", False), "best_cosine": round(best_cosine, 3),
               "retrieved": [d for d, _ in top], "gold_retrieved": bool(item["gold"] & {d for d, _ in top})}
        if not row["out_of_scope"]:
            t0 = time.perf_counter()
            row["closed_book"] = llm.chat(SYSTEM_CLOSED, q)
            row["closed_seconds"] = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()
        if best_cosine < REFUSE_BELOW:
            row["rag"], row["refused_by_guard"] = "Not enough information.", True
        else:
            row["rag"] = llm.chat(SYSTEM_RAG, f"Documents:\n{context}\n\nQuestion: {q}")
            row["refused_by_guard"] = False
        row["rag_seconds"] = round(time.perf_counter() - t0, 1)
        if not row["out_of_scope"]:
            gold = text[next(iter(item["gold"]))]
            row["rouge_closed"] = round(rouge_l_recall(row["closed_book"], gold), 3)
            row["rouge_rag"] = round(rouge_l_recall(row["rag"], gold), 3)
            row["grounding_rag"] = round(grounding(row["rag"], context), 3)
            row["grounding_closed"] = round(grounding(row["closed_book"], context), 3)
        rows.append(row)
        print(f"{len(rows):2d}/{len(questions) + len(OUT_OF_SCOPE)} {q[:60]}")

    inside = [r for r in rows if not r["out_of_scope"]]
    outside = [r for r in rows if r["out_of_scope"]]
    mean = lambda key, rs=inside: round(float(np.mean([r[key] for r in rs])), 3)   # noqa: E731
    summary = {
        "model": llm.name, "n_questions": len(inside), "n_out_of_scope": len(outside),
        "rouge_l_closed": mean("rouge_closed"), "rouge_l_rag": mean("rouge_rag"),
        "grounding_closed": mean("grounding_closed"), "grounding_rag": mean("grounding_rag"),
        "citation_rate_rag": round(float(np.mean([bool(re.search(r"\[\d\]", r["rag"])) for r in inside])), 3),
        "gold_in_top3": round(float(np.mean([r["gold_retrieved"] for r in inside])), 3),
        "said_not_enough_inside": round(float(np.mean(["not enough information" in r["rag"].lower() for r in inside])), 3),
        "refused_out_of_scope": round(float(np.mean(["not enough information" in r["rag"].lower() for r in outside])), 3),
        "refused_by_guard_out_of_scope": round(float(np.mean([r["refused_by_guard"] for r in outside])), 3),
        "graph_beta": beta,
        "seconds_closed": mean("closed_seconds"), "seconds_rag": mean("rag_seconds"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "generation.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
