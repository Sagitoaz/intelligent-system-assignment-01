"""Tab Chương 5: một câu hỏi, bốn cách truy hồi trên 20 nghìn đoạn văn, và sự kiện lấy từ Knowledge Graph.

Sự kiện lấy bằng Cypher nếu Neo4j đang chạy; nếu không thì đọc cùng dữ liệu đó từ data/graph/*.jsonl (tệp đã nạp vào Neo4j).
"""

from __future__ import annotations

import json
import re
import socket
from collections import defaultdict
from functools import lru_cache

import numpy as np

from common.paths import RESULTS
from neo4j_db.graph import read_bundle
from neo4j_db.sources.links import SYNONYMS, pattern
from project01.mas.ask import detect_vi, vi_to_en_terms
from tieuluan.ch5_kg_rag import kb_link as K
from tieuluan.ch5_kg_rag import retrieval as R

EDGE = re.compile(r"\((\w)[^)]*\)-\[r:(\w+)\]->")
CORPUS = {"pubmed_2024_2026": "bài báo PubMed", "medquad": "hỏi đáp MedQuAD", "niddk_cdc_web": "trang web NIDDK/CDC", "niddk_pdf": "tài liệu PDF NIDDK"}


class FileKB(K.KnowledgeBase):
    """Cùng cách nhận ý định và thực thể như KnowledgeBase, nhưng đi theo cạnh trong tệp thay cho Neo4j."""

    def __init__(self):
        self.concepts = {cid: pattern(words) for cid, words in SYNONYMS.items()}
        self.nodes, self.edges = {}, []
        for name in ("core", "primekg", "links"):
            nodes, edges = read_bundle(name)
            for n in nodes:                                       # trùng mã thì gộp nhãn và thuộc tính, bản sau ghi đè, giống lúc nạp Neo4j
                if "Passage" not in n["labels"]:
                    old = self.nodes.get(n["id"], {"labels": [], "props": {}})
                    self.nodes[n["id"]] = {"labels": [*old["labels"], *n["labels"]], "props": {**old["props"], **n["props"]}}
            self.edges += edges
        self.drugs = {i: re.compile(rf"\b{re.escape(n['props']['name'])}\b", re.I) for i, n in self.nodes.items() if "Compound" in n["labels"]}
        self.by_node = defaultdict(list)
        for e in self.edges:
            if e["src"] in self.nodes and e["dst"] in self.nodes:
                self.by_node[e["src"]].append(e)
                self.by_node[e["dst"]].append(e)

    def name(self, node_id: str) -> str:
        return self.nodes[node_id]["props"]["name"]

    def facts(self, question: str) -> dict:
        found, node = self.intent(question), self.entity(question)
        if not found or node not in self.nodes:
            return {"intent": None, "id": node, "cypher": None, "rows": []}
        first, relation = EDGE.match(found[1]).groups()
        mine, other = ("src", "dst") if first == "s" else ("dst", "src")          # (s)-[r]->(x) hay (x)-[r]->(s)
        label = re.search(r"\(x:(\w+)\)", found[1])
        rows = [{"s": self.name(e["src"]), "p": relation, "o": self.name(e["dst"]), "criterion": e["props"].get("criterion"),
                 "source": e["props"].get("source", "NIDDK/CDC"), "id": e[other], "name": self.name(e[other])}
                for e in self.by_node[node] if e["type"] == relation and e[mine] == node
                and (not label or label[1] in self.nodes[e[other]]["labels"])]
        return {"intent": found[0], "id": node, "cypher": K.FACTS.replace("{pattern}", found[1]), "rows": sorted(rows, key=lambda r: r["name"])}

    def space(self) -> dict:
        """Khái niệm, thuốc, gen và quan hệ giữa chúng, kèm tọa độ 3 chiều để vẽ: cạnh kéo hai nút lại gần, mọi cặp nút đẩy nhau."""
        kinds = ("Concept", "Compound", "Gene", "Disease")
        pairs = {(e["src"], e["dst"]): e["type"] for e in self.edges if e["type"] != "INTERACTS_WITH" and e["src"] != e["dst"]
                 and all(e[k] in self.nodes and set(kinds) & set(self.nodes[e[k]]["labels"]) for k in ("src", "dst"))}
        ids = sorted({i for pair in pairs for i in pair})
        index = {node: i for i, node in enumerate(ids)}
        a, b = np.array([[index[s], index[d]] for s, d in pairs]).T
        rng, n = np.random.default_rng(0), len(ids)
        p, k = rng.normal(size=(n, 3)), 1.6 / n ** (1 / 3)
        for step in range(160):                                   # thuật toán Fruchterman–Reingold trong không gian 3 chiều
            diff = p[:, None] - p[None]
            move = (diff * (k * k / ((diff ** 2).sum(-1, keepdims=True) + 1e-4))).sum(1) * .5 - .6 * p * k
            pull = (p[a] - p[b]) * np.linalg.norm(p[a] - p[b], axis=1, keepdims=True) / k * .35
            np.add.at(move, a, -pull)
            np.add.at(move, b, pull)
            size = np.linalg.norm(move, axis=1, keepdims=True) + 1e-9
            p += move / size * np.minimum(size, .25 * (1 - step / 160) + .005)
        p -= p.mean(0)
        p /= np.quantile(np.linalg.norm(p, axis=1), .97)
        kind = [next(x for x in kinds if x in self.nodes[i]["labels"]) for i in ids]
        return {"nodes": [[i, self.nodes[i]["props"].get("name_vi") or self.name(i), "Concept" if x == "Disease" else x, *q]
                          for i, x, q in zip(ids, kind, p.round(3).tolist())],
                "links": [[index[s], index[d], t] for (s, d), t in pairs.items()]}


@lru_cache(maxsize=1)
def files() -> FileKB:
    return FileKB()


@lru_cache(maxsize=1)
def engine():
    from neo4j_db.embed import CACHE, CACHE_IDS, Encoder
    docs = R.load_documents()
    bm25 = R.BM25Retriever(docs)
    dense = R.DenseRetriever(json.loads(CACHE_IDS.read_text()), np.load(CACHE), Encoder())
    hybrid = R.HybridRetriever(bm25, dense)
    return [bm25, dense, hybrid, R.GraphRetriever(hybrid, *R.graph_index())], {d["id"]: d for d in docs}, files()


def neo4j_facts(question: str) -> dict | None:
    """Thử Neo4j trong Docker (dò cổng 0,3 giây trước để không phải chờ khi nó tắt)."""
    try:
        with socket.create_connection(("127.0.0.1", 7687), timeout=0.3):
            pass
        with K.open_driver("local") as driver:
            return K.KnowledgeBase(driver).facts(question)
    except Exception:                                             # đang khởi động, sai mật khẩu, chưa nạp dữ liệu...: dùng tệp
        return None


def best_sentence(text: str, words: set[str]) -> str:
    """Câu chứa nhiều từ của câu hỏi nhất, để người xem thấy ngay vì sao đoạn được chọn."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return max(parts, key=lambda s: len(words & set(re.findall(r"[a-z0-9\-]+", s.lower()))))[:360]


def search(body: dict) -> dict:
    question = str(body.get("question", "")).strip()[:300]
    if not question:
        raise ValueError("hãy nhập câu hỏi")
    english = " ".join(vi_to_en_terms(question)) if detect_vi(question) else question
    if not english:
        raise ValueError("chưa nhận ra từ khóa nào về tiểu đường trong câu hỏi, hãy thử hỏi bằng tiếng Anh")
    retrievers, docs, kb = engine()
    words = set(re.findall(r"[a-z0-9\-]{3,}", english.lower())) - {"the", "and", "for", "what", "are", "which", "how", "does"}
    methods = []
    for r in retrievers:
        hits = [{"id": i, "title": docs[i]["title"], "source": CORPUS.get(docs[i]["corpus"], docs[i]["corpus"]),
                 "text": best_sentence(docs[i]["text"], words)} for i, _ in r.search(english, 5)]
        methods.append({"name": r.name, "hits": hits})
    live = neo4j_facts(english)
    facts = live if live and live["rows"] else kb.facts(english)
    concepts = [c for c in retrievers[3].concepts_in(english) if c in kb.nodes]
    if facts["id"] in kb.nodes and facts["id"] not in concepts and "Concept" in kb.nodes[facts["id"]]["labels"]:
        concepts.append(facts["id"])
    return {"english": english if english != question else None, "methods": methods, "n_docs": len(docs),
            "facts": {"backend": "Neo4j (Cypher)" if facts is live else "tệp data/graph (Neo4j chưa chạy)", "cypher": facts["cypher"],
                      "rows": [{k: r[k] for k in ("s", "p", "o", "criterion", "source")} for r in facts["rows"]]},
            "lit": list(dict.fromkeys([*concepts, *([facts["id"]] if facts["rows"] else []), *(r["id"] for r in facts["rows"])]))}


def space(_: dict) -> dict:
    return files().space()


def saved(_: dict) -> dict:
    """20 câu hỏi của thí nghiệm mục 5.9.3 cùng câu trả lời Qwen đã lưu (chạy trực tiếp mất khoảng 1–2 phút mỗi câu trên CPU)."""
    d = json.loads((RESULTS / "tieuluan" / "ch5_kg_rag" / "kb_link.json").read_text(encoding="utf-8"))
    keys = ("question", "n_facts", "answer_passages", "answer_both", "answer_recall_passages", "answer_recall_both")
    return {"summary": d["summary"], "rows": [{k: r.get(k) for k in keys} for r in d["rows"]]}


ROUTES = {"search": search, "saved": saved, "space": space}
