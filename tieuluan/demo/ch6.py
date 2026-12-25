"""Tab Chương 6: đoán chủ đề một bài báo PubMed từ văn bản (MLP) và từ mạng trích dẫn (GCN, GraphSAGE, GAT).

Đồ thị đọc từ data/graph/pubmed_*.jsonl, chính là các tệp đã nạp vào Neo4j, nên không cần bật Neo4j.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch

from common.paths import MODELS, RESULTS
from neo4j_db.graph import read_bundle
from tieuluan.ch6_gnn import data as D
from tieuluan.ch6_gnn.models import GraphTensors, build_model

torch.set_num_threads(3)
MODEL_DIR = MODELS / "tieuluan" / "ch6_gnn"
NAMES = ["MLP", "GCN", "GraphSAGE", "GAT"]
TOPICS = [vi for vi, _ in D.TOPICS.values()]
SETTING = "random4"


def graph_from_files() -> tuple[D.CitationGraph, dict[str, str]]:
    """Dựng lại đúng CitationGraph của D.load_graph() nhưng đọc từ tệp thay cho hai câu Cypher."""
    nodes, edges = read_bundle("pubmed")
    mesh = {n["id"]: n["props"]["name"] for n in nodes if "MeshTerm" in n["labels"] and n["props"].get("name") in D.TOPIC_MESH}
    about = {e["src"]: e["dst"] for e in edges if e["type"] == "ABOUT"}
    articles = {n["id"]: n["props"] for n in nodes if "Article" in n["labels"] and n["id"] in about}
    ids = sorted(articles)
    index = {a: i for i, a in enumerate(ids)}
    tagged: dict[str, set] = {a: set() for a in ids}
    pairs = set()
    for e in edges:
        if e["type"] == "TAGGED_WITH" and e["dst"] in mesh and e["src"] in tagged:
            tagged[e["src"]].add(mesh[e["dst"]])
        elif e["type"] == "CITES" and e["src"] != e["dst"] and e["src"] in index and e["dst"] in index:
            pairs.add((index[e["src"]], index[e["dst"]]))
    g = D.CitationGraph(ids, D.load_embeddings(ids, None), np.array([D.TOPIC_IDS.index(about[a]) for a in ids]),
                        np.array([articles[a].get("year") or -1 for a in ids]),
                        np.array([tagged[a] == {D.TOPICS[about[a]][1]} for a in ids]),
                        np.array([len(tagged[a]) for a in ids]), np.array(sorted(pairs)).T)
    return g, {a: articles[a]["title"] for a in ids}


class World:
    def __init__(self):
        self.g, self.titles = graph_from_files()
        self.x, self.edges = torch.from_numpy(self.g.x), self.g.undirected()
        self.split = D.make_split(self.g, SETTING, 0)              # đúng cách chia mà các mô hình đã lưu dùng khi học
        self.models = {}
        for name in NAMES:
            m = build_model(name, self.x.shape[1], len(TOPICS))
            m.load_state_dict(torch.load(MODEL_DIR / f"{SETTING}_{name}.pt"))
            self.models[name] = m.eval()
        self.proba = self.run(self.edges)
        test = self.split.test
        self.accuracy = {n: float((p[test].argmax(1) == self.split.y[test]).mean()) for n, p in self.proba.items()}
        self.degree = self.g.degree()

    def run(self, edges: np.ndarray) -> dict[str, np.ndarray]:
        """Xác suất bốn chủ đề của mọi bài báo theo từng mô hình."""
        gt = GraphTensors.from_edges(edges, self.g.n)
        with torch.no_grad():
            return {n: torch.softmax(m(self.x, gt), 1).numpy() for n, m in self.models.items()}


@lru_cache(maxsize=1)
def world() -> World:
    return World()


def brief(w: World, i: int) -> dict:
    return {"index": int(i), "title": w.titles[w.g.ids[i]], "year": int(w.g.year[i]), "topic": TOPICS[w.g.topic[i]],
            "degree": int(w.degree[i]), "pmid": w.g.ids[i].split(":")[1]}


def articles(body: dict) -> dict:
    """Bài báo của tập kiểm tra: lọc theo từ trong tiêu đề, hoặc chỉ lấy bài mà văn bản và đồ thị cho kết quả khác nhau."""
    w = world()
    query, test = str(body.get("query", "")).lower().strip(), w.split.test
    if body.get("disagree"):
        test = test[w.proba["MLP"][test].argmax(1) != w.proba["GCN"][test].argmax(1)]
    test = test[(w.degree[test] >= 2) & (w.degree[test] <= 25)]
    if query:
        test = np.array([i for i in test if query in w.titles[w.g.ids[i]].lower()], dtype=int)
    rng = np.random.default_rng(int(body.get("seed", 0)))
    pick = rng.permutation(test)[:8]
    return {"articles": [brief(w, i) for i in pick], "found": len(test), "accuracy": w.accuracy,
            "stats": {"nodes": w.g.n, "edges": int(w.g.cites.shape[1]), "test": len(w.split.test)}}


def predict(body: dict) -> dict:
    """Dự đoán của bốn mô hình cho một bài, có và không có các cạnh trích dẫn của bài đó."""
    w, i = world(), int(body["index"])
    if not 0 <= i < w.g.n:
        raise ValueError("không có bài báo này")
    cut = w.run(w.edges[:, (w.edges[0] != i) & (w.edges[1] != i)])
    near = w.edges[1][w.edges[0] == i][:24]
    inside = {int(i), *map(int, near)}
    links = [[int(a), int(b)] for a, b in w.g.cites.T if int(a) in inside and int(b) in inside]
    train = set(w.split.train.tolist())
    return {"article": brief(w, i), "topics": TOPICS,
            "models": [{"name": n, "with": w.proba[n][i].tolist(), "without": cut[n][i].tolist()} for n in NAMES],
            "nodes": [{**brief(w, j), "center": bool(j == i), "train": int(j) in train} for j in [i, *near]], "links": links}


def galaxy(_: dict) -> dict:
    """Bản đồ t-SNE đã lưu của các bài kiểm tra, trong ba không gian: văn bản gốc, lớp ẩn MLP, lớp ẩn GCN."""
    w = world()
    d = json.loads((RESULTS / "tieuluan" / "ch6_gnn" / "tsne.json").read_text(encoding="utf-8"))
    test = w.split.test
    if d["label"] != w.split.y[test].tolist() or d["degree"] != w.degree[test].tolist():
        raise RuntimeError("tsne.json không khớp với đồ thị hiện tại, hãy chạy lại python -m tieuluan.ch6_gnn.experiments")
    maps = []
    for name, xy in d["maps"].items():                            # đưa cả ba bản đồ về cùng khung [-1, 1]
        xy = np.array(xy)
        xy = 2 * (xy - xy.min(0)) / np.ptp(xy, axis=0) - 1
        maps.append({"name": name, "xy": xy.round(3).tolist()})
    return {"index": test.tolist(), "label": d["label"], "title": [w.titles[w.g.ids[i]] for i in test], "maps": maps}


ROUTES = {"articles": articles, "predict": predict, "galaxy": galaxy}
