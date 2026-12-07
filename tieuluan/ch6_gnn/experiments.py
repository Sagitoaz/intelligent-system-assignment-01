"""Chạy toàn bộ thực nghiệm Chương 6 và lưu kết quả vào results/tieuluan/ch6_gnn/*.json.

    graph.json        thống kê đồ thị trích dẫn, độ thuần nhất, phân bố bậc, câu Cypher đã dùng
    node.json         phân loại chủ đề bài báo: MLP, GCN, GraphSAGE, GAT, lan truyền nhãn, GCN trên cạnh xáo trộn
    smoothing.json    làm trơn quá mức: lan truyền K bước (SGC) và GCN sâu K lớp
    tsne.json         tọa độ t-SNE của bài test: vector văn bản gốc, lớp ẩn MLP, lớp ẩn GCN
    link.json         dự đoán liên kết trích dẫn (AUC, AP)

Cần Neo4j Docker đang chạy (chỉ đọc). Thời gian khoảng 20–30 phút trên CPU 3 luồng.
Chạy:  python -m tieuluan.ch6_gnn.experiments
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score

from common.paths import MODELS, RESULTS
from tieuluan.ch6_gnn.data import (CYPHER_ARTICLES, CYPHER_CITES, SETTINGS, TOPIC_IDS, TOPICS, edge_homophily,
                                   graph_stats, load_graph, make_split)
from tieuluan.ch6_gnn.link import run_link_prediction
from tieuluan.ch6_gnn.models import GraphTensors, build_model, label_propagation
from tieuluan.ch6_gnn.train import THREADS, hidden, scores, setup, train_node

OUT = RESULTS / "tieuluan" / "ch6_gnn"
MODEL_DIR = MODELS / "tieuluan" / "ch6_gnn"
GNN_NAMES = ["MLP", "GCN", "GraphSAGE", "GAT"]
SEEDS = (0, 1, 2)


def save_json(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def rewired(g, seed: int) -> np.ndarray:
    """Đồ thị đối chứng: giữ nguyên SỐ cạnh nhưng nối hai đầu ngẫu nhiên (mất hết ý nghĩa trích dẫn)."""
    rng = np.random.default_rng(seed)
    m = g.cites.shape[1]
    e = rng.integers(0, g.n, size=(2, m))
    e = e[:, e[0] != e[1]]
    return np.unique(np.hstack([e, e[::-1]]), axis=1)


# ------------------------------------------------------------------------------------- 1. thống kê đồ thị
def graph_summary(g) -> dict:
    deg = g.degree()
    info = dict(stats=graph_stats(g), cypher=dict(articles=CYPHER_ARTICLES.strip(), cites=CYPHER_CITES.strip()),
                degree_hist={int(k): int(v) for k, v in zip(*np.unique(deg, return_counts=True))},
                in_degree_hist={int(k): int(v) for k, v in zip(*np.unique(np.bincount(g.cites[1], minlength=g.n),
                                                                          return_counts=True))},
                topics={t: dict(name=TOPICS[t][0], about=int((g.topic == i).sum()),
                                single=int(((g.topic == i) & g.single).sum()),
                                by_year={int(y): int(((g.topic == i) & g.single & (g.year == y)).sum())
                                         for y in np.unique(g.year)})
                        for i, t in enumerate(TOPIC_IDS)},
                settings={})
    for name in SETTINGS:
        sp_ = make_split(g, name)
        h = edge_homophily(g, sp_.y)
        labeled = np.r_[sp_.train, sp_.val, sp_.test]
        info["settings"][name] = dict(
            name=SETTINGS[name]["name"], classes=[TOPICS[c][0] for c in sp_.classes],
            train=len(sp_.train), val=len(sp_.val), test=len(sp_.test),
            train_counts=np.bincount(sp_.y[sp_.train], minlength=sp_.n_classes).tolist(),
            test_counts=np.bincount(sp_.y[sp_.test], minlength=sp_.n_classes).tolist(),
            homophily=h["homophily"], chance=h["chance"], edges_labeled=h["edges_labeled"],
            per_class_homophily=[h["per_class"][c] for c in range(sp_.n_classes)],
            isolated_test=float((deg[sp_.test] == 0).mean()), isolated_labeled=float((deg[labeled] == 0).mean()))
    return info


# ------------------------------------------------------------------------------------ 2. phân loại nút
def subgroup(split, pred: np.ndarray, deg: np.ndarray) -> dict:
    """Tách bài test thành bài cô lập (không cạnh) và bài có cạnh, đo riêng từng nhóm."""
    t = split.test
    out = {}
    for name, mask in (("isolated", deg[t] == 0), ("connected", deg[t] > 0)):
        out[name] = dict(n=int(mask.sum()), **scores(split.y[t][mask], pred[t][mask]))
    return out


def node_classification(g, x, gt) -> dict:
    deg = g.degree()
    result = {}
    for setting in SETTINGS:
        runs = []
        seeds = SEEDS
        for seed in seeds:
            sp_ = make_split(g, setting, seed)                 # temporal3: cách chia cố định, chỉ đổi hạt khởi tạo
            row = {}
            lp = label_propagation(gt.a_hat, sp_.y, sp_.train, sp_.n_classes)
            row["Lan truyền nhãn"] = dict(test=scores(sp_.y[sp_.test], lp[sp_.test]), groups=subgroup(sp_, lp, deg))
            for name in GNN_NAMES:
                model = build_model(name, x.shape[1], sp_.n_classes)
                r = train_node(model, x, gt, sp_, seed=seed)
                row[name] = dict(test=r["test"], val=r["val"], best_epoch=r["best_epoch"], seconds=r["seconds"],
                                 epochs=len(r["history"]), groups=subgroup(sp_, r["pred"], deg),
                                 per_class_f1=f1_score(sp_.y[sp_.test], r["pred"][sp_.test], average=None).tolist())
                if seed == seeds[0]:
                    row[name]["history"] = r["history"]
                    MODEL_DIR.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), MODEL_DIR / f"{setting}_{name}.pt")
            gr = GraphTensors.from_edges(rewired(g, seed), g.n)
            r = train_node(build_model("GCN", x.shape[1], sp_.n_classes), x, gr, sp_, seed=seed)
            row["GCN, cạnh xáo trộn"] = dict(test=r["test"], groups=subgroup(sp_, r["pred"], deg))
            runs.append(dict(seed=seed, methods=row))
            print(f"  {setting} seed {seed}: " + ", ".join(f"{k} {v['test']['macro_f1']:.3f}" for k, v in row.items()))
        result[setting] = dict(runs=runs, classes=[TOPICS[c][0] for c in make_split(g, setting).classes])
    return result


# ------------------------------------------------------------------------------- 3. làm trơn quá mức
def mean_cosine(h: np.ndarray, idx: np.ndarray, rng, pairs: int = 20000) -> float:
    """Độ tương đồng cosin trung bình giữa các cặp nút ngẫu nhiên: tiến về 1 nghĩa là mọi nút giống hệt nhau."""
    hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    a, b = rng.choice(idx, pairs), rng.choice(idx, pairs)
    return float((hn[a] * hn[b]).sum(1).mean())


def smoothing(g, x, gt) -> dict:
    """(a) SGC: X_K = Â^K X rồi hồi quy logistic, K = 0..64; (b) GCN sâu 1..16 lớp, cùng cách chia temporal3."""
    sp_ = make_split(g, "temporal3")
    deg = g.degree()
    giant = np.flatnonzero(deg > 0)
    rng = np.random.default_rng(0)
    sgc, h, k_done = [], x.clone(), 0
    for k in (0, 1, 2, 3, 4, 6, 8, 16, 32, 64):
        while k_done < k:
            h, k_done = torch.sparse.mm(gt.a_hat, h), k_done + 1
        feats = h.numpy()
        clf = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced").fit(feats[sp_.train], sp_.y[sp_.train])
        pred = np.full(g.n, -1)
        pred[np.r_[sp_.train, sp_.val, sp_.test]] = clf.predict(feats[np.r_[sp_.train, sp_.val, sp_.test]])
        sgc.append(dict(k=k, test=scores(sp_.y[sp_.test], pred[sp_.test]), groups=subgroup(sp_, pred, deg),
                        cosine_connected=mean_cosine(feats, giant, rng)))
        print(f"  SGC K={k}: F1 {sgc[-1]['test']['macro_f1']:.3f}, cos {sgc[-1]['cosine_connected']:.3f}")
    deep = []
    for layers in (1, 2, 4, 8, 16):
        for seed in (0, 1):
            model = build_model("GCN", x.shape[1], sp_.n_classes, d_hidden=64, layers=layers)
            r = train_node(model, x, gt, sp_, seed=seed)
            rep = hidden(model, x, gt) if layers > 1 else None
            deep.append(dict(layers=layers, seed=seed, test=r["test"], groups=subgroup(sp_, r["pred"], deg),
                             cosine_connected=mean_cosine(rep, giant, rng) if rep is not None else None))
        print(f"  GCN {layers} lớp: F1 {np.mean([d['test']['macro_f1'] for d in deep[-2:]]):.3f}")
    return dict(setting="temporal3", sgc=sgc, deep=deep)


# ---------------------------------------------------------------------------------------- 4. t-SNE
def tsne_maps(g, x, gt) -> dict:
    """Chiếu 2 chiều các bài test (cách chia ngẫu nhiên 4 chủ đề) theo ba biểu diễn để so độ tách lớp."""
    sp_ = make_split(g, "random4", 0)
    reps = {"Vector văn bản gốc (384 chiều)": g.x}
    for name in ("MLP", "GCN"):
        model = build_model(name, x.shape[1], sp_.n_classes)
        model.load_state_dict(torch.load(MODEL_DIR / f"random4_{name}.pt"))
        reps[f"Lớp ẩn {name} (128 chiều)"] = hidden(model, x, gt)
    idx = sp_.test
    out = dict(label=sp_.y[idx].tolist(), degree=g.degree()[idx].tolist(), classes=[TOPICS[c][0] for c in sp_.classes],
               maps={})
    for title, rep in reps.items():
        xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(rep[idx])
        out["maps"][title] = np.round(xy, 3).tolist()
    return out


def main() -> None:
    setup(0)
    t0 = time.perf_counter()
    g = load_graph()
    x = torch.as_tensor(g.x)
    gt = GraphTensors.from_edges(g.undirected(), g.n)
    timings = {}
    save_json("graph", graph_summary(g))
    for name, fn in (("node", lambda: node_classification(g, x, gt)), ("smoothing", lambda: smoothing(g, x, gt)),
                     ("tsne", lambda: tsne_maps(g, x, gt)), ("link", lambda: run_link_prediction(g))):
        start = time.perf_counter()
        print(f"== {name}")
        res = fn()
        timings[name] = time.perf_counter() - start
        save_json(name, res)
    save_json("timing", dict(seconds=timings, total=time.perf_counter() - t0, threads=THREADS))
    print(f"Xong sau {(time.perf_counter() - t0) / 60:.1f} phút")


if __name__ == "__main__":
    main()
