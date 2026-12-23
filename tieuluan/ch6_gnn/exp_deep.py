"""GNN sâu 6 lớp (có kết nối tắt) trên hai đồ thị lấy từ Neo4j: trích dẫn PubMed và PrimeKG quanh bệnh tiểu đường.

Mạng là hợp của các hàm:  f = D6 ∘ G5 ∘ G4 ∘ G3 ∘ G2 ∘ R ∘ D1,  với
    D(H) = HW + b               lớp tuyến tính áp cho từng nút
    R(H) = max(0, H)            ReLU
    G(H) = H + R(Â H W)         một lớp truyền thông điệp GCN cộng kết nối tắt (giữ lại thông tin của chính nút)
Kết nối tắt là cách chống làm trơn quá mức (mục 6.7): thông tin gốc luôn có đường đi thẳng lên lớp trên.

    pubmed   phân loại chủ đề bài báo (4 lớp): so với MLP, GCN 2 lớp và GCN 6 lớp không có kết nối tắt
    primekg  dự đoán cạnh bị giấu (thuốc–gen, thuốc–bệnh, gen–pathway...); mẫu âm giữ nguyên LOẠI của hai đầu

Chạy:  python -m tieuluan.ch6_gnn.exp_deep pubmed | primekg       (pubmed cần Neo4j đang chạy)
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from common.paths import PROCESSED, RESULTS
from tieuluan.ch6_gnn.link import auc_ap, pair_score
from tieuluan.ch6_gnn.models import GCN, MLP, GraphTensors, gcn_norm
from tieuluan.ch6_gnn.train import setup, train_node

OUT = RESULTS / "tieuluan" / "ch6_gnn"
SEEDS = (0, 1, 2)


class ResGCN(nn.Module):
    """Sáu lớp có tham số: D1 (tuyến tính) – bốn lớp G có kết nối tắt – D6 (tuyến tính)."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, blocks: int = 4, dropout: float = 0.5):
        super().__init__()
        self.first, self.last = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)
        self.blocks = nn.ModuleList(nn.Linear(d_hidden, d_hidden) for _ in range(blocks))
        self.dropout = dropout

    def hidden(self, x, a_hat):
        h = F.relu(self.first(x))                                                            # R ∘ D1
        for w in self.blocks:                                                                # G2 … G5
            h = h + F.relu(torch.sparse.mm(a_hat, w(F.dropout(h, self.dropout, self.training))))
        return h

    def forward(self, x, graph):
        a_hat = graph.a_hat if hasattr(graph, "a_hat") else graph
        return self.last(F.dropout(self.hidden(x, a_hat), self.dropout, self.training))


# ------------------------------------------------------------------------------------------------ đồ thị 1: PubMed
def run_pubmed() -> dict:
    from tieuluan.ch6_gnn.data import load_graph, make_split
    g = load_graph()
    x, gt = torch.as_tensor(g.x), GraphTensors.from_edges(g.undirected(), g.n)
    d = x.shape[1]
    builders = {"MLP (2 lớp)": lambda k: MLP(d, 128, k), "GCN (2 lớp)": lambda k: GCN(d, 128, k, layers=2),
                "GCN 6 lớp, không kết nối tắt": lambda k: GCN(d, 128, k, layers=6), "GCN 6 lớp, có kết nối tắt": lambda k: ResGCN(d, 128, k)}
    out = {}
    for name, make in builders.items():
        runs = []
        for seed in SEEDS:
            s = make_split(g, "random4", seed)
            model = make(s.n_classes)
            r = train_node(model, x, gt, s, seed=seed)
            runs.append({**r["test"], "seconds": r["seconds"], "params": sum(p.numel() for p in model.parameters())})
        out[name] = runs
        print("pubmed", name, np.mean([r["macro_f1"] for r in runs]).round(4), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ đồ thị 2: PrimeKG
def load_primekg() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Cạnh (2 × m, mỗi cặp một lần), loại từng nút, tên các loại, tên nút. Cùng dữ liệu với phần PrimeKG trong Neo4j."""
    p = pd.read_csv(PROCESSED / "primekg_diabetes_subgraph.csv")
    nodes = pd.concat([p[["head_id", "head_type", "head_name"]].set_axis(["id", "type", "name"], axis=1),
                       p[["tail_id", "tail_type", "tail_name"]].set_axis(["id", "type", "name"], axis=1)]).drop_duplicates("id").reset_index(drop=True)
    index, types = {i: k for k, i in enumerate(nodes.id)}, sorted(nodes.type.unique())
    e = np.sort(np.array([[index[a] for a in p.head_id], [index[b] for b in p.tail_id]]), axis=0)
    e = np.unique(e[:, e[0] != e[1]], axis=1)
    return e, np.array([types.index(t) for t in nodes.type]), types, nodes.name.tolist()


def typed_negatives(rng, pairs: np.ndarray, kind: np.ndarray, known: set) -> np.ndarray:
    """Mẫu âm: giữ đầu u, thay v bằng một nút CÙNG LOẠI với v mà chưa có cạnh (không đoán được chỉ nhờ loại nút)."""
    pools, out = {t: np.flatnonzero(kind == t) for t in np.unique(kind)}, []
    for u, v in pairs.T:
        for _ in range(50):
            w = int(rng.choice(pools[kind[v]]))
            if w != u and (min(u, w), max(u, w)) not in known:
                break
        out.append((u, w))
    return np.array(out).T


class LinkNet(nn.Module):
    """Mỗi nút có một vector học được (PrimeKG không có đặc trưng số); GNN hoặc không GNN phía sau, điểm cặp = z_u · z_v."""

    def __init__(self, n: int, use_graph: bool, dim: int = 64):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(n, dim) * 0.1)
        self.net = ResGCN(dim, dim, dim, dropout=0.3) if use_graph else None

    def forward(self, a_hat):
        return self.net(self.emb, a_hat) if self.net else self.emb


def run_primekg() -> dict:
    e, kind, types, _ = load_primekg()
    n, known, out = len(kind), set(map(tuple, e.T)), {}
    for seed in SEEDS:
        setup(seed)
        rng = np.random.default_rng(seed)
        order = rng.permutation(e.shape[1])
        a, b = int(0.05 * len(order)), int(0.15 * len(order))
        val, test, train = e[:, order[:a]], e[:, order[a:b]], e[:, order[b:]]
        val_neg, test_neg = typed_negatives(rng, val, kind, known), typed_negatives(rng, test, kind, known)
        both = np.hstack([train, train[::-1]])
        adj = sp.csr_matrix((np.ones(both.shape[1]), (both[0], both[1])), shape=(n, n))
        deg = np.asarray(adj.sum(1)).ravel()
        weighted = adj.multiply(1 / np.log(np.maximum(deg, 2))[None, :]).tocsr()
        fixed = {"Bậc của hai nút": lambda p: np.log1p(deg[p[0]]) + np.log1p(deg[p[1]]),
                 "Adamic–Adar": lambda p: np.asarray(weighted[p[0]].multiply(adj[p[1]]).sum(1)).ravel()}
        for name, fn in fixed.items():
            out.setdefault(name, []).append(auc_ap(fn(test), fn(test_neg)))
        a_hat = gcn_norm(both, n)
        for name, use_graph in (("Vector nút, không GNN", False), ("GCN 6 lớp, có kết nối tắt", True)):
            setup(seed)
            model, t0 = LinkNet(n, use_graph), time.perf_counter()
            opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
            score = lambda p: pair_score(model(a_hat), torch.as_tensor(p)).detach().numpy()     # noqa: B023, E731
            best, state, wait = -1.0, None, 0
            for _ in range(300):
                model.train()
                opt.zero_grad()
                neg = typed_negatives_fast(rng, train, kind)
                z = model(a_hat)
                logits = torch.cat([pair_score(z, torch.as_tensor(train)), pair_score(z, torch.as_tensor(neg))])
                F.binary_cross_entropy_with_logits(logits, torch.cat([torch.ones(train.shape[1]), torch.zeros(train.shape[1])])).backward()
                opt.step()
                model.eval()
                v = auc_ap(score(val), score(val_neg))["auc"]
                if v > best:
                    best, state, wait = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
                else:
                    wait += 1
                    if wait >= 40:
                        break
            model.load_state_dict(state)
            out.setdefault(name, []).append({**auc_ap(score(test), score(test_neg)), "seconds": time.perf_counter() - t0,
                                             "params": sum(p.numel() for p in model.parameters())})
    for k, r in out.items():
        print("primekg", k, np.mean([x["auc"] for x in r]).round(4), np.mean([x["ap"] for x in r]).round(4), flush=True)
    return {"n": n, "edges": int(e.shape[1]), "types": {t: int((kind == i).sum()) for i, t in enumerate(types)}, "n_test": int(test.shape[1]), "runs": out}


def typed_negatives_fast(rng, pairs: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """Bản nhanh cho lúc huấn luyện: xáo trộn đầu v trong từng loại nút (đôi khi trúng cạnh thật, tỉ lệ rất nhỏ)."""
    v = pairs[1].copy()
    for t in np.unique(kind[v]):
        at = np.flatnonzero(kind[v] == t)
        v[at] = rng.choice(np.flatnonzero(kind == t), size=len(at))
    return np.vstack([pairs[0], v])


if __name__ == "__main__":
    task = sys.argv[1]
    result = {"pubmed": run_pubmed, "primekg": run_primekg}[task]()
    (OUT / f"deep_{task}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
