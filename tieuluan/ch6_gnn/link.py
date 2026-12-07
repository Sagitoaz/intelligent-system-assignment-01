"""Dự đoán liên kết (link prediction) trên cạnh trích dẫn: cho hai bài báo, đoán xem giữa chúng có trích dẫn không.

Cách làm (theo kiểu bộ tự mã hóa đồ thị, Kipf & Welling 2016):
  1. Giấu 15% cặp trích dẫn (5% val, 10% test); mô hình chỉ được thấy 85% cạnh còn lại.
  2. Bộ mã hóa (GCN hoặc MLP) biến mỗi bài thành vector z; điểm của cặp (u, v) là tích vô hướng z_u · z_v.
  3. Huấn luyện để cặp có cạnh điểm cao, cặp ngẫu nhiên (mẫu âm) điểm thấp; chấm AUC trên cạnh bị giấu.
Hai loại mẫu âm khi chấm: cặp ngẫu nhiên bất kỳ (dễ) và cặp ngẫu nhiên CÙNG chủ đề (khó hơn, vì không thể
chỉ dựa vào "cùng chủ đề thì hay trích dẫn nhau").
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from tieuluan.ch6_gnn.models import gcn_norm
from tieuluan.ch6_gnn.train import setup


def unique_pairs(g) -> np.ndarray:
    """Cặp trích dẫn vô hướng (u < v), mỗi cặp một lần."""
    e = np.sort(g.cites, axis=0)
    return np.unique(e, axis=1)


def sample_negatives(rng, n: int, count: int, forbidden: set, topic=None) -> np.ndarray:
    """Lấy `count` cặp không có cạnh. Nếu truyền `topic` thì hai đầu phải cùng chủ đề (mẫu âm khó)."""
    out = set()
    groups = [np.flatnonzero(topic == t) for t in np.unique(topic)] if topic is not None else None
    sizes = np.array([len(gr) for gr in groups]) if groups else None
    while len(out) < count:
        if groups is None:
            u, v = rng.integers(0, n, 2)
        else:
            gr = groups[rng.choice(len(groups), p=sizes ** 2 / (sizes ** 2).sum())]
            u, v = rng.choice(gr, 2)
        u, v = min(u, v), max(u, v)
        if u != v and (u, v) not in forbidden:
            out.add((int(u), int(v)))
    return np.array(sorted(out)).T


def split_edges(g, seed: int, val_frac: float = 0.05, test_frac: float = 0.10) -> dict:
    rng = np.random.default_rng(seed)
    pairs = unique_pairs(g)
    order = rng.permutation(pairs.shape[1])
    n_val, n_test = int(val_frac * len(order)), int(test_frac * len(order))
    val, test, train = (pairs[:, order[:n_val]], pairs[:, order[n_val:n_val + n_test]],
                        pairs[:, order[n_val + n_test:]])
    forbidden = set(map(tuple, pairs.T))
    return dict(train=train, val=val, test=test, forbidden=forbidden,
                val_neg=sample_negatives(rng, g.n, val.shape[1], forbidden),
                test_neg=sample_negatives(rng, g.n, test.shape[1], forbidden),
                test_neg_topic=sample_negatives(rng, g.n, test.shape[1], forbidden, topic=g.topic))


def auc_ap(pos: np.ndarray, neg: np.ndarray) -> dict:
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    s = np.r_[pos, neg]
    return dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)))


def evaluate(score_fn, sp_: dict) -> dict:
    """AUC/AP trên cạnh test, với hai loại mẫu âm."""
    pos = score_fn(sp_["test"])
    return dict(random=auc_ap(pos, score_fn(sp_["test_neg"])), same_topic=auc_ap(pos, score_fn(sp_["test_neg_topic"])))


# ---------------------------------------------------------------------------------------- mốc không học
def heuristic_scores(g, sp_: dict) -> dict:
    """Ba mốc không cần huấn luyện: cosin văn bản, số láng giềng chung, Adamic–Adar (trên đồ thị train)."""
    n, tr = g.n, sp_["train"]
    a = sp.csr_matrix((np.ones(2 * tr.shape[1]), (np.r_[tr[0], tr[1]], np.r_[tr[1], tr[0]])), shape=(n, n))
    deg = np.asarray(a.sum(1)).ravel()
    a_aa = a.multiply(1 / np.log(np.maximum(deg, 2))[None, :]).tocsr()   # trọng số 1/log(bậc) cho láng giềng chung
    x = g.x / np.linalg.norm(g.x, axis=1, keepdims=True)
    fns = {
        "Cosin văn bản (không học)": lambda p: (x[p[0]] * x[p[1]]).sum(1),
        "Láng giềng chung": lambda p: np.asarray(a[p[0]].multiply(a[p[1]]).sum(1)).ravel(),
        "Adamic–Adar": lambda p: np.asarray(a_aa[p[0]].multiply(a[p[1]]).sum(1)).ravel(),
    }
    return {name: evaluate(fn, sp_) for name, fn in fns.items()}


# ------------------------------------------------------------------------------------------- mô hình học
class Encoder(nn.Module):
    """Hai lớp: GCN (dùng đồ thị train) hoặc MLP (chỉ văn bản). Đầu ra là vector z 64 chiều mỗi bài."""

    def __init__(self, kind: str, d_in: int, d_hidden: int = 128, d_out: int = 64, dropout: float = 0.2):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        self.lin1, self.lin2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)

    def forward(self, x, a_hat):
        prop = (lambda h: torch.sparse.mm(a_hat, h)) if self.kind == "GCN" else (lambda h: h)
        h = F.relu(prop(self.lin1(x)))
        return prop(self.lin2(F.dropout(h, self.dropout, self.training)))


def pair_score(z, pairs) -> torch.Tensor:
    return (z[pairs[0]] * z[pairs[1]]).sum(-1)


def train_link(kind: str, g, sp_: dict, seed: int = 0, epochs: int = 150, lr: float = 0.01, patience: int = 20) -> dict:
    """Huấn luyện bộ mã hóa với mất mát entropy chéo nhị phân; mẫu âm mới được bốc lại sau mỗi vòng."""
    setup(seed)
    rng = np.random.default_rng(seed)
    tr = sp_["train"]
    a_hat = gcn_norm(np.hstack([tr, tr[::-1]]), g.n)
    x = torch.as_tensor(g.x)
    model = Encoder(kind, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    pos = torch.as_tensor(tr)
    best, best_state, wait, history, start = -1.0, None, 0, [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        neg = torch.as_tensor(rng.integers(0, g.n, size=tr.shape))
        z = model(x, a_hat)
        logits = torch.cat([pair_score(z, pos), pair_score(z, neg)])
        target = torch.cat([torch.ones(pos.shape[1]), torch.zeros(neg.shape[1])])
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        opt.step()
        val = auc_ap(*(score_with(model, x, a_hat, sp_[k]) for k in ("val", "val_neg")))["auc"]
        history.append(dict(epoch=epoch, loss=loss.item(), val_auc=val))
        if val > best:
            best, best_state, wait, best_epoch = val, {k: v.clone() for k, v in model.state_dict().items()}, 0, epoch
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    result = evaluate(lambda p: score_with(model, x, a_hat, p), sp_)
    return dict(result, best_epoch=best_epoch, val_auc=best, seconds=time.perf_counter() - start, history=history)


@torch.no_grad()
def score_with(model, x, a_hat, pairs: np.ndarray) -> np.ndarray:
    model.eval()
    return pair_score(model(x, a_hat), torch.as_tensor(pairs)).numpy()


def run_link_prediction(g, seeds=(0, 1, 2)) -> dict:
    """Chạy đủ mốc và mô hình trên nhiều lần chia cạnh, trả về kết quả từng lần."""
    runs = []
    for seed in seeds:
        sp_ = split_edges(g, seed)
        row = heuristic_scores(g, sp_)
        for kind in ("MLP", "GCN"):
            r = train_link(kind, g, sp_, seed)
            row[f"{kind} + tích vô hướng"] = {k: r[k] for k in ("random", "same_topic")}
            row[f"{kind} + tích vô hướng"]["meta"] = {k: r[k] for k in ("best_epoch", "val_auc", "seconds")}
            if seed == seeds[0]:
                row[f"{kind} + tích vô hướng"]["meta"]["history"] = r["history"]
        runs.append(dict(seed=seed, n_train=int(sp_["train"].shape[1]), n_val=int(sp_["val"].shape[1]),
                         n_test=int(sp_["test"].shape[1]), methods=row))
    return dict(runs=runs)
