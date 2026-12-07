"""Các mô hình của Chương 6, cài bằng PyTorch thuần (không dùng thư viện GNN có sẵn) để thấy rõ từng phép tính.

    MLP         chỉ nhìn vector văn bản của chính bài báo, bỏ qua cạnh (mốc so sánh)
    GCN         Kipf & Welling (2017):  H' = σ( Â H W ),  Â = D^-1/2 (A + I) D^-1/2
    GraphSAGE   Hamilton và cộng sự (2017), gộp trung bình:  h_v' = σ( W1 h_v + W2 · mean_{u∈N(v)} h_u )
    GAT         Veličković và cộng sự (2018): trọng số láng giềng α_vu học được bằng cơ chế chú ý
    label_propagation   lan truyền nhãn, chỉ dùng cạnh, không dùng văn bản (mốc so sánh thứ hai)

Dropout chỉ đặt ở lớp ẩn (không đặt trên vector văn bản đầu vào) để mọi mô hình được điều chuẩn như nhau.

Nói đơn giản: mỗi lớp GNN cho mỗi bài báo "hỏi ý kiến" các bài nó trích dẫn hoặc được trích dẫn, trộn ý kiến đó
với thông tin của chính nó, rồi qua một phép biến đổi học được. Xếp K lớp thì bài báo nghe được láng giềng cách K bước.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ------------------------------------------------------------------------------------- ma trận lan truyền
def sparse(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int) -> torch.Tensor:
    index = torch.as_tensor(np.vstack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(index, torch.as_tensor(vals, dtype=torch.float32), (n, n),
                                   check_invariants=False).coalesce().to_sparse_csr()   # CSR: nhân nhanh hơn


def gcn_norm(edges: np.ndarray, n: int) -> torch.Tensor:
    """Â = D^-1/2 (A + I) D^-1/2, với D là bậc của A + I. Thêm I (tự nối) để nút giữ thông tin của chính nó;
    chia cho căn bậc hai bậc của hai đầu để nút có nhiều láng giềng không lấn át."""
    loops = np.arange(n)
    rows, cols = np.concatenate([edges[0], loops]), np.concatenate([edges[1], loops])
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    vals = 1.0 / np.sqrt(deg[rows] * deg[cols])
    return sparse(rows, cols, vals, n)


def mean_norm(edges: np.ndarray, n: int) -> torch.Tensor:
    """D^-1 A: mỗi hàng là trung bình của láng giềng (nút cô lập có hàng toàn 0)."""
    deg = np.bincount(edges[0], minlength=n).astype(np.float32)
    return sparse(edges[0], edges[1], 1.0 / deg[edges[0]], n)


@dataclass
class GraphTensors:
    """Ba cách biểu diễn cùng một đồ thị, mỗi mô hình dùng một cách."""
    a_hat: torch.Tensor        # cho GCN
    a_mean: torch.Tensor       # cho GraphSAGE
    edge_index: torch.Tensor   # danh sách cạnh có tự nối, cho GAT (2 x E: nguồn -> đích)
    n: int

    @classmethod
    def from_edges(cls, edges: np.ndarray, n: int) -> "GraphTensors":
        """edges: cạnh vô hướng đã có cả hai chiều (2 x m)."""
        loops = np.arange(n)
        with_loops = np.hstack([edges, np.vstack([loops, loops])])
        return cls(gcn_norm(edges, n), mean_norm(edges, n), torch.as_tensor(with_loops, dtype=torch.long), n)


# ------------------------------------------------------------------------------------------------ mô hình
class MLP(nn.Module):
    """Hai lớp kết nối đầy đủ, chỉ dùng vector văn bản."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.5):
        super().__init__()
        self.lin1, self.lin2, self.dropout = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out), dropout

    def hidden(self, x, graph=None):
        return F.relu(self.lin1(x))

    def forward(self, x, graph=None):
        return self.lin2(F.dropout(self.hidden(x, graph), self.dropout, self.training))


class GCN(nn.Module):
    """K lớp GCN. Mỗi lớp: H' = Â (H W) – nhân ma trận thưa Â với đặc trưng đã biến đổi."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, layers: int = 2, dropout: float = 0.5):
        super().__init__()
        dims = [d_in] + [d_hidden] * (layers - 1) + [d_out]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.dropout = dropout

    def hidden(self, x, graph: GraphTensors):
        h = x
        for i, lin in enumerate(self.lins[:-1]):
            h = F.dropout(h, self.dropout, self.training) if i > 0 else h
            h = F.relu(torch.sparse.mm(graph.a_hat, lin(h)))
        return h

    def forward(self, x, graph: GraphTensors):
        h = F.dropout(self.hidden(x, graph), self.dropout, self.training)
        return torch.sparse.mm(graph.a_hat, self.lins[-1](h))


class SAGELayer(nn.Module):
    """h_v' = W1 h_v + W2 · trung bình(h_u, u là láng giềng của v). Tách riêng "bản thân" và "láng giềng"."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.self_lin, self.neigh_lin = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out, bias=False)

    def forward(self, h, graph: GraphTensors):
        return self.self_lin(h) + self.neigh_lin(torch.sparse.mm(graph.a_mean, h))


class GraphSAGE(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.5):
        super().__init__()
        self.l1, self.l2, self.dropout = SAGELayer(d_in, d_hidden), SAGELayer(d_hidden, d_out), dropout

    def hidden(self, x, graph):
        return F.relu(self.l1(x, graph))

    def forward(self, x, graph):
        return self.l2(F.dropout(self.hidden(x, graph), self.dropout, self.training), graph)


class GATLayer(nn.Module):
    """Một lớp chú ý đồ thị nhiều đầu.

    e_vu = LeakyReLU( aᵀ [W h_v ‖ W h_u] ),  α_vu = softmax_u(e_vu),  h_v' = Σ_u α_vu W h_u.
    Softmax chỉ chạy trên láng giềng của v (kể cả chính v), cài bằng scatter theo nút đích."""

    def __init__(self, d_in: int, d_out: int, heads: int, concat: bool = True, dropout: float = 0.5):
        super().__init__()
        self.heads, self.d_out, self.concat, self.dropout = heads, d_out, concat, dropout
        self.lin = nn.Linear(d_in, heads * d_out, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, d_out))
        self.att_dst = nn.Parameter(torch.empty(heads, d_out))
        self.bias = nn.Parameter(torch.zeros(heads * d_out if concat else d_out))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def attention(self, h, edge_index, n):
        """Trả về hệ số chú ý α (E x heads) cho mọi cạnh u -> v."""
        src, dst = edge_index
        score = F.leaky_relu((h * self.att_src).sum(-1)[src] + (h * self.att_dst).sum(-1)[dst], 0.2)
        top = torch.full((n, self.heads), -1e9).scatter_reduce(0, dst[:, None].expand_as(score), score, "amax")
        w = torch.exp(score - top[dst])
        return w / torch.zeros(n, self.heads).index_add_(0, dst, w)[dst]

    def forward(self, x, graph: GraphTensors):
        n, (src, dst) = graph.n, graph.edge_index
        h = self.lin(x).view(n, self.heads, self.d_out)
        alpha = F.dropout(self.attention(h, graph.edge_index, n), self.dropout, self.training)
        out = torch.zeros_like(h).index_add_(0, dst, alpha[..., None] * h[src])
        out = out.reshape(n, -1) if self.concat else out.mean(1)
        return out + self.bias


class GAT(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.l1 = GATLayer(d_in, d_hidden // heads, heads, concat=True, dropout=dropout)
        self.l2 = GATLayer(d_hidden, d_out, 1, concat=False, dropout=dropout)
        self.dropout = dropout

    def hidden(self, x, graph):
        return F.elu(self.l1(x, graph))

    def forward(self, x, graph):
        return self.l2(F.dropout(self.hidden(x, graph), self.dropout, self.training), graph)


def build_model(name: str, d_in: int, d_out: int, d_hidden: int = 128, layers: int = 2) -> nn.Module:
    if name == "MLP":
        return MLP(d_in, d_hidden, d_out)
    if name == "GCN":
        return GCN(d_in, d_hidden if layers > 1 else d_out, d_out, layers=layers)
    if name == "GraphSAGE":
        return GraphSAGE(d_in, d_hidden, d_out)
    if name == "GAT":
        return GAT(d_in, d_hidden, d_out)
    raise ValueError(name)


# ------------------------------------------------------------------------------- mốc chỉ dùng cấu trúc
def label_propagation(a_hat: torch.Tensor, y: np.ndarray, train: np.ndarray, n_classes: int,
                      alpha: float = 0.9, iters: int = 50) -> np.ndarray:
    """Lan truyền nhãn (Zhou và cộng sự, 2004): Y ← α Â Y + (1-α) Y0, Y0 là one-hot của nút train.

    Không dùng văn bản. Nút không nối được tới nút train nào nhận lớp đông nhất của tập train."""
    y0 = torch.zeros(a_hat.shape[0], n_classes)
    y0[torch.as_tensor(train), torch.as_tensor(y[train])] = 1.0
    out = y0.clone()
    for _ in range(iters):
        out = alpha * torch.sparse.mm(a_hat, out) + (1 - alpha) * y0
    pred = out.argmax(1).numpy()
    pred[out.sum(1).numpy() == 0] = np.bincount(y[train]).argmax()
    return pred
