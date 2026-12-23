"""Sinh và chạy notebook Chương 6: notebooks/tieuluan/ch6_gnn.ipynb

Cần Neo4j Docker đang chạy (chỉ đọc) và đã chạy `python -m tieuluan.ch6_gnn.experiments` (để có kết quả đầy đủ).
Notebook chỉ huấn luyện lại MLP và GCN một lần để minh họa (khoảng 2–4 phút), phần còn lại đọc kết quả đã lưu.
Chạy:  python -m tieuluan.ch6_gnn.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch6_gnn.ipynb"

CELLS = [
    ("md", """
# Chương 6 – Học sâu trên đồ thị (Graph Neural Network)

Notebook đi lại các bước của Chương 6 trên **đồ thị trích dẫn bài báo PubMed 2024–2026** lấy từ Neo4j (KG của Chương 5):

| Phần | Nội dung | Mục trong báo cáo |
|---|---|---|
| 1 | Lấy đồ thị từ Neo4j bằng Cypher, thống kê, phân bố bậc | 6.2, 6.5 |
| 2 | Ma trận kề và phép chuẩn hóa Â = D^-1/2 (A+I) D^-1/2 trên ví dụ nhỏ | 6.3 |
| 3 | Độ thuần nhất (homophily) của đồ thị | 6.5 |
| 4 | Huấn luyện lại MLP và GCN (chia theo năm) | 6.6 |
| 5 | Kết quả đầy đủ: MLP, GCN, GraphSAGE, GAT, lan truyền nhãn | 6.6 |
| 6 | Làm trơn quá mức (over-smoothing) | 6.7 |
| 7 | Dự đoán liên kết trích dẫn | 6.8 |

**Cách chạy:** bật Neo4j (`docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d`), rồi chọn
*Kernel → Restart Kernel and Run All*. Mọi phép tính dùng tối đa 3 luồng CPU.
"""),
    ("md", """
## 1. Lấy đồ thị trích dẫn từ Neo4j

Hai câu Cypher dưới đây (in ra từ `tieuluan/ch6_gnn/data.py`) là toàn bộ cách lấy dữ liệu: câu 1 lấy mỗi bài báo,
năm xuất bản, chủ đề (cạnh `ABOUT`) và các từ khóa MeSH chủ đề; câu 2 lấy mọi cạnh `CITES`. Chỉ đọc, không sửa CSDL.
Vector văn bản 384 chiều là thuộc tính `embedding` của nút (đọc từ bản đệm giống hệt trong `data/graph`).
"""),
    ("code", """
import json
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display

from tieuluan.ch6_gnn.data import CYPHER_ARTICLES, CYPHER_CITES, load_graph, graph_stats, make_split, edge_homophily, TOPICS, TOPIC_IDS

torch.set_num_threads(3)                 # dùng chung máy: tối đa 3 luồng
print(CYPHER_ARTICLES)
print(CYPHER_CITES)
g = load_graph()                         # mở kết nối Neo4j (Docker), chạy 2 câu Cypher
print("Ma trận đặc trưng X:", g.x.shape, "| số cạnh CITES đọc được:", g.raw_cites, "| cạnh tự trỏ bị bỏ:", g.self_cites)
pd.Series(graph_stats(g)).to_frame("giá trị")
"""),
    ("md", """
Bảng trên cho thấy đồ thị rất **thưa**: bậc trung vị chỉ khoảng 1 và hàng nghìn bài không có cạnh nào (bài cô lập).
Hình phân bố bậc (thang log) có đuôi dài: vài bài tổng quan được trích rất nhiều lần, đa số được trích 0–2 lần.
"""),
    ("code", """
display(Image("figures/tieuluan/ch6_gnn/ch6_degree.png", width=650))
display(Image("figures/tieuluan/ch6_gnn/ch6_ego.png", width=650))
"""),
    ("md", """
## 2. Ma trận kề và phép chuẩn hóa của GCN trên ví dụ 4 nút

Đồ thị 4 bài: 0–1, 1–2, 1–3 (bài 1 là "trung tâm"). Ma trận kề A có A[i, j] = 1 nếu có cạnh. GCN dùng
Â = D^-1/2 (A + I) D^-1/2: thêm I để mỗi nút giữ thông tin của chính nó, chia cho căn bậc hai bậc của hai đầu
để nút nhiều láng giềng không lấn át. Nhân Â với ma trận đặc trưng H nghĩa là **mỗi nút lấy trung bình có trọng số
của chính nó và láng giềng** – đó là một bước truyền thông điệp.
"""),
    ("code", """
from tieuluan.ch6_gnn.models import gcn_norm
edges = np.array([[0, 1, 1, 2, 1, 3], [1, 0, 2, 1, 3, 1]])     # cạnh vô hướng, ghi cả hai chiều
A = np.zeros((4, 4)); A[edges[0], edges[1]] = 1
A_hat = gcn_norm(edges, 4).to_dense().numpy()
H = np.array([[1.0], [0.0], [0.0], [0.0]])                        # chỉ bài 0 mang tín hiệu
print("A =\\n", A)
print("Â =\\n", A_hat.round(3))
print("Â·H (sau 1 bước):", (A_hat @ H).ravel().round(3))
print("Â²·H (sau 2 bước):", (A_hat @ A_hat @ H).ravel().round(3), "← tín hiệu của bài 0 đã tới bài 2, 3 (cách 2 bước)")
"""),
    ("md", """
## 3. Độ thuần nhất (homophily): cạnh trích dẫn có nối các bài cùng chủ đề không?

Nếu phần lớn cạnh nối hai bài **cùng** chủ đề (homophily cao), việc trộn thông tin láng giềng sẽ giúp phân loại.
So với mức ngẫu nhiên Σ p_k² (xác suất hai bài bốc ngẫu nhiên cùng chủ đề).
"""),
    ("code", """
rows = []
for setting in ("random4", "temporal3"):
    sp_ = make_split(g, setting)
    h = edge_homophily(g, sp_.y)
    rows.append(dict(cach_chia=setting, so_canh_co_nhan_2_dau=h["edges_labeled"], homophily=round(h["homophily"], 3),
                     muc_ngau_nhien=round(h["chance"], 3),
                     **{f"h[{TOPICS[c][0]}]": round(h["per_class"][i], 3) for i, c in enumerate(sp_.classes)}))
pd.DataFrame(rows)
"""),
    ("md", """
## 4. Huấn luyện lại MLP và GCN – chia theo năm (train ≤ 2024, val 2025, test ≥ 2026)

Bài toán: đoán chủ đề (típ 1 / thai kỳ / tiền tiểu đường) của bài báo. Típ 2 không dùng ở cách chia này vì mọi bài
típ 2 trong KG đều xuất bản từ 2025 (PubMed được lấy theo "8.000 bài mới nhất"); các bài đó vẫn nằm trong đồ thị
như nút không nhãn. MLP chỉ đọc vector văn bản; GCN đọc thêm cạnh trích dẫn. Mỗi mô hình chạy khoảng 30–60 giây.
"""),
    ("code", """
from tieuluan.ch6_gnn.models import GraphTensors, build_model
from tieuluan.ch6_gnn.train import train_node, scores

x = torch.as_tensor(g.x)
graph = GraphTensors.from_edges(g.undirected(), g.n)
split = make_split(g, "temporal3")
deg = g.degree()
iso = deg[split.test] == 0
for name in ("MLP", "GCN"):
    r = train_node(build_model(name, x.shape[1], split.n_classes), x, graph, split, seed=0)
    t = split.test
    print(f"{name:4s} test acc {r['test']['accuracy']:.3f}  macro-F1 {r['test']['macro_f1']:.3f} | "
          f"bài cô lập {scores(split.y[t[iso]], r['pred'][t[iso]])['accuracy']:.3f}  "
          f"bài có cạnh {scores(split.y[t[~iso]], r['pred'][t[~iso]])['accuracy']:.3f} | {r['seconds']:.0f} giây")
"""),
    ("md", """
## 5. Kết quả đầy đủ (đọc từ `results/tieuluan/ch6_gnn/node.json`)

Bảng gom trung bình ± độ lệch chuẩn qua 3 lần chạy cho hai cách chia, kèm mốc lan truyền nhãn (chỉ dùng cạnh) và
GCN trên đồ thị có cạnh xáo trộn ngẫu nhiên (cùng số cạnh, mất ý nghĩa trích dẫn).
"""),
    ("code", """
node = json.loads(open("results/tieuluan/ch6_gnn/node.json", encoding="utf-8").read())
rows = []
for setting, res in node.items():
    for m in res["runs"][0]["methods"]:
        acc = [r["methods"][m]["test"]["accuracy"] for r in res["runs"]]
        f1 = [r["methods"][m]["test"]["macro_f1"] for r in res["runs"]]
        iso_acc = [r["methods"][m]["groups"]["isolated"]["accuracy"] for r in res["runs"]]
        con_acc = [r["methods"][m]["groups"]["connected"]["accuracy"] for r in res["runs"]]
        rows.append(dict(cach_chia=setting, phuong_phap=m, accuracy=f"{np.mean(acc):.3f} ± {np.std(acc):.3f}",
                         macro_f1=f"{np.mean(f1):.3f} ± {np.std(f1):.3f}", acc_bai_co_lap=round(np.mean(iso_acc), 3),
                         acc_bai_co_canh=round(np.mean(con_acc), 3)))
pd.DataFrame(rows)
"""),
    ("code", """
for name in ("ch6_results", "ch6_subgroup", "ch6_learning", "ch6_tsne"):
    display(Image(f"figures/tieuluan/ch6_gnn/{name}.png", width=800))
"""),
    ("md", """
## 6. Làm trơn quá mức (over-smoothing)

Lặp phép nhân Â nhiều lần (X_K = Â^K X) làm vector của các bài trong cùng thành phần liên thông ngày càng giống nhau
(cosin trung bình tiến về 1). Vài bước đầu có ích (gom thông tin láng giềng), quá nhiều bước làm mất thông tin riêng
của từng bài. Ô dưới tính lại độ tương đồng cosin cho vài giá trị K ngay trong notebook.
"""),
    ("code", """
rng = np.random.default_rng(0)
connected = np.flatnonzero(deg > 0)
a, b = rng.choice(connected, 20000), rng.choice(connected, 20000)
h = x.clone()
for k in range(0, 65):
    if k in (0, 1, 2, 4, 8, 16, 32, 64):
        hn = torch.nn.functional.normalize(h, dim=1).numpy()
        print(f"K = {k:2d}: cosin trung bình giữa hai bài có cạnh bất kỳ = {(hn[a] * hn[b]).sum(1).mean():.3f}")
    h = torch.sparse.mm(graph.a_hat, h)
display(Image("figures/tieuluan/ch6_gnn/ch6_smoothing.png", width=800))
"""),
    ("md", """
## 7. Dự đoán liên kết trích dẫn

Giấu 15% cặp trích dẫn, học vector z cho mỗi bài từ phần còn lại, chấm AUC trên cặp bị giấu so với cặp không có cạnh.
Hai loại mẫu âm: ngẫu nhiên (dễ) và cùng chủ đề (khó hơn).
"""),
    ("code", """
link = json.loads(open("results/tieuluan/ch6_gnn/link.json", encoding="utf-8").read())
rows = []
for m in link["runs"][0]["methods"]:
    for neg in ("random", "same_topic"):
        auc = [r["methods"][m][neg]["auc"] for r in link["runs"]]
        ap = [r["methods"][m][neg]["ap"] for r in link["runs"]]
        rows.append(dict(phuong_phap=m, mau_am=neg, AUC=round(np.mean(auc), 3), AP=round(np.mean(ap), 3)))
display(pd.DataFrame(rows).pivot(index="phuong_phap", columns="mau_am", values=["AUC", "AP"]))
display(Image("figures/tieuluan/ch6_gnn/ch6_link.png", width=800))
"""),
    ("md", """
## 8. GNN sáu lớp có kết nối tắt trên hai đồ thị

`f = D6 ∘ G5 ∘ G4 ∘ G3 ∘ G2 ∘ R ∘ D1` với `G(H) = H + ReLU(Â H W)`. Kết quả đọc từ `exp_deep.py`: phân loại chủ đề trên PubMed
và dự đoán cạnh bị giấu trên PrimeKG (mẫu âm giữ nguyên loại nút).
"""),
    ("code", """
from tieuluan.ch6_gnn.exp_deep import ResGCN
print(ResGCN(384, 128, 4))
pub = json.loads(open("results/tieuluan/ch6_gnn/deep_pubmed.json", encoding="utf-8").read())
display(pd.DataFrame({k: {m: np.mean([r[m] for r in runs]) for m in ("accuracy", "macro_f1")} for k, runs in pub.items()}).T.round(3))
prime = json.loads(open("results/tieuluan/ch6_gnn/deep_primekg.json", encoding="utf-8").read())
display(pd.DataFrame({k: {m: np.mean([r[m] for r in runs]) for m in ("auc", "ap")} for k, runs in prime["runs"].items()}).T.round(3))
"""),
    ("md", """
## Tóm tắt

- Đồ thị trích dẫn lấy trực tiếp từ KG Neo4j bằng hai câu Cypher; thưa, nhiều bài cô lập, homophily cao nhưng
  không đều (típ 2 và tiền tiểu đường trích dẫn lẫn nhau nhiều).
- Vector văn bản đã gần như đủ để đoán chủ đề. Chỉ GraphSAGE (tách riêng thông tin bản thân và láng giềng) vượt MLP;
  GCN và GAT thua nhẹ vì bị láng giềng khác chủ đề kéo lệch. Bài cô lập không được cạnh giúp gì.
- Xáo trộn cạnh làm GCN tụt mạnh: lợi ích của GNN đến từ ý nghĩa của trích dẫn, không phải từ phép làm trơn.
- Lan truyền quá nhiều bước làm các nút giống nhau (over-smoothing); 2 lớp là đủ.
- Dự đoán liên kết: cosin văn bản (không học) là mốc mạnh nhất; GCN chưa vượt được, nhất là với mẫu âm cùng chủ đề.
"""),
]


def main() -> None:
    print(build_notebook(CELLS, OUT))


if __name__ == "__main__":
    main()
