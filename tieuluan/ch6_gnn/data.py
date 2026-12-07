"""Lấy đồ thị trích dẫn bài báo từ Neo4j và chuẩn bị dữ liệu cho bài toán phân loại nút.

Nói đơn giản: mỗi bài báo PubMed là một nút; bài A trích dẫn bài B là một cạnh; "đặc trưng" của nút là vector
384 số (MiniLM) tóm tắt tiêu đề + tóm tắt; "nhãn" là chủ đề bài báo lấy từ cạnh ABOUT (típ 1, típ 2, thai kỳ,
tiền tiểu đường). Module này CHỈ ĐỌC Neo4j, không sửa gì trong cơ sở dữ liệu.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from common.paths import GRAPH

# Mã nút bệnh trong KG -> (tên tiếng Việt, từ khóa MeSH tương ứng)
TOPICS = {
    "disease:type1": ("Típ 1", "Diabetes Mellitus, Type 1"),
    "disease:type2": ("Típ 2", "Diabetes Mellitus, Type 2"),
    "disease:gestational": ("Thai kỳ", "Diabetes, Gestational"),
    "disease:prediabetes": ("Tiền tiểu đường", "Prediabetic State"),
}
TOPIC_IDS = list(TOPICS)
TOPIC_MESH = [mesh for _, mesh in TOPICS.values()]

# Câu Cypher 1: mỗi bài báo, năm xuất bản, chủ đề (cạnh ABOUT) và các từ khóa MeSH chủ đề mà bài được gắn.
CYPHER_ARTICLES = """
MATCH (a:Article)-[:ABOUT]->(d:Disease)
RETURN a.id AS id, a.year AS year, d.id AS topic,
       [(a)-[:TAGGED_WITH]->(m:MeshTerm) WHERE m.name IN $topic_mesh | m.name] AS topic_mesh
ORDER BY id
"""
# Câu Cypher 2: mọi cạnh trích dẫn giữa hai bài trong tập.
CYPHER_CITES = """
MATCH (a:Article)-[:CITES]->(b:Article)
RETURN a.id AS src, b.id AS dst
"""
# Câu Cypher 3 (chỉ dùng khi chưa có bản đệm vector): vector MiniLM lưu trên nút.
CYPHER_EMBEDDINGS = "MATCH (a:Article) RETURN a.id AS id, a.embedding AS embedding"

EMB_CACHE, EMB_IDS = GRAPH / "document_embeddings.npy", GRAPH / "document_embeddings.ids.json"


@dataclass
class CitationGraph:
    """Đồ thị trích dẫn đã chuyển sang mảng số.

    ids      mã nút Neo4j (article:<pmid>), thứ tự này là chỉ số 0..n-1 của nút
    x        ma trận đặc trưng n x 384 (vector văn bản)
    topic    chỉ số chủ đề theo TOPIC_IDS (từ cạnh ABOUT)
    year     năm xuất bản (-1 nếu thiếu)
    single   True nếu bài chỉ gắn đúng MỘT từ khóa MeSH chủ đề và trùng với ABOUT (bài một nhãn)
    n_mesh   số từ khóa MeSH chủ đề của bài (0..4)
    cites    mảng 2 x m: cites[0] trích dẫn cites[1] (có hướng, không trùng, không tự trích)
    raw_cites, self_cites   số cạnh CITES đọc từ Neo4j và số cạnh tự trỏ (bài "trích dẫn chính nó") đã bỏ
    """
    ids: list[str]
    x: np.ndarray
    topic: np.ndarray
    year: np.ndarray
    single: np.ndarray
    n_mesh: np.ndarray
    cites: np.ndarray
    raw_cites: int = 0
    self_cites: int = 0

    @property
    def n(self) -> int:
        return len(self.ids)

    def undirected(self) -> np.ndarray:
        """Cạnh vô hướng (mỗi cặp xuất hiện theo cả hai chiều): GNN cho thông tin chảy cả hai phía trích dẫn."""
        both = np.concatenate([self.cites, self.cites[::-1]], axis=1)
        return np.unique(both, axis=1)

    def adjacency(self) -> sp.csr_matrix:
        """Ma trận kề A (n x n, đối xứng, 0/1) dạng thưa."""
        e = self.undirected()
        return sp.csr_matrix((np.ones(e.shape[1], dtype=np.float32), (e[0], e[1])), shape=(self.n, self.n))

    def degree(self) -> np.ndarray:
        return np.asarray(self.adjacency().sum(1)).ravel().astype(int)


def load_embeddings(ids: list[str], driver) -> np.ndarray:
    """Vector 384 chiều của từng bài. Dùng bản đệm data/graph (chính là vector đã ghi vào Neo4j) nếu có đủ,
    nếu không thì đọc thuộc tính `embedding` trực tiếp từ Neo4j (khoảng 25 giây)."""
    if EMB_CACHE.exists() and EMB_IDS.exists():
        position = {d: i for i, d in enumerate(json.loads(EMB_IDS.read_text(encoding="utf-8")))}
        if all(i in position for i in ids):
            matrix = np.load(EMB_CACHE, mmap_mode="r")
            return np.asarray(matrix[[position[i] for i in ids]], dtype=np.float32)
    from neo4j_db.connect import run
    rows = {r["id"]: r["embedding"] for r in run(driver, CYPHER_EMBEDDINGS)}
    return np.asarray([rows[i] for i in ids], dtype=np.float32)


def load_graph(driver=None) -> CitationGraph:
    """Chạy hai câu Cypher ở trên và dựng CitationGraph. Tự mở kết nối Neo4j (Docker) nếu không truyền driver."""
    from neo4j_db.connect import open_driver, run
    own = driver is None
    driver = driver or open_driver("local")
    try:
        rows = run(driver, CYPHER_ARTICLES, topic_mesh=TOPIC_MESH)
        cites = run(driver, CYPHER_CITES)
        ids = [r["id"] for r in rows]
        x = load_embeddings(ids, driver)
    finally:
        if own:
            driver.close()
    index = {d: i for i, d in enumerate(ids)}
    topic = np.array([TOPIC_IDS.index(r["topic"]) for r in rows])
    n_mesh = np.array([len(set(r["topic_mesh"])) for r in rows])
    single = np.array([len(set(r["topic_mesh"])) == 1 and r["topic_mesh"][0] == TOPICS[r["topic"]][1] for r in rows])
    year = np.array([r["year"] if r["year"] is not None else -1 for r in rows])
    pairs = {(index[c["src"]], index[c["dst"]]) for c in cites if c["src"] != c["dst"]}
    edges = np.array(sorted(pairs)).T if pairs else np.zeros((2, 0), dtype=int)
    self_cites = sum(c["src"] == c["dst"] for c in cites)
    return CitationGraph(ids, x, topic, year, single, n_mesh, edges, len(cites), self_cites)


# ------------------------------------------------------------------------------------------------ chia tập
SETTINGS = {
    # 4 chủ đề, chia ngẫu nhiên phân tầng 60/20/20 (bắt buộc vì mọi bài típ 2 trong KG đều từ 2025–2027)
    "random4": dict(classes=TOPIC_IDS, name="Ngẫu nhiên, 4 chủ đề"),
    # 3 chủ đề có đủ bài ở mọi năm, chia theo năm: học trên quá khứ, kiểm tra trên tương lai
    "temporal3": dict(classes=["disease:type1", "disease:gestational", "disease:prediabetes"],
                      name="Theo thời gian, 3 chủ đề"),
}


@dataclass
class Split:
    """Nhãn dùng cho một cách chia: y = -1 ở nút không dùng (bài nhiều nhãn hoặc chủ đề bị loại)."""
    y: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    classes: list[str]

    @property
    def n_classes(self) -> int:
        return len(self.classes)


def make_split(g: CitationGraph, setting: str, seed: int = 0) -> Split:
    """Tạo nhãn và chỉ số train/val/test. Mọi nút vẫn ở trong đồ thị (học bán giám sát kiểu transductive),
    chỉ nút có nhãn trong tập train mới góp vào hàm mất mát."""
    classes = SETTINGS[setting]["classes"]
    keep = g.single & np.isin(g.topic, [TOPIC_IDS.index(c) for c in classes])
    y = np.full(g.n, -1)
    y[keep] = [classes.index(TOPIC_IDS[t]) for t in g.topic[keep]]
    labeled = np.flatnonzero(keep)
    if setting == "temporal3":
        yr = g.year[labeled]
        train, val, test = labeled[(yr >= 0) & (yr <= 2024)], labeled[yr == 2025], labeled[yr >= 2026]
    else:
        from sklearn.model_selection import train_test_split
        train, rest = train_test_split(labeled, test_size=0.4, stratify=y[labeled], random_state=seed)
        val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return Split(y, np.sort(train), np.sort(val), np.sort(test), classes)


# ----------------------------------------------------------------------------------------- thống kê đồ thị
def edge_homophily(g: CitationGraph, y: np.ndarray) -> dict:
    """Độ thuần nhất cạnh: tỉ lệ cạnh nối hai bài CÙNG chủ đề (chỉ xét cạnh có nhãn ở cả hai đầu).

    So với mức ngẫu nhiên sum_k p_k^2 (nếu nối cạnh ngẫu nhiên thì hai đầu trùng chủ đề với xác suất này)."""
    s, d = g.cites
    ok = (y[s] >= 0) & (y[d] >= 0)
    same = y[s][ok] == y[d][ok]
    k = y.max() + 1
    p = np.bincount(y[y >= 0], minlength=k) / (y >= 0).sum()
    per_class = {}
    for c in range(k):
        mine = ok & ((y[s] == c) | (y[d] == c))
        per_class[c] = float((y[s][mine] == y[d][mine]).mean()) if mine.any() else float("nan")
    return dict(edges_labeled=int(ok.sum()), homophily=float(same.mean()), chance=float((p ** 2).sum()),
                per_class=per_class)


def graph_stats(g: CitationGraph) -> dict:
    """Số nút, số cạnh, bậc, số bài cô lập, thành phần liên thông lớn nhất."""
    a = g.adjacency()
    deg = np.asarray(a.sum(1)).ravel()
    n_comp, comp = connected_components(a, directed=False)
    sizes = np.bincount(comp)
    in_deg = np.bincount(g.cites[1], minlength=g.n)
    out_deg = np.bincount(g.cites[0], minlength=g.n)
    return dict(nodes=g.n, raw_cites=g.raw_cites, self_cites=g.self_cites, cites=int(g.cites.shape[1]), undirected_edges=int(a.nnz // 2),
                isolated=int((deg == 0).sum()), mean_degree=float(deg.mean()), median_degree=float(np.median(deg)),
                max_degree=int(deg.max()), max_in_degree=int(in_deg.max()), max_out_degree=int(out_deg.max()),
                components=int(n_comp), largest_component=int(sizes.max()),
                density=float(a.nnz / (g.n * (g.n - 1))),
                single_label=int(g.single.sum()), multi_label=int((g.n_mesh >= 2).sum()),
                no_topic_mesh=int((g.n_mesh == 0).sum()))
