"""Vẽ các hình của Chương 6 từ kết quả đã lưu (results/tieuluan/ch6_gnn) – không nhập tay số liệu nào.

    ch6_ego             lân cận 2 bước của một bài báo trong đồ thị trích dẫn (minh họa đồ thị và ma trận kề)
    ch6_message         sơ đồ truyền thông điệp: một lớp GNN gom thông tin láng giềng
    ch6_degree          phân bố bậc (thang log)
    ch6_results         macro-F1 trên tập test của các phương pháp, hai cách chia
    ch6_subgroup        accuracy riêng cho bài cô lập và bài có cạnh
    ch6_learning        đường học: mất mát train và macro-F1 val theo vòng
    ch6_smoothing       làm trơn quá mức: lan truyền K bước và GCN sâu
    ch6_tsne            t-SNE của bài test theo ba biểu diễn
    ch6_link            AUC dự đoán liên kết trích dẫn

Chạy:  python -m tieuluan.ch6_gnn.figures      (hình ch6_ego cần Neo4j đang chạy)
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from common.paths import RESULTS
from tieuluan.common.plotting import INK, INK2, MUTED, SERIES, save

R = RESULTS / "tieuluan" / "ch6_gnn"
CH = "ch6_gnn"
TOPIC_COLOR = {"Típ 1": SERIES[0], "Típ 2": SERIES[1], "Thai kỳ": SERIES[2], "Tiền tiểu đường": SERIES[3]}
METHODS = ["Lan truyền nhãn", "MLP", "GCN", "GraphSAGE", "GAT"]
METHOD_COLOR = dict(zip(METHODS, SERIES[:5]))


def load(name: str) -> dict:
    return json.loads((R / f"{name}.json").read_text(encoding="utf-8"))


def mean_std(runs: list[dict], method: str, key: str = "macro_f1", part: str = "test") -> tuple[float, float]:
    vals = [r["methods"][method][part][key] for r in runs]
    return float(np.mean(vals)), float(np.std(vals))


# ----------------------------------------------------------------------------------- hình minh họa
def fig_ego() -> None:
    """Lấy từ Neo4j một bài báo có nhiều liên kết và vẽ lân cận 2 bước, tô màu theo chủ đề."""
    import networkx as nx

    from neo4j_db.connect import open_driver, run
    from tieuluan.ch6_gnn.data import TOPICS
    cypher = """
    MATCH (c:Article)-[:CITES]-(n:Article) WITH c, count(DISTINCT n) AS k WHERE 6 <= k <= 9
    WITH c ORDER BY c.id LIMIT 1
    MATCH p = (c)-[:CITES*1..2]-(:Article)
    UNWIND relationships(p) AS r
    WITH DISTINCT c, startNode(r) AS a, endNode(r) AS b
    MATCH (a)-[:ABOUT]->(da), (b)-[:ABOUT]->(db)
    RETURN c.id AS center, a.id AS src, da.id AS src_topic, b.id AS dst, db.id AS dst_topic
    """
    with open_driver("local") as driver:
        rows = run(driver, cypher)
    g = nx.Graph()
    for r in rows:
        g.add_node(r["src"], topic=TOPICS[r["src_topic"]][0])
        g.add_node(r["dst"], topic=TOPICS[r["dst_topic"]][0])
        g.add_edge(r["src"], r["dst"])
    center = rows[0]["center"]
    hop = nx.single_source_shortest_path_length(g, center, cutoff=2)
    g = g.subgraph(hop).copy()
    pos = nx.kamada_kawai_layout(g)
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#c8c8c8", width=0.8)
    for topic, color in TOPIC_COLOR.items():
        nodes = [v for v in g if g.nodes[v]["topic"] == topic]
        if nodes:
            nx.draw_networkx_nodes(g, pos, nodelist=nodes, node_color=color, node_size=[220 if v == center else 60 for v in nodes],
                                   edgecolors="white", linewidths=1.2, ax=ax, label=f"{topic} ({len(nodes)})")
    ax.annotate(f"bài trung tâm\nPMID {center.split(':')[1]}", pos[center], xytext=(18, 18), textcoords="offset points",
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.set_axis_off()
    ax.legend(loc="lower left", fontsize=9, title="Chủ đề (số bài)", title_fontsize=9)
    ax.set_title(f"Lân cận 2 bước trong đồ thị trích dẫn: {g.number_of_nodes()} bài, {g.number_of_edges()} cạnh")
    save(fig, CH, "ch6_ego")


def box(ax, x, y, text, color, w=1.7, h=0.62):
    ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, edgecolor="white", lw=1.5, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK, zorder=4)


def arrow(ax, a, b, color=INK2, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.2, zorder=2))


def fig_message() -> None:
    """Sơ đồ một lớp truyền thông điệp: thông điệp từ láng giềng → gộp → cập nhật."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.6)
    ax.set_axis_off()
    neigh = [(1.2, 4.2, "h_u1"), (1.2, 2.9, "h_u2"), (1.2, 1.6, "h_u3")]
    for x, y, name in neigh:
        ax.add_patch(plt.Circle((x, y), 0.42, color=SERIES[0], alpha=0.85, zorder=3))
        ax.text(x, y, name, ha="center", va="center", fontsize=9, color="white", zorder=4)
        arrow(ax, (x + 0.45, y), (3.55, 2.9 + (y - 2.9) * 0.25))
    ax.text(1.2, 0.6, "láng giềng u ∈ N(v)\n(bài trích dẫn / được trích)", ha="center", fontsize=8.5, color=INK2)
    box(ax, 4.6, 2.9, "Thông điệp\nm_u = W·h_u", "#dbe9fb", w=2.0, h=1.0)
    arrow(ax, (5.6, 2.9), (6.3, 2.9))
    box(ax, 7.3, 2.9, "Gộp (AGG)\ntổng / trung bình /\nchú ý α_vu", "#fde3d4", w=2.0, h=1.2)
    arrow(ax, (8.3, 2.9), (8.68, 2.9))
    box(ax, 10.3, 2.9, "Cập nhật\nh_v' = σ(W_self·h_v + AGG)", "#d3f3ea", w=3.2, h=1.0)
    ax.add_patch(plt.Circle((10.3, 4.3), 0.42, color=SERIES[1], alpha=0.9, zorder=3))
    ax.text(10.3, 4.3, "h_v", ha="center", va="center", fontsize=9, color="white", zorder=4)
    ax.text(10.85, 4.3, "chính nút v", ha="left", va="center", fontsize=8.5, color=INK2)
    arrow(ax, (10.3, 3.86), (10.3, 3.42))
    ax.text(10.3, 1.9, "GCN: AGG = Σ h_u /√(d_u d_v)\nSAGE: AGG = trung bình h_u\nGAT: AGG = Σ α_vu h_u",
            ha="center", va="top", fontsize=8.5, color=INK2)
    ax.text(6.0, 5.35, "Một lớp GNN = một bước truyền thông điệp; K lớp ⇒ nút nghe được láng giềng cách K bước",
            ha="center", fontsize=9.5, color=INK, fontweight="bold")
    save(fig, CH, "ch6_message")


# ---------------------------------------------------------------------------------- hình kết quả
def fig_degree() -> None:
    gi = load("graph")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (key, label), color in zip((("degree_hist", "Bậc vô hướng (trích + được trích)"),
                                    ("in_degree_hist", "Bậc vào (số lần được trích trong tập)")), SERIES):
        h = {int(k): v for k, v in gi[key].items() if int(k) > 0}
        ax.scatter(list(h), list(h.values()), s=18, color=color, label=label, alpha=0.85, edgecolors="white", lw=0.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Bậc k (thang log)")
    ax.set_ylabel("Số bài có bậc k (thang log)")
    ax.set_title("Phân bố bậc của đồ thị trích dẫn (bài bậc 0 không hiện trên thang log)")
    ax.legend(fontsize=9)
    save(fig, CH, "ch6_degree")


def fig_results() -> None:
    node = load("node")
    methods = METHODS + ["GCN, cạnh xáo trộn"]
    colors = SERIES[:5] + ["#bdbdbd"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (setting, title) in zip(axes, (("random4", "Chia ngẫu nhiên, 4 chủ đề"),
                                            ("temporal3", "Chia theo năm, 3 chủ đề"))):
        runs = node[setting]["runs"]
        stats = [mean_std(runs, m) for m in methods]
        xs = np.arange(len(methods))
        ax.bar(xs, [s[0] for s in stats], yerr=[s[1] for s in stats], color=colors, width=0.68, capsize=3,
               error_kw=dict(ecolor=INK2, lw=1))
        for x, (m, _) in zip(xs, stats):
            ax.text(x, m + 0.012, f"{m:.3f}".replace(".", ","), ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(xs, [m.replace(", ", ",\n").replace("truyền ", "truyền\n") for m in methods], fontsize=8.5)
        ax.set_title(title)
        lo = min(s[0] for s in stats)
        ax.set_ylim(max(0, lo - 0.1), 1.0)
    axes[0].set_ylabel("Macro-F1 trên tập test (TB ± ĐLC, 3 lần)")
    save(fig, CH, "ch6_results")


def fig_subgroup() -> None:
    node = load("node")
    methods = ["Lan truyền nhãn", "MLP", "GCN", "GraphSAGE", "GAT"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, setting in zip(axes, ("random4", "temporal3")):
        runs = node[setting]["runs"]
        xs = np.arange(2)
        for i, m in enumerate(methods):
            vals = [np.mean([r["methods"][m]["groups"][grp]["accuracy"] for r in runs]) for grp in ("isolated", "connected")]
            ax.bar(xs + (i - 2) * 0.16, vals, width=0.15, color=METHOD_COLOR[m], label=m)
        g0 = runs[0]["methods"]["MLP"]["groups"]
        ax.set_xticks(xs, [f"Bài cô lập\n(n = {g0['isolated']['n']:,})".replace(",", "."),
                           f"Bài có cạnh trích dẫn\n(n = {g0['connected']['n']:,})".replace(",", ".")])
        ax.set_title("Chia ngẫu nhiên, 4 chủ đề" if setting == "random4" else "Chia theo năm, 3 chủ đề")
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel("Accuracy trên tập test")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    save(fig, CH, "ch6_subgroup")


def fig_learning() -> None:
    node = load("node")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in ("MLP", "GCN", "GraphSAGE", "GAT"):
        h = node["temporal3"]["runs"][0]["methods"][m]["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["loss"] for r in h], color=METHOD_COLOR[m], lw=2, label=m)
        axes[1].plot(ep, [r["val_f1"] for r in h], color=METHOD_COLOR[m], lw=2, label=m)
    axes[0].set_ylabel("Mất mát train (entropy chéo có trọng số)")
    axes[1].set_ylabel("Macro-F1 trên tập val (2025)")
    axes[1].set_ylim(0.88, 0.99)
    for ax in axes:
        ax.set_xlabel("Vòng huấn luyện (epoch)")
    axes[0].set_title("Mất mát giảm theo vòng")
    axes[1].set_title("Chất lượng trên dữ liệu năm 2025")
    axes[1].legend(fontsize=9, loc="lower right")
    save(fig, CH, "ch6_learning")


def fig_smoothing() -> None:
    s = load("smoothing")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ks = [r["k"] for r in s["sgc"]]
    xs = np.arange(len(ks))
    ax = axes[0]
    ax.plot(xs, [r["groups"]["connected"]["accuracy"] for r in s["sgc"]], "-o", color=SERIES[0], lw=2, ms=6,
            label="Accuracy – bài có cạnh")
    ax.plot(xs, [r["groups"]["isolated"]["accuracy"] for r in s["sgc"]], "-o", color=SERIES[1], lw=2, ms=6,
            label="Accuracy – bài cô lập")
    ax.plot(xs, [r["cosine_connected"] for r in s["sgc"]], "--s", color=SERIES[2], lw=2, ms=6,
            label="Cosin TB của hai bài ngẫu nhiên (nhóm có cạnh)")
    ax.set_xticks(xs, [str(k) for k in ks])
    ax.set_xlabel("Số bước lan truyền K trong X_K = Â^K X")
    ax.set_ylabel("Giá trị (0–1)")
    ax.set_title("(a) Lan truyền K bước + hồi quy logistic")
    ax.legend(fontsize=8.5, loc="lower right")
    ax = axes[1]
    deep = s["deep"]
    layers = sorted({d["layers"] for d in deep})
    xs = np.arange(len(layers))
    for key, label, color in (("connected", "Bài có cạnh", SERIES[0]), ("isolated", "Bài cô lập", SERIES[1])):
        mean = [np.mean([d["groups"][key]["accuracy"] for d in deep if d["layers"] == L]) for L in layers]
        sd = [np.std([d["groups"][key]["accuracy"] for d in deep if d["layers"] == L]) for L in layers]
        ax.errorbar(xs, mean, yerr=sd, fmt="-o", color=color, lw=2, ms=6, capsize=3, label=label)
    ax.set_xticks(xs, [str(L) for L in layers])
    ax.set_xlabel("Số lớp GCN")
    ax.set_ylabel("Accuracy trên tập test (2026)")
    ax.set_title("(b) GCN sâu dần (TB ± ĐLC, 2 lần)")
    ax.legend(fontsize=8.5, loc="lower left")
    save(fig, CH, "ch6_smoothing")


def fig_tsne() -> None:
    t = load("tsne")
    labels = np.array(t["label"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (title, xy) in zip(axes, t["maps"].items()):
        xy = np.array(xy)
        for c, name in enumerate(t["classes"]):
            m = labels == c
            ax.scatter(xy[m, 0], xy[m, 1], s=4, color=TOPIC_COLOR[name], alpha=0.7, label=name, rasterized=True)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=TOPIC_COLOR[n], label=n) for n in t["classes"]]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    save(fig, CH, "ch6_tsne")


def fig_link() -> None:
    lk = load("link")
    methods = list(lk["runs"][0]["methods"])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    xs = np.arange(len(methods))
    for i, (neg, label) in enumerate((("random", "Mẫu âm ngẫu nhiên"), ("same_topic", "Mẫu âm cùng chủ đề (khó)"))):
        vals = [[r["methods"][m][neg]["auc"] for r in lk["runs"]] for m in methods]
        mean = [np.mean(v) for v in vals]
        ax.bar(xs + (i - 0.5) * 0.36, mean, width=0.34, yerr=[np.std(v) for v in vals], capsize=3,
               color=SERIES[i], label=label, error_kw=dict(ecolor=INK2, lw=1))
        for x, m in zip(xs, mean):
            ax.text(x + (i - 0.5) * 0.36, m + 0.012, f"{m:.3f}".replace(".", ","), ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", label="Đoán ngẫu nhiên (AUC = 0,5)")
    ax.set_xticks(xs, [m.replace(" + ", "\n+ ").replace(" (", "\n(") for m in methods], fontsize=8.5)
    ax.set_ylabel("AUC trên cạnh test (TB, 3 lần chia)")
    ax.set_ylim(0.4, 1.12)
    ax.legend(fontsize=9, loc="upper center", ncol=3)
    save(fig, CH, "ch6_link")


def main() -> None:
    for fn in (fig_message, fig_degree, fig_results, fig_subgroup, fig_learning, fig_smoothing, fig_tsne, fig_link,
               fig_ego):
        fn()
        print("ok", fn.__name__)


if __name__ == "__main__":
    main()
