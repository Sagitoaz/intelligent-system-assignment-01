"""Vẽ các hình của Chương 5 từ kết quả đã lưu (không nhập tay số liệu nào).

    ch5_schema          lược đồ KG tiểu đường: 7 nhóm thực thể chính và quan hệ (câu 23)
    ch5_pipeline        quy trình dựng KG từ 6 nguồn dữ liệu đến Neo4j
    ch5_rag             kiến trúc RAG đầy đủ (câu 26)
    ch5_retrieval       so sánh các cách truy hồi (câu 27)
    ch5_chunking        ảnh hưởng của độ dài đoạn (câu 26)
    ch5_risk_count      tỉ lệ tiểu đường theo số yếu tố nguy cơ, tính bằng Cypher trên BRFSS 2025 (câu 24)

Chạy:  python -m tieuluan.ch5_kg_rag.figures
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common.paths import RESULTS, ROOT
from tieuluan.common.plotting import INK, INK2, SERIES, save

R = RESULTS / "tieuluan" / "ch5_kg_rag"
EXAM = ROOT / "neo4j_db" / "cypher_exam" / "results"
CH = "ch5_kg_rag"

# Màu nút giống Neo4j Browser để người đọc nhận ra cùng một loại nút ở hình chụp và hình vẽ.
NODE_COLOR = {"Patient": "#c9a46b", "RiskFactor": "#8fd8c0", "Disease": "#8ec5f7", "Symptom": "#b892c9",
              "Measurement": "#6aa8f2", "Test": "#fcd7a9", "Complication": "#efc2f2", "Recommendation": "#e66aaf",
              "Compound": "#f79aa7", "Gene": "#f2896b", "Article": "#cdb4f5", "Passage": "#a98fcf"}


def graph_counts() -> dict:
    """Đếm số nút theo nhãn và số cạnh từ các túi đồ thị đã dựng (data/graph)."""
    from neo4j_db.graph import read_bundle
    from neo4j_db.load import SOURCES
    labels, nodes, edges = {}, set(), 0
    for name in SOURCES:
        ns, es = read_bundle(name)
        edges += len(es)
        for n in ns:
            if n["id"] not in nodes:
                nodes.add(n["id"])
                for label in n["labels"]:
                    labels[label] = labels.get(label, 0) + 1
    return {"labels": labels, "nodes": len(nodes), "edges": edges}


def vn_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def circle(ax, x, y, label, sub=""):
    ax.add_patch(plt.Circle((x, y), 0.62, color=NODE_COLOR[label], ec="white", lw=2, zorder=3))
    size = 8.5 if len(label) <= 11 else 7.2
    ax.text(x, y + (0.08 if sub else 0), label, ha="center", va="center", fontsize=size, fontweight="bold", color=INK, zorder=4)
    if sub:
        ax.text(x, y - 0.25, sub, ha="center", va="center", fontsize=7, color=INK2, zorder=4)


def arrow(ax, a, b, text, bend=0.0, offset=(0, 0)):
    (x1, y1), (x2, y2) = a, b
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#7a7a7a",
                                 shrinkA=24, shrinkB=24, connectionstyle=f"arc3,rad={bend}", zorder=2))
    ax.text((x1 + x2) / 2 + offset[0], (y1 + y2) / 2 + offset[1], text, ha="center", va="center", fontsize=6.6,
            color=INK2, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=5)


TREATS = "TREATS /\nCONTRAINDICATED_FOR"   # nhãn hai dòng


def fig_schema():
    pos = {"Patient": (0, 0), "RiskFactor": (3, 2.2), "Disease": (6, 0), "Symptom": (9, 1.6), "Measurement": (3, -2.2),
           "Test": (6, -2.8), "Complication": (9, -1.4), "Recommendation": (6, 3.2), "Compound": (9, 4.0),
           "Gene": (11.6, 4.0), "Article": (11.6, 0), "Passage": (11.6, -2.8)}
    counts = graph_counts()["labels"]
    sub = {label: vn_int(counts.get(label, 0)) for label in pos}
    fig, ax = plt.subplots(figsize=(11, 6.2))
    edges = [("Patient", "RiskFactor", "HAS_RISK_FACTOR", 0), ("Patient", "Measurement", "HAS_MEASUREMENT {value}", 0),
             ("Patient", "Disease", "DIAGNOSED_WITH", 0), ("RiskFactor", "Disease", "INCREASES_RISK_OF", 0),
             ("Disease", "Symptom", "HAS_SYMPTOM", 0), ("Disease", "Complication", "HAS_COMPLICATION", 0),
             ("Disease", "Test", "DIAGNOSED_BY {criterion}", 0), ("Test", "Measurement", "MEASURES", 0),
             ("Disease", "Recommendation", "MANAGED_BY / PREVENTED_BY", 0), ("Recommendation", "RiskFactor", "REDUCES", 0.25),
             ("Recommendation", "Compound", "USES_DRUG", 0), ("Compound", "Disease", TREATS, 0.15),
             ("Compound", "Gene", "TARGETS", 0), ("Article", "Disease", "ABOUT", 0),
             ("Passage", "Complication", "MENTIONS", 0), ("Gene", "Disease", "ASSOCIATES", -0.3)]
    offsets = {"ASSOCIATES": (1.0, 0.9), TREATS: (0.55, 0.75)}
    for a, b, text, bend in edges:
        arrow(ax, pos[a], pos[b], text, bend, offsets.get(text, (0, 0)))
    for label, (x, y) in pos.items():
        circle(ax, x, y, label, sub.get(label, ""))
    ax.set_xlim(-1, 12.6), ax.set_ylim(-3.7, 4.9), ax.set_aspect("equal"), ax.axis("off")
    return save(fig, CH, "ch5_schema")


def box(ax, x, y, w, h, title, lines=(), color="#eef4fc", edge=SERIES[0]):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=INK)
    for k, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.55 - 0.27 * k, line, ha="center", va="top", fontsize=7.2, color=INK2)


def flow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#7a7a7a"))


def fig_pipeline():
    from neo4j_db.graph import read_bundle
    c = graph_counts()
    lab = c["labels"]
    cites = sum(1 for e in read_bundle("pubmed")[1] if e["type"] == "CITES")
    pk = read_bundle("primekg")[0]
    brfss = sum(1 for n in read_bundle("patients")[0] if n["props"].get("dataset") == "BRFSS 2025")
    nhanes = lab.get("Patient", 0) - brfss
    fig, ax = plt.subplots(figsize=(11, 5.0))
    sources = [("Lõi tri thức (nhóm biên soạn)", f"{lab.get('Concept', 0)} khái niệm, 720 đoạn NIDDK/CDC"),
               ("PrimeKG (Harvard, 2023)", f"{len(pk):,} nút: thuốc, gen, chống chỉ định".replace(",", ".")),
               ("PubMed 2024–2026 + iCite", f"{vn_int(lab.get('Article', 0))} bài, {vn_int(cites)} trích dẫn"),
               ("MedQuAD (NIH)", f"{lab.get('Question', 0)} cặp hỏi–đáp tiểu đường"),
               ("BRFSS 2025 (CDC)", f"{vn_int(brfss)} người (mẫu phân tầng)"),
               ("NHANES 2021–2023 (CDC)", f"{vn_int(nhanes)} người có xét nghiệm")]
    for k, (t, s) in enumerate(sources):
        box(ax, 0, 4.1 - 0.82 * k, 3.1, 0.7, t, [s])
        flow(ax, (3.15, 4.45 - 0.82 * k), (3.95, 2.45))
    box(ax, 4.0, 1.6, 2.2, 1.7, "Túi đồ thị", ["GraphBundle", "nodes/edges .jsonl", "mã nút thống nhất", "+ cạnh nối chéo"],
        color="#fff4ec", edge=SERIES[1])
    flow(ax, (6.25, 2.45), (6.95, 2.45))
    box(ax, 7.0, 1.2, 2.2, 2.5, "Neo4j 5.26 (Docker)", [f"{vn_int(c['nodes'])} nút", f"{vn_int(c['edges'])} cạnh", "ràng buộc khóa id",
                                                        "chỉ mục full-text", "chỉ mục vector 384 chiều"],
        color="#e8f8f3", edge=SERIES[2])
    flow(ax, (9.25, 2.45), (9.85, 2.45))
    box(ax, 9.9, 1.5, 1.9, 1.9, "Sử dụng", ["Cypher (câu 22–24)", "Graph-RAG", "agent Project 01", "Neo4j Browser"])
    ax.set_xlim(-0.1, 11.9), ax.set_ylim(-0.1, 4.9), ax.axis("off")
    return save(fig, CH, "ch5_pipeline")


def fig_rag():
    fig, ax = plt.subplots(figsize=(11, 4.4))
    off = [("1. Nạp tài liệu", ["web, PDF, PubMed,", "MedQuAD"]), ("2. Chia đoạn", ["128–256 từ", "gối 20%"]),
           ("3. Tạo vector", ["MiniLM-L6", "384 chiều"]), ("4. Lưu trữ", ["Neo4j: nút Document", "+ chỉ mục vector HNSW"])]
    on = [("5. Câu hỏi", ["người dùng"]), ("6. Truy hồi", ["từ khóa + vector", "+ đi theo KG"]),
          ("7. Dựng ngữ cảnh", ["3 đoạn + nguồn", "đánh số [1]–[3]"]), ("8. Sinh câu trả lời", ["Qwen2.5-1.5B", "có trích dẫn"]),
          ("9. Chốt chặn", ["từ chối nếu thiếu", "bằng chứng"])]
    ax.text(0, 4.15, "Luồng chuẩn bị (chạy một lần)", fontsize=9, fontweight="bold", color=SERIES[0])
    for k, (t, ls) in enumerate(off):
        box(ax, k * 2.75, 2.9, 2.3, 1.05, t, ls)
        if k:
            flow(ax, (k * 2.75 - 0.42, 3.42), (k * 2.75 - 0.02, 3.42))
    ax.text(0, 2.35, "Luồng trả lời (mỗi câu hỏi)", fontsize=9, fontweight="bold", color=SERIES[1])
    for k, (t, ls) in enumerate(on):
        box(ax, k * 2.2, 1.0, 1.95, 1.05, t, ls, color="#fff4ec", edge=SERIES[1])
        if k:
            flow(ax, (k * 2.2 - 0.23, 1.52), (k * 2.2 - 0.02, 1.52))
    flow(ax, (9.4, 2.88), (3.4, 2.07))
    ax.set_xlim(-0.1, 11.1), ax.set_ylim(0.8, 4.4), ax.axis("off")
    return save(fig, CH, "ch5_rag")


def fig_retrieval():
    data = json.loads((R / "retrieval.json").read_text(encoding="utf-8"))
    sets = list(data["sets"])
    fig, axes = plt.subplots(1, len(sets), figsize=(11, 3.8), sharex=True)
    for ax, name in zip(axes, sets):
        methods = list(data["sets"][name])
        vals = [data["sets"][name][m]["hit@5"] for m in methods]
        ci = [data["sets"][name][m]["ci95"]["hit@5"] for m in methods]
        best = max(range(len(vals)), key=lambda i: vals[i])
        y = range(len(methods))[::-1]
        ax.barh(list(y), vals, color=[SERIES[1] if i == best else SERIES[0] for i in range(len(vals))], height=0.6)
        ax.errorbar(vals, list(y), xerr=[[v - c[0] for v, c in zip(vals, ci)], [c[1] - v for v, c in zip(vals, ci)]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
        for yy, v in zip(y, vals):
            ax.text(v + 0.02, yy + 0.25, f"{v:.2f}".replace(".", ","), fontsize=8, color=INK)
        ax.set_yticks(list(y), methods, fontsize=8.5)
        ax.set_title(name)
        ax.set_xlim(0, 1)
        ax.set_xlabel("hit@5 (đoạn đúng nằm trong 5 kết quả đầu)")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, CH, "ch5_retrieval")


def fig_chunking():
    rows = json.loads((R / "chunking.json").read_text(encoding="utf-8"))
    labels = [str(r["chunk_words"]) if isinstance(r["chunk_words"], int) else "nguyên văn" for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    methods = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    for k, m in enumerate(methods):
        vals = [r[m]["hit@5"] for r in rows]
        ax.plot(labels, vals, marker="o", ms=6, lw=2, color=SERIES[k], label=m)
    ax.set_xlabel("Độ dài đoạn (số từ)")
    ax.set_ylabel("hit@5")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=8)
    return save(fig, CH, "ch5_chunking")


def fig_risk_count():
    blocks = json.loads((EXAM / "Q24_multi_hop_reasoning.json").read_text(encoding="utf-8"))
    rows = next(b for b in blocks if b["title"].startswith("Q24d"))["rows"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = [r["so_yeu_to"] for r in rows]
    y = [r["ti_le_tieu_duong_phan_tram"] for r in rows]
    ax.bar(x, y, color=SERIES[0], width=0.65)
    for xx, yy in zip(x, y):
        ax.text(xx, yy + 1.2, f"{yy:.1f}%".replace(".", ","), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"{xx}\n(n={vn_int(r['so_nguoi'])})" for xx, r in zip(x, rows)], fontsize=8)
    ax.set_xlabel("Số yếu tố nguy cơ của một người (n = số người)")
    ax.set_ylabel("Tỉ lệ đã được chẩn đoán tiểu đường (%)")
    ax.set_ylim(0, max(y) + 10)
    ax.grid(axis="x", visible=False)
    return save(fig, CH, "ch5_risk_count")


def main() -> None:
    for f in (fig_schema, fig_pipeline, fig_rag, fig_risk_count, fig_retrieval, fig_chunking):
        try:
            print("đã vẽ", f())
        except FileNotFoundError as err:
            print("chưa có dữ liệu cho", f.__name__, err)


if __name__ == "__main__":
    main()
