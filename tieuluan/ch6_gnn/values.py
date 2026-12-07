"""Số liệu và bảng của Chương 6, đọc từ results/tieuluan/ch6_gnn/*.json (không gõ tay con số nào).

Trong docs/tieuluan/md/06_gnn.md: {{v:ch6.<khóa>}} là một giá trị, {{t:ch6.<khóa>}} là một bảng Markdown.
"""

from __future__ import annotations

import json

import numpy as np

from common.paths import RESULTS
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

R = RESULTS / "tieuluan" / "ch6_gnn"
SHORT = {"Lan truyền nhãn": "lp", "MLP": "mlp", "GCN": "gcn", "GraphSAGE": "sage", "GAT": "gat",
         "GCN, cạnh xáo trộn": "shuf"}
CLASS_KEY = {"Típ 1": "type1", "Típ 2": "type2", "Thai kỳ": "gest", "Tiền tiểu đường": "pre"}
LINK_KEY = {"Cosin văn bản (không học)": "cos", "Láng giềng chung": "cn", "Adamic–Adar": "aa",
            "MLP + tích vô hướng": "mlp", "GCN + tích vô hướng": "gcn"}
SETTING_NAME = {"random4": "Ngẫu nhiên", "temporal3": "Theo năm"}


def load(name: str) -> dict:
    return json.loads((R / f"{name}.json").read_text(encoding="utf-8"))


def ms(values: list[float], nd: int = 3) -> str:
    """Trung bình ± độ lệch chuẩn kiểu Việt Nam."""
    return f"{vn(np.mean(values), nd)} ± {vn(np.std(values), nd)}"


def graph_values(v: dict, t: dict) -> None:
    g = load("graph")
    s = g["stats"]
    for key in ("nodes", "raw_cites", "self_cites", "cites", "undirected_edges", "isolated", "max_degree",
                "max_in_degree", "largest_component", "single_label", "multi_label", "no_topic_mesh", "components"):
        v[f"ch6.{key}"] = vn_int(s[key])
    v["ch6.undirected"], v["ch6.giant"], v["ch6.max_in"] = v["ch6.undirected_edges"], v["ch6.largest_component"], v["ch6.max_in_degree"]
    v["ch6.single"], v["ch6.multi"], v["ch6.no_mesh"] = v["ch6.single_label"], v["ch6.multi_label"], v["ch6.no_topic_mesh"]
    v["ch6.isolated_pct"] = vn_pct(s["isolated"] / s["nodes"])
    v["ch6.giant_pct"] = vn_pct(s["largest_component"] / s["nodes"])
    v["ch6.mean_degree"], v["ch6.median_degree"] = vn(s["mean_degree"], 2), vn(s["median_degree"], 0)
    v["ch6.density"] = vn(s["density"] * 1e4, 2) + "·10⁻⁴"
    years = [2024, 2025, 2026]
    rows = []
    for tp in g["topics"].values():
        by = {int(y): c for y, c in tp["by_year"].items()}
        rows.append([tp["name"], vn_int(tp["about"]), vn_int(tp["single"]),
                     vn_int(sum(c for y, c in by.items() if 0 <= y < 2024))] + [vn_int(by.get(y, 0)) for y in years]
                    + [vn_int(sum(c for y, c in by.items() if y > 2026))])
    t["ch6.topics"] = md_table(["Chủ đề (ABOUT)", "Tổng số bài", "Bài một nhãn", "Trước 2024", "2024", "2025", "2026",
                                "2027 (in trước)"], rows)
    rows, hrows = [], []
    for key, st in g["settings"].items():
        counts = lambda c: ", ".join(f"{n} {vn_int(x)}" for n, x in zip(st["classes"], c))   # noqa: E731
        rows.append([SETTING_NAME[key], vn_int(st["train"]), vn_int(st["val"]), vn_int(st["test"]), counts(st["test_counts"]),
                     vn_pct(st["isolated_test"])])
        hrows.append([SETTING_NAME[key], vn_int(st["edges_labeled"]), vn(st["homophily"]), vn(st["chance"])] +
                     ["; ".join(f"{n} {vn(h)}" for n, h in zip(st["classes"], st["per_class_homophily"]))])
        v[f"ch6.h.{key}"], v[f"ch6.chance.{key}"] = vn(st["homophily"]), vn(st["chance"])
        for n, h in zip(st["classes"], st["per_class_homophily"]):
            v[f"ch6.h.{key}.{CLASS_KEY[n]}"] = vn(h)
        v[f"ch6.isotest.{key}"] = vn_pct(st["isolated_test"])
    t["ch6.splits"] = md_table(["Cách chia", "Train", "Val", "Test", "Số bài test theo chủ đề", "Bài test cô lập"], rows)
    t["ch6.homophily"] = md_table(["Cách chia", "Cạnh có nhãn 2 đầu", "Độ thuần nhất h", "Mức ngẫu nhiên h₀",
                                   "Theo chủ đề (tỉ lệ cạnh chạm lớp đó nối cùng lớp)"], hrows)


def node_values(v: dict, t: dict) -> None:
    node = load("node")
    rows = []
    for setting, res in node.items():
        runs = res["runs"]
        for m, short in SHORT.items():
            rs = [r["methods"][m] for r in runs]
            acc = [r["test"]["accuracy"] for r in rs]
            f1 = [r["test"]["macro_f1"] for r in rs]
            iso = [r["groups"]["isolated"]["accuracy"] for r in rs]
            con = [r["groups"]["connected"]["accuracy"] for r in rs]
            sec = [r["seconds"] for r in rs if "seconds" in r]
            base = f"ch6.{setting}.{short}"
            v[base + ".acc"], v[base + ".f1"] = vn(np.mean(acc)), vn(np.mean(f1))
            v[base + ".iso"], v[base + ".conn"] = vn(np.mean(iso)), vn(np.mean(con))
            rows.append([SETTING_NAME[setting], m, ms(acc), ms(f1),
                         vn(np.mean([r["best_epoch"] for r in rs]), 0) if "best_epoch" in rs[0] else "–",
                         vn(np.mean(sec), 0) if sec else "< 1"])
            if sec:
                v[base + ".sec"] = vn(np.mean(sec), 0)
        n_iso = runs[0]["methods"]["MLP"]["groups"]["isolated"]["n"]
        n_con = runs[0]["methods"]["MLP"]["groups"]["connected"]["n"]
        v[f"ch6.{setting}.n_iso"], v[f"ch6.{setting}.n_conn"] = vn_int(n_iso), vn_int(n_con)
    t["ch6.node"] = md_table(["Cách chia", "Phương pháp", "Accuracy", "Macro-F1", "Vòng tốt nhất (TB)", "Giây/lần"], rows)
    classes = node["random4"]["classes"]
    pc_rows = []
    for m in ("MLP", "GCN", "GraphSAGE", "GAT"):
        pcs = np.mean([r["methods"][m]["per_class_f1"] for r in node["random4"]["runs"]], axis=0)
        pc_rows.append([m] + [vn(x) for x in pcs])
        for c, x in zip(classes, pcs):
            v[f"ch6.pc.{SHORT[m]}.{CLASS_KEY[c]}"] = vn(x)
    g = load("graph")["settings"]["random4"]
    pc_rows.append(["Độ thuần nhất cạnh của lớp (Bảng 6.4)"] + [vn(h) for h in g["per_class_homophily"]])
    t["ch6.perclass"] = md_table(["Phương pháp"] + classes, pc_rows)
    tm = node["temporal3"]["runs"]
    v["ch6.gat_mlp_ratio"] = vn(np.mean([r["methods"]["GAT"]["seconds"] for r in tm]) /
                                    np.mean([r["methods"]["MLP"]["seconds"] for r in tm]), 1)


def smoothing_values(v: dict, t: dict) -> None:
    s = load("smoothing")
    rows = []
    for r in s["sgc"]:
        k = r["k"]
        v[f"ch6.sgc.k{k}.f1"], v[f"ch6.sgc.k{k}.cos"] = vn(r["test"]["macro_f1"]), vn(r["cosine_connected"])
        v[f"ch6.sgc.k{k}.iso"], v[f"ch6.sgc.k{k}.conn"] = vn(r["groups"]["isolated"]["accuracy"]), vn(r["groups"]["connected"]["accuracy"])
        if k in (3, 6, 32):           # bảng chỉ giữ các bước tiêu biểu, hình vẽ đủ mọi K
            continue
        rows.append([f"SGC, K = {k}", vn(r["test"]["macro_f1"]), vn(r["groups"]["connected"]["accuracy"]),
                     vn(r["groups"]["isolated"]["accuracy"]), vn(r["cosine_connected"])])
    for layers in sorted({d["layers"] for d in s["deep"]}):
        ds = [d for d in s["deep"] if d["layers"] == layers]
        cos = [d["cosine_connected"] for d in ds if d["cosine_connected"] is not None]
        f1 = np.mean([d["test"]["macro_f1"] for d in ds])
        con = np.mean([d["groups"]["connected"]["accuracy"] for d in ds])
        iso = np.mean([d["groups"]["isolated"]["accuracy"] for d in ds])
        v[f"ch6.deep.l{layers}.f1"], v[f"ch6.deep.l{layers}.conn"], v[f"ch6.deep.l{layers}.iso"] = vn(f1), vn(con), vn(iso)
        if cos:
            v[f"ch6.deep.l{layers}.cos"] = vn(np.mean(cos))
        rows.append([f"GCN {layers} lớp", vn(f1), vn(con), vn(iso), vn(np.mean(cos)) if cos else "–"])
    t["ch6.smoothing"] = md_table(["Cấu hình", "Macro-F1 test", "Acc. bài có cạnh", "Acc. bài cô lập",
                                   "Cosin TB hai bài ngẫu nhiên (nhóm có cạnh)"], rows)


def link_values(v: dict, t: dict) -> None:
    lk = load("link")
    runs = lk["runs"]
    rows = []
    for m, short in LINK_KEY.items():
        cells = []
        for neg in ("random", "same_topic"):
            auc = [r["methods"][m][neg]["auc"] for r in runs]
            ap = [r["methods"][m][neg]["ap"] for r in runs]
            v[f"ch6.link.{short}.{neg}"] = vn(np.mean(auc))
            cells += [ms(auc), vn(np.mean(ap))]
        rows.append([m] + cells)
    t["ch6.link"] = md_table(["Phương pháp", "AUC (âm ngẫu nhiên)", "AP (âm ngẫu nhiên)", "AUC (âm cùng chủ đề)",
                              "AP (âm cùng chủ đề)"], rows)
    v["ch6.link.n_train"], v["ch6.link.n_test"] = vn_int(runs[0]["n_train"]), vn_int(runs[0]["n_test"])
    v["ch6.link.gcn_sec"] = vn(np.mean([r["methods"]["GCN + tích vô hướng"]["meta"]["seconds"] for r in runs]), 0)


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    if not (R / "graph.json").exists():
        return v, t
    graph_values(v, t)
    node_values(v, t)
    smoothing_values(v, t)
    link_values(v, t)
    timing = load("timing")
    v["ch6.time_total"] = vn(timing["total"] / 60, 0)
    v["ch6.time_node"] = vn(timing["seconds"]["node"] / 60, 0)
    return v, t
