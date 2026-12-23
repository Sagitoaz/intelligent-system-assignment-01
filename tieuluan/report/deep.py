"""Bảng và hình về mô hình 6 lớp của Chương 2, 3, 4, 6: hợp các hàm, ba cách cài đặt, so sánh trên các bộ dữ liệu.

Đọc results/tieuluan/<chương>/deep_*.json (do exp_deep.py của từng chương ghi ra).
Vẽ hình:  python -m tieuluan.report.deep
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from common.paths import RESULTS
from tieuluan.common.plotting import INK, INK2, SERIES, save
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

SETS = {"ch2_ml": ["brfss", "nhanes", "house"], "ch3_cnn": ["fashion", "cifar", "derma"], "ch4_rnn": ["cgm", "pm25", "stocks"]}
TITLES = {"brfss": "BRFSS 2025", "nhanes": "NHANES 2021–2023", "house": "Giá nhà Hoa Kỳ", "fashion": "Fashion-MNIST", "cifar": "CIFAR-10",
          "derma": "DermaMNIST", "cgm": "CGMacros (đường huyết)", "pm25": "PM2.5 Hà Nội", "stocks": "19 mã cổ phiếu"}
IMPLS = ["NumPy (tự viết)", "Keras", "PyTorch"]


def load(chapter: str, name: str) -> dict:
    return json.loads((RESULTS / "tieuluan" / chapter / f"deep_{name}.json").read_text(encoding="utf-8"))


def sci(x: float) -> str:
    """7.7e-07 → 7,7·10⁻⁷"""
    m, e = f"{x:.1e}".split("e")
    return m.replace(".", ",") + "·10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


# ------------------------------------------------------------------------------------------------ sơ đồ hợp các hàm
CHAINS = {
    "ch2_ml": [("L₁", "52→64"), ("R", ""), ("L₂", "64→64"), ("R", ""), ("L₃", "64→32"), ("R", ""), ("L₄", "32→32"), ("R", ""), ("L₅", "32→16"), ("R", ""), ("L₆", "16→1"), ("σ", "")],
    "ch3_cnn": [("C₁", "8 lọc"), ("R", ""), ("C₂", "8 lọc"), ("R", ""), ("P", "÷2"), ("C₃", "16 lọc"), ("R", ""), ("C₄", "16 lọc"), ("R", ""), ("P", "÷2"), ("F", ""), ("D₅", "64"), ("R", ""), ("D₆", "K lớp"), ("softmax", "")],
    "ch4_rnn": [("D₁", "d→24"), ("R", ""), ("LSTM₂", "24"), ("LSTM₃", "24"), ("LSTM₄", "24"), ("last", "h_T"), ("D₅", "24→12"), ("R", ""), ("D₆", "12→1")],
}


def fig_chain(chapter: str) -> None:
    """Chuỗi hộp: mỗi hộp là một hàm; hộp đậm có tham số, hộp nhạt không có tham số."""
    chain = CHAINS[chapter]
    fig, ax = plt.subplots(figsize=(13, 1.75))
    ax.axis("off")
    x = 0.0
    ax.text(x, 0, "x", ha="center", va="center", fontsize=14, style="italic")
    for name, note in chain:
        learned = name[-1] in "₁₂₃₄₅₆"
        w = 1.9 if len(name) > 5 else 1.45 if len(name) > 3 else 1.0
        ax.annotate("", (x + 0.62, 0), (x + 0.2, 0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
        ax.add_patch(plt.Rectangle((x + 0.62, -0.42), w, 0.84, facecolor=SERIES[0] if learned else "#e9f1fb", edgecolor=SERIES[0], lw=1.2))
        ax.text(x + 0.62 + w / 2, 0, name, ha="center", va="center", fontsize=12, color="white" if learned else INK, weight="bold")
        ax.text(x + 0.62 + w / 2, -0.72, note, ha="center", va="center", fontsize=8.5, color=INK2)
        x += 0.62 + w - 0.12
    ax.annotate("", (x + 0.62, 0), (x + 0.2, 0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.text(x + 0.85, 0, "ŷ", ha="center", va="center", fontsize=14, style="italic")
    ax.set_xlim(-0.3, x + 1.2)
    ax.set_ylim(-1, 0.7)
    save(fig, chapter, f"{chapter.split('_')[0]}_chain")


def fig_curves(chapter: str, key: str, ylabel: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, name in zip(axes, SETS[chapter]):
        for k, impl in enumerate(IMPLS):
            y = load(chapter, name)["runs"][impl][key]
            ax.plot(range(1, len(y) + 1), y, ls=["-", "--", ":"][k], marker="o", ms=3.5, lw=2, color=SERIES[k], label=impl)
        ax.set(title=TITLES[name], xlabel="Epoch")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, chapter, f"{chapter.split('_')[0]}_deep_curves")


def fig_ch4_forecast() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    for ax, name, n, unit in ((axes[0], "cgm", 96, "Đường huyết (mg/dL)"), (axes[1], "pm25", 168, "PM2.5 (µg/m³)")):
        s = load("ch4_rnn", name)["sample"]
        ax.plot(s["y"][:n], color=INK, lw=1.6, label="giá trị thật")
        ax.plot(s["pred"][:n], color=SERIES[1], lw=1.6, label="LSTM 6 lớp")
        ax.plot(s["naive"][:n], color=SERIES[0], lw=1, ls=":", label="giữ nguyên giá trị cuối")
        ax.set(title=TITLES[name], xlabel="Mẫu test liên tiếp", ylabel=unit)
    axes[0].legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "ch4_rnn", "ch4_deep_forecast")


# ------------------------------------------------------------------------------------------------ bảng
def compare_table(chapter: str, header: list[str], cells) -> str:
    """Mỗi dòng: bộ dữ liệu × phương pháp (ba cách cài + các mốc)."""
    rows = []
    for name in SETS[chapter]:
        d = load(chapter, name)
        for k, r in {**d["runs"], **d["baselines"]}.items():
            own = k in d["runs"]
            rows.append([TITLES[name] if k == IMPLS[0] else "", ("6 lớp, " if own else "Mốc: ") + (k if own else k[0].lower() + k[1:] if not k.startswith("Hist") else k),
                         *cells(r), sci(r["mean_abs_diff_vs_numpy"]) if own and k != IMPLS[0] else "–", vn(r["seconds"], 0) if own else "–"])
    return md_table(["Bộ dữ liệu", "Mô hình", *header, "Lệch TB so với NumPy", "Giây"], rows)


def span(xs, fmt) -> str:
    lo, hi = fmt(min(xs)), fmt(max(xs))
    return lo if lo == hi else f"{lo}–{hi}"


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    pick = lambda r: [vn(r["auc"], 3), vn(r["pr_auc"], 3)] if "auc" in r else [f"R² = {vn(r['r2_log'], 3)}", f"MAPE = {vn_pct(r['mape'])}"]   # noqa: E731
    t["deep2.compare"] = compare_table("ch2_ml", ["AUC (hoặc R²)", "PR-AUC (hoặc MAPE)"], pick)
    t["deep3.compare"] = compare_table("ch3_cnn", ["Độ chính xác", "Macro-F1"], lambda r: [vn_pct(r["accuracy"]), vn(r["macro_f1"])])
    t["deep4.compare"] = compare_table("ch4_rnn", ["RMSE", "MAE", "Điểm kỹ năng"], lambda r: [vn(r["rmse"], 2), vn(r["mae"], 2), vn(r["skill"], 3)])
    for chapter, names in SETS.items():
        for name in names:
            d = load(chapter, name)
            v[f"deep.{name}.params"], v[f"deep.{name}.epochs"], v[f"deep.{name}.batch"] = vn_int(d["n_params"]), d["epochs"], d["batch"]
            for part, n in d["n"].items():
                v[f"deep.{name}.n_{part}"] = vn_int(n)
            for key in ("auc", "r2_log", "accuracy", "macro_f1", "skill", "rmse", "mape"):
                xs = [d["runs"][i][key] for i in IMPLS if key in d["runs"][i]]
                if xs:
                    v[f"deep.{name}.{key}"] = span(xs, vn_pct if key in ("accuracy", "mape") else (lambda x: vn(x, 2 if key == "rmse" else 3)))   # noqa: B023
                for b, r in d["baselines"].items():
                    if key in r:
                        short = {"Hồi quy logistic": "lin", "Hồi quy tuyến tính": "lin", "HistGradientBoosting": "hgb", "Đoán lớp đông nhất": "major",
                                 "Hồi quy logistic trên điểm ảnh": "lin", "Hồi quy Ridge": "lin"}.get(b, "naive")
                        v[f"deep.{name}.{short}.{key}"] = vn_pct(r[key]) if key in ("accuracy", "mape") else vn(r[key], 2 if key == "rmse" else 3)
            v[f"deep.{name}.gap"] = sci(max(d["runs"][i]["mean_abs_diff_vs_numpy"] for i in IMPLS[1:]))
            v |= {f"deep.{name}.sec_{i.split()[0].lower()}": vn(d["runs"][i]["seconds"], 0) for i in IMPLS}
    c3 = [load("ch3_cnn", n) for n in SETS["ch3_cnn"]]
    v["deep3.grad"] = sci(max(d["grad_gap"] for d in c3))
    v["deep3.same"] = vn_pct(min(d["runs"][i]["same_label_as_numpy"] for d in c3 for i in IMPLS[1:]))
    g = load("ch4_rnn", "cgm")["gradient_check"]
    v["deep4.gc_n"], v["deep4.gc_max"], v["deep4.gc_mean"] = g["n_params"], sci(g["max_rel_error"]), sci(g["mean_rel_error"])
    # số tham số từng lớp
    s = load("ch2_ml", "brfss")["sizes"]
    v["deep2.arch"] = "–".join(map(str, s))
    v["deep2.layer_sum"] = " + ".join(vn_int(a * b + b) for a, b in zip(s[:-1], s[1:]))
    c, h, _ = c3[0]["input"]
    names = [("C₁", f"{c} × {h} × {h}", f"8 × {h} × {h}", "(3·3·1 + 1)·8"), ("C₂", f"8 × {h} × {h}", f"8 × {h} × {h}", "(3·3·8 + 1)·8"), ("C₃", "8 × 14 × 14", "16 × 14 × 14", "(3·3·8 + 1)·16"),
             ("C₄", "16 × 14 × 14", "16 × 14 × 14", "(3·3·16 + 1)·16"), ("D₅", "784", "64", "784·64 + 64"), ("D₆", "64", "10", "64·10 + 10")]
    t["deep3.layers"] = md_table(["Lớp có tham số", "Đầu vào", "Đầu ra", "Cách tính", "Số tham số"], [[*r, vn_int(p)] for r, p in zip(names, c3[0]["layer_params"])] + [["**Tổng**", "", "", "", f"**{vn_int(c3[0]['n_params'])}**"]])
    lp = load("ch4_rnn", "cgm")["layer_params"]
    v["deep4.layer_sum"], v["deep4.lstm"] = " + ".join(vn_int(p) for p in lp), vn_int(lp[1])
    # Chương 6
    pub, prime = load("ch6_gnn", "pubmed"), load("ch6_gnn", "primekg")
    ms = lambda rs, k: f"{vn(np.mean([r[k] for r in rs]))} ± {vn(np.std([r[k] for r in rs]))}"     # noqa: E731
    t["deep6.pubmed"] = md_table(["Mô hình", "Số tham số", "Độ chính xác", "Macro-F1"], [[k, vn_int(r[0]["params"]), ms(r, "accuracy"), ms(r, "macro_f1")] for k, r in pub.items()])
    t["deep6.primekg"] = md_table(["Phương pháp", "AUC", "AP"], [[k, ms(r, "auc"), ms(r, "ap")] for k, r in prime["runs"].items()])
    keys = {"MLP (2 lớp)": "mlp", "GCN (2 lớp)": "gcn2", "GCN 6 lớp, không kết nối tắt": "plain6", "GCN 6 lớp, có kết nối tắt": "res6"}
    v |= {f"deep6.{keys[k]}.f1": vn(np.mean([x["macro_f1"] for x in r])) for k, r in pub.items()}
    pk = {"Bậc của hai nút": "deg", "Adamic–Adar": "aa", "Vector nút, không GNN": "emb", "GCN 6 lớp, có kết nối tắt": "gcn"}
    v |= {f"deep6.pk.{pk[k]}": vn(np.mean([x["auc"] for x in r])) for k, r in prime["runs"].items()}
    v |= {"deep6.pk.edges": vn_int(prime["edges"]), "deep6.pk.test": vn_int(prime["n_test"])}
    return v, t


def main() -> None:
    for chapter in CHAINS:
        fig_chain(chapter)
    fig_curves("ch2_ml", "val_loss", "Mất mát trên validation")
    fig_curves("ch3_cnn", "val_acc", "Độ chính xác trên validation")
    fig_curves("ch4_rnn", "val_loss", "MSE trên validation (đã chuẩn hóa)")
    fig_ch4_forecast()


if __name__ == "__main__":
    main()
