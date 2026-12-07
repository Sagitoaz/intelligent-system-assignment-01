"""Vẽ mọi hình của Chương 2 từ các tệp kết quả JSON (không huấn luyện lại).

Chạy:  python -m tieuluan.ch2_ml.figures
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from tieuluan.ch2_ml.data import CHAPTER, OUT
from tieuluan.common.plotting import GRID, INK, INK2, MUTED, SERIES, save


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def comma(ax, x: bool = False):
    """Nhãn trục kiểu Việt Nam (0,5 thay cho 0.5) cho trục y, và trục x nếu x=True."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda val, _: f"{val:g}".replace(".", ","))
    ax.yaxis.set_major_formatter(fmt)
    if x:
        ax.xaxis.set_major_formatter(fmt)


def short(name: str) -> str:
    return name.replace(" (PyTorch, 64-32)", "").replace("HistGradientBoosting", "HistGB")


# ============================================================================================ SƠ ĐỒ
def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=color, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=INK2, lw=1.2))


def fig_workflow():
    """Quy trình ML: 7 bước, có vòng lặp quay lại khi đánh giá chưa đạt và khi giám sát phát hiện trôi dữ liệu."""
    steps = ["1. Xác định\nbài toán, nhãn,\nthước đo", "2. Thu thập\ndữ liệu", "3. Làm sạch,\ntiền xử lý",
             "4. Đặc trưng\n(feature\nengineering)", "5. Huấn luyện\n(train)", "6. Chọn mô hình,\nngưỡng\n(validation)",
             "7. Kiểm tra\nmột lần\n(test)", "8. Triển khai\nAPI, giám sát"]
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    light = ["#dbe9fa", "#dbe9fa", "#dbe9fa", "#dbe9fa", "#fde3d4", "#fde3d4", "#d5f3ec", "#d5f3ec"]
    for i, (s, c) in enumerate(zip(steps, light)):
        box(ax, 0.1 + i * 2.0, 1.2, 1.75, 1.35, s, c, fs=8.5)
        if i:
            arrow(ax, (i * 2.0 - 0.15, 1.875), (0.1 + i * 2.0, 1.875))
    ax.annotate("", xy=(6.95, 1.2), xytext=(11.0, 1.2), arrowprops=dict(arrowstyle="-|>", color=SERIES[1],
                connectionstyle="arc3,rad=-0.35", lw=1.2))
    ax.text(8.95, 0.35, "chưa đạt: sửa đặc trưng, đổi mô hình, tinh chỉnh", ha="center", fontsize=8.5, color=INK2)
    ax.annotate("", xy=(2.95, 2.55), xytext=(15.05, 2.55), arrowprops=dict(arrowstyle="-|>", color=SERIES[2],
                connectionstyle="arc3,rad=0.12", lw=1.2))
    ax.text(9.0, 3.25, "giám sát phát hiện dữ liệu trôi → thu thập dữ liệu mới, huấn luyện lại", ha="center",
            fontsize=8.5, color=INK2)
    return save(fig, CHAPTER, "ch2_workflow")


def fig_ann():
    """Kiến trúc MLP dùng ở mục 2.5: lớp vào (rút gọn), hai lớp ẩn, lớp ra sigmoid."""
    layers = [("Lớp vào\n52 đặc trưng\n(BMI, tuổi, huyết áp...)", 6), ("Lớp ẩn 1\n32 nơ-ron ReLU", 5),
              ("Lớp ẩn 2\n16 nơ-ron ReLU", 4), ("Lớp ra\n1 nơ-ron sigmoid\nP(tiểu đường)", 1)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axis("off")
    xs = [0.5, 3.5, 6.5, 9.2]
    pos = []
    for (label, n), x in zip(layers, xs):
        ys = np.linspace(0.8, 4.0, n) if n > 1 else np.array([2.4])
        pos.append([(x, yy) for yy in ys])
        ax.text(x, 4.55, label, ha="center", va="bottom", fontsize=9, color=INK)
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=GRID, lw=0.8, zorder=1)
    colors = [SERIES[0], SERIES[2], SERIES[2], SERIES[1]]
    for layer, c in zip(pos, colors):
        for (x, yy) in layer:
            ax.add_patch(plt.Circle((x, yy), 0.2, color=c, zorder=2))
    for x in xs[:3]:
        ax.text(x, 0.35, "⋮", ha="center", fontsize=14, color=MUTED)
    ax.text(2.0, 0.0, "W¹ (52×32), b¹ (32)", ha="center", fontsize=9, color=INK2)
    ax.text(5.0, 0.0, "W² (32×16), b² (16)", ha="center", fontsize=9, color=INK2)
    ax.text(7.85, 0.0, "W³ (16×1), b³ (1)", ha="center", fontsize=9, color=INK2)
    ax.text(4.8, -0.55, "z = a·W + b  →  a = ReLU(z);  lớp ra: p = σ(z).   Tổng cộng 2.241 tham số học được.",
            ha="center", fontsize=9.5, color=INK)
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.8, 5.4)
    ax.set_aspect("equal")
    return save(fig, CHAPTER, "ch2_ann")


# ============================================================================================ GIÁ NHÀ
def fig_house_data(h):
    info = h["info"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
    bins = np.array(info["hist_log10_bins"])
    a.bar(10 ** bins[:-1], np.array(info["hist_counts"]) / 1000, width=np.diff(10 ** bins), align="edge",
          color=SERIES[0], edgecolor="white", linewidth=0.3)
    a.set_xscale("log")
    a.set_xlabel("Giá (USD, thang log)")
    a.set_ylabel("Số căn (nghìn)")
    a.set_title(f"(a) Phân bố giá – {h['n_rows'] / 1e6:.2f} triệu căn sau làm sạch".replace(".", ","))
    m = [x for x in info["monthly_sold"] if x["n"] >= 5000]      # bỏ tháng quá ít giao dịch (05/2022)
    labels = [x["month"][2:].replace("-", "/") for x in m]
    b.plot(labels, [x["median"] / 1000 for x in m], marker="o", color=SERIES[0], lw=2)
    b.set_ylabel("Giá bán trung vị (nghìn USD)")
    b.set_xlabel("Tháng bán (năm/tháng)")
    b.set_title("(b) Giá trung vị các căn đã bán theo tháng")
    return save(fig, CHAPTER, "ch2_house_data")


def fig_house_scatter(h):
    s = h["scatter"]
    fig, ax = plt.subplots(figsize=(5.6, 5))
    act, pred = np.array(s["actual"]), np.array(s["pred"])
    ax.hexbin(act / 1000, pred / 1000, gridsize=45, xscale="log", yscale="log", cmap="Blues", mincnt=1, linewidths=0)
    lo, hi = 30, 6000
    ax.plot([lo, hi], [lo, hi], color=SERIES[1], lw=1.5, label="dự báo = thực tế")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Giá thực tế (nghìn USD)")
    ax.set_ylabel("Giá dự báo (nghìn USD)")
    ax.legend(loc="upper left")
    ax.set_title("HistGradientBoosting trên tập test (6.000 căn ngẫu nhiên)")
    return save(fig, CHAPTER, "ch2_house_scatter")


def fig_tree_depth(h):
    rows = h["depth_sweep"]
    d = [r["depth"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(d, [r["train_rmse_log"] for r in rows], marker="o", color=SERIES[0], lw=2, label="train")
    ax.plot(d, [r["val_rmse_log"] for r in rows], marker="o", color=SERIES[1], lw=2, label="validation")
    best = min(rows, key=lambda r: r["val_rmse_log"])
    ax.axvline(best["depth"], color=MUTED, ls="--", lw=1)
    ax.text(best["depth"] + 0.5, max(r["val_rmse_log"] for r in rows) * 0.95, f"tốt nhất: độ sâu {best['depth']}",
            fontsize=9, color=INK2)
    ax.text(2.5, 0.12, "thiếu khớp", fontsize=9, color=INK2)
    ax.text(30, 0.12, "quá khớp", fontsize=9, color=INK2)
    ax.set_xlabel("Độ sâu tối đa của cây quyết định (độ phức tạp)")
    ax.set_ylabel("RMSE trên log(giá)")
    ax.set_ylim(0, None)
    ax.legend()
    comma(ax)
    return save(fig, CHAPTER, "ch2_tree_depth")


# ============================================================================================ TIỂU ĐƯỜNG
def fig_roc_pr(d):
    curves = d["roc_pr_test2025"]
    names = [n for n in curves if "trọng số" not in n]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3))
    for k, n in enumerate(names):
        c = curves[n]
        m = d["full"][n]["test"]["at_0.5"]
        a.plot(c["fpr"], c["tpr"], color=SERIES[k], lw=1.8, label=f"{short(n)} (AUC {m['auc']:.3f})".replace(".", ","))
        b.plot(c["recall"], c["precision"], color=SERIES[k], lw=1.8, label=f"{short(n)} (PR-AUC {m['pr_auc']:.3f})".replace(".", ","))
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="đoán ngẫu nhiên")
    rate = d["positive_rate"]["test"]
    b.axhline(rate, color=MUTED, ls="--", lw=1, label=f"đoán ngẫu nhiên ({rate:.3f})".replace(".", ","))
    a.set(xlabel="Tỉ lệ dương tính giả (1 − specificity)", ylabel="Recall (độ nhạy)", title="(a) Đường ROC")
    b.set(xlabel="Recall", ylabel="Precision", title="(b) Đường Precision–Recall", ylim=(0, 1))
    a.legend(fontsize=8, loc="lower right")
    b.legend(fontsize=8, loc="upper right")
    comma(a, x=True)
    comma(b, x=True)
    return save(fig, CHAPTER, "ch2_roc_pr")


def heat(ax, cm, labels, title):
    cm = np.asarray(cm)
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:,}".replace(",", ".") + f"\n({100 * frac:.1f}%)".replace(".", ","),
                    ha="center", va="center", fontsize=9, color="white" if frac > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.grid(False)
    ax.set_title(title, fontsize=10)


def fig_confusion(d):
    base = d["full"]["Luôn đoán \"không\" (đường cơ sở)"]["test"]["at_0.5"]
    best = d["full"][d["deployed"]]["test"]["at_val_threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m, t in ((axes[0], base, "(a) Luôn đoán \"không\""),
                     (axes[1], best, f"(b) {short(d['deployed'])}, ngưỡng {best['threshold']:.3f}".replace(".", ","))):
        c = m["confusion"]
        heat(ax, [[c["tn"], c["fp"]], [c["fn"], c["tp"]]], ["không", "tiểu đường"],
             f"{t}\naccuracy {100 * m['accuracy']:.1f}%, recall {100 * m['recall']:.1f}%".replace(".", ","))
    return save(fig, CHAPTER, "ch2_confusion")


def fig_threshold(d):
    rows = [r for r in d["threshold_sweep_val"] if r["threshold"] <= 0.75]   # ngưỡng cao: quá ít ca, precision nhiễu
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, key, lab in ((0, "precision", "Precision"), (1, "recall", "Recall"), (2, "f1", "F1")):
        ax.plot(t, [r[key] for r in rows], color=SERIES[k], lw=2, label=lab)
    thr = d["full"][d["deployed"]]["threshold"]
    ax.axvline(thr, color=MUTED, ls="--", lw=1)
    ax.axvline(0.5, color=MUTED, ls=":", lw=1)
    ax.text(thr + 0.01, 0.93, f"ngưỡng chọn = {thr:.3f}".replace(".", ","), fontsize=9, color=INK2)
    ax.text(0.51, 0.93, "ngưỡng mặc định 0,5", fontsize=9, color=INK2)
    ax.set(xlabel="Ngưỡng quyết định", ylabel="Giá trị trên validation 2025", ylim=(0, 1))
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42))
    comma(ax, x=True)
    return save(fig, CHAPTER, "ch2_threshold")


def fig_calibration_drift(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for k, (name, c) in enumerate(d["calibration"].items()):
        a.plot(c["mean_pred"], c["frac_pos"], marker="o", color=SERIES[k], lw=1.8, label=name)
    a.plot([0, 0.6], [0, 0.6], color=MUTED, ls="--", lw=1, label="hiệu chỉnh hoàn hảo")
    a.set(xlabel="Xác suất dự báo trung bình (mỗi nhóm 10%)", ylabel="Tỉ lệ mắc thực tế",
          title=f"(a) Độ hiệu chỉnh – {short(d['best_common'])} đặc trưng chung")
    a.legend(fontsize=8.5, loc="upper left")
    psi = list(d["drift"]["psi"].items())[:10][::-1]
    b.barh([k for k, _ in psi], [v for _, v in psi], color=SERIES[0], height=0.6)
    b.set(xlabel="PSI (2025 → 2024)", title="(b) Độ trôi phân bố đặc trưng (10 đặc trưng trôi nhất)")
    b.grid(axis="y", visible=False)
    comma(a, x=True)
    b.xaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}".replace(".", ",")))
    return save(fig, CHAPTER, "ch2_calibration_drift")


# ============================================================================================ HUẤN LUYỆN
def fig_three(m):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    styles = ["-", "--", ":"]
    for k, (name, r) in enumerate(m["runs"].items()):
        ep = np.arange(1, len(r["val_loss"]) + 1)
        ax.plot(ep, r["val_loss"], ls=styles[k], marker="o", ms=4, color=SERIES[k], lw=2,
                label=f"{name}: AUC test {r['test_auc']:.4f}".replace(".", ","))
    ax.set(xlabel="Epoch", ylabel="BCE trên validation 2025")
    ax.legend()
    comma(ax)
    return save(fig, CHAPTER, "ch2_three_impl")


def fig_gd(t):
    gd = t["gd"]
    names = [n for n in gd if not n.startswith("_")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for k, n in enumerate(names):
        r = gd[n]
        axes[0].plot(range(len(r["val"])), r["val"], color=SERIES[k], lw=2, label=n)
        axes[1].plot(np.maximum(r["seconds"], 1e-2), r["val"], color=SERIES[k], lw=2, label=n)
    axes[0].set(xlabel="Epoch (số lượt duyệt hết dữ liệu)", ylabel="BCE trên validation", title="(a) Theo epoch")
    axes[1].set(xscale="log", xlabel="Thời gian huấn luyện (giây, thang log)", title="(b) Theo thời gian")
    axes[0].legend(fontsize=8.5)
    comma(axes[0], x=True)
    comma(axes[1])
    return save(fig, CHAPTER, "ch2_gd_variants")


def fig_lr(t):
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    for k, (lr, r) in enumerate(t["lr"].items()):
        vals = np.array([np.nan if v is None else v for v in r["val"]])
        ax.plot(range(len(vals)), vals, color=SERIES[k], lw=2, marker="o", ms=3,
                label=f"η = {lr}".replace(".", ","))
    ax.set(xlabel="Epoch", ylabel="BCE trên validation", ylim=(0.3, 1.25))
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(ncol=2)
    comma(ax)
    return save(fig, CHAPTER, "ch2_learning_rate")


def fig_losses(t):
    L = t["losses"]
    th = L["theory"]
    p = np.array(th["p"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    axes[0].plot(p, th["mse"], color=SERIES[0], lw=2, label="MSE = (1 − p)²")
    axes[0].plot(p, np.minimum(th["bce"], 5), color=SERIES[1], lw=2, label="BCE = −ln p")
    axes[0].set(xlabel="Xác suất dự báo p cho một ca thực sự mắc (y = 1)", ylabel="Mất mát", title="(a) Mức phạt")
    axes[1].plot(p, th["grad_mse"], color=SERIES[0], lw=2, label="MSE: 2(1 − p)·p(1 − p)")
    axes[1].plot(p, th["grad_bce"], color=SERIES[1], lw=2, label="BCE: (1 − p)")
    axes[1].set(xlabel="p", ylabel="|∂L/∂z| (độ lớn gradient)", title="(b) Gradient về z (trước sigmoid)")
    for k, loss in enumerate(("mse", "bce")):
        axes[2].plot(range(1, len(L[loss]["val_auc"]) + 1), L[loss]["val_auc"], color=SERIES[k], lw=2, marker="o", ms=3,
                     label=f"huấn luyện bằng {loss.upper()}")
    axes[2].set(xlabel="Epoch", ylabel="AUC trên validation", title="(c) Cùng mạng, cùng khởi tạo")
    for k, ax in enumerate(axes):
        ax.legend(fontsize=8.5)
        comma(ax, x=k < 2)
    return save(fig, CHAPTER, "ch2_loss_functions")


def fig_regularization(t):
    R = t["regularization"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    base = R["Không chính quy hóa"]
    a.plot(range(1, len(base["train"]) + 1), base["train"], color=SERIES[0], lw=2, label="train")
    a.plot(range(1, len(base["val"]) + 1), base["val"], color=SERIES[1], lw=2, label="validation")
    a.axvline(base["best_epoch"], color=MUTED, ls="--", lw=1)
    a.text(base["best_epoch"] + 2, max(base["val"]) * 0.9, f"val nhỏ nhất ở epoch {base['best_epoch']}", fontsize=9, color=INK2)
    a.set(xlabel="Epoch", ylabel="BCE", title="(a) Không chính quy hóa (3.000 người)")
    a.legend()
    for k, (name, r) in enumerate(R.items()):
        b.plot(range(1, len(r["val"]) + 1), r["val"], color=SERIES[k], lw=1.8,
               label=f"{name}: AUC test {r['test_auc']:.3f}".replace(".", ","))
    b.set(xlabel="Epoch", ylabel="BCE trên validation", title="(b) Năm cấu hình", ylim=(0.25, 1.0))
    b.legend(fontsize=8)
    comma(a)
    comma(b)
    return save(fig, CHAPTER, "ch2_regularization")


def main() -> None:
    fig_workflow()
    fig_ann()
    if (OUT / "house.json").exists():
        h = load("house")
        fig_house_data(h)
        fig_house_scatter(h)
        fig_tree_depth(h)
    if (OUT / "diabetes.json").exists():
        d = load("diabetes")
        fig_roc_pr(d)
        fig_confusion(d)
        fig_threshold(d)
        fig_calibration_drift(d)
    if (OUT / "mlp_three.json").exists():
        fig_three(load("mlp_three"))
    if (OUT / "training.json").exists():
        t = load("training")
        fig_gd(t)
        fig_lr(t)
        fig_losses(t)
        fig_regularization(t)


if __name__ == "__main__":
    main()
