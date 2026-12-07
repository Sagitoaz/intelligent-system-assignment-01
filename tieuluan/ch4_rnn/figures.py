"""Hình của Chương 4: sơ đồ RNN/LSTM, dữ liệu, thí nghiệm gradient, cổng LSTM, kết quả dự báo.

Chạy:  python -m tieuluan.ch4_rnn.figures   (đọc results/tieuluan/ch4_rnn/*.json, không huấn luyện lại)
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch

from common.paths import RESULTS
from tieuluan.ch4_rnn import data as D
from tieuluan.common.plotting import GRID, INK, INK2, MUTED, SERIES, save

CH = "ch4_rnn"
OUT = RESULTS / "tieuluan" / CH
MODEL_COLORS = {"SimpleRNN": SERIES[0], "LSTM": SERIES[1], "GRU": SERIES[2], "CNN-1D": SERIES[3],
                "Transformer": SERIES[4], "LSTM (b_f = 4)": SERIES[6]}
GATE_COLORS = {"f": SERIES[0], "i": SERIES[1], "o": SERIES[2]}
GATE_NAMES = {"f": "cổng quên f", "i": "cổng vào i", "o": "cổng ra o"}


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ sơ đồ
def box(ax, x, y, w, h, text, fill="#dcf1ea", size=11):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=MUTED, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, a, b, color=INK2, style="-|>", lw=1.6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def diagram_rnn_unrolled():
    """RNN dạng vòng lặp và dạng trải theo thời gian; mũi tên đỏ đứt là đường gradient của BPTT."""
    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.set_xlim(-0.6, 11.2)
    ax.set_ylim(-0.1, 4.4)
    ax.axis("off")
    # dạng gọn: vòng lặp bên phải ô
    box(ax, 0.5, 2.0, 1.1, 0.8, "RNN")
    arrow(ax, (0.5, 0.55), (0.5, 1.6))
    arrow(ax, (0.5, 2.4), (0.5, 3.3))
    arrow(ax, (1.05, 2.25), (1.05, 1.75), rad=-1.9)
    ax.text(1.55, 2.0, "$h_{t-1}$", va="center", fontsize=10, color=INK2)
    ax.text(0.5, 0.3, "$x_t$", ha="center", fontsize=12)
    ax.text(0.5, 3.45, r"$\hat{y}_t$", ha="center", fontsize=12)
    ax.text(2.2, 2.0, "=", fontsize=22, ha="center", va="center")
    # dạng trải
    xs, steps = [3.6, 5.5, 7.4, 10.0], ["1", "2", "3", "T"]
    ax.text(2.75, 2.0, "$h_0$", ha="center", va="center", fontsize=11, color=INK2)
    arrow(ax, (2.95, 2.0), (xs[0] - 0.55, 2.0))
    for k, (x, t) in enumerate(zip(xs, steps)):
        box(ax, x, 2.0, 1.1, 0.8, "RNN\n(W, U, b)", size=9.5)
        arrow(ax, (x, 0.55), (x, 1.6))
        ax.text(x, 0.3, f"$x_{t}$", ha="center", fontsize=12)
        if k == len(xs) - 1:
            break
        if t == "3":
            ax.text(8.7, 2.0, "· · ·", ha="center", va="center", fontsize=16)
            arrow(ax, (x + 0.55, 2.0), (8.25, 2.0))
            arrow(ax, (9.15, 2.0), (xs[k + 1] - 0.55, 2.0))
        else:
            arrow(ax, (x + 0.55, 2.0), (xs[k + 1] - 0.55, 2.0))
            ax.text((x + xs[k + 1]) / 2, 1.72, f"$h_{t}$", ha="center", fontsize=10, color=INK2)
    arrow(ax, (xs[-1], 2.4), (xs[-1], 3.3))
    ax.text(xs[-1], 3.45, r"$\hat{y} = V h_T + c$  →  $L(\hat{y}, y)$", ha="center", fontsize=11)
    # đường gradient ngược (BPTT) phía trên các ô
    for x0, x1 in ((xs[-1] - 0.3, xs[2] + 0.3), (xs[2] - 0.3, xs[1] + 0.3), (xs[1] - 0.3, xs[0] + 0.3)):
        arrow(ax, (x0, 2.7), (x1, 2.7), color=SERIES[7], ls="--", lw=1.4)
    ax.text(6.5, 3.0, r"BPTT: $\partial L/\partial h_{t-1} = (\partial h_t/\partial h_{t-1})^{\top}\,\partial L/\partial h_t$",
            ha="center", fontsize=10, color=SERIES[7])
    ax.text(6.0, 4.15, "Dạng trải theo thời gian: cùng một bộ trọng số (W, U, b) dùng lại ở mọi bước", ha="center",
            fontsize=10.5, color=INK2)
    return save(fig, CH, "ch4_rnn_unrolled")


def diagram_lstm_cell():
    """Một ô LSTM: băng chuyền ô nhớ c ở trên, bốn khối cổng ở dưới, các phép nhân/cộng từng phần tử."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.2, 0.55), 8.3, 4.2, boxstyle="round,pad=0.02,rounding_size=0.2", fc="#fafaf8",
                                ec=MUTED, lw=1.2))
    top, bottom = 4.15, 1.0
    op = dict(fc="#fff1d6", ec=SERIES[3], lw=1.8, zorder=3)
    # băng chuyền ô nhớ
    ax.plot([0.3, 10.7], [top, top], color=INK2, lw=3)
    ax.text(0.3, top + 0.3, "cₜ₋₁ (ô nhớ cũ)", fontsize=10.5)
    ax.text(10.7, top + 0.2, "cₜ", fontsize=11, ha="right")
    # đầu vào chung
    ax.plot([0.3, 7.6], [bottom, bottom], color=INK2, lw=2)
    ax.text(0.3, bottom - 0.4, "[hₜ₋₁, xₜ]", fontsize=10.5)
    gates = [(2.6, "σ\nfₜ: cổng quên", "#dcf1ea"), (4.3, "σ\niₜ: cổng vào", "#dcf1ea"),
             (5.9, "tanh\ngₜ: ứng viên", "#e1edf9"), (7.6, "σ\noₜ: cổng ra", "#dcf1ea")]
    for x, text, fill in gates:
        ax.plot([x, x], [bottom, 1.75], color=INK2, lw=1.6)
        box(ax, x, 2.2, 1.35, 0.85, text, fill=fill, size=9.5)
    # cổng quên nhân vào băng chuyền
    ax.plot([2.6, 2.6], [2.62, top - 0.28], color=INK2, lw=1.6)
    ax.add_patch(Circle((2.6, top), 0.28, **op))
    ax.text(2.6, top, "×", ha="center", va="center", fontsize=14, zorder=4)
    # i × g rồi cộng vào băng chuyền
    ax.add_patch(Circle((5.1, 3.25), 0.28, **op))
    ax.text(5.1, 3.25, "×", ha="center", va="center", fontsize=14, zorder=4)
    ax.plot([4.3, 4.3, 4.82], [2.62, 3.25, 3.25], color=INK2, lw=1.6)
    ax.plot([5.9, 5.9, 5.38], [2.62, 3.25, 3.25], color=INK2, lw=1.6)
    ax.plot([5.1, 5.1], [3.53, top - 0.28], color=INK2, lw=1.6)
    ax.add_patch(Circle((5.1, top), 0.28, **op))
    ax.text(5.1, top, "+", ha="center", va="center", fontsize=14, zorder=4)
    # nhánh ra: tanh(c) × o
    ax.plot([8.9, 8.9], [top, 3.55], color=INK2, lw=1.6)
    box(ax, 8.9, 3.2, 0.95, 0.6, "tanh", fill="#e1edf9", size=10)
    ax.plot([8.9, 8.9], [2.9, 2.48], color=INK2, lw=1.6)
    ax.add_patch(Circle((8.9, 2.2), 0.28, **op))
    ax.text(8.9, 2.2, "×", ha="center", va="center", fontsize=14, zorder=4)
    ax.plot([8.275, 8.62], [2.2, 2.2], color=INK2, lw=1.6)
    ax.plot([9.18, 10.7], [2.2, 2.2], color=INK2, lw=3)
    ax.text(10.7, 1.85, "hₜ (trạng thái ẩn)", fontsize=10.5, ha="right")
    ax.text(5.5, 5.25, "cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ          hₜ = oₜ ⊙ tanh(cₜ)", ha="center", fontsize=12.5)
    return save(fig, CH, "ch4_lstm_cell")


# ------------------------------------------------------------------------------------------------ dữ liệu
def shade_splits(ax):
    """Tô nền nhạt ba giai đoạn train / validation / test."""
    ax.axvspan(pd.Timestamp(D.TRAIN_END), pd.Timestamp(D.VAL_END), color=SERIES[3], alpha=0.10, lw=0)
    ax.axvspan(pd.Timestamp(D.VAL_END), pd.Timestamp("2026-12-31"), color=SERIES[7], alpha=0.08, lw=0)


def fig_data(prices: pd.DataFrame):
    """Giá điều chỉnh (chuẩn về 1 tại phiên đầu, thang log) của 6 mã tiêu biểu và ba giai đoạn chia dữ liệu."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for color, ticker in zip(SERIES, ["^GSPC", "NVDA", "AAPL", "JPM", "FPT.VN", "VCB.VN"]):
        g = prices[prices.ticker == ticker]
        ax.plot(g.date, g.adj_close / g.adj_close.iloc[0], color=color, lw=1.3, label=ticker)
    ax.set_yscale("log")
    shade_splits(ax)
    ymax = ax.get_ylim()[1]
    for x, text in (("2018-06-01", "train 2015–2022"), ("2023-03-01", "val"), ("2025-03-01", "test")):
        ax.text(pd.Timestamp(x), ymax * 0.6, text, fontsize=9.5, color=INK2)
    ax.set_ylabel("Giá điều chỉnh (phiên đầu = 1, thang log)")
    ax.set_xlabel("Ngày")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 0.93))
    return save(fig, CH, "ch4_data")


def fig_autocorr(prices: pd.DataFrame):
    """Tự tương quan bậc 1 của lợi suất ngày từng mã, kèm dải ±1,96/√n (vùng 'không khác 0')."""
    table = D.summary_table(prices)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [SERIES[0] if m == "US" else SERIES[1] for m in table.market]
    band = 1.96 / np.sqrt(table.n_days.mean())
    ax.axhspan(-band, band, color=GRID, alpha=0.9, lw=0, zorder=0)
    ax.bar(table.ticker, table.ac1, color=colors, zorder=2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Tự tương quan bậc 1")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(handles=[Patch(color=SERIES[0], label="Mỹ"), Patch(color=SERIES[1], label="Việt Nam (HOSE)"),
                       Patch(color=GRID, label="±1,96/√n (không khác 0)")], loc="lower left")
    return save(fig, CH, "ch4_autocorr")


# ------------------------------------------------------------------------------------------------ kết quả dự báo
def fig_regression(stocks: dict):
    """R² ngoài mẫu trên test (so với dự báo 0) của từng mô hình, ghi p-value Diebold–Mariano."""
    rows = [(n, r["test"]["r2_oos"] * 100, r.get("dm_vs_zero", {}).get("p_value"))
            for n, r in stocks["regression"].items() if n != "Lợi suất 0 (ngây thơ)"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = [r[0] for r in rows][::-1]
    values = [r[1] for r in rows][::-1]
    colors = [MUTED if n in ("Trung bình lịch sử", "Hồi quy tuyến tính (Ridge)") else SERIES[0] for n in names]
    ax.barh(names, values, color=colors)
    ax.axvline(0, color=INK, lw=1)
    for y, (v, (_, _, p)) in enumerate(zip(values, rows[::-1])):
        ax.text(v + (0.05 if v >= 0 else -0.05), y, f"p = {p:.2f}".replace(".", ","), va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=INK2)
    lo, hi = min(values), max(values)
    ax.set_xlim(lo - 0.6, hi + 0.6)
    ax.set_xlabel("R² ngoài mẫu so với dự báo lợi suất 0 (%) — dương là tốt hơn ngây thơ")
    return save(fig, CH, "ch4_regression")


def fig_direction(stocks: dict):
    """Độ chính xác hướng trên test với khoảng tin cậy 95% (bootstrap khối 20 ngày); vạch đứt là lớp đa số."""
    rows = list(stocks["direction"].items())[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.0))
    acc = np.array([r["test"]["accuracy"] for _, r in rows]) * 100
    ci = np.array([r["vs_majority"]["ci95"] for _, r in rows]) * 100
    colors = [MUTED if n in ("Lớp đa số", "Lặp lại hướng hôm nay", "Hồi quy logistic") else SERIES[0] for n, _ in rows]
    ax.barh([n for n, _ in rows], acc, color=colors, xerr=[acc - ci[:, 0], ci[:, 1] - acc], ecolor=INK, capsize=3)
    ax.axvline(stocks["direction"]["Lớp đa số"]["test"]["accuracy"] * 100, color=SERIES[7], ls="--", lw=1.2)
    ax.set_xlim(46, 54)
    ax.set_xlabel("Độ chính xác hướng trên test (%)")
    return save(fig, CH, "ch4_direction")


def fig_learning(stocks: dict):
    """Loss validation theo epoch (hạt giống 0, bài hồi quy): mọi mạng đạt tốt nhất sau 1–5 epoch rồi quá khớp."""
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for name in ("SimpleRNN", "LSTM", "GRU", "CNN-1D", "Transformer"):
        h = stocks["regression"][name]["history_seed0"]
        ax.plot(range(1, len(h["val"]) + 1), h["val"], marker="o", ms=3.5, color=MODEL_COLORS[name], label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE trên validation (lợi suất chuẩn hóa)")
    ax.legend(ncol=3)
    return save(fig, CH, "ch4_learning")


def fig_predictions():
    """Lợi suất thật của S&P 500 trên test và dự báo của LSTM, GRU: dự báo co sát về 0."""
    p = pd.read_csv(OUT / "test_predictions.csv", parse_dates=["date"])
    g = p[p.ticker == "^GSPC"]
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.vlines(g.date, 0, g.actual_return * 100, color=MUTED, lw=1.0, label="Lợi suất thật")
    for color, name in ((SERIES[1], "LSTM"), (SERIES[2], "GRU")):
        ax.plot(g.date, g[f"reg::{name}"] * 100, color=color, lw=1.2, label=f"Dự báo {name}")
    ax.set_ylabel("Lợi suất log ngày (%)")
    ax.set_xlabel("Ngày (giai đoạn test)")
    ax.legend(loc="lower left", ncol=3)
    return save(fig, CH, "ch4_predictions")


def fig_window(stocks: dict):
    """R² ngoài mẫu của LSTM theo độ dài cửa sổ trên validation và test."""
    w = stocks["windows"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = [r["window"] for r in w]
    for color, part, label in ((SERIES[0], "val", "Validation 2023–2024"), (SERIES[1], "test", "Test 2025–2026")):
        ax.plot(x, [r[part]["r2_oos"] * 100 for r in w], marker="o", color=color, label=label)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_xlabel("Độ dài cửa sổ (số phiên)")
    ax.set_ylabel("R² ngoài mẫu (%)")
    ax.legend()
    return save(fig, CH, "ch4_window")


# ------------------------------------------------------------------------------------------------ bên trong mạng
def grid_with_colorbar(rows: int, ratios: list[float], height: float):
    """Lưới `rows` trục chung trục x, thêm một cột hẹp bên phải cho thanh màu (chỉ dùng ở hàng bản đồ nhiệt)."""
    fig = plt.figure(figsize=(10, height))
    gs = fig.add_gridspec(rows, 2, height_ratios=ratios, width_ratios=[1, 0.02], wspace=0.03, hspace=0.12)
    axes = [fig.add_subplot(gs[0, 0])]
    axes += [fig.add_subplot(gs[r, 0], sharex=axes[0]) for r in range(1, rows)]
    return fig, axes, gs


def date_ticks(ax, dates: pd.DatetimeIndex, step: int = 10):
    ticks = np.arange(0, len(dates), step)
    ax.set_xticks(ticks, [dates[i].strftime("%d/%m") for i in ticks])
    ax.set_xlabel("Phiên (ngày/tháng năm 2025)")


def fig_states_stock(states: dict):
    """LSTM đọc 60 phiên S&P 500: giá, ô nhớ c_t từng đơn vị (bản đồ nhiệt), trung bình ba cổng."""
    dates = pd.to_datetime(states["dates"])
    L = {k: np.array(v) for k, v in states["lstm"].items()}
    t = np.arange(len(dates))
    fig, axes, gs = grid_with_colorbar(3, [1, 1.6, 1.2], 8.2)
    axes[0].plot(t, states["close"], color=INK, lw=1.4)
    axes[0].set_ylabel("S&P 500 (điểm)")
    order = np.argsort(L["c"][-1])
    vmax = np.abs(L["c"]).max()
    im = axes[1].pcolormesh(t, np.arange(L["c"].shape[1]), L["c"][:, order].T, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                            shading="nearest")
    axes[1].set_ylabel("Đơn vị ô nhớ")
    axes[1].grid(False)
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 1]), label="$c_t$")
    for k in "fio":
        axes[2].plot(t, L[k].mean(axis=1), color=GATE_COLORS[k], lw=1.5, label=f"{GATE_NAMES[k]} (TB 32 đơn vị)")
    axes[2].set_ylabel("Giá trị cổng")
    axes[2].set_ylim(0.4, 0.85)
    axes[2].legend(ncol=3, loc="upper left")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    date_ticks(axes[2], dates)
    return save(fig, CH, "ch4_states_stock")


def fig_rnn_hidden(states: dict):
    """Trạng thái ẩn h_t (32 đơn vị) của SimpleRNN qua 60 phiên, dưới chuỗi lợi suất ngày."""
    dates = pd.to_datetime(states["dates"])
    h = np.array(states["rnn_h"])
    t = np.arange(len(dates))
    fig, axes, gs = grid_with_colorbar(2, [1, 1.8], 5.8)
    axes[0].bar(t, np.array(states["ret"]) * 100, color=SERIES[0], width=0.8)
    axes[0].set_ylabel("Lợi suất ngày (%)")
    axes[0].tick_params(labelbottom=False)
    im = axes[1].pcolormesh(t, np.arange(h.shape[1]), h.T, cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
    axes[1].set_ylabel("Đơn vị ẩn")
    axes[1].grid(False)
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 1]), label="$h_t$")
    date_ticks(axes[1], dates)
    return save(fig, CH, "ch4_rnn_hidden")


# ------------------------------------------------------------------------------------------------ bài toán nhớ
MEM_NAMES = {"rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU", "lstm_fb": "LSTM (b_f = 4)", "relu_rnn": "RNN ReLU, U = 1,05·I"}


def fig_memory_accuracy(memory: dict):
    """Độ chính xác theo độ dài chuỗi (trung bình hạt giống, chấm nhỏ là từng hạt giống)."""
    acc = pd.DataFrame(memory["accuracy"])
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for kind in ("rnn", "lstm", "gru", "lstm_fb"):
        g = acc[acc.kind == kind]
        mean = g.groupby("T").accuracy.mean()
        color = MODEL_COLORS[MEM_NAMES[kind]]
        ax.plot(mean.index, mean * 100, marker="o", color=color, label=MEM_NAMES[kind])
        ax.scatter(g["T"], g.accuracy * 100, color=color, s=10, alpha=0.5)
    ax.axhline(25, color=SERIES[7], ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(memory["lengths"], [str(T) for T in memory["lengths"]])
    ax.set_ylim(0, 105)
    ax.set_xlabel("Độ dài chuỗi T (số bước phải nhớ)")
    ax.set_ylabel("Độ chính xác trên chuỗi mới (%)")
    ax.legend()
    return save(fig, CH, "ch4_memory_accuracy")


def fig_gradients(memory: dict):
    """‖∂L/∂h_t‖ theo t, lúc khởi tạo và sau huấn luyện (thang log)."""
    g = memory["gradients"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, phase, title in ((axes[0], "init", "Lúc khởi tạo"), (axes[1], "trained", "Sau huấn luyện (T = 100)")):
        for kind, prof in g[phase].items():
            prof = np.where(np.array(prof) > 0, prof, np.nan)         # gradient bằng 0 (dưới giới hạn float32) không vẽ được trên thang log
            ax.plot(range(1, len(prof) + 1), prof, color=MODEL_COLORS.get(MEM_NAMES[kind], SERIES[7]), lw=1.6,
                    label=MEM_NAMES[kind])
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Bước thời gian t (bước 1 chứa ký hiệu cần nhớ)")
    axes[0].set_ylabel("Chuẩn trung bình ‖∂L/∂hₜ‖")
    axes[0].legend(loc="lower right")
    return save(fig, CH, "ch4_gradients")


def fig_clipping(memory: dict):
    """Loss và chuẩn gradient theo bước khi không cắt và khi cắt gradient về 1."""
    c = memory["clipping"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for color, key, label in ((SERIES[7], "no_clip", "Không cắt gradient"), (SERIES[0], "clip_1", "Cắt chuẩn gradient c = 1")):
        loss = np.array(c[key]["loss"], dtype=float)
        norm = np.array(c[key]["grad_norm"], dtype=float)
        axes[0].plot(np.arange(1, len(loss) + 1), np.where(np.isfinite(loss), loss, np.nan), color=color, lw=1.2, label=label)
        axes[1].plot(np.arange(1, len(norm) + 1), np.where(np.isfinite(norm), norm, np.nan), color=color, lw=1.0, label=label)
    axes[0].set_ylabel("Loss (entropy chéo, thang log)")
    axes[1].set_ylabel("‖g‖ trước khi cắt")
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Bước huấn luyện")
    axes[0].legend()
    return save(fig, CH, "ch4_clipping")


def fig_memory_gates(memory: dict):
    """Cổng và ô nhớ của LSTM ở bài nhớ: cổng vào mở ở bước 1, cổng quên ≈ 1 sau đó, c giữ gần như không đổi."""
    gates = memory["gates"]
    units = gates["units"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.0), sharex=True)
    t = np.arange(1, len(gates["f"]) + 1)
    for k in "fio":
        axes[0].plot(t, np.array(gates[k])[:, units].mean(axis=1), color=GATE_COLORS[k], lw=1.6, label=GATE_NAMES[k])
    axes[0].set_ylabel("Giá trị cổng (TB 6 đơn vị)")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(ncol=3, loc="center right")
    c = np.array(gates["c"])[:, units]
    for j in range(c.shape[1]):
        axes[1].plot(t, c[:, j], color=SERIES[j % len(SERIES)], lw=1.3)
    axes[1].set_ylabel("Ô nhớ cₜ (6 đơn vị)")
    axes[1].set_xlabel("Bước thời gian t")
    return save(fig, CH, "ch4_memory_gates")


def main() -> None:
    prices = D.load_prices()
    stocks = load("stocks")
    diagram_rnn_unrolled()
    diagram_lstm_cell()
    fig_data(prices)
    fig_autocorr(prices)
    fig_regression(stocks)
    fig_direction(stocks)
    fig_learning(stocks)
    fig_predictions()
    fig_window(stocks)
    if (OUT / "states.json").exists():
        states = load("states")
        fig_states_stock(states)
        fig_rnn_hidden(states)
    if (OUT / "memory.json").exists():
        memory = load("memory")
        fig_memory_accuracy(memory)
        fig_gradients(memory)
        fig_clipping(memory)
        fig_memory_gates(memory)


if __name__ == "__main__":
    main()
