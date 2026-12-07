"""Vẽ các hình của Chương 7 từ kết quả đã lưu ở results/tieuluan/ch7_agents/.

Chạy:  python -m tieuluan.ch7_agents.figures
Hình sơ đồ (vòng lặp agent, ba kiến trúc MAS, chuỗi Contract Net) vẽ bằng matplotlib để không phụ thuộc công cụ ngoài.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from tieuluan.common.plotting import GRID, INK, INK2, MUTED, SERIES, save
from tieuluan.ch7_agents import trust as T
from tieuluan.ch7_agents.experiments import OUT
from tieuluan.report.fmt import vn

CH = "ch7_agents"
ARCH_COLOR = dict(zip(["Tập trung", "Phi tập trung (Contract Net)", "Phân cấp"], SERIES[:3]))
METHOD_COLOR = dict(zip(["random", "exp_flat", "exp_decay", "combo_naive", "combo_full"], SERIES[:5]))


def fmt(x) -> str:
    """Số thập phân kiểu Việt Nam, 2 chữ số (0,99)."""
    return "" if x is None else vn(float(x), 2)


PERCENT = FuncFormatter(lambda x, _: f"{100 * x:.0f}%")                       # 0,25 -> 25%
COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))                 # 0.8 -> 0,8


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ sơ đồ
def box(ax, x, y, w, h, text, color="#eef4fb", edge=SERIES[0], size=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor=edge, linewidth=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, weight="bold" if bold else "normal")


def arrow(ax, p, q, text="", color=INK2, rad=0.0, size=8, offset=(0, 0.12), style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, linewidth=1.2,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1], text, ha="center", va="center",
                fontsize=size, color=INK2)


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def fig_agent_loop():
    """Vòng lặp cảm nhận – suy nghĩ – hành động của một agent và các thành phần kiến trúc."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    blank(ax, (0, 11.5), (0, 5.6))
    ax.add_patch(FancyBboxPatch((2.45, 0.3), 6.35, 4.75, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor="#fafafa", edgecolor=MUTED, linewidth=1, linestyle="--"))
    ax.text(5.6, 4.8, "AGENT", ha="center", fontsize=11, weight="bold", color=INK)
    box(ax, 1.1, 2.8, 1.8, 3.6, "MÔI TRƯỜNG\n\nbệnh nhân,\nhồ sơ, thiết bị,\nagent khác,\nngười dùng",
        color="#f1f8f4", edge=SERIES[2], size=9)
    box(ax, 3.55, 3.75, 1.9, 0.95, "Đầu vào\n(cảm biến,\nperception)", size=8.5)
    box(ax, 5.6, 3.75, 1.9, 0.95, "Trạng thái nội bộ\n(niềm tin, bộ nhớ)", size=8.5)
    box(ax, 5.6, 1.75, 1.9, 0.95, "Tri thức\n(luật, KG,\nmô hình đã học)", color="#fff6e5", edge=SERIES[3], size=8.5)
    box(ax, 7.65, 3.75, 1.9, 0.95, "Cơ chế quyết định\n(mục tiêu, tiện ích,\nchính sách π)", color="#fdeee6",
        edge=SERIES[1], size=8.5)
    box(ax, 7.65, 1.75, 1.9, 0.95, "Đầu ra\n(hành động, gọi công cụ,\nthông điệp)", size=8.5)
    box(ax, 10.3, 2.8, 2.0, 2.3, "Ví dụ Project 01:\nhồ sơ → MLP dự đoán\n→ đối chiếu KG\n→ chọn lời khuyên\n→ trả lời, cảnh báo",
        color="white", edge=MUTED, size=8)
    arrow(ax, (2.0, 3.75), (2.6, 3.75), "quan sát", offset=(-0.05, 0.38))
    arrow(ax, (4.5, 3.75), (4.65, 3.75))
    arrow(ax, (6.55, 3.75), (6.7, 3.75))
    arrow(ax, (5.6, 2.23), (5.6, 3.27), "suy luận", offset=(0.45, 0))
    arrow(ax, (6.55, 2.0), (7.0, 3.27))
    arrow(ax, (7.65, 3.27), (7.65, 2.23), "hành động", offset=(0.5, 0))
    ax.plot([7.65, 7.65], [1.27, 0.75], color=INK2, linewidth=1.2)
    arrow(ax, (7.65, 0.75), (2.0, 0.75))
    ax.text(4.8, 0.5, "tác động lên môi trường (thay đổi trạng thái thế giới)", ha="center", fontsize=8, color=INK2)
    arrow(ax, (8.6, 1.75), (9.3, 2.2), style="-")
    return save(fig, CH, "ch7_agent_loop")


def fig_architectures():
    """Ba kiến trúc tổ chức MAS trên cùng bài toán sàng lọc: tập trung, phi tập trung, phân cấp."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    kinds = [("P", SERIES[0]), ("K", SERIES[2]), ("R", SERIES[1])]

    def worker(ax, x, y, k):
        label, color = kinds[k]
        ax.add_patch(plt.Circle((x, y), 0.22, facecolor="white", edgecolor=color, linewidth=1.6))
        ax.text(x, y, label, ha="center", va="center", fontsize=8, color=INK)

    # (a) tập trung
    ax = axes[0]
    blank(ax, (0, 4), (0, 4.4))
    box(ax, 2, 3.4, 1.6, 0.6, "Coordinator", color="#eef4fb", bold=True)
    pts = [(0.5 + i * 0.6, 1.2) for i in range(6)]
    for i, (x, y) in enumerate(pts):
        arrow(ax, (2, 3.1), (x, y + 0.24), style="<|-|>")
        worker(ax, x, y, i // 2)
    ax.text(2, 0.45, "mọi thông điệp đi qua một nút", ha="center", fontsize=8.5, color=INK2)
    ax.set_title("(a) Tập trung")

    # (b) phi tập trung
    ax = axes[1]
    blank(ax, (0, 4), (0, 4.4))
    ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 2
    pts = [(2 + 1.35 * np.cos(a), 2.2 + 1.35 * np.sin(a)) for a in ang]
    for i, p in enumerate(pts):
        for q in pts[i + 1:]:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=GRID, linewidth=1, zorder=0)
    for i, (x, y) in enumerate(pts):
        worker(ax, x, y, i % 3)
    box(ax, 2, 2.2, 1.25, 0.5, "quản lý hồ sơ\n(Contract Net)", color="#fdeee6", edge=SERIES[1], size=7.5)
    ax.text(2, 0.45, "cfp → propose → accept / reject → inform", ha="center", fontsize=8.5, color=INK2)
    ax.set_title("(b) Phi tập trung")

    # (c) phân cấp
    ax = axes[2]
    blank(ax, (0, 4), (0, 4.4))
    box(ax, 2, 3.7, 1.4, 0.5, "Cấp trên", bold=True)
    for j, xl in enumerate((1.0, 3.0)):
        box(ax, xl, 2.55, 1.3, 0.5, f"Trưởng nhóm {j + 1}", color="#f1f8f4", edge=SERIES[2], size=8.5)
        arrow(ax, (2, 3.45), (xl, 2.8), style="<|-|>")
        for i in range(3):
            x = xl - 0.6 + i * 0.6
            arrow(ax, (xl, 2.3), (x, 1.44), style="<|-|>")
            worker(ax, x, 1.2, i)
    ax.text(2, 0.45, "lỗi được cô lập trong từng nhóm", ha="center", fontsize=8.5, color=INK2)
    ax.set_title("(c) Phân cấp")
    fig.text(0.5, 0.0, "P = agent dự đoán, K = agent tri thức, R = agent phản hồi", ha="center", fontsize=9, color=INK2)
    return save(fig, CH, "ch7_architectures")


def fig_cnp_sequence():
    """Biểu đồ tuần tự của bước 1 (dự đoán) cho bệnh nhân 0, vẽ trực tiếp từ vết thông điệp FIPA-ACL đã ghi."""
    trace = load("acl_trace")["messages"]
    msgs = [m for m in trace if m["conversation_id"] == "case-0-step-1"]
    actors = ["case-0"] + sorted({m["receiver"] for m in msgs if m["receiver"] != "case-0"})
    x = {a: i * 2.6 for i, a in enumerate(actors)}
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(msgs) + 1.6))
    height = len(msgs) + 1
    blank(ax, (-1.3, x[actors[-1]] + 1.3), (-0.6, height + 0.7))
    for a in actors:
        box(ax, x[a], height, 1.9, 0.6, a, color="#eef4fb" if a == "case-0" else "white", size=9, bold=a == "case-0")
        ax.plot([x[a], x[a]], [0, height - 0.3], color=MUTED, linestyle="--", linewidth=0.9, zorder=0)
    color = {"cfp": SERIES[0], "propose": SERIES[2], "accept-proposal": SERIES[5], "reject-proposal": SERIES[7],
             "inform-done": SERIES[6]}
    for k, m in enumerate(msgs):
        y = height - 1 - k
        arrow(ax, (x[m["sender"]], y), (x[m["receiver"]], y), color=color[m["performative"]])
        detail = {"propose": f" (xong dự kiến {fmt(m['content'].get('eta'))})",
                  "inform-done": f" (xong lúc {fmt(m['content'].get('finished'))})"}
        ax.text((x[m["sender"]] + x[m["receiver"]]) / 2, y + 0.18, m["performative"] + detail.get(m["performative"], ""),
                ha="center", fontsize=7.5, color=INK)
        ax.text(-1.25, y, f"t = {fmt(m['time'])}", fontsize=7, color=INK2, va="center")
    return save(fig, CH, "ch7_cnp_sequence")


# ------------------------------------------------------------------------------------------------ MDP và RL
def fig_mdp_convergence():
    d = load("mdp")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].semilogy(np.arange(1, len(d["vi_deltas"]) + 1), d["vi_deltas"], color=SERIES[0], linewidth=2)
    axes[0].set(title="(a) Value iteration", xlabel="Vòng lặp k", ylabel="‖V(k+1) − V(k)‖∞ (thang log)")
    logs = d["q_learning"]["logs"]
    ep = np.array([r["episode"] for r in logs[0]])
    for ax, key, title, ylabel in ((axes[1], "max_abs_error", "(b) Q-learning: sai số bảng Q", "max |Q − Q∗|"),
                                   (axes[2], "value_loss", "(c) Q-learning: mất mát giá trị", "max V∗(s) − V^π(s)")):
        vals = np.array([[r[key] for r in log] for log in logs])
        for i, row in enumerate(vals):
            ax.plot(ep, row, color=SERIES[1], alpha=0.25, linewidth=1, label="từng seed" if i == 0 else None)
        ax.plot(ep, vals.mean(axis=0), color=SERIES[1], linewidth=2, label=f"trung bình {len(vals)} seed")
        ax.set(title=title, xlabel="Số tập huấn luyện (episode)", ylabel=ylabel)
        ax.legend(fontsize=8)
    axes[1].set_yscale("log")
    axes[2].yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    return save(fig, CH, "ch7_mdp_convergence")


# ------------------------------------------------------------------------------------------------ ba kiến trúc MAS
def fig_mas_scale():
    d = load("mas")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    n_agents = [s["n_agents"] for s in d["scale"]]
    metrics = [("makespan", "(a) Thời gian hoàn thành", "Thời gian (đơn vị mô phỏng)", False),
               ("messages", "(b) Tổng số thông điệp", "Số thông điệp (thang log)", True),
               ("coordinator_load", "(c) Tải nút điều phối bận nhất", "Thông điệp nút đó xử lý (thang log)", True)]
    for ax, (key, title, ylabel, logy) in zip(axes, metrics):
        for arch in d["architectures"]:
            ax.plot(n_agents, [s["results"][arch][key]["mean"] for s in d["scale"]], marker="o", linewidth=2,
                    markersize=6, color=ARCH_COLOR[arch], label=arch)
        ax.set(title=title, xlabel="Số agent thực thi (bệnh nhân = 10 × số agent)", ylabel=ylabel)
        ax.set_xscale("log", base=2)
        ax.set_xticks(n_agents, [str(n) for n in n_agents])
        if logy:
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return save(fig, CH, "ch7_mas_scale")


def fig_mas_failures():
    d = load("mas")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    frac = [100 * f["crash_fraction"] for f in d["failures"]]
    for ax, key, title, ylabel, scale in ((axes[0], "completion", "(a) Tỉ lệ bệnh nhân được xử lý xong",
                                           "Tỉ lệ hoàn thành (%)", 100),
                                          (axes[1], "makespan", "(b) Thời gian hoàn thành", "Thời gian (đơn vị mô phỏng)", 1)):
        for arch in d["architectures"]:
            ax.plot(frac, [scale * f["results"][arch][key]["mean"] for f in d["failures"]], marker="o", linewidth=2,
                    markersize=6, color=ARCH_COLOR[arch], label=arch)
        ax.set(title=title, xlabel="Tỉ lệ agent thực thi bị hỏng trong lượt chạy (%)", ylabel=ylabel)
        ax.set_xticks(frac)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return save(fig, CH, "ch7_mas_failures")


# ------------------------------------------------------------------------------------------------ mô hình tin cậy
def rolling(x, w=15):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def fig_trust_accuracy():
    d = load("trust")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (scen, res) in zip(axes, d["scenarios"].items()):
        for m, label in T.METHODS.items():
            curve = rolling(np.array(res[m]["curve"]))
            ax.plot(np.arange(len(curve)) + 15, curve, color=METHOD_COLOR[m], linewidth=2 if m == "combo_full" else 1.4,
                    label=label)
        ax.axvline(d["switch_round"], color=MUTED, linestyle="--", linewidth=1)
        ax.text(d["switch_round"] + 3, 0.52, "S1 bắt đầu nói dối", fontsize=8, color=INK2)
        ax.set(title=scen, xlabel="Ca bệnh thứ", ylabel="Độ chính xác (trung bình trượt 15 ca)")
        ax.set_ylim(0.5, 1.0)
        ax.yaxis.set_major_formatter(PERCENT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8.5)
    return save(fig, CH, "ch7_trust_accuracy")


def fig_trust_values():
    d = load("trust")
    res = d["scenarios"]["3/5 người giới thiệu nói dối"]["combo_full"]
    trust, cred = np.array(res["trust_mean"]), np.array(res["credibility_mean"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for j, name in enumerate(d["advisors"]):
        if name in ("A1", "A4", "L1", "S1"):
            k = ["A1", "A4", "L1", "S1"].index(name)
            axes[0].plot(trust[:, j], color=SERIES[k], linewidth=2,
                         label=f"{name} (độ chính xác {d['accuracy'][j]:.2f}".replace(".", ",")
                         + (" → 0,10)" if name == "S1" else ")"))
    axes[0].axvline(d["switch_round"], color=MUTED, linestyle="--", linewidth=1)
    axes[0].set(title="(a) Tin cậy tổng hợp T của agent điều phối về 4 agent tư vấn", xlabel="Ca bệnh thứ",
                ylabel="T (trung bình các seed)")
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    honest = [i for i in range(cred.shape[1]) if i not in (2, 3, 4)]
    axes[1].plot(cred[:, honest].mean(axis=1), color=SERIES[2], linewidth=2, label="2 phòng khám trung thực")
    axes[1].plot(cred[:, [2, 3, 4]].mean(axis=1), color=SERIES[7], linewidth=2, label="3 phòng khám nói dối")
    axes[1].set(title="(b) Độ đáng tin của người giới thiệu", xlabel="Ca bệnh thứ", ylabel="cₗ (trung bình các seed)")
    axes[1].set_ylim(-0.03, 1.05)
    for ax in axes:
        ax.yaxis.set_major_formatter(COMMA)
    axes[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    return save(fig, CH, "ch7_trust_values")


def main():
    for fn in (fig_agent_loop, fig_architectures, fig_cnp_sequence, fig_mdp_convergence,
               fig_mas_scale, fig_mas_failures, fig_trust_accuracy, fig_trust_values):
        print(fn())


if __name__ == "__main__":
    main()
