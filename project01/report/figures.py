"""Vẽ các hình của báo cáo Project 01 vào figures/project01/: sơ đồ kiến trúc, luồng hội chẩn, luồng hỏi đáp,
kiến trúc MLP và các biểu đồ số liệu (đọc từ results/project01/*.json, không gõ tay số nào).

Chạy:  python -m project01.report.figures
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from common.paths import FIGURES, RESULTS
from tieuluan.common.plotting import GRID, INK, INK2, MUTED, SERIES

OUT = FIGURES / "project01"
RES = RESULTS / "project01"
AGENT_VI = {"predictor": "Bác sĩ dữ liệu\n(MLP)", "knowledge": "Thủ thư tri thức\n(KG + RAG)", "guardian": "Hộ lý an toàn\n(luật)",
            "critic": "Bác sĩ phản biện", "coach": "Huấn luyện viên\n(Q-learning)", "reporter": "Thư ký báo cáo", "doctor": "Bác sĩ trưởng\n(dựng kịch bản)"}


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("đã vẽ", OUT / f"{name}.png")


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def box(ax, x, y, w, h, text, color, size=8.5, bold=False, fill_alpha=0.13):
    """Hộp bo góc: viền màu, nền cùng màu nhạt, chữ màu mực (không tô chữ theo màu chuỗi)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", lw=1.4, ec=color,
                                fc=(*plt.matplotlib.colors.to_rgb(color), fill_alpha)))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, a, b, color=INK2, style="-|>", lw=1.2, text=None, ls="-", text_offset=(0, 0.12), rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2 + text_offset[0], (a[1] + b[1]) / 2 + text_offset[1], text, ha="center", va="center",
                fontsize=7, color=INK2, bbox=dict(fc="white", ec="none", pad=0.6))


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# ------------------------------------------------------------------------------------------------ kiến trúc tổng thể
def architecture() -> None:
    fig, ax = blank(16, 9.4)
    c_ui, c_srv, c_ag, c_data, c_ext = SERIES[0], SERIES[6], SERIES[2], SERIES[3], SERIES[1]
    # tầng giao diện
    box(ax, 0.3, 7.6, 15.4, 1.4, "", c_ui, fill_alpha=0.06)
    ax.text(0.55, 8.75, "Tầng giao diện (trình duyệt) – project01/static", fontsize=9, color=INK2, fontweight="bold")
    for i, t in enumerate(["Khám bệnh\n(phòng khám 3D)", "Sống 24 giờ\n(mô phỏng RL)", "Bản đồ tri thức\n(đồ thị 3D)", "Hỏi bác sĩ\n(hỏi đáp có trích dẫn)",
                           "Độ tin cậy\n(công bằng)", "Hàng đợi, PDF,\ngiọng nói"]):
        box(ax, 0.6 + i * 2.55, 7.75, 2.3, 0.85, t, c_ui, size=8)
    # máy chủ
    box(ax, 0.3, 6.35, 15.4, 0.9, "Máy chủ HTTP project01/server.py (ThreadingHTTPServer, JSON): /api/consult, /api/ask, /api/kg/search, /api/whatif, /api/trust, "
        "/api/life/*, /api/report/pdf ...", c_srv, size=8.5)
    arrow(ax, (8, 7.6), (8, 7.27), text="yêu cầu JSON / phản hồi JSON", text_offset=(1.6, 0.0), style="<|-|>")
    # coordinator hội chẩn
    box(ax, 0.3, 4.75, 9.6, 1.2, "Bác sĩ trưởng – coordinator Clinic.consult() (mas/orchestrator.py)\n"
        "mời lần lượt từng agent, gom kết quả, áp quy tắc ưu tiên an toàn, sinh danh sách sự kiện cho giao diện", c_ag, size=8.8, bold=True)
    box(ax, 10.3, 4.75, 5.4, 1.2, "Bộ hỏi đáp AskEngine.ask() (mas/ask.py)\nchặn câu nguy hiểm → truy hồi lai → sinh (Qwen)\n→ kiểm tra bám nguồn → trích dẫn",
        c_ag, size=8.5, bold=True)
    arrow(ax, (5, 6.35), (5, 5.97))
    arrow(ax, (13, 6.35), (13, 5.97))
    # các agent chuyên môn
    agents = [("Bác sĩ dữ liệu\nMLP 17→128→64→32→3\nmas/dl_agent.py", 0.3), ("Thủ thư tri thức\nKG + Graph-RAG (BM25)\nmas/kb.py, neo4j_kb.py", 1.95),
              ("Hộ lý an toàn\n10 luật R1–R10\nmas/rules.py", 3.6), ("Bác sĩ phản biện\n4 phép thử, ≤ 2 vòng\nmas/critic.py", 5.25),
              ("Huấn luyện viên\nQ-learning 24 giờ\nmas/rl.py", 6.9), ("Thư ký báo cáo\n3 hình + 7 bảng\nmas/report.py", 8.55)]
    for t, x in agents:
        box(ax, x, 2.85, 1.55, 1.35, t, c_ag, size=7)
        arrow(ax, (x + 0.78, 4.75), (x + 0.78, 4.22), style="<|-|>")
    box(ax, 10.3, 2.85, 2.6, 1.35, "Truy hồi lai\nBM25 + vector MiniLM\n+ mở rộng bằng KG (RRF)", c_ag, size=7.5)
    box(ax, 13.1, 2.85, 2.6, 1.35, "Sinh câu trả lời\nQwen2.5-1.5B (int8)\nhoặc trích nguyên văn", c_ag, size=7.5)
    arrow(ax, (11.6, 4.75), (11.6, 4.22), style="<|-|>")
    arrow(ax, (14.4, 4.75), (14.4, 4.22), style="<|-|>")
    # dữ liệu
    data = [("dl_model.npz\nBRFSS 2025\n(219.759 hồ sơ)", 0.3, 2.2), ("Neo4j (Docker)\nKG tiểu đường\nCypher", 2.7, 2.2),
            ("kg.json – bản\ndự phòng 41 khái niệm", 5.1, 2.2), ("Kho 720 đoạn\nNIDDK, CDC,\nMedlinePlus + 3 PDF", 7.5, 2.2),
            ("rl_qtable.json\nbảng Q", 9.9, 1.6), ("Vector MiniLM\n(cache .npy)", 11.7, 1.6), ("Qwen2.5-1.5B\nmodels/chapter05", 13.5, 2.2)]
    for t, x, w in data:
        box(ax, x, 0.55, w, 1.1, t, c_data, size=7.5)
    ax.text(0.3, 0.12, "Dữ liệu và mô hình đã huấn luyện (project01/artifacts, Neo4j, models/)", fontsize=8.5, color=INK2, fontweight="bold")
    for xa, xb in ((1.05, 1.4), (2.7, 3.8), (2.7, 6.15), (2.7, 8.6)):
        arrow(ax, (xa, 2.85), (xb, 1.67), color=MUTED, lw=0.9)
    arrow(ax, (7.65, 2.85), (10.6, 1.67), color=MUTED, lw=0.9)
    arrow(ax, (11.6, 2.85), (12.5, 1.67), color=MUTED, lw=0.9)
    arrow(ax, (11.0, 2.85), (8.8, 1.67), color=MUTED, lw=0.9)
    arrow(ax, (10.6, 2.85), (3.6, 1.67), color=MUTED, lw=0.9, ls="--")      # tab Hỏi bác sĩ cũng truy vấn KG trên Neo4j
    arrow(ax, (14.4, 2.85), (14.6, 1.67), color=MUTED, lw=0.9)
    save(fig, "architecture")


# ------------------------------------------------------------------------------------------------ luồng hội chẩn (sơ đồ tuần tự)
def consult_sequence() -> None:
    lanes = ["Người dùng /\ngiao diện", "Bác sĩ trưởng\n(điều phối)", "Bác sĩ dữ liệu\n(MLP)", "Thủ thư\ntri thức", "Hộ lý\nan toàn",
             "Bác sĩ\nphản biện", "Huấn luyện\nviên RL", "Thư ký\nbáo cáo"]
    fig, ax = blank(16, 10.6)
    xs = [1.0 + i * 2.0 for i in range(len(lanes))]
    for x, t in zip(xs, lanes):
        box(ax, x - 0.85, 9.6, 1.7, 0.8, t, SERIES[6] if t.startswith("Bác sĩ trưởng") else SERIES[0], size=8, bold=True)
        ax.plot([x, x], [0.3, 9.6], color=GRID, lw=1.2, zorder=0)
    steps = [
        (0, 1, "POST /api/consult {profile}"),
        (1, 2, "1. hồ sơ chuẩn hóa → vector 17 số"),
        (2, 1, "xác suất 3 lớp, risk_index, yếu tố tác động, what-if"),
        (1, 4, "2. luật R1–R10 (đường huyết, triệu chứng, BMI...)"),
        (4, 1, "cờ đỏ / cảnh báo → mức cơ sở"),
        (1, 5, "3. kiểm tra chéo MLP với luật, số đo, tài liệu"),
        (5, 3, "hỏi trích dẫn làm bằng chứng"),
        (3, 5, "đoạn tài liệu NIDDK"),
        (5, 1, "đồng ý / tranh luận ≤ 2 vòng → mức cuối"),
        (1, 3, "4. nút KG liên quan hồ sơ"),
        (3, 1, "≤ 3 đoạn trích có URL + sự kiện từ KG"),
        (1, 6, "5. bệnh nhân ảo suy từ risk_index"),
        (6, 1, "kế hoạch 24 giờ, so sánh 3 chiến lược"),
        (1, 7, "6. tổng hợp"),
        (7, 1, "3 hình + 7 bảng"),
        (1, 0, "events (kịch bản lượt nói) + summary + report"),
    ]
    y = 9.2
    for a, b, t in steps:
        y -= 0.55
        col = SERIES[1] if b == 1 and a != 0 else SERIES[0]
        arrow(ax, (xs[a], y), (xs[b], y), color=col, lw=1.3, ls="--" if b == 1 and a != 0 else "-")
        ax.text((xs[a] + xs[b]) / 2, y + 0.13, t, ha="center", va="bottom", fontsize=7.4, color=INK, bbox=dict(fc="white", ec="none", pad=0.3))
    ax.plot([], [], color=SERIES[0], label="lời mời / yêu cầu")
    ax.plot([], [], color=SERIES[1], ls="--", label="kết quả trả về coordinator")
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "consult_sequence")


# ------------------------------------------------------------------------------------------------ luồng hỏi đáp
def ask_flow() -> None:
    fig, ax = blank(16, 4.6)
    steps = [("Câu hỏi\n(tiếng Việt\nhoặc Anh)", SERIES[0]), ("Chặn cấp cứu và\ncâu hỏi chẩn đoán,\nliều thuốc cá nhân", SERIES[7]),
             ("Dịch thuật ngữ\nViệt → Anh\n(bảng TERMS)", SERIES[0]), ("Khớp nút KG\n+ mở rộng 1 bước\n(Cypher)", SERIES[2]),
             ("Truy hồi lai:\nBM25 + vector\n+ điểm cộng KG, RRF", SERIES[2]), ("Ngưỡng liên quan:\nkhông đủ → từ chối\n«nohit»", SERIES[7]),
             ("Sinh: Qwen\n(≤ 60 s) hoặc\ntrích nguyên văn", SERIES[6]), ("Kiểm tra bám nguồn:\n≥ 70% từ khóa,\nsố có trong tài liệu", SERIES[7]),
             ("Trả lời + [n]\n+ URL nguồn\n+ lời nhắc", SERIES[0])]
    w, gap = 1.55, 0.2
    for i, (t, c) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        box(ax, x, 1.6, w, 1.7, t, c, size=7.6)
        if i:
            arrow(ax, (x - gap, 2.45), (x, 2.45))
    ax.text(0.2 + 1 * (w + gap) + w / 2, 1.25, "từ chối «personal» / «emergency»", ha="center", fontsize=7.2, color=INK2)
    ax.text(0.2 + 5 * (w + gap) + w / 2, 1.25, "không đoán khi thiếu tài liệu", ha="center", fontsize=7.2, color=INK2)
    ax.text(0.2 + 7 * (w + gap) + w / 2, 1.25, "không đạt → dùng trích nguyên văn", ha="center", fontsize=7.2, color=INK2)
    handles = [Patch(fc=c, ec=c, label=lab) for c, lab in ((SERIES[7], "chốt chặn chống trả lời sai / nguy hiểm"),
                                                         (SERIES[2], "truy hồi tri thức (KG + RAG)"), (SERIES[6], "sinh câu trả lời"))]
    ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    ax.set_ylim(0.3, 3.5)
    save(fig, "ask_flow")


# ------------------------------------------------------------------------------------------------ kiến trúc MLP
def mlp_diagram() -> None:
    dm = load("dl_model")
    fig, ax = blank(14, 5.4)
    layers = [(f"Đầu vào\n{len(dm['features'])} chỉ số\n(chuẩn hóa z-score)", 8), ("Ẩn 1\n128 nơ-ron\nReLU, Dropout 0,15", 10),
              ("Ẩn 2\n64 nơ-ron\nReLU, Dropout 0,1", 8), ("Ẩn 3\n32 nơ-ron\nReLU", 6), ("Đầu ra\n3 lớp, softmax", 3)]
    xs = [1.3 + i * 2.9 for i in range(len(layers))]
    pos = []
    for x, (_, n) in zip(xs, layers):
        ys = np.linspace(1.3, 4.6, n)
        pos.append([(x, y) for y in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color=GRID, lw=0.5, zorder=0)
    for k, ((t, _), ps) in enumerate(zip(layers, pos)):
        c = SERIES[0] if k == 0 else SERIES[2] if k < 4 else SERIES[1]
        for p in ps:
            ax.add_patch(plt.Circle(p, 0.13, color=c, zorder=2))
        ax.text(xs[k], 0.55, t, ha="center", va="center", fontsize=8.3, color=INK)
    for lab, y in zip(["không tiểu đường", "tiền tiểu đường", "tiểu đường"], np.linspace(1.3, 4.6, 3)):
        ax.text(xs[-1] + 0.3, y, lab, va="center", fontsize=8.3, color=INK)
    ax.text(xs[0] - 0.3, 4.95, "huyết áp cao, mỡ máu cao, BMI, hút thuốc, đột quỵ, bệnh tim, bệnh thận, vận động, rượu bia,\n"
            "sức khỏe tự đánh giá, ngày tinh thần/thể chất kém, khó đi lại, giới, nhóm tuổi, học vấn, thu nhập",
            fontsize=7.8, color=INK2, va="bottom")
    ax.text(xs[-1], 5.05, f"tổng cộng {dm['n_params']:,} tham số".replace(",", "."), ha="center", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 5.9)
    ax.set_aspect("equal")
    save(fig, "mlp")


# ------------------------------------------------------------------------------------------------ biểu đồ số liệu
def learning_curve() -> None:
    h = load("dl_model")["history"]
    ep = [r["epoch"] for r in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
    a1.plot(ep, [r["train_loss"] for r in h], color=SERIES[0], lw=2, marker="o", ms=4)
    a1.set(xlabel="Epoch", ylabel="Hàm mất mát (train)", title="Mất mát huấn luyện")
    a2.plot(ep, [r["val_auc_ovr"] for r in h], color=SERIES[0], lw=2, marker="o", ms=4, label="AUC (validation)")
    a2.plot(ep, [r["val_macro_f1"] for r in h], color=SERIES[1], lw=2, marker="s", ms=4, label="macro-F1 (validation)")
    best = load("dl_model")["best_epoch"]
    a2.axvline(best, color=MUTED, ls="--", lw=1)
    a2.text(best + 0.2, 0.62, f"epoch được giữ: {best}", fontsize=8, color=INK2)
    a2.set(xlabel="Epoch", ylabel="Điểm", title="Chất lượng trên tập validation", ylim=(0.4, 0.8))
    a2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "dl_learning")


def confusion() -> None:
    dm = load("dl_model")
    cm = np.array(dm["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    labels = ["Không\ntiểu đường", "Tiền\ntiểu đường", "Tiểu đường"]
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j]):,}".replace(",", ".") + f"\n({norm[i, j] * 100:.1f}%)".replace(".", ","), ha="center", va="center",
                    fontsize=8.5, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set(xlabel="Mô hình dự đoán", ylabel="Nhãn thật (tự khai trong khảo sát)")
    save(fig, "dl_confusion")


def importance() -> None:
    imp = load("dl_model")["importance"]
    from project01.mas.dl_agent import VI_FEATURE
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.barh([VI_FEATURE[k] for k, _ in items], [v for _, v in items], color=SERIES[0], height=0.62)
    ax.set(xlabel="AUC giảm khi xáo trộn cột (càng lớn càng quan trọng)")
    ax.grid(axis="y", visible=False)
    save(fig, "dl_importance")


HALO = [withStroke(linewidth=3, foreground="white")]   # viền trắng để đường lưới không cắt qua con số


def _vi(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def compare_risk() -> None:
    """Hình 2.5: vẽ lại Bảng 2.3 thành cột, mỗi nhóm cột là một thước đo, mỗi màu là một mô hình."""
    d = load("model_comparison")["risk"]
    models = [("always_none", "Luôn đoán «không tiểu đường»", MUTED), ("logistic", "Hồi quy logistic", SERIES[1]),
              ("mlp_argmax", "MLP, argmax thuần", SERIES[2]), ("mlp", "MLP + hệ số ngưỡng (đang dùng)", SERIES[0])]
    metrics = [("Accuracy", lambda m: m["accuracy"], False), ("Macro-F1", lambda m: m["macro_f1"], False), ("AUC", lambda m: m["auc"], False),
               ("Recall\ntiền tiểu đường", lambda m: m["recall_per_class"][1], True), ("Recall\ntiểu đường", lambda m: m["recall_per_class"][2], True)]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    w = 0.2
    for i, (key, name, color) in enumerate(models):
        xs = np.arange(len(metrics)) + (i - 1.5) * w
        values = [get(d[key]) for _, get, _ in metrics]
        ax.bar(xs, values, width=w - 0.025, color=color, label=name)
        for x, v, (_, _, percent) in zip(xs, values, metrics):
            ax.text(x, v + 0.012, _vi(100 * v, 1) + "%" if percent else _vi(v), ha="center", va="bottom", fontsize=7.4, color=INK,
                    path_effects=HALO)
    ax.set_xticks(range(len(metrics)), [m[0] for m in metrics])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_yticks(np.arange(0, 1.01, 0.2), [_vi(t, 1) for t in np.arange(0, 1.01, 0.2)])
    ax.set(ylim=(0, 0.95), ylabel="Điểm (càng cao càng tốt)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8.3, handlelength=1.1, columnspacing=1.4)
    save(fig, "compare_risk")


def compare_tasks() -> None:
    """Hình 2.6: ba mô hình học sâu của project, mỗi mô hình so với mốc của chính bài toán đó (ba thang đo riêng)."""
    d = load("model_comparison")
    r, g, e = d["risk"], d["glucose_rmse"], d["retina"]
    panels = [
        ("MLP: đoán nguy cơ", "AUC (cao hơn là tốt hơn)", 3, 1.0,
         [("Luôn đoán\n«không»", r["always_none"]["auc"], None), ("Hồi quy\nlogistic", r["logistic"]["auc"], None), ("MLP", r["mlp"]["auc"], None)]),
        ("LSTM: đường huyết sau 30 phút", "RMSE, mg/dL (thấp hơn là tốt hơn)", 1, 20,
         [("Giữ nguyên\nsố đo cuối", g["keep_last"], None), ("Hồi quy\nRidge", g["ridge"], None), ("LSTM\n6 lớp", g["lstm"], None)]),
        ("ResNet-18: ảnh đáy mắt", "AUC (cao hơn là tốt hơn)", 3, 1.0,
         [("CNN nhỏ,\nhọc từ đầu", e["cnn"]["auc"]["mean"], e["cnn"]["auc"]["std"]),
          ("ResNet-18,\nhọc từ đầu", e["resnet_scratch"]["auc"]["mean"], None),
          ("ResNet-18,\nhọc chuyển giao", e["resnet_transfer"]["auc"]["mean"], e["resnet_transfer"]["auc"]["std"])])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (title, unit, digits, top, bars) in zip(axes, panels):
        for i, (_, v, std) in enumerate(bars):
            ax.bar(i, v, width=0.6, color=SERIES[0] if i == len(bars) - 1 else "#b9c0ca", yerr=std,
                   error_kw=dict(ecolor=INK2, elinewidth=1.2, capsize=4))
            ax.text(i, v + (std or 0) + top * 0.015, _vi(v, digits), ha="center", va="bottom", fontsize=9.5, color=INK,
                    fontweight="bold" if i == len(bars) - 1 else "normal", path_effects=HALO)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8.3)
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ticks = np.linspace(0, top, 5 if top > 1 else 6)
        ax.set_yticks(ticks, [_vi(t, 0 if top > 1 else 1) for t in ticks])
        ax.set(ylim=(0, top), ylabel=unit)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2)
    save(fig, "compare_tasks")


def compare_size() -> None:
    """Hình 2.7: số lớp (cột) và số tham số (chấm, thang log) của sáu mô hình học sâu."""
    m = load("model_comparison")["models"]
    rows = [("mlp", "MLP"), ("lstm", "LSTM"), ("resnet", "ResNet-18"), ("minilm", "MiniLM"), ("envit5", "envit5"), ("qwen", "Qwen2.5-1.5B")]
    y = np.arange(len(rows))
    colors = [SERIES[0]] * 3 + [SERIES[1]] * 3
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    layers, params = [m[k]["layers"] for k, _ in rows], [m[k]["n_params"] for k, _ in rows]
    a.barh(y, layers, height=0.6, color=colors)
    b.hlines(y, 1e3, params, color=GRID, lw=2)
    b.scatter(params, y, s=75, color=colors, zorder=3)
    for i, (n, p) in enumerate(zip(layers, params)):
        a.text(n + 0.4, i, str(n), va="center", fontsize=9.5, color=INK)
        text = f"{p:,}".replace(",", ".") if p < 1e6 else _vi(p / 1e6, 1) + " triệu" if p < 1e9 else _vi(p / 1e9, 2) + " tỷ"
        b.text(p * 1.7, i, text, va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, [n for _, n in rows])
    a.tick_params(axis="y", length=0, labelcolor=INK)
    a.invert_yaxis()
    a.set(xlim=(0, 31), xlabel="Số lớp có tham số (Transformer: số khối)", title="Số lớp")
    b.set(xscale="log", xlim=(1e3, 1e11), xlabel="Số tham số (thang log: mỗi vạch gấp 10 lần)", title="Số tham số")
    b.set_xticks([10 ** k for k in range(3, 12)])
    b.tick_params(axis="y", length=0)
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    a.legend(handles=[Patch(fc=SERIES[0], label="tự huấn luyện"), Patch(fc=SERIES[1], label="có sẵn")], loc="upper right", fontsize=8.5)
    fig.tight_layout(w_pad=2)
    save(fig, "compare_size")


def compare_depth() -> None:
    """Hình 2.8: đổi số lớp thì kết quả thay đổi thế nào. Trục tung phóng to nên dùng chấm, không dùng cột."""
    d, c = load("depth"), load("model_comparison")
    e, m = c["retina"], c["models"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, rows, used, digits in ((axes[0], d["mlp"], m["mlp"]["layers"], 3), (axes[1], d["lstm"], m["lstm"]["layers"], 2)):
        x, y, s = ([r[k] for r in rows] for k in ("layers", "mean", "std"))
        ax.errorbar(x, y, yerr=s, color=MUTED, lw=1.5, marker="o", ms=6, mfc=MUTED, mec="white", ecolor=MUTED, capsize=3, zorder=2)
        i = x.index(used)
        ax.errorbar([x[i]], [y[i]], yerr=[s[i]], color=SERIES[0], marker="o", ms=9, capsize=3, zorder=3, label="số lớp đang dùng")
        top = max(a + b for a, b in zip(y, s)) - min(a - b for a, b in zip(y, s))
        for a, b, w in zip(x, y, s):
            ax.text(a, b + w + 0.05 * top, _vi(b, digits), ha="center", va="bottom", fontsize=8.5, color=INK, path_effects=HALO)
        ax.set_ylim(min(a - b for a, b in zip(y, s)) - 0.15 * top, max(a + b for a, b in zip(y, s)) + 0.45 * top)
        ax.set_xticks(x)
        ax.margins(x=0.13)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(lambda t, _, k=digits: _vi(t, k))
        ax.legend(loc="upper right", fontsize=8.3)
    axes[0].set(title="MLP: đoán nguy cơ", ylabel="AUC (cao hơn là tốt hơn)", xlabel="Số lớp")
    axes[1].set(title="LSTM: đường huyết", ylabel="RMSE, mg/dL (thấp hơn là tốt hơn)", xlabel="Số lớp")
    ax = axes[2]
    for i, (key, layers) in enumerate((("cnn", m["cnn"]["layers"]), ("resnet_scratch", m["resnet"]["layers"]), ("resnet_transfer", m["resnet"]["layers"]))):
        v, w, col = e[key]["auc"]["mean"], e[key]["auc"]["std"] or 0, SERIES[0] if i == 2 else MUTED
        ax.errorbar([i], [v], yerr=[w] if w else None, color=col, marker="o", ms=9 if i == 2 else 7, capsize=3)
        ax.text(i, v + w + 0.003, _vi(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.text(i, 0.7065, f"{layers} lớp", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(3), ["CNN nhỏ,\nhọc từ đầu", "ResNet-18,\nhọc từ đầu", "ResNet-18,\nchuyển giao"], fontsize=8.3)
    ax.grid(axis="x", visible=False)
    ax.set(xlim=(-0.5, 2.5), ylim=(0.705, 0.80), title="Mạng xem ảnh đáy mắt", ylabel="AUC (cao hơn là tốt hơn)")
    ax.yaxis.set_major_formatter(lambda t, _: _vi(t, 2))
    fig.tight_layout(w_pad=2)
    save(fig, "compare_depth")


def latency() -> None:
    lat = load("coordination")["latency_ms"]
    order = ["predictor", "guardian", "critic", "knowledge", "coach", "doctor", "reporter"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(order))
    ax.barh(y + 0.2, [lat[a]["p50"] for a in order], height=0.36, color=SERIES[0], label="trung vị (p50)")
    ax.barh(y - 0.2, [lat[a]["p95"] for a in order], height=0.36, color=SERIES[1], label="phân vị 95 (p95)")
    ax.set_yticks(y, [AGENT_VI[a].replace("\n", " ") for a in order])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set(xlabel="Thời gian xử lý (ms, thang log)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "latency_agents")


def main() -> None:
    architecture()
    consult_sequence()
    ask_flow()
    mlp_diagram()
    learning_curve()
    confusion()
    importance()
    compare_risk()
    compare_tasks()
    compare_size()
    if (RES / "depth.json").exists():
        compare_depth()
    if (RES / "coordination.json").exists():
        latency()


if __name__ == "__main__":
    main()
