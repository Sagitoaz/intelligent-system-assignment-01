"""Vẽ mọi hình của Chương 3 vào figures/tieuluan/ch3_cnn/.

Chạy:  python -m tieuluan.ch3_cnn.figures
Hình minh họa khái niệm (phép tích chập, sơ đồ kiến trúc, quy trình) vẽ từ mã; hình kết quả đọc từ results/ và models/.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, Rectangle

from common.paths import MODELS, RESULTS
from tieuluan.common.plotting import GRID, INK, INK2, MUTED, SERIES, save

CH = "ch3_cnn"
OUT = RESULTS / "tieuluan" / CH
MODEL_DIR = MODELS / "tieuluan" / CH


def load(name: str):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------- Ví dụ tích chập bằng số
EX_INPUT = np.array([[1, 2, 0, 1, 3],
                     [0, 1, 3, 2, 1],
                     [2, 0, 1, 0, 2],
                     [1, 3, 2, 1, 0],
                     [0, 1, 0, 2, 1]])
EX_KERNEL = np.array([[1, 0, -1],
                      [1, 0, -1],
                      [1, 0, -1]])                        # bộ lọc phát hiện cạnh dọc (sáng bên trái, tối bên phải)


def conv2d_numbers(x: np.ndarray, k: np.ndarray, stride: int = 1, pad: int = 0) -> np.ndarray:
    """Tích chập (đúng hơn là tương quan chéo, như mọi thư viện học sâu) bằng hai vòng lặp, để kiểm tra ví dụ tay."""
    x = np.pad(x, pad)
    n = (x.shape[0] - k.shape[0]) // stride + 1
    return np.array([[(x[i * stride:i * stride + 3, j * stride:j * stride + 3] * k).sum() for j in range(n)] for i in range(n)])


def _grid(ax, m, title, highlight=None, cmap_color="#dbe9fb", fmt="{:d}", pad=0):
    """Vẽ một ma trận số dạng lưới ô vuông; `highlight` = (hàng, cột, cỡ) tô viền cam."""
    n = m.shape[0]
    for i in range(n):
        for j in range(n):
            is_pad = pad and (i < pad or j < pad or i >= n - pad or j >= n - pad)
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, facecolor="#f1f1f1" if is_pad else cmap_color,
                                   edgecolor="white", linewidth=2))
            ax.text(j + 0.5, n - 0.5 - i, fmt.format(int(m[i, j])), ha="center", va="center", fontsize=11,
                    color=MUTED if is_pad else INK)
    if highlight:
        r, c, s = highlight
        ax.add_patch(Rectangle((c, n - r - s), s, s, fill=False, edgecolor=SERIES[1], linewidth=2.5))
    ax.set_xlim(-0.1, n + 0.1)
    ax.set_ylim(-0.1, n + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def fig_conv_example():
    out1 = conv2d_numbers(EX_INPUT, EX_KERNEL)
    out2 = conv2d_numbers(EX_INPUT, EX_KERNEL, stride=2, pad=1)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), gridspec_kw={"width_ratios": [5, 3, 3, 7, 3]})
    _grid(axes[0], EX_INPUT, "Ảnh vào 5×5", highlight=(0, 0, 3))
    _grid(axes[1], EX_KERNEL, "Bộ lọc 3×3 (cạnh dọc)", cmap_color="#fde3d3")
    _grid(axes[2], out1, "Đầu ra: s = 1, p = 0 → 3×3", highlight=(0, 0, 1), cmap_color="#d5f3ea")
    _grid(axes[3], np.pad(EX_INPUT, 1), "Đệm p = 1 (ô xám = 0) → 7×7", highlight=(0, 0, 3), pad=1)
    _grid(axes[4], out2, "Đầu ra: s = 2, p = 1 → 3×3", highlight=(0, 0, 1), cmap_color="#d5f3ea")
    fig.tight_layout()
    return save(fig, CH, "ch3_conv_example")


# --------------------------------------------------------------------------------------- Sơ đồ kiến trúc
def _box(ax, x, y, w, h, text, color, fs=8.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=MUTED, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=INK2, linewidth=1))


def fig_architecture():
    """CNN nhỏ của Fashion-MNIST: khối chồng lên nhau thể hiện số kênh, kèm kích thước tensor."""
    fig, ax = plt.subplots(figsize=(15, 4.4))
    stages = [("Ảnh vào\n1×28×28", 1, 28, "#eeeeee"),
              ("Conv 3×3, 8 bộ lọc\n+ ReLU → 8×28×28", 8, 28, "#dbe9fb"),
              ("MaxPool 2×2\n→ 8×14×14", 8, 14, "#d5f3ea"),
              ("Conv 3×3, 16 bộ lọc\n+ ReLU → 16×14×14", 16, 14, "#dbe9fb"),
              ("MaxPool 2×2\n→ 16×7×7", 16, 7, "#d5f3ea")]
    x = 0.0
    for label, depth, size, color in stages:
        h = 0.9 + size / 28 * 2.2
        n_sheets = min(depth, 8)
        for s in range(n_sheets):
            ax.add_patch(Rectangle((x + s * 0.09, 0.6 + s * 0.07), h * 0.55, h, facecolor=color, edgecolor=MUTED, linewidth=0.6))
        ax.text(x + h * 0.3 + n_sheets * 0.045, 0.25, label, ha="center", va="top", fontsize=8.5, color=INK)
        nx = x + h * 0.55 + n_sheets * 0.09 + 0.75
        _arrow(ax, x + h * 0.55 + n_sheets * 0.09 + 0.05, 1.9, nx - 0.1, 1.9)
        x = nx
    _box(ax, x, 1.0, 1.4, 1.8, "Làm phẳng\n784", "#fdf0c8")
    _arrow(ax, x + 1.45, 1.9, x + 2.05, 1.9)
    _box(ax, x + 2.1, 1.0, 1.9, 1.8, "Kết nối đầy đủ\n784 → 10\n(+ softmax)", "#fde3d3")
    _arrow(ax, x + 4.05, 1.9, x + 4.6, 1.9)
    _box(ax, x + 4.65, 1.25, 1.5, 1.3, "Xác suất\n10 lớp", "#eeeeee")
    ax.annotate("", xy=(0, 4.5), xytext=(x - 0.2, 4.5), arrowprops=dict(arrowstyle="<->", color=SERIES[0]))
    ax.text((x - 0.2) / 2, 4.65, "Trích xuất đặc trưng (tích chập + gộp)", ha="center", color=SERIES[0], fontsize=9.5)
    ax.annotate("", xy=(x, 4.5), xytext=(x + 6.15, 4.5), arrowprops=dict(arrowstyle="<->", color=SERIES[1]))
    ax.text(x + 3.07, 4.65, "Phân loại", ha="center", color=SERIES[1], fontsize=9.5)
    ax.set_xlim(-0.3, x + 6.4)
    ax.set_ylim(-0.6, 5.0)
    ax.axis("off")
    return save(fig, CH, "ch3_architecture")


def fig_pipeline():
    """Quy trình phát triển ứng dụng phân loại ảnh (Câu 14)."""
    steps = [("1. Thu thập &\ngán nhãn", "MedMNIST v2\nRetinaMNIST"), ("2. Tiền xử lý", "64×64, RGB\nchuẩn hóa"),
             ("3. Chia dữ liệu", "train / val / test\ncố định"), ("4. Tăng cường", "cắt, lật\nngẫu nhiên"),
             ("5. Huấn luyện", "AdamW, OneCycle\nhọc chuyển giao"), ("6. Kiểm định", "AUC trên val\ndừng sớm"),
             ("7. Đánh giá", "ACC, AUC,\nma trận nhầm lẫn"), ("8. Xuất mô hình", "ONNX +\ncấu hình JSON"),
             ("9. Suy luận &\ntriển khai", "ONNX Runtime\nAPI / thiết bị")]
    fig, ax = plt.subplots(figsize=(15, 2.6))
    w, gap = 1.45, 0.25
    for i, (title, sub) in enumerate(steps):
        x = i * (w + gap)
        color = "#dbe9fb" if i < 4 else "#d5f3ea" if i < 7 else "#fde3d3"
        ax.add_patch(Rectangle((x, 0.9), w, 1.0, facecolor=color, edgecolor=MUTED, linewidth=0.8))
        ax.text(x + w / 2, 1.4, title, ha="center", va="center", fontsize=8.2, color=INK, weight="bold")
        ax.text(x + w / 2, 0.75, sub, ha="center", va="top", fontsize=7.8, color=INK2)
        if i < len(steps) - 1:
            _arrow(ax, x + w + 0.02, 1.4, x + w + gap - 0.02, 1.4)
    for x0, x1, label, c in ((0, 4, "Dữ liệu", SERIES[0]), (4, 7, "Mô hình", SERIES[2]), (7, 9, "Sản phẩm", SERIES[1])):
        a, b = x0 * (w + gap), x1 * (w + gap) - gap
        ax.plot([a, b], [2.1, 2.1], color=c, linewidth=2)
        ax.text((a + b) / 2, 2.2, label, ha="center", va="bottom", fontsize=9.5, color=c)
    ax.set_xlim(-0.1, len(steps) * (w + gap))
    ax.set_ylim(-0.1, 2.6)
    ax.axis("off")
    return save(fig, CH, "ch3_pipeline")


# ------------------------------------------------------------------------------------------- Fashion-MNIST
def fig_fashion_samples_and_maps():
    """Hàng trên: mẫu 10 lớp. Dưới: 8 bộ lọc lớp tích chập 1 và 8 feature map của chúng trên một ảnh."""
    from tieuluan.ch3_cnn.data import load_fashion_mnist
    from tieuluan.ch3_cnn.models import SmallCNN
    from tieuluan.ch3_cnn.train import Normalizer

    d = load_fashion_mnist()
    x, y = d["test"]
    res = load("fashion")["cnn_vs_mlp"]
    model = SmallCNN()
    model.load_state_dict(torch.load(MODEL_DIR / "fashion_small_cnn_full.pt"))
    model.eval()
    norm = Normalizer(res["normalizer"]["mean"], res["normalizer"]["std"])
    fig, axes = plt.subplots(4, 10, figsize=(14, 6.4), gridspec_kw={"height_ratios": [1, 1, 1, 1]})
    for c in range(10):
        ax = axes[0, c]
        ax.imshow(x[np.flatnonzero(y == c)[0], 0], cmap="gray_r")
        ax.set_title(d["classes"][c], fontsize=8.5)
    img = x[np.flatnonzero(y == 9)[0]:np.flatnonzero(y == 9)[0] + 1]           # một chiếc bốt
    with torch.no_grad():
        a1 = torch.relu(model.features[0](norm(img)))[0].numpy()
        a2 = model.features[:5](norm(img))[0].numpy()
    w = model.features[0].weight.detach().numpy()[:, 0]
    axes[1, 0].imshow(img[0, 0], cmap="gray_r")
    axes[1, 0].set_title("Ảnh vào", fontsize=8.5)
    for f in range(8):
        axes[1, f + 1].imshow(w[f], cmap="RdBu_r", vmin=-np.abs(w).max(), vmax=np.abs(w).max())
        axes[1, f + 1].set_title(f"Bộ lọc {f + 1}", fontsize=8.5)
        axes[2, f + 1].imshow(a1[f], cmap="viridis")
        axes[2, f + 1].set_title(f"Feature map {f + 1}", fontsize=8.5)
    for f in range(9):
        axes[3, f].imshow(a2[f], cmap="viridis")
        axes[3, f].set_title(f"Lớp 2 – kênh {f + 1}", fontsize=8.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    for ax in (axes[1, 9], axes[2, 0], axes[2, 9], axes[3, 9]):
        ax.axis("off")
    fig.text(0.005, 0.86, "Mẫu", rotation=90, va="center", fontsize=9, color=INK2)
    fig.text(0.005, 0.62, "Lớp conv 1", rotation=90, va="center", fontsize=9, color=INK2)
    fig.text(0.005, 0.39, "Đầu ra lớp 1", rotation=90, va="center", fontsize=9, color=INK2)
    fig.text(0.005, 0.14, "Đầu ra lớp 2", rotation=90, va="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    return save(fig, CH, "ch3_fashion_maps")


def fig_three_impl():
    r = load("fashion")["three_impl"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    epochs = np.arange(1, r["epochs"] + 1)
    for i, (key, name) in enumerate((("numpy", "NumPy (tự viết)"), ("keras", "Keras"), ("pytorch", "PyTorch"))):
        style = dict(color=SERIES[i], linewidth=2, marker="o", markersize=5 + 2 * (2 - i), label=name, alpha=0.9)
        axes[0].plot(epochs, r[key]["train_loss"], **style)
        axes[1].plot(epochs, np.array(r[key]["val_acc"]) * 100, **style)
    axes[0].set(xlabel="Epoch", ylabel="Mất mát huấn luyện (entropy chéo)", title="Mất mát huấn luyện")
    axes[1].set(xlabel="Epoch", ylabel="Độ chính xác trên tập kiểm định (%)", title="Độ chính xác kiểm định")
    for ax in axes:
        ax.set_xticks(epochs)
        ax.legend()
    fig.tight_layout()
    return save(fig, CH, "ch3_three_impl")


def fig_shift():
    r = load("fashion")["cnn_vs_mlp"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (name, v) in enumerate((k, v) for k, v in r.items() if k != "normalizer"):
        s = sorted(v["shift_acc"], key=int)
        ax.plot([int(k) for k in s], [100 * v["shift_acc"][k] for k in s], marker="o", color=SERIES[i], linewidth=2,
                label=f"{name} ({v['n_params']:,} tham số)".replace(",", "."))
    ax.set(xlabel="Dịch ảnh (số điểm ảnh, trung bình 4 hướng)", ylabel="Độ chính xác trên tập kiểm tra (%)",
           xticks=range(5))
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return save(fig, CH, "ch3_shift")


# ---------------------------------------------------------------------------------------------- CIFAR-10
def fig_cifar_curves():
    r = dict(sorted(load("cifar")["runs"].items()))                    # theo thứ tự A, B, C, D
    fig, axes = plt.subplots(1, len(r), figsize=(15, 3.6), sharey=True)
    for ax, (name, v) in zip(np.atleast_1d(axes), r.items()):
        h = v["history"]
        ep = np.arange(1, len(h["train_acc"]) + 1)
        ax.plot(ep, 100 * np.array(h["train_acc"]), color=SERIES[0], linewidth=2, label="huấn luyện")
        ax.plot(ep, 100 * np.array(h["val_acc"]), color=SERIES[1], linewidth=2, label="kiểm định")
        ax.set_title(name.split(" (")[0].replace(" + tăng cường dữ liệu", "\n+ tăng cường"), fontsize=9.5)
        ax.set_xlabel("Epoch")
    np.atleast_1d(axes)[0].set_ylabel("Độ chính xác (%)")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    return save(fig, CH, "ch3_cifar_curves")


def _confusion(ax, cm, labels, title, rotate=45):
    cm = np.array(cm, dtype=float)
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if pct[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=rotate, ha="right" if rotate else "center", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Lớp dự đoán")
    ax.set_ylabel("Lớp thật")
    ax.set_title(title)
    ax.grid(False)


def best_cifar_run() -> tuple[str, dict]:
    r = load("cifar")["runs"]
    name = max(r, key=lambda k: r[k]["test"]["acc"])
    return name, r[name]


def fig_cifar_confusion():
    from tieuluan.ch3_cnn.data import CIFAR_CLASSES
    name, run = best_cifar_run()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    _confusion(ax, run["test"]["confusion"], CIFAR_CLASSES, "")
    fig.tight_layout()
    return save(fig, CH, "ch3_cifar_confusion")


def _cifar_vgg():
    """Mô hình C (VGG + tăng cường) đã huấn luyện, dữ liệu kiểm tra và bộ chuẩn hóa."""
    from tieuluan.ch3_cnn.data import load_cifar10
    from tieuluan.ch3_cnn.models import VGGStyle
    from tieuluan.ch3_cnn.train import Normalizer

    model = VGGStyle(width=16)
    model.load_state_dict(torch.load(MODEL_DIR / "cifar_C_vgg16.pt"))
    model.eval()
    norm = Normalizer(**load("cifar")["normalizer"])
    return model, load_cifar10()["test"], norm


def fig_cifar_hierarchy():
    """Câu 13: bộ lọc lớp đầu, feature map ở ba độ sâu và mảnh ảnh kích hoạt mạnh nhất."""
    from tieuluan.ch3_cnn.interpret import feature_maps, top_patches
    model, (x, y), norm = _cifar_vgg()
    # (a) bộ lọc lớp đầu + feature map ba khối trên một ảnh
    w = model.block1[0][0].weight.detach().numpy()                  # (16, 3, 3, 3)
    fig, axes = plt.subplots(4, 9, figsize=(14.5, 6.6))
    img_idx = int(np.flatnonzero(y == 7)[3])                        # một con ngựa
    t = norm(x[img_idx:img_idx + 1])
    maps = feature_maps(model, t, ["block1", "block2", "block3"])
    axes[0, 0].imshow(x[img_idx].transpose(1, 2, 0))
    axes[0, 0].set_title("Ảnh vào 32×32", fontsize=8.5)
    for f in range(8):
        k = w[f].transpose(1, 2, 0)
        axes[0, f + 1].imshow((k - k.min()) / (k.max() - k.min() + 1e-8))
        axes[0, f + 1].set_title(f"Bộ lọc {f + 1} (3×3×3)", fontsize=8)
    for row, (blk, label) in enumerate((("block1", "Khối 1: 16×16"), ("block2", "Khối 2: 8×8"), ("block3", "Khối 3: 8×8")), 1):
        a = maps[blk][0]
        order = np.argsort(-a.reshape(len(a), -1).mean(1))[:9]       # 9 kênh hoạt động mạnh nhất
        for c, ch in enumerate(order):
            axes[row, c].imshow(a[ch], cmap="viridis")
            axes[row, c].set_title(f"{label}, kênh {ch}", fontsize=6.8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    p1 = save(fig, CH, "ch3_cifar_featuremaps")

    # (b) mảnh ảnh kích hoạt mạnh nhất: 4 kênh mỗi khối, 6 mảnh mỗi kênh
    xt = norm(x)
    fig, axes = plt.subplots(3, 1, figsize=(13, 3.6))
    for ax, blk in zip(axes, ("block1", "block2", "block3")):
        acts = feature_maps(model, xt[:2000], [blk])[blk]
        channels = np.argsort(-acts.max(axis=(0, 2, 3)))[:4].tolist()
        tp = top_patches(model, x, xt, blk, channels, k=6)
        tiles = []
        for c in channels:
            row = [np.pad(p, ((1, 1), (1, 1), (0, 0)), constant_values=255) for p in tp[c]["patches"]]
            tiles.append(np.concatenate(row, 1))
            tiles.append(np.full((tiles[-1].shape[0], max(3, tp["rf"] // 3), 3), 255, np.uint8))
        ax.imshow(np.concatenate(tiles[:-1], 1), interpolation="nearest")
        ax.set_title(f"{ {'block1': 'Khối 1', 'block2': 'Khối 2', 'block3': 'Khối 3'}[blk] } – vùng tiếp nhận "
                     f"{tp['rf']}×{tp['rf']} điểm ảnh; 4 kênh, mỗi kênh 6 mảnh ảnh kích hoạt mạnh nhất", fontsize=9.5)
        ax.axis("off")
    fig.tight_layout()
    p2 = save(fig, CH, "ch3_cifar_top_patches")
    return p1, p2


def fig_gradcam():
    from tieuluan.ch3_cnn.data import CIFAR_CLASSES
    from tieuluan.ch3_cnn.interpret import grad_cam
    model, (x, y), norm = _cifar_vgg()
    picks = [int(np.flatnonzero(y == c)[1]) for c in (0, 1, 2, 3, 4, 5, 7, 8)]
    fig, axes = plt.subplots(2, 8, figsize=(14, 4.2))
    for j, i in enumerate(picks):
        cam, target, proba = grad_cam(model, model.block3, norm(x[i:i + 1]).requires_grad_(False))
        img = x[i].transpose(1, 2, 0)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f"Thật: {CIFAR_CLASSES[y[i]]}", fontsize=8.5)
        axes[1, j].imshow(img)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, j].set_title(f"Đoán: {CIFAR_CLASSES[target]} ({100 * proba[target]:.0f}%)", fontsize=8.5)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    return save(fig, CH, "ch3_gradcam")


# ---------------------------------------------------------------------------------------------- MedMNIST
def fig_medmnist_samples():
    from tieuluan.ch3_cnn.data import load_medmnist
    fig, axes = plt.subplots(2, 7, figsize=(14, 4.6))
    r = load_medmnist("retinamnist", 64)
    for c in range(5):
        axes[0, c].imshow(r["train"][0][np.flatnonzero(r["train"][1] == c)[0]].transpose(1, 2, 0))
        axes[0, c].set_title("Võng mạc, mức " + r["classes"][c].replace(" – ", "\n"), fontsize=8.5)
    dm = load_medmnist("dermamnist", 64)
    for c in range(7):
        axes[1, c].imshow(dm["train"][0][np.flatnonzero(dm["train"][1] == c)[0]].transpose(1, 2, 0))
        axes[1, c].set_title(dm["classes"][c].replace(" tế bào", "\ntế bào").replace(" lành", "\nlành"), fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    return save(fig, CH, "ch3_medmnist_samples")


def fig_retina_confusion():
    """Ma trận nhầm lẫn của mô hình triển khai (mục 3.9) trên tập kiểm tra RetinaMNIST."""
    from tieuluan.ch3_cnn.data import RETINA_CLASSES
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    _confusion(ax, load("pipeline")["torch_test"]["confusion"], [c.split(" – ")[0] for c in RETINA_CLASSES], "", rotate=0)
    ax.set_xlabel("Mức dự đoán")
    ax.set_ylabel("Mức thật (bác sĩ chấm)")
    fig.tight_layout()
    return save(fig, CH, "ch3_retina_confusion")


def fig_retina_gradcam():
    """Grad-CAM trên ảnh đáy mắt: mô hình triển khai (ResNet-18) nhìn vào đâu khi chấm mức bệnh."""
    from tieuluan.ch3_cnn.data import load_medmnist
    from tieuluan.ch3_cnn.experiments import med_model
    from tieuluan.ch3_cnn.interpret import grad_cam
    from tieuluan.ch3_cnn.train import Normalizer
    cfg = json.loads((MODEL_DIR / "large" / "retina_config.json").read_text(encoding="utf-8"))
    d = load_medmnist("retinamnist", cfg["size"])
    model = med_model(cfg["model"], 5)
    model.load_state_dict(torch.load(MODEL_DIR / "large" / "retina_classifier.pt"))
    norm = Normalizer(cfg["mean"], cfg["std"])
    x, y = d["test"]
    picks = [int(np.flatnonzero(y == c)[0]) for c in range(5)]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    for j, i in enumerate(picks):
        cam, target, proba = grad_cam(model, model.layer3, norm(x[i:i + 1]))
        img = x[i].transpose(1, 2, 0)
        axes[0, j].imshow(img)
        axes[0, j].set_title(f"Mức thật: {y[i]}", fontsize=9)
        axes[1, j].imshow(img)
        axes[1, j].imshow(cam, cmap="jet", alpha=0.4)
        axes[1, j].set_title(f"Dự đoán: {target} ({100 * proba[target]:.0f}%)", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    return save(fig, CH, "ch3_retina_gradcam")


def main():
    for f in (fig_conv_example, fig_architecture, fig_pipeline):
        print(f())
    if (OUT / "fashion.json").exists():
        for f in (fig_fashion_samples_and_maps, fig_three_impl, fig_shift):
            print(f())
    if (OUT / "cifar.json").exists():
        for f in (fig_cifar_curves, fig_cifar_confusion, fig_cifar_hierarchy, fig_gradcam):
            print(f())
    if (OUT / "medmnist.json").exists():
        print(fig_medmnist_samples())
    if (OUT / "pipeline.json").exists():
        for f in (fig_retina_confusion, fig_retina_gradcam):
            print(f())


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
