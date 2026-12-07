"""Nhìn vào bên trong CNN: bản đồ đặc trưng, vùng tiếp nhận, mảnh ảnh kích hoạt mạnh nhất và Grad-CAM.

Nói đơn giản:
- Bản đồ đặc trưng (feature map) = "ảnh" đầu ra của một bộ lọc; chỗ sáng là chỗ bộ lọc thấy mẫu nó tìm.
- Vùng tiếp nhận (receptive field) = phần ảnh gốc mà một điểm của feature map "nhìn thấy"; càng vào sâu càng rộng.
- Grad-CAM = tô màu những vùng ảnh khiến mạng tin vào lớp dự đoán (Selvaraju và cộng sự, 2017).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def receptive_fields(layers: list[tuple[int, int, int]]) -> list[dict]:
    """Vùng tiếp nhận sau từng lớp. layers: danh sách (kernel k, stride s, padding p) theo thứ tự.

    Công thức truy hồi: r_l = r_{l-1} + (k−1)·j_{l-1};  j_l = j_{l-1}·s;  start_l = start_{l-1} + ((k−1)/2 − p)·j_{l-1}
    với j là "bước nhảy" (khoảng cách giữa hai điểm kề nhau của feature map, đo bằng điểm ảnh gốc).
    """
    r, j, start, out = 1, 1, 0.5, []
    for k, s, p in layers:
        r, start, j = r + (k - 1) * j, start + ((k - 1) / 2 - p) * j, j * s
        out.append({"rf": r, "jump": j, "start": start})
    return out


# Ba khối của VGGStyle: [conv3, conv3, pool2], [conv3, conv3, pool2], [conv3, conv3]
VGG_LAYERS = [(3, 1, 1), (3, 1, 1), (2, 2, 0), (3, 1, 1), (3, 1, 1), (2, 2, 0), (3, 1, 1), (3, 1, 1)]
VGG_BLOCK_RF = {name: receptive_fields(VGG_LAYERS)[i] for name, i in (("block1", 2), ("block2", 5), ("block3", 7))}


@torch.no_grad()
def feature_maps(model: nn.Module, x: torch.Tensor, names: list[str]) -> dict[str, np.ndarray]:
    """Đầu ra của các khối con có tên trong `names` (ví dụ "block1") cho lô ảnh x."""
    model.eval()
    store, hooks = {}, []
    for name in names:
        hooks.append(getattr(model, name).register_forward_hook(lambda m, i, o, n=name: store.__setitem__(n, o.numpy())))
    model(x)
    for h in hooks:
        h.remove()
    return store


def top_patches(model: nn.Module, x_img: np.ndarray, x: torch.Tensor, block: str, channels: list[int], k: int = 6) -> dict:
    """Với mỗi kênh của `block`, lấy k mảnh ảnh gốc (mỗi ảnh một mảnh) làm kênh đó kích hoạt mạnh nhất.

    x_img: ảnh gốc uint8 (N, 3, H, W) để cắt mảnh; x: cùng ảnh đã chuẩn hóa. Mảnh có cỡ = vùng tiếp nhận của khối.
    """
    acts = np.concatenate([feature_maps(model, x[i:i + 1000], [block])[block] for i in range(0, len(x), 1000)])
    rf = VGG_BLOCK_RF[block]
    size, h = rf["rf"], x_img.shape[2]
    out = {}
    for c in channels:
        a = acts[:, c].reshape(len(acts), -1)
        best_img = np.argsort(-a.max(1))[:k]
        patches = []
        for n in best_img:
            i, j = np.unravel_index(a[n].argmax(), acts.shape[2:])
            cy, cx = rf["start"] + i * rf["jump"], rf["start"] + j * rf["jump"]
            y0, x0 = int(round(cy - size / 2)), int(round(cx - size / 2))
            pad = np.pad(x_img[n], ((0, 0), (size, size), (size, size)), constant_values=255)   # mép ảnh tô trắng
            patches.append(pad[:, y0 + size:y0 + 2 * size, x0 + size:x0 + 2 * size].transpose(1, 2, 0))
        out[c] = {"patches": patches, "images": best_img.tolist()}
    return out | {"rf": size, "image_size": h}


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor, target: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
    """Grad-CAM cho một ảnh x (1, C, H, W).

    L = ReLU( Σ_k α_k · A^k ),   α_k = trung bình theo không gian của ∂y_c / ∂A^k
    (A^k: feature map thứ k của lớp `layer`, y_c: điểm số của lớp c trước softmax).
    Trả về bản đồ nhiệt đã phóng về H×W (giá trị 0..1), lớp được giải thích và xác suất các lớp.
    """
    model.eval()
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("G", go[0]))
    logits = model(x)
    target = int(logits.argmax(1)) if target is None else target
    model.zero_grad()
    logits[0, target].backward()
    h1.remove()
    h2.remove()
    alpha = store["G"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((alpha * store["A"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, target, torch.softmax(logits, 1)[0].detach().numpy()
