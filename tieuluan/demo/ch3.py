"""Tab Chương 3: CNN nhận dạng ảnh của tập kiểm tra hoặc ảnh tải lên, kèm Grad-CAM (vùng ảnh khiến mạng quyết định)."""

from __future__ import annotations

import base64
import io
import json
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from common.paths import MODELS, RESULTS
from tieuluan.ch3_cnn import data as D
from tieuluan.ch3_cnn.interpret import grad_cam
from tieuluan.ch3_cnn.models import SmallCNN, VGGStyle, resnet18_transfer
from tieuluan.ch3_cnn.train import Normalizer

torch.set_num_threads(3)
MODEL_DIR, OUT = MODELS / "tieuluan" / "ch3_cnn", RESULTS / "tieuluan" / "ch3_cnn"
CIFAR_RUN = "C. CNN sâu kiểu VGG + tăng cường dữ liệu"
RESNET = ["relu", "layer1", "layer2", "layer3", "layer4"]
LAYERS = {"fashion": ["features.1", "features.4"], "cifar": ["block1", "block2", "block3"], "retina": RESNET, "derma": RESNET}   # tầng cho xem bên trong
RETINA, DERMA = "retinamnist|64|resnet18_imagenet", "dermamnist|64|resnet18_imagenet"


def result(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def test_arrays(path, prefix: str = "x_test y_test") -> tuple[np.ndarray, np.ndarray]:
    """Chỉ đọc tập KIỂM TRA (mô hình chưa từng thấy khi học); ảnh về dạng uint8 (N, kênh, cao, rộng)."""
    kx, ky = prefix.split()
    with np.load(path) as d:
        x, y = d[kx], d[ky].reshape(-1).astype(int)
    if x.ndim == 3:
        x = x[:, None]
    return (x.transpose(0, 3, 1, 2) if x.shape[-1] == 3 else x), y


def med(flag: str, weights: str, key: str, classes: list[str], accuracy: float):
    x, y = test_arrays(D.MEDMNIST_DIR / f"{flag}_64.npz", "test_images test_labels")
    model = resnet18_transfer(len(classes), pretrained=False)
    model.load_state_dict(torch.load(MODEL_DIR / "large" / weights))
    return x, y, classes, model.eval(), "layer3", Normalizer(**result("medmnist")[key]["normalizer"]), "ResNet-18 (học chuyển giao)", accuracy


@lru_cache(maxsize=None)
def load(name: str):
    """(ảnh, nhãn, tên lớp, mô hình, tên lớp mạng để vẽ Grad-CAM, chuẩn hóa, tên mô hình, độ chính xác trên tập kiểm tra)."""
    if name == "retina":
        return med("retinamnist", "retina_classifier.pt", RETINA, D.RETINA_CLASSES, result("pipeline")["torch_test"]["acc"])
    if name == "derma":
        return med("dermamnist", "dermamnist64_resnet18_imagenet.pt", DERMA, D.DERMA_CLASSES,
                   result("medmnist")[DERMA]["runs"][0]["test"]["acc"])
    if name == "cifar":
        res, model = result("cifar"), VGGStyle(width=16)
        model.load_state_dict(torch.load(MODEL_DIR / "cifar_C_vgg16.pt"))
        x, y = test_arrays(D.CIFAR_DIR / "cifar10.npz")
        return x, y, D.CIFAR_CLASSES, model.eval(), "block3", Normalizer(**res["normalizer"]), "CNN kiểu VGG, 6 lớp tích chập", res["runs"][CIFAR_RUN]["test"]["acc"]
    if name == "fashion":
        res, model = result("fashion")["cnn_vs_mlp"], SmallCNN()
        model.load_state_dict(torch.load(MODEL_DIR / "fashion_small_cnn_full.pt"))
        x, y = test_arrays(D.FASHION_DIR / "fashion_mnist.npz")
        return x, y, D.FASHION_CLASSES, model.eval(), "features", Normalizer(**res["normalizer"]), "CNN nhỏ, 2 lớp tích chập", res["CNN nhỏ (8–16 bộ lọc)"]["test"]["acc"]
    raise ValueError(f"không có bộ ảnh {name!r}")


def data_url(img: np.ndarray) -> str:
    """Ảnh (kênh, cao, rộng) uint8 → chuỗi PNG đặt thẳng vào thẻ <img>."""
    buf = io.BytesIO()
    Image.fromarray(img[0] if len(img) == 1 else img.transpose(1, 2, 0)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay(img: np.ndarray, cam: np.ndarray) -> str:
    """Phủ bản đồ Grad-CAM lên ảnh xám: càng cam càng quan trọng với quyết định của mạng."""
    gray = np.repeat(img.mean(axis=0, keepdims=True), 3, axis=0)
    heat = np.array([244, 114, 48], dtype=float)[:, None, None]
    a = 0.85 * cam[None]
    return data_url(((1 - a) * gray + a * heat).clip(0, 255).astype(np.uint8))


def through_layers(model: torch.nn.Module, x: torch.Tensor, names: list[str], keep: int = 9) -> list[dict]:
    """Ảnh sau từng tầng của mạng: mỗi tầng lấy `keep` kênh phản ứng mạnh nhất, đổi thành ảnh xám."""
    store, hooks = {}, [model.get_submodule(n).register_forward_hook(lambda m, i, o, n=n: store.__setitem__(n, o[0].detach().numpy())) for n in names]
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()
    out = []
    for n in names:
        a = store[n]
        top = np.argsort(-a.mean(axis=(1, 2)))[:keep]
        lo, hi = a[top].min(axis=(1, 2), keepdims=True), a[top].max(axis=(1, 2), keepdims=True)
        maps = (255 * (a[top] - lo) / (hi - lo + 1e-8)).astype(np.uint8)
        out.append({"size": a.shape[1], "channels": a.shape[0], "maps": [data_url(m[None]) for m in maps]})
    return out


def samples(body: dict) -> dict:
    x, y, classes, _, _, _, model_name, acc = load(body["dataset"])
    rng = np.random.default_rng(int(body.get("seed", 0)))
    pick = rng.permutation(np.concatenate([rng.choice(np.flatnonzero(y == c), 2, replace=False) for c in range(len(classes))]))[:12]
    return {"images": [{"index": int(i), "src": data_url(x[i]), "label": classes[y[i]]} for i in pick],
            "classes": classes, "model": model_name, "accuracy": acc, "n_test": len(y), "size": x.shape[-1]}


def uploaded(text: str, channels: int, size: int) -> np.ndarray:
    """Ảnh người dùng tải lên → cùng kích thước và số kênh với ảnh huấn luyện (cắt vuông ở giữa rồi thu nhỏ)."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(text.split(",", 1)[-1])))
        img = img.convert("L" if channels == 1 else "RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("không đọc được ảnh, hãy dùng tệp PNG hoặc JPG") from exc
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    a = np.asarray(img.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC))
    return a[None] if channels == 1 else a.transpose(2, 0, 1)


def predict(body: dict) -> dict:
    x, y, classes, model, layer, norm, _, _ = load(body["dataset"])
    if body.get("image"):
        img, truth = uploaded(body["image"], x.shape[1], x.shape[-1]), None
    else:
        i = int(body["index"])
        if not 0 <= i < len(x):
            raise ValueError("số thứ tự ảnh nằm ngoài tập kiểm tra")
        img, truth = x[i], classes[y[i]]
    batch = norm(np.ascontiguousarray(img)[None])
    cam, k, proba = grad_cam(model, getattr(model, layer), batch)
    return {"src": data_url(np.ascontiguousarray(img)), "cam": overlay(img, cam), "truth": truth,
            "layers": through_layers(model, batch, LAYERS[body["dataset"]]), "predicted": classes[k],
            "proba": [{"label": c, "p": float(p)} for c, p in zip(classes, proba)]}


ROUTES = {"samples": samples, "predict": predict}
