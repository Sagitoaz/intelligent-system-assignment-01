"""Nạp ba bộ ảnh của Chương 3: Fashion-MNIST, CIFAR-10 và MedMNIST v2 (RetinaMNIST, DermaMNIST).

Nói đơn giản: mỗi hàm `load_*` trả về các mảng NumPy ảnh (N, kênh, cao, rộng) kiểu uint8 và nhãn (N,),
đã chia sẵn train / val / test. Lần đầu chạy, dữ liệu được tải về `data/raw/<nguồn>/` (không đưa lên git).
"""

from __future__ import annotations

import shutil
import tarfile

import numpy as np
import requests

from common.paths import DATA, RAW

FASHION_DIR, CIFAR_DIR, MEDMNIST_DIR = RAW / "fashion_mnist", RAW / "cifar10", RAW / "medmnist"

FASHION_CLASSES = ["Áo phông", "Quần dài", "Áo len", "Váy liền", "Áo khoác",
                   "Dép quai", "Áo sơ mi", "Giày thể thao", "Túi xách", "Bốt cổ ngắn"]
CIFAR_CLASSES = ["máy bay", "ô tô", "chim", "mèo", "hươu", "chó", "ếch", "ngựa", "tàu thủy", "xe tải"]
# RetinaMNIST: mức độ bệnh võng mạc do tiểu đường (thang 0–4 của bộ DeepDRiD)
RETINA_CLASSES = ["0 – không bệnh", "1 – nhẹ", "2 – trung bình", "3 – nặng", "4 – tăng sinh"]
# DermaMNIST: 7 loại tổn thương da của HAM10000
DERMA_CLASSES = ["Dày sừng quang hóa", "Ung thư biểu mô tế bào đáy", "Tổn thương dạng dày sừng lành tính",
                 "U xơ da", "U hắc tố (melanoma)", "Nốt ruồi sắc tố", "Tổn thương mạch máu"]

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
ZENODO = "https://zenodo.org/records/10519652/files/{name}?download=1"   # MedMNIST v2 (bản phát hành chính thức)


def download(url: str, path) -> None:
    """Tải một tệp về `path` (bỏ qua nếu đã có)."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(path)


def split_validation(x: np.ndarray, y: np.ndarray, n_val: int, seed: int = 0):
    """Tách n_val ảnh cuối (sau khi xáo trộn cố định) làm tập kiểm định."""
    idx = np.random.default_rng(seed).permutation(len(x))
    tr, va = idx[n_val:], idx[:n_val]
    return x[tr], y[tr], x[va], y[va]


# ------------------------------------------------------------------------------------------ Fashion-MNIST
def load_fashion_mnist(n_val: int = 5000) -> dict:
    """Fashion-MNIST: 60.000 ảnh huấn luyện + 10.000 ảnh kiểm tra, ảnh xám 28×28, 10 loại quần áo."""
    path = FASHION_DIR / "fashion_mnist.npz"
    if not path.exists():
        old = DATA / "fashion_mnist" / "fashion_mnist.npz"            # bản đã có từ bài tập trước
        path.parent.mkdir(parents=True, exist_ok=True)
        if old.exists():
            shutil.copy(old, path)
        else:
            import keras
            (xtr, ytr), (xte, yte) = keras.datasets.fashion_mnist.load_data()
            np.savez_compressed(path, x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)
    d = np.load(path)
    xtr, ytr, xva, yva = split_validation(d["x_train"][:, None], d["y_train"].astype(np.int64), n_val)
    return {"train": (xtr, ytr), "val": (xva, yva), "test": (d["x_test"][:, None], d["y_test"].astype(np.int64)),
            "classes": FASHION_CLASSES}


# ------------------------------------------------------------------------------------------------ CIFAR-10
def _read_cifar_bin(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Mỗi bản ghi CIFAR nhị phân = 1 byte nhãn + 3.072 byte ảnh (3 kênh × 32 × 32)."""
    rec = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3073)
    return rec[:, 1:].reshape(-1, 3, 32, 32), rec[:, 0].astype(np.int64)


def load_cifar10(n_val: int = 5000) -> dict:
    """CIFAR-10: 50.000 + 10.000 ảnh màu 32×32, 10 lớp. Tải bản nhị phân gốc của Đại học Toronto."""
    cache = CIFAR_DIR / "cifar10.npz"
    if not cache.exists():
        archive = CIFAR_DIR / "cifar-10-binary.tar.gz"
        download(CIFAR_URL, archive)
        parts = {}
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                if member.name.endswith(".bin") and "batch" in member.name:
                    parts[member.name.split("/")[-1]] = _read_cifar_bin(tar.extractfile(member).read())
        train = [parts[f"data_batch_{i}.bin"] for i in range(1, 6)]
        np.savez_compressed(cache, x_train=np.concatenate([p[0] for p in train]),
                            y_train=np.concatenate([p[1] for p in train]),
                            x_test=parts["test_batch.bin"][0], y_test=parts["test_batch.bin"][1])
    d = np.load(cache)
    xtr, ytr, xva, yva = split_validation(d["x_train"], d["y_train"], n_val)
    return {"train": (xtr, ytr), "val": (xva, yva), "test": (d["x_test"], d["y_test"]), "classes": CIFAR_CLASSES}


# ---------------------------------------------------------------------------------------------- MedMNIST
def load_medmnist(flag: str = "retinamnist", size: int = 28) -> dict:
    """MedMNIST v2: đọc tệp .npz chính thức (đã chia sẵn train/val/test) tải từ Zenodo.

    flag: "retinamnist" (ảnh đáy mắt, 5 mức bệnh võng mạc tiểu đường) hoặc "dermamnist" (7 loại tổn thương da).
    size: 28, 64, 128 hoặc 224 điểm ảnh.
    """
    name = f"{flag}.npz" if size == 28 else f"{flag}_{size}.npz"
    path = MEDMNIST_DIR / name
    download(ZENODO.format(name=name), path)
    d = np.load(path)                                   # ảnh (N, H, W, 3) uint8, nhãn (N, 1)

    def part(split):
        x = d[f"{split}_images"]
        x = x[:, None] if x.ndim == 3 else x.transpose(0, 3, 1, 2)
        return np.ascontiguousarray(x), d[f"{split}_labels"].reshape(-1).astype(np.int64)

    classes = RETINA_CLASSES if flag == "retinamnist" else DERMA_CLASSES
    return {"train": part("train"), "val": part("val"), "test": part("test"), "classes": classes}
