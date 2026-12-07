"""Vòng huấn luyện PyTorch dùng chung: chuẩn hóa ảnh, tăng cường dữ liệu, early stopping, đánh giá ACC/AUC.

Nói đơn giản: mọi thí nghiệm của chương (CIFAR-10, MedMNIST, quy trình ứng dụng) đều gọi `fit(...)` với cùng một
công thức: chia mini-batch → tính mất mát → lan truyền ngược → cập nhật bằng AdamW, sau mỗi epoch đo trên tập
kiểm định và giữ lại trọng số tốt nhất; dừng sớm nếu nhiều epoch liền không tiến bộ.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch import nn

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_threads(n: int = 3) -> None:
    """Giới hạn số luồng CPU (máy chạy nhiều thí nghiệm song song)."""
    torch.set_num_threads(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass


class Normalizer:
    """Đổi ảnh uint8 (N, C, H, W) thành tensor số thực đã chuẩn hóa (x/255 − trung bình) / độ lệch chuẩn theo kênh."""

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normalizer":
        """Tính trung bình, độ lệch chuẩn từ TẬP HUẤN LUYỆN (không nhìn tập kiểm tra)."""
        x = x.astype(np.float32) / 255
        return cls(x.mean(axis=(0, 2, 3)).tolist(), x.std(axis=(0, 2, 3)).tolist())

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(x)).float().div_(255)
        if t.shape[1] != self.mean.shape[1]:          # ảnh xám đưa vào mạng 3 kênh (ResNet ImageNet)
            t = t.expand(-1, self.mean.shape[1], -1, -1)
        return (t - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.flatten().tolist(), "std": self.std.flatten().tolist()}


def augment(x: torch.Tensor, gen: torch.Generator, pad: int = 4, flip: bool = True, vflip: bool = False) -> torch.Tensor:
    """Tăng cường dữ liệu trên cả mini-batch: cắt ngẫu nhiên sau khi đệm `pad` điểm ảnh, lật ngang (và lật dọc)."""
    n, _, h, w = x.shape
    if pad:
        xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        dy = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
        dx = torch.randint(0, 2 * pad + 1, (n,), generator=gen)
        x = _crop(xp, dy, dx, h, w)
    if flip:
        mask = torch.rand(n, generator=gen) < 0.5
        x = torch.where(mask.view(n, 1, 1, 1), x.flip(3), x)
    if vflip:
        mask = torch.rand(n, generator=gen) < 0.5
        x = torch.where(mask.view(n, 1, 1, 1), x.flip(2), x)
    return x


def _crop(xp: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Cắt ô h×w bắt đầu tại (dy, dx) cho từng ảnh trong batch."""
    return torch.stack([xp[i, :, y:y + h, x:x + w] for i, (y, x) in enumerate(zip(dy.tolist(), dx.tolist()))])


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, norm: Normalizer, batch: int = 500) -> np.ndarray:
    """Xác suất từng lớp (softmax) cho mọi ảnh, chạy theo lô để tiết kiệm bộ nhớ."""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(torch.softmax(model(norm(x[i:i + batch])), 1).numpy())
    return np.concatenate(out)


def multiclass_auc(y: np.ndarray, proba: np.ndarray) -> float:
    """AUC trung bình một-với-phần-còn-lại trên các lớp, đúng cách tính của bộ đánh giá MedMNIST."""
    aucs = [roc_auc_score(y == k, proba[:, k]) for k in range(proba.shape[1]) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(aucs))


def evaluate(y: np.ndarray, proba: np.ndarray) -> dict:
    pred = proba.argmax(1)
    return {"acc": float((pred == y).mean()), "auc": multiclass_auc(y, proba),
            "confusion": confusion_matrix(y, pred, labels=range(proba.shape[1])).tolist()}


def fit(model: nn.Module, data: dict, norm: Normalizer, *, epochs: int, lr: float = 1e-3, batch: int = 128,
        weight_decay: float = 5e-4, aug: dict | None = None, patience: int | None = None, monitor: str = "acc",
        seed: int = 0, label: str = "") -> dict:
    """Huấn luyện `model` trên data["train"], chọn epoch tốt nhất theo data["val"] (thước đo `monitor`).

    aug: tham số cho `augment` (None = không tăng cường). patience: dừng sớm sau bấy nhiêu epoch không cải thiện.
    Trả về lịch sử từng epoch, epoch tốt nhất, thời gian; trọng số tốt nhất được nạp lại vào `model`.
    """
    torch.manual_seed(seed)
    model.to(memory_format=torch.channels_last)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = data["train"]
    x_val, y_val = data["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(x) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": [], "seconds": []}
    best, best_state, wait = -np.inf, None, 0
    for e in range(epochs):
        model.train()
        start, losses, correct = time.perf_counter(), [], 0
        for idx in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / batch))):
            xb, yb = norm(x[idx]), torch.from_numpy(y[idx])
            if aug is not None:
                xb = augment(xb, gen, **aug)
            logits = model(xb.contiguous(memory_format=torch.channels_last))   # bố cục NHWC: nhanh hơn trên CPU
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item() * len(idx))
            correct += (logits.argmax(1) == yb).sum().item()
        proba = predict_proba(model, x_val, norm)
        hist["seconds"].append(time.perf_counter() - start)
        hist["train_loss"].append(sum(losses) / len(x))
        hist["train_acc"].append(correct / len(x))
        hist["val_loss"].append(float(-np.log(proba[np.arange(len(y_val)), y_val] + 1e-12).mean()))
        hist["val_acc"].append(float((proba.argmax(1) == y_val).mean()))
        hist["val_auc"].append(multiclass_auc(y_val, proba))
        score = hist[f"val_{monitor}"][-1]
        print(f"  [{label}] epoch {e + 1}/{epochs}: loss={hist['train_loss'][-1]:.3f} train_acc={hist['train_acc'][-1]:.3f} "
              f"val_acc={hist['val_acc'][-1]:.3f} val_auc={hist['val_auc'][-1]:.3f} ({hist['seconds'][-1]:.0f}s)", flush=True)
        if score > best:
            best, best_state, wait, hist["best_epoch"] = score, copy.deepcopy(model.state_dict()), 0, e + 1
        else:
            wait += 1
            if patience is not None and wait >= patience:
                hist["stopped_early_at"] = e + 1
                break
    model.load_state_dict(best_state)
    hist["epochs_run"] = len(hist["seconds"])
    hist["train_seconds"] = float(sum(hist["seconds"]))
    return hist
