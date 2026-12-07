"""Huấn luyện và đánh giá mô hình phân loại nút (toàn đồ thị trong một lô, CPU).

Nói đơn giản: mỗi vòng (epoch) mô hình tính dự đoán cho MỌI bài báo cùng lúc, nhưng chỉ bài thuộc tập train
được dùng để tính sai số và sửa trọng số. Sau mỗi vòng đo macro-F1 trên tập val; giữ lại trọng số tốt nhất
và dừng sớm khi val không cải thiện sau `patience` vòng. Tập test chỉ được chấm MỘT lần ở cuối.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

THREADS = 3


def setup(seed: int) -> None:
    """Cố định hạt ngẫu nhiên và giới hạn 3 luồng CPU (máy dùng chung cho nhiều thí nghiệm)."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    np.random.seed(seed)


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, average="macro")))


def class_weights(y: np.ndarray, train: np.ndarray, k: int) -> torch.Tensor:
    """Trọng số nghịch với tần suất lớp trong tập train, để lớp hiếm (tiền tiểu đường) không bị bỏ qua."""
    counts = np.bincount(y[train], minlength=k).astype(np.float32)
    return torch.as_tensor(counts.sum() / (k * counts))


def train_node(model, x: torch.Tensor, graph, split, seed: int = 0, epochs: int = 150, lr: float = 0.01,
               weight_decay: float = 5e-4, patience: int = 25) -> dict:
    """Huấn luyện một mô hình, trả về đường học, chỉ số val/test tốt nhất, dự đoán trên mọi nút và thời gian."""
    setup(seed)
    for p in model.parameters():                       # khởi tạo lại theo hạt ngẫu nhiên vừa đặt
        if p.dim() > 1:
            torch.nn.init.xavier_uniform_(p)
    y = torch.as_tensor(np.where(split.y >= 0, split.y, 0))
    tr, va = torch.as_tensor(split.train), split.val
    weight = class_weights(split.y, split.train, split.n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history, best, best_state, wait, start = [], -1.0, None, 0, time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, graph)[tr], y[tr], weight=weight)
        loss.backward()
        opt.step()
        pred = predict(model, x, graph)
        val = scores(split.y[va], pred[va])
        history.append(dict(epoch=epoch, loss=loss.item(), train_acc=float((pred[split.train] == split.y[split.train]).mean()),
                            val_acc=val["accuracy"], val_f1=val["macro_f1"]))
        if val["macro_f1"] > best:
            best, best_state, wait, best_epoch = val["macro_f1"], {k: v.clone() for k, v in model.state_dict().items()}, 0, epoch
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    pred = predict(model, x, graph)
    return dict(history=history, best_epoch=best_epoch, seconds=time.perf_counter() - start, pred=pred,
                val=scores(split.y[split.val], pred[split.val]), test=scores(split.y[split.test], pred[split.test]))


@torch.no_grad()
def predict(model, x, graph) -> np.ndarray:
    model.eval()
    return model(x, graph).argmax(1).numpy()


@torch.no_grad()
def hidden(model, x, graph) -> np.ndarray:
    """Biểu diễn ở lớp ẩn cuối (dùng cho t-SNE và đo hiện tượng làm trơn quá mức)."""
    model.eval()
    return model.hidden(x, graph).numpy()
