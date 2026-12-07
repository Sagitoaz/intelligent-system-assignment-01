"""Vòng huấn luyện chung cho mọi mô hình PyTorch của Chương 4.

Nói đơn giản: lặp qua dữ liệu train theo từng lô, sau mỗi vòng (epoch) đo sai số trên validation;
giữ lại trọng số tốt nhất trên validation và dừng khi nhiều vòng liền không cải thiện (dừng sớm).
Gradient luôn được cắt về chuẩn tối đa 1 (gradient clipping) để tránh bùng nổ gradient.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

THREADS = 3                     # nhiều chương huấn luyện song song trên cùng máy 12 lõi
torch.set_num_threads(THREADS)


@dataclass
class FitResult:
    model: nn.Module
    best_epoch: int
    seconds: float
    history: dict = field(default_factory=lambda: {"train": [], "val": []})


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def loss_function(task: str) -> nn.Module:
    """Hồi quy: sai số bình phương trung bình (MSE). Phân loại hướng: entropy chéo nhị phân trên logit (BCE)."""
    return nn.MSELoss() if task == "regression" else nn.BCEWithLogitsLoss()


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate_loss(model: nn.Module, X: np.ndarray, y: np.ndarray, task: str) -> float:
    return float(loss_function(task)(torch.from_numpy(predict(model, X)), torch.from_numpy(y)))


def fit(model: nn.Module, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, task: str,
        seed: int = 0, epochs: int = 30, patience: int = 5, lr: float = 1e-3, batch: int = 256,
        clip: float = 1.0, weight_decay: float = 1e-4) -> FitResult:
    """Huấn luyện với Adam, cắt gradient, dừng sớm theo loss validation; trả về mô hình ở epoch tốt nhất."""
    set_seed(seed)
    loss_fn = loss_function(task)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)
    result = FitResult(model, 0, 0.0)
    best, best_state, waited, start = np.inf, None, 0, time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order, total = torch.randperm(len(X_t)), 0.0
        for k in range(0, len(order), batch):         # trộn thứ tự lô CHỈ bên trong tập train: hợp lệ
            idx = order[k:k + batch]
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total += loss.item() * len(idx)
        val = evaluate_loss(model, X_val, y_val, task)
        result.history["train"].append(total / len(X_t))
        result.history["val"].append(val)
        if val < best - 1e-6:
            best, best_state, waited, result.best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    result.seconds = time.perf_counter() - start
    return result
