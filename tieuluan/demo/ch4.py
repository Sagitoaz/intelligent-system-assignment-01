"""Tab Chương 4: LSTM sáu lớp (bản NumPy tự viết) dự báo chuỗi thật, và bài "nhớ ký hiệu đầu tiên" so RNN với LSTM."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from common.paths import MODELS
from tieuluan.ch4_rnn import exp_deep as E
from tieuluan.ch4_rnn import memory as M
from tieuluan.ch4_rnn.models import lstm_trace
from tieuluan.ch4_rnn.numpy_lstm import DeepLSTM

MODEL_DIR = MODELS / "tieuluan" / "ch4_rnn"
SERIES = {"cgm": dict(unit="mg/dL", step="15 phút", ahead="30 phút", length=96),
          "pm25": dict(unit="µg/m³", step="1 giờ", ahead="6 giờ", length=120),
          "stocks": dict(unit="%", step="1 phiên", ahead="1 phiên", length=90)}
NETS = {"rnn": "SimpleRNN", "gru": "GRU", "lstm": "LSTM", "lstm_fb": "LSTM, cổng quên thiên về giữ"}


@lru_cache(maxsize=None)
def series(name: str):
    """Dữ liệu, mạng đã huấn luyện và vị trí các đoạn liên tục của tập kiểm tra."""
    if name not in SERIES:
        raise ValueError(f"không có chuỗi {name!r}")
    d = E.load(name)
    X = d["test"]["X"]
    net = DeepLSTM(X.shape[2], E.HIDDEN)
    with np.load(MODEL_DIR / f"deep_{name}_numpy.npz") as w:
        for i, layer in enumerate(net.trainable(), 1):
            for k in layer.p:
                layer.p[k] = w[f"{k}{i}"]
    # Hai cửa sổ kề nhau thuộc cùng một chuỗi khi cửa sổ sau = cửa sổ trước trượt đúng một bước
    broken = np.flatnonzero((X[1:, :-1] != X[:-1, 1:]).any(axis=(1, 2))) + 1
    starts, ends = np.r_[0, broken], np.r_[broken, len(X)]
    n = SERIES[name]["length"]
    long = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= n]
    return d, net, long


def forecast(body: dict) -> dict:
    name = body["name"]
    d, net, long = series(name)
    info, test = SERIES[name], d["test"]
    rng = np.random.default_rng(int(body.get("seed", 0)))
    a, b = long[rng.integers(len(long))]
    s = int(rng.integers(a, b - info["length"] + 1))
    pick = slice(s, s + info["length"])
    part = {k: (v[pick] if isinstance(v, np.ndarray) else v) for k, v in test.items()}
    pred = E.restore({**d, "test": part}, "test", net.forward(part["X"].astype(np.float64)))
    naive = np.zeros(info["length"]) if name == "stocks" else part["last"]
    rmse = lambda p: float(np.sqrt(np.mean((part["y_raw"] - p) ** 2)))        # noqa: E731
    return {**info, "actual": part["y_raw"].tolist(), "pred": pred.tolist(), "naive": naive.tolist(),
            "rmse": {"pred": rmse(pred), "naive": rmse(naive)}, "n_test": len(test["y_raw"])}


def glucose(body: dict) -> dict:
    """Người dùng tự đặt 8 số đo đường huyết cách nhau 15 phút → dự báo sau 30 phút."""
    values = np.array([float(v) for v in body["values"]])
    if len(values) != 8 or not np.all((values >= 40) & (values <= 400)):
        raise ValueError("cần đúng 8 số đo trong khoảng 40–400 mg/dL")
    d, net, _ = series("cgm")
    z = net.forward(((values - d["mu"]) / d["sd"])[None, :, None])[0]
    jump = float(np.abs(np.diff(values)).max())
    return {"pred": float(values[-1] + z * d["sd"]), "last": float(values[-1]), "jump": jump, "usual": usual_jump(), "unusual": jump > usual_jump()}


@lru_cache(maxsize=1)
def usual_jump() -> float:
    """Mức đổi trong 15 phút mà 99,9% số bước của tập huấn luyện không vượt quá: lớn hơn thì mạng gần như chưa từng thấy."""
    d, _, _ = series("cgm")
    return float(np.quantile(np.abs(np.diff(d["train"]["X"][:, :, 0], axis=1)), .999) * d["sd"])


@lru_cache(maxsize=None)
def memory_net(kind: str) -> M.MemoryNet:
    net = M.MemoryNet(kind)
    net.load_state_dict(torch.load(MODEL_DIR / f"memory_{kind}_T100.pt"))
    return net.eval()


def memory(body: dict) -> dict:
    """Chuỗi dài T, ký hiệu đầu do người dùng chọn, phần còn lại là nhiễu. Bốn mạng (học với T = 100) phải nhắc lại ký hiệu đầu."""
    symbol, T, seed = int(body["symbol"]), int(body["length"]), int(body.get("seed", 0))
    if not 0 <= symbol < M.SYMBOLS or not 5 <= T <= 200:
        raise ValueError("ký hiệu 0–3, độ dài 5–200")
    x, _ = M.make_batch(1, T, np.random.default_rng(seed))
    x[0, 0, :M.SYMBOLS] = 0
    x[0, 0, symbol] = 1
    sequence, rows = x[0, :, :M.SYMBOLS].argmax(1).tolist(), []
    for kind, label in NETS.items():
        with torch.no_grad():
            p = torch.softmax(memory_net(kind)(x), 1)[0]
        rows.append({"label": label, "answer": int(p.argmax()), "p_true": float(p[symbol]),
                     "accuracy": M.accuracy(memory_net(kind), T, n=400)})
    # Trí nhớ về ký hiệu đầu = phần của ô nhớ THAY ĐỔI khi chỉ đổi ký hiệu đó. Vì vậy chạy cùng phần nhiễu với cả bốn ký hiệu
    # đầu rồi trừ trung bình; những gì không phụ thuộc ký hiệu đầu (ví dụ đơn vị chỉ đếm bước) sẽ triệt tiêu.
    cells = []
    for first in range(M.SYMBOLS):
        x[0, 0, :M.SYMBOLS] = 0
        x[0, 0, first] = 1
        cells.append(lstm_trace(memory_net("lstm_fb").rnn, x[0].numpy())["c"])
    cells = np.stack(cells)                                 # (4 ký hiệu đầu, T bước, 32 đơn vị)
    delta = cells - cells.mean(axis=0)
    order = np.argsort(-delta[:, -1].std(axis=0))           # đơn vị phân biệt bốn ký hiệu rõ nhất ở bước cuối đứng đầu
    return {"sequence": sequence, "rows": rows, "cells": delta[symbol][:, order].T.round(3).tolist(),
            "unit": delta[:, :, order[0]].round(3).tolist()}


ROUTES = {"forecast": forecast, "glucose": glucose, "memory": memory}
