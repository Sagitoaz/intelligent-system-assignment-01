"""LSTM sâu 6 lớp cài bằng ba cách (NumPy tự viết, Keras, PyTorch), chấm trên ba bộ chuỗi thời gian.

    cgm     CGMacros: đường huyết sau 30 phút (mg/dL), chia theo người
    pm25    PM2.5 Hà Nội sau 6 giờ (µg/m³), chia theo thời gian, test là năm 2026
    stocks  lợi suất ngày kế tiếp của 19 mã cổ phiếu (%), chia theo thời gian

Mạng là hợp của các hàm:  f = D6 ∘ R ∘ D5 ∘ last ∘ LSTM4 ∘ LSTM3 ∘ LSTM2 ∘ R ∘ D1.
Ba bản dùng chung trọng số khởi tạo, thứ tự lô, Adam (η = 0,001) và cắt chuẩn gradient ở 1.

Chạy:  python -m tieuluan.ch4_rnn.exp_deep cgm|pm25|stocks
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge

from common.paths import RESULTS
from tieuluan.ch4_rnn import data as D
from tieuluan.ch4_rnn import data_series as S
from tieuluan.ch4_rnn.numpy_lstm import Adam, DeepLSTM, gradient_check

OUT = RESULTS / "tieuluan" / "ch4_rnn"
HIDDEN, LR, BATCH = 24, 1e-3, 128
EPOCHS = {"cgm": 10, "pm25": 10, "stocks": 5}


def load_stocks(window: int = 20) -> dict:
    """Cổ phiếu: nhãn đã chuẩn hóa theo từng mã; dự báo "giữ nguyên" tương ứng lợi suất 0."""
    out = {}
    for k, s in D.make_splits(window).items():
        mu, sd = s.meta.mu.to_numpy(), s.meta.sd.to_numpy()
        out[k] = {"X": s.X, "y": s.y_z, "last": 100 * mu, "y_raw": 100 * s.y.astype(np.float64), "scale": 100 * sd}
    return out


def load(name: str) -> dict:
    return {"cgm": S.cgm_dataset, "pm25": S.pm25_dataset, "stocks": load_stocks}[name]()


def restore(d: dict, part: str, z: np.ndarray) -> np.ndarray:
    """Đổi đầu ra của mạng (phần thay đổi đã chuẩn hóa) về đơn vị gốc."""
    p = d[part]
    return p["last"] + z * p.get("scale", d.get("sd"))


# ------------------------------------------------------------------------------------------------ Keras và PyTorch
def keras_deep(T: int, d_in: int, src: DeepLSTM):
    import keras
    from keras import layers as L
    H = HIDDEN
    net = keras.Sequential([keras.Input((T, d_in)), L.Dense(H, activation="relu"), L.LSTM(H, return_sequences=True),
                            L.LSTM(H, return_sequences=True), L.LSTM(H), L.Dense(H // 2, activation="relu"), L.Dense(1)])
    weights = []
    for s in src.trainable():
        W, b = s.p["W"], s.p["b"]                 # LSTM: Keras tách W thành phần của x và phần của h
        weights += [W[:s.D], W[s.D:], b] if hasattr(s, "H") else [W, b]
    net.set_weights(weights)
    return net


def torch_deep(d_in: int, src: DeepLSTM):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            H = HIDDEN
            self.d1, self.d5, self.d6 = nn.Linear(d_in, H), nn.Linear(H, H // 2), nn.Linear(H // 2, 1)
            self.l2, self.l3, self.l4 = (nn.LSTM(H, H, batch_first=True) for _ in range(3))

        def forward(self, x):
            h = torch.relu(self.d1(x))
            for lstm in (self.l2, self.l3, self.l4):
                h, _ = lstm(h)
            return self.d6(torch.relu(self.d5(h[:, -1])))[:, 0]

    net = Net()
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)           # noqa: E731
    with torch.no_grad():
        for t, s in zip((net.d1, net.l2, net.l3, net.l4, net.d5, net.d6), src.trainable()):
            W, b = s.p["W"], s.p["b"]
            if isinstance(t, nn.LSTM):
                t.weight_ih_l0.copy_(as_t(W[:s.D].T))
                t.weight_hh_l0.copy_(as_t(W[s.D:].T))
                t.bias_ih_l0.copy_(as_t(b))
                t.bias_hh_l0.zero_()
                t.bias_hh_l0.requires_grad_(False)          # PyTorch có hai vector bias cộng nhau: khóa một cái để giống hai bản kia
            else:
                t.weight.copy_(as_t(W.T))
                t.bias.copy_(as_t(b))
    return net


# ------------------------------------------------------------------------------------------------ huấn luyện
def run_numpy(net: DeepLSTM, d, orders):
    X, y, opt, hist, t0 = d["train"]["X"].astype(np.float64), d["train"]["y"].astype(np.float64), Adam(net, LR), [], time.perf_counter()
    for order in orders:
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            net.backward(net.forward(X[b]), y[b])
            opt.step()
        hist.append(float(np.mean((net.forward(d["val"]["X"]) - d["val"]["y"]) ** 2)))
    return net.forward(d["test"]["X"]), hist, time.perf_counter() - t0


def run_keras(net, d, orders):
    import keras
    net.compile(optimizer=keras.optimizers.Adam(LR, epsilon=1e-7, global_clipnorm=1.0), loss="mse")
    hist, t0 = [], time.perf_counter()
    for order in orders:
        net.fit(d["train"]["X"][order], d["train"]["y"][order], batch_size=BATCH, epochs=1, shuffle=False, verbose=0)
        hist.append(float(net.evaluate(d["val"]["X"], d["val"]["y"], batch_size=2048, verbose=0)))
    return net.predict(d["test"]["X"], batch_size=2048, verbose=0)[:, 0], hist, time.perf_counter() - t0


def run_torch(net, d, orders):
    import torch
    params = [p for p in net.parameters() if p.requires_grad]
    opt, hist, t0 = torch.optim.Adam(params, lr=LR, eps=1e-7), [], time.perf_counter()
    X, y = torch.from_numpy(d["train"]["X"]), torch.from_numpy(d["train"]["y"])
    val, test = torch.from_numpy(d["val"]["X"]), torch.from_numpy(d["test"]["X"])
    for order in orders:
        for i in range(0, len(order), BATCH):
            b = torch.from_numpy(order[i:i + BATCH])
            opt.zero_grad()
            torch.mean((net(X[b]) - y[b]) ** 2).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        with torch.no_grad():
            hist.append(float(np.mean((net(val).numpy() - d["val"]["y"]) ** 2)))
    with torch.no_grad():
        return net(test).numpy(), hist, time.perf_counter() - t0


def score(y, p, naive) -> dict:
    """RMSE, MAE theo đơn vị gốc; skill = 1 − MSE/MSE của dự báo giữ nguyên (dương nghĩa là tốt hơn giữ nguyên)."""
    mse = np.mean((y - p) ** 2)
    return {"rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(y - p))), "skill": float(1 - mse / np.mean((y - naive) ** 2)),
            "r2": float(1 - mse / np.var(y))}


def main(name: str) -> None:
    import tensorflow as tf
    import torch
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    torch.set_num_threads(3)
    d = load(name)
    rng = np.random.default_rng(0)
    orders = [rng.permutation(len(d["train"]["y"])) for _ in range(EPOCHS[name])]
    T, d_in = d["train"]["X"].shape[1:]
    src = DeepLSTM(d_in, HIDDEN)
    kn, tn = keras_deep(T, d_in, src), torch_deep(d_in, src)
    y, naive = d["test"]["y_raw"], d["test"]["last"] if name != "stocks" else np.zeros(len(d["test"]["y"]))
    out = {"n": {k: len(d[k]["y"]) for k in ("train", "val", "test")}, "window": T, "n_features": d_in, "epochs": EPOCHS[name], "batch": BATCH,
           "n_params": src.n_params(), "layer_params": [int(sum(a.size for a in s.p.values())) for s in src.trainable()],
           "gradient_check": gradient_check(), "runs": {}, "baselines": {}}
    results = {"NumPy (tự viết)": run_numpy(src, d, orders), "Keras": run_keras(kn, d, orders), "PyTorch": run_torch(tn, d, orders)}
    ref = results["NumPy (tự viết)"][0]
    for k, (z, hist, sec) in results.items():
        out["runs"][k] = {**score(y, restore(d, "test", z), naive), "val_loss": hist, "seconds": sec,
                          "mean_abs_diff_vs_numpy": float(np.abs(z - ref).mean())}
        print(name, k, out["runs"][k]["rmse"], out["runs"][k]["skill"], round(sec), flush=True)
    out["baselines"]["Giữ nguyên giá trị cuối" if name != "stocks" else "Luôn đoán 0"] = score(y, naive, naive)
    flat = {k: d[k]["X"].reshape(len(d[k]["X"]), -1) for k in ("train", "test")}
    ridge = Ridge(alpha=10.0).fit(flat["train"], d["train"]["y"])
    out["baselines"]["Hồi quy Ridge"] = score(y, restore(d, "test", ridge.predict(flat["test"])), naive)
    pick = slice(0, 288)
    out["sample"] = {"y": y[pick].tolist(), "pred": restore(d, "test", ref)[pick].tolist(), "naive": naive[pick].tolist()}
    (OUT / f"deep_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(OUT.parents[2] / "models" / "tieuluan" / "ch4_rnn" / f"deep_{name}_numpy.npz",
                        **{f"{k}{i}": a for i, s in enumerate(src.trainable(), 1) for k, a in s.p.items()})


if __name__ == "__main__":
    main(sys.argv[1])
