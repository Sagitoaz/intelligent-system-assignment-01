"""CNN sâu 6 lớp cài bằng ba cách (NumPy tự viết, Keras, PyTorch), chấm trên ba bộ ảnh.

    Fashion-MNIST (ảnh xám quần áo), CIFAR-10 (ảnh màu vật thể), DermaMNIST (ảnh tổn thương da)

Mạng là hợp của các hàm (C: tích chập 3×3, R: ReLU, P: max-pooling 2×2, F: làm phẳng, D: kết nối đầy đủ):
    f = softmax ∘ D6 ∘ R ∘ D5 ∘ F ∘ P ∘ R ∘ C4 ∘ R ∘ C3 ∘ P ∘ R ∘ C2 ∘ R ∘ C1
Bốn lớp tích chập + hai lớp kết nối đầy đủ = 6 lớp có tham số. Ba bản dùng chung trọng số khởi tạo,
thứ tự lô và Adam (η = 0,001).

Chạy:  python -m tieuluan.ch3_cnn.exp_deep fashion|cifar|derma
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from common.paths import RESULTS
from tieuluan.ch3_cnn import data as D
from tieuluan.ch3_cnn import numpy_cnn as npc

OUT = RESULTS / "tieuluan" / "ch3_cnn"
WIDTH, DENSE, LR, BATCH = (8, 16), 64, 1e-3, 64
TASKS = {"fashion": (D.load_fashion_mnist, 10_000, 5), "cifar": (D.load_cifar10, 10_000, 8),
         "derma": (lambda: D.load_medmnist("dermamnist", 28), 7_007, 8)}


# ------------------------------------------------------------------------------------------------ bản NumPy
class DeepCNN(npc.NumpyCNN):
    """Sáu lớp có tham số, ghép từ các hàm Conv2D, ReLU, MaxPool2, Flatten, Dense đã viết trong numpy_cnn.py."""

    def __init__(self, c_in: int, size: int, n_classes: int, seed: int = 0):
        rng, (a, b) = np.random.default_rng(seed), WIDTH
        flat = b * (size // 4) ** 2
        self.layers = [npc.Conv2D(c_in, a, rng=rng), npc.ReLU(), npc.Conv2D(a, a, rng=rng), npc.ReLU(), npc.MaxPool2(),
                       npc.Conv2D(a, b, rng=rng), npc.ReLU(), npc.Conv2D(b, b, rng=rng), npc.ReLU(), npc.MaxPool2(),
                       npc.Flatten(), npc.Dense(flat, DENSE, rng=rng), npc.ReLU(), npc.Dense(DENSE, n_classes, rng=rng)]

    def trainable(self) -> list:
        return [layer for layer in self.layers if layer.params()]

    def logits(self, x, batch: int = 500):
        return np.concatenate([self.forward(x[i:i + batch]) for i in range(0, len(x), batch)])


# ------------------------------------------------------------------------------------------------ bản PyTorch
def torch_deep(c_in: int, size: int, n_classes: int, source: DeepCNN | None = None):
    import torch
    from torch import nn
    a, b = WIDTH
    net = nn.Sequential(nn.Conv2d(c_in, a, 3, padding=1), nn.ReLU(), nn.Conv2d(a, a, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(b * (size // 4) ** 2, DENSE), nn.ReLU(), nn.Linear(DENSE, n_classes))
    if source is not None:                       # chép trọng số từ bản NumPy: cùng điểm xuất phát
        with torch.no_grad():
            for t, s in zip([m for m in net if hasattr(m, "weight")], source.trainable()):
                t.weight.copy_(torch.from_numpy(s.W if s.W.ndim == 4 else s.W.T.copy()))
                t.bias.copy_(torch.from_numpy(s.b))
    return net


# ------------------------------------------------------------------------------------------------ bản Keras
def keras_deep(c_in: int, size: int, n_classes: int, source: DeepCNN | None = None):
    import keras
    from keras import layers as L
    a, b = WIDTH
    conv = lambda f: L.Conv2D(f, 3, padding="same", activation="relu")     # noqa: E731
    net = keras.Sequential([keras.Input((size, size, c_in)), conv(a), conv(a), L.MaxPooling2D(2), conv(b), conv(b),
                            L.MaxPooling2D(2), L.Flatten(), L.Dense(DENSE, activation="relu"), L.Dense(n_classes)])
    if source is not None:
        weights, s4 = [], size // 4
        for i, s in enumerate(source.trainable()):
            if s.W.ndim == 4:                    # NumPy (F, C, k, k) → Keras (k, k, C, F)
                W = s.W.transpose(2, 3, 1, 0)
            elif i == 4:                         # NumPy làm phẳng theo (C, H, W), Keras theo (H, W, C)
                W = s.W.reshape(b, s4, s4, -1).transpose(1, 2, 0, 3).reshape(s.W.shape)
            else:
                W = s.W
            weights += [W, s.b]
        net.set_weights(weights)
    return net


# ------------------------------------------------------------------------------------------------ huấn luyện
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def score(y, logits) -> dict:
    pred = logits.argmax(1)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}


def run_numpy(net, X, y, orders):
    opt, hist, t = npc.Adam(net, LR), [], time.perf_counter()
    for order in orders:
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            _, grad = npc.softmax_cross_entropy(net.forward(X["train"][b]), y["train"][b])
            net.backward(grad)
            opt.step()
        hist.append(score(y["val"], net.logits(X["val"]))["accuracy"])
    return net.logits(X["test"]), hist, time.perf_counter() - t


def run_keras(net, X, y, orders):
    import keras
    net.compile(optimizer=keras.optimizers.Adam(LR, epsilon=1e-7), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    K, hist, t = {k: v.transpose(0, 2, 3, 1) for k, v in X.items()}, [], time.perf_counter()
    for order in orders:
        net.fit(K["train"][order], y["train"][order], batch_size=BATCH, epochs=1, shuffle=False, verbose=0)
        hist.append(score(y["val"], net.predict(K["val"], batch_size=500, verbose=0))["accuracy"])
    return net.predict(K["test"], batch_size=500, verbose=0), hist, time.perf_counter() - t


def run_torch(net, X, y, orders):
    import torch
    opt, hist, t = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-7), [], time.perf_counter()
    T = {k: torch.from_numpy(v) for k, v in X.items()}
    target = torch.from_numpy(y["train"])

    def logits(x):
        with torch.no_grad():
            return torch.cat([net(c) for c in x.split(500)]).numpy()
    for order in orders:
        for i in range(0, len(order), BATCH):
            b = torch.from_numpy(order[i:i + BATCH])
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(T["train"][b]), target[b]).backward()
            opt.step()
        hist.append(score(y["val"], logits(T["val"]))["accuracy"])
    return logits(T["test"]), hist, time.perf_counter() - t


def gradient_gap(net: DeepCNN, X, y) -> float:
    """Sai khác lớn nhất giữa gradient tự viết và autograd của PyTorch, cùng trọng số, cùng 32 ảnh."""
    import torch
    tm = torch_deep(X.shape[1], X.shape[2], net.layers[-1].b.size, net)
    _, g = npc.softmax_cross_entropy(net.forward(X), y)
    net.backward(g)
    torch.nn.functional.cross_entropy(tm(torch.from_numpy(X)), torch.from_numpy(y)).backward()
    grads = [m.weight.grad.numpy() for m in tm if hasattr(m, "weight")]
    return float(max(np.abs((s.dW if s.dW.ndim == 4 else s.dW.T) - g).max() for s, g in zip(net.trainable(), grads)))


def main(name: str) -> None:
    import tensorflow as tf
    import torch
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    torch.set_num_threads(3)
    loader, n_train, epochs = TASKS[name]
    d = loader()
    X = {k: d[k][0].astype(np.float32) / 255 for k in ("train", "val", "test")}
    y = {k: d[k][1] for k in X}
    X["train"], y["train"] = X["train"][:n_train], y["train"][:n_train]
    n_classes, (c, size) = len(d["classes"]), X["train"].shape[1:3]
    rng = np.random.default_rng(0)
    orders = [rng.permutation(len(X["train"])) for _ in range(epochs)]
    source = DeepCNN(c, size, n_classes)
    nets = {"Keras": (run_keras, keras_deep(c, size, n_classes, source)), "PyTorch": (run_torch, torch_deep(c, size, n_classes, source))}
    out = {"n": {k: len(v) for k, v in y.items()}, "epochs": epochs, "batch": BATCH, "input": [c, size, size], "classes": d["classes"],
           "n_params": source.n_params(), "layer_params": [int(s.W.size + s.b.size) for s in source.trainable()],
           "grad_gap": gradient_gap(source, X["train"][:32], y["train"][:32]), "runs": {}, "baselines": {}}
    results = {"NumPy (tự viết)": run_numpy(source, X, y, orders)}
    results |= {k: fn(net, X, y, orders) for k, (fn, net) in nets.items()}
    ref = softmax(results["NumPy (tự viết)"][0])
    for k, (z, hist, sec) in results.items():
        out["runs"][k] = {**score(y["test"], z), "val_acc": hist, "seconds": sec, "mean_abs_diff_vs_numpy": float(np.abs(softmax(z) - ref).mean()),
                          "same_label_as_numpy": float((z.argmax(1) == ref.argmax(1)).mean())}
        print(name, k, out["runs"][k]["accuracy"], out["runs"][k]["macro_f1"], round(sec), flush=True)
    major = np.bincount(y["train"]).argmax()
    out["baselines"]["Đoán lớp đông nhất"] = score(y["test"], np.eye(n_classes)[np.full(len(y["test"]), major)])
    flat = {k: v.reshape(len(v), -1) for k, v in X.items()}
    lr = LogisticRegression(max_iter=60, C=0.05).fit(flat["train"], y["train"])
    out["baselines"]["Hồi quy logistic trên điểm ảnh"] = score(y["test"], lr.predict_proba(flat["test"]))
    (OUT / f"deep_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(OUT.parents[2] / "models" / "tieuluan" / "ch3_cnn" / f"deep_{name}_numpy.npz",
                        **{f"{n}{i}": a for i, s in enumerate(source.trainable(), 1) for n, a in (("W", s.W), ("b", s.b))})


if __name__ == "__main__":
    main(sys.argv[1])
