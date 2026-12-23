"""Mạng nơ-ron nhiều lớp (MLP) cài bằng ba cách – NumPy tự viết, PyTorch, Keras – và các hàm chấm điểm.

Nói đơn giản: bản NumPy cho thấy "bên trong" một mạng nơ-ron (nhân ma trận, đạo hàm theo quy tắc chuỗi,
cập nhật trọng số); bản PyTorch và Keras làm đúng việc đó nhưng thư viện tự tính đạo hàm.
Ba bản dùng chung một bộ trọng số khởi tạo nên kết quả phải gần như trùng nhau.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

EPS = 1e-7


# ============================================================================================ CHẤM ĐIỂM
def classification_metrics(y, p, threshold: float = 0.5) -> dict:
    """Các chỉ số phân loại nhị phân tại một ngưỡng: accuracy, precision, recall, F1, AUC, PR-AUC, Brier, ma trận nhầm lẫn."""
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)), "specificity": float(tn / (tn + fp)),
        "auc": float(roc_auc_score(y, p)) if np.ptp(p) > 0 else 0.5,
        "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_f1_threshold(y, p) -> float:
    """Ngưỡng làm F1 lớn nhất – chỉ được chọn trên tập validation, không bao giờ trên tập test."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, EPS)
    return float(thr[np.argmax(f1[:-1])])


def bce(y, p) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def regression_metrics(y_log, pred_log) -> dict:
    """Chỉ số hồi quy tính trên đơn vị USD (đổi log(giá) về giá): RMSE, MAE, MAPE; R² tính trên log(giá)."""
    y, pred = np.exp(y_log), np.exp(pred_log)
    ss_res, ss_tot = np.sum((y_log - pred_log) ** 2), np.sum((y_log - y_log.mean()) ** 2)
    return {"rmse_usd": float(np.sqrt(np.mean((y - pred) ** 2))), "mae_usd": float(np.mean(np.abs(y - pred))),
            "mape": float(np.mean(np.abs(y - pred) / y)), "r2_log": float(1 - ss_res / ss_tot),
            "r2_usd": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
            "rmse_log": float(np.sqrt(np.mean((y_log - pred_log) ** 2))),
            "median_ratio": float(np.median(pred / y))}


# ============================================================================================ MLP NUMPY
def he_init(sizes: list[int], seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Khởi tạo He: W ~ N(0, 2/n_vào), b = 0 – giữ phương sai tín hiệu ổn định qua các lớp ReLU."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / a), size=(a, b)).astype(np.float64), np.zeros(b))
            for a, b in zip(sizes[:-1], sizes[1:])]


class NumpyMLP:
    """MLP viết tay: lớp ẩn ReLU, lớp ra sigmoid (nhị phân), softmax (nhiều lớp) hoặc tuyến tính (hồi quy).

    Lan truyền tiến:  a⁰ = x;  zˡ = aˡ⁻¹·Wˡ + bˡ;  aˡ = ReLU(zˡ) (lớp ẩn) hoặc hàm ra (lớp cuối).
    Lan truyền ngược: δᴸ = ∂L/∂zᴸ;  ∂L/∂Wˡ = (aˡ⁻¹)ᵀ·δˡ;  ∂L/∂bˡ = Σ δˡ;  δˡ⁻¹ = (δˡ·Wˡᵀ) ⊙ 1[zˡ⁻¹ > 0].
    """

    def __init__(self, sizes: list[int], output: str = "sigmoid", loss: str = "bce", seed: int = 0, params=None):
        self.sizes, self.output, self.loss_name = sizes, output, loss
        self.params = [(W.copy(), b.copy()) for W, b in (params or he_init(sizes, seed))]
        self._adam = None

    # ---------------------------------------------------------------- lan truyền tiến
    def forward(self, X):
        """Trả về đầu ra và lưu lại (a, z) từng lớp để dùng khi lan truyền ngược."""
        self.cache = [(X, None)]
        a = X
        for i, (W, b) in enumerate(self.params):
            z = a @ W + b
            last = i == len(self.params) - 1
            a = self._out(z) if last else np.maximum(z, 0)
            self.cache.append((a, z))
        return a

    def _out(self, z):
        if self.output == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        if self.output == "softmax":
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        return z

    def loss(self, y, out) -> float:
        out = out.reshape(len(y), -1)
        if self.loss_name == "bce":
            return bce(y.reshape(-1, 1), out)
        if self.loss_name == "cce":
            return float(-np.mean(np.log(np.clip(out[np.arange(len(y)), y], EPS, 1))))
        return float(np.mean((out - y.reshape(-1, 1)) ** 2))

    # ---------------------------------------------------------------- lan truyền ngược
    def _delta_out(self, y, out):
        """δᴸ = ∂L/∂zᴸ của lớp cuối, đã chia cho n (mất mát là trung bình trên lô)."""
        n = len(y)
        if self.loss_name == "cce":                                  # softmax + CCE: δ = p − one_hot(y)
            onehot = np.zeros_like(out)
            onehot[np.arange(n), y] = 1
            return (out - onehot) / n
        y = y.reshape(-1, 1)
        if self.loss_name == "bce":                                  # sigmoid + BCE: δ = p − y (gọn nhờ triệt tiêu)
            return (out - y) / n
        grad = 2 * (out - y) / n                                      # MSE: ∂L/∂ŷ = 2(ŷ − y)/n
        return grad * out * (1 - out) if self.output == "sigmoid" else grad   # nhân σ'(z) nếu lớp ra là sigmoid

    def backward(self, y):
        """Tính gradient của mất mát theo mọi W, b bằng quy tắc chuỗi, đi ngược từ lớp ra về lớp vào."""
        out = self.cache[-1][0]
        delta = self._delta_out(y, out)
        grads = []
        for i in range(len(self.params) - 1, -1, -1):
            a_prev = self.cache[i][0]
            W, _ = self.params[i]
            grads.append((a_prev.T @ delta, delta.sum(axis=0)))
            if i > 0:
                delta = (delta @ W.T) * (self.cache[i][1] > 0)       # ReLU'(z) = 1 nếu z > 0, ngược lại 0
        return grads[::-1]

    # ---------------------------------------------------------------- cập nhật tham số
    def step(self, grads, lr: float, optimizer: str = "sgd", beta1=0.9, beta2=0.999, eps=1e-8):
        """SGD: θ ← θ − η·g.  Adam: dùng trung bình trượt của g và g² để mỗi tham số có bước riêng."""
        if optimizer == "sgd":
            self.params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(self.params, grads)]
            return
        if self._adam is None:
            self._adam = {"t": 0, "m": [(np.zeros_like(W), np.zeros_like(b)) for W, b in self.params],
                          "v": [(np.zeros_like(W), np.zeros_like(b)) for W, b in self.params]}
        s = self._adam
        s["t"] += 1
        new = []
        for k, ((W, b), (gW, gb)) in enumerate(zip(self.params, grads)):
            mW, mb = s["m"][k]
            vW, vb = s["v"][k]
            mW, mb = beta1 * mW + (1 - beta1) * gW, beta1 * mb + (1 - beta1) * gb
            vW, vb = beta2 * vW + (1 - beta2) * gW ** 2, beta2 * vb + (1 - beta2) * gb ** 2
            s["m"][k], s["v"][k] = (mW, mb), (vW, vb)
            c1, c2 = 1 - beta1 ** s["t"], 1 - beta2 ** s["t"]
            W = W - lr * (mW / c1) / (np.sqrt(vW / c2) + eps)
            b = b - lr * (mb / c1) / (np.sqrt(vb / c2) + eps)
            new.append((W, b))
        self.params = new

    def fit(self, X, y, epochs: int, batch_size: int, lr: float, optimizer: str = "sgd", X_val=None, y_val=None,
            seed: int = 0, order=None):
        """Huấn luyện theo lô; ghi mất mát train/val, số lần cập nhật và thời gian sau mỗi epoch."""
        rng = np.random.default_rng(seed)
        hist = {"train": [], "val": [], "updates": [], "seconds": []}
        t0, updates = time.perf_counter(), 0

        def record():
            hist["train"].append(self.loss(y, self.forward(X)))
            if X_val is not None:
                hist["val"].append(self.loss(y_val, self.forward(X_val)))
            hist["updates"].append(updates)
            hist["seconds"].append(time.perf_counter() - t0)

        record()
        for epoch in range(epochs):
            idx = order[epoch] if order is not None else rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                batch = idx[start:start + batch_size]
                self.forward(X[batch])
                self.step(self.backward(y[batch]), lr, optimizer)
                updates += 1
            record()
        return hist

    def predict(self, X):
        return self.forward(X).ravel() if self.output != "softmax" else self.forward(X)


def gradient_check(seed: int = 0, n: int = 20, sizes=(6, 5, 4, 1), h: float = 1e-5) -> dict:
    """So gradient lan truyền ngược với gradient số (sai phân trung tâm) trên một mạng nhỏ, số thực 64 bit.

    Sai số tương đối |g_bp − g_số| / max(|g_bp| + |g_số|, ε) cỡ 1e-7 trở xuống chứng tỏ backprop đã cài đúng.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, sizes[0]))
    y = (rng.random(n) < 0.4).astype(float)
    net = NumpyMLP(list(sizes), seed=seed)
    # Bias khác 0: với b = 0, một mẫu có toàn bộ nơ-ron lớp trước bằng 0 sẽ cho z = 0 đúng tại điểm gãy của ReLU,
    # nơi đạo hàm không tồn tại và sai phân số cho kết quả "nửa vời" – không phải lỗi của lan truyền ngược.
    net.params = [(W, rng.normal(0, 0.1, size=b.shape)) for W, b in net.params]
    net.forward(X)
    analytic = net.backward(y)
    errors = []
    for li, (W, b) in enumerate(net.params):
        for P, G in ((W, analytic[li][0]), (b, analytic[li][1])):
            for idx in np.ndindex(P.shape):
                old = P[idx]
                P[idx] = old + h
                lp = net.loss(y, net.forward(X))
                P[idx] = old - h
                lm = net.loss(y, net.forward(X))
                P[idx] = old
                num = (lp - lm) / (2 * h)
                errors.append(abs(G[idx] - num) / max(abs(G[idx]) + abs(num), 1e-12))
    errors = np.array(errors)
    return {"n_params": int(errors.size), "max_rel_error": float(errors.max()), "mean_rel_error": float(errors.mean())}


# ============================================================================================ PYTORCH
def torch_mlp(sizes: list[int], dropout: float = 0.0, params=None):
    """nn.Sequential gồm Linear → ReLU (→ Dropout) ... → Linear; đầu ra là logit (chưa qua sigmoid/softmax)."""
    import torch
    from torch import nn
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    model = nn.Sequential(*layers)
    if params is not None:                         # chép trọng số khởi tạo từ bản NumPy (PyTorch lưu W dạng ra×vào)
        linears = [m for m in model if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for lin, (W, b) in zip(linears, params):
                lin.weight.copy_(torch.tensor(W.T, dtype=torch.float32))
                lin.bias.copy_(torch.tensor(b, dtype=torch.float32))
    return model


def torch_fit(model, X, y, loss: str, epochs: int, batch_size: int, lr: float, X_val=None, y_val=None,
              weight_decay: float = 0.0, optimizer: str = "adam", patience: int | None = None, order=None,
              pos_weight: float | None = None, seed: int = 0):
    """Vòng huấn luyện PyTorch chuẩn: zero_grad → forward → loss → backward → step; có dừng sớm tùy chọn.

    loss: "bce" (BCEWithLogits), "mse_sigmoid" (MSE trên xác suất), "cce" (CrossEntropy), "mse" (hồi quy).
    Trả về lịch sử mất mát và số epoch tốt nhất (theo mất mát validation).
    """
    import torch
    from torch import nn
    torch.manual_seed(seed)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    Xv = torch.as_tensor(X_val, dtype=torch.float32) if X_val is not None else None
    yv = torch.as_tensor(y_val) if y_val is not None else None
    pw = torch.tensor(pos_weight) if pos_weight else None
    fn = {"bce": nn.BCEWithLogitsLoss(pos_weight=pw), "cce": nn.CrossEntropyLoss(), "mse": nn.MSELoss()}

    def loss_of(out, target):
        if loss == "cce":
            return fn["cce"](out, target.long())
        if loss == "mse_sigmoid":
            return fn["mse"](torch.sigmoid(out.squeeze(1)), target.float())
        return fn[loss](out.squeeze(1), target.float())

    opt_cls = torch.optim.Adam if optimizer == "adam" else torch.optim.SGD
    opt = opt_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist, best, best_state, wait = {"train": [], "val": []}, np.inf, None, 0
    gen = np.random.default_rng(seed)
    for epoch in range(epochs):
        model.train()
        idx = order[epoch] if order is not None else gen.permutation(len(Xt))
        total = 0.0
        for start in range(0, len(idx), batch_size):
            b = torch.as_tensor(idx[start:start + batch_size])
            opt.zero_grad()
            l = loss_of(model(Xt[b]), yt[b])
            l.backward()
            opt.step()
            total += l.item() * len(b)
        hist["train"].append(total / len(idx))
        if Xv is not None:
            model.eval()
            with torch.no_grad():
                hist["val"].append(loss_of(model(Xv), yv).item())
            if hist["val"][-1] < best - 1e-5:
                best, wait = hist["val"][-1], 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if patience and wait >= patience:
                    break
    if patience and best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val"])) + 1 if hist["val"] else epochs
    return hist


def torch_predict(model, X, kind: str = "sigmoid", batch: int = 65536):
    """Dự báo theo lô lớn: sigmoid → xác suất, softmax → xác suất từng lớp, linear → giá trị."""
    import torch
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            o = model(torch.as_tensor(X[s:s + batch], dtype=torch.float32))
            o = torch.sigmoid(o).squeeze(1) if kind == "sigmoid" else torch.softmax(o, 1) if kind == "softmax" else o.squeeze(1)
            outs.append(o.numpy())
    return np.concatenate(outs)


# ============================================================================================ KERAS
def keras_mlp(sizes: list[int], params=None, output: str = "sigmoid"):
    """keras.Sequential: Dense(ReLU) ... Dense(1, output); nạp đúng trọng số khởi tạo của bản NumPy nếu có."""
    import tensorflow as tf
    try:                                            # giới hạn luồng CPU; chỉ đặt được trước lần dùng TF đầu tiên
        tf.config.threading.set_intra_op_parallelism_threads(3)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    import keras
    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input((sizes[0],))] +
                             [keras.layers.Dense(b, activation="relu") for b in sizes[1:-1]] +
                             [keras.layers.Dense(sizes[-1], activation=output)])
    if params is not None:
        model.set_weights([w.astype(np.float32) for W, b in params for w in (W, b)])
    return model


def keras_fit(model, X, y, epochs: int, batch_size: int, lr: float, X_val, y_val, order, loss: str = "binary_crossentropy"):
    """Huấn luyện Keras với Adam (ε = 1e-8 như PyTorch) theo đúng thứ tự lô đã cho, ghi mất mát mỗi epoch."""
    import keras
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, epsilon=1e-8), loss=loss)
    hist = {"train": [], "val": []}
    for epoch in range(epochs):
        idx = order[epoch]
        h = model.fit(X[idx], y[idx], batch_size=batch_size, epochs=1, shuffle=False, verbose=0)
        hist["train"].append(float(h.history["loss"][0]))
        hist["val"].append(float(model.evaluate(X_val, y_val, batch_size=65536, verbose=0)))
    return hist


def set_threads(n: int = 3) -> None:
    """Giới hạn số luồng CPU cho PyTorch, OpenMP/BLAS của NumPy–sklearn (TensorFlow được giới hạn trong keras_mlp)."""
    import os

    import torch
    from threadpoolctl import threadpool_limits
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    torch.set_num_threads(n)
    threadpool_limits(n)
