"""Mạng LSTM sâu viết hoàn toàn bằng NumPy: mỗi hàm của mạng là một lớp có `forward` (tính xuôi) và `backward` (tính ngược).

Nói đơn giản: Keras và PyTorch gói cả LSTM trong một dòng lệnh. Ở đây ta tự viết bốn khối f, i, g, o của ô LSTM
và tự đi ngược thời gian (BPTT) để thấy gradient chảy qua ô nhớ c như thế nào.
Dữ liệu chuỗi có dạng (số mẫu N, số bước T, số đặc trưng D).
"""

from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Dense:
    """y = xW + b, áp cho từng bước thời gian nếu x có ba chiều."""

    def __init__(self, d_in: int, d_out: int, rng):
        self.p = {"W": rng.normal(0, np.sqrt(2 / (d_in + d_out)), (d_in, d_out)), "b": np.zeros(d_out)}

    def forward(self, x):
        self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, d):
        flat_x, flat_d = self.x.reshape(-1, self.x.shape[-1]), d.reshape(-1, d.shape[-1])
        self.g = {"W": flat_x.T @ flat_d, "b": flat_d.sum(axis=0)}
        return d @ self.p["W"].T


class ReLU:
    p: dict = {}

    def forward(self, x):
        self.on = x > 0
        return x * self.on

    def backward(self, d):
        return d * self.on


class LSTM:
    """Một lớp LSTM trả về cả chuỗi trạng thái ẩn h₁…h_T.

    Tính xuôi ở bước t, với u = [xₜ, hₜ₋₁]:
        f = σ(uW_f + b_f)   i = σ(uW_i + b_i)   g = tanh(uW_g + b_g)   o = σ(uW_o + b_o)
        cₜ = f ⊙ cₜ₋₁ + i ⊙ g                 hₜ = o ⊙ tanh(cₜ)
    Bốn khối được tính một lần bằng một ma trận W có 4H cột, theo thứ tự i, f, g, o (thứ tự của Keras và PyTorch).
    """

    def __init__(self, d_in: int, hidden: int, rng):
        self.H, self.D = hidden, d_in
        W = rng.normal(0, np.sqrt(2 / (d_in + 2 * hidden)), (d_in + hidden, 4 * hidden))
        b = np.zeros(4 * hidden)
        b[hidden:2 * hidden] = 1.0                     # cổng quên khởi đầu nghiêng về "giữ trí nhớ"
        self.p = {"W": W, "b": b}

    def forward(self, x):
        N, T, _ = x.shape
        H = self.H
        h, c, self.cache, out = np.zeros((N, H)), np.zeros((N, H)), [], np.zeros((N, T, H))
        for t in range(T):
            u = np.concatenate([x[:, t], h], axis=1)
            z = u @ self.p["W"] + self.p["b"]
            i, f, g, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sigmoid(z[:, 3 * H:])
            c_prev, c = c, f * c + i * g
            tc = np.tanh(c)
            h = o * tc
            self.cache.append((u, i, f, g, o, c_prev, tc))
            out[:, t] = h
        return out

    def backward(self, d_out):
        """BPTT: đi từ bước T về bước 1, cộng dồn gradient của W và b, trả gradient theo x cho lớp bên dưới."""
        N, T, H = d_out.shape
        dW, db, dx = np.zeros_like(self.p["W"]), np.zeros_like(self.p["b"]), np.zeros((N, T, self.D))
        dh, dc = np.zeros((N, H)), np.zeros((N, H))
        for t in reversed(range(T)):
            u, i, f, g, o, c_prev, tc = self.cache[t]
            dh = dh + d_out[:, t]                      # gradient từ lớp trên + từ bước t+1
            dc = dc + dh * o * (1 - tc ** 2)
            dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], axis=1)
            dW += u.T @ dz
            db += dz.sum(axis=0)
            du = dz @ self.p["W"].T
            dx[:, t], dh = du[:, :self.D], du[:, self.D:]
            dc = dc * f                                # đường băng chuyền: gradient chỉ nhân với cổng quên
        self.g = {"W": dW, "b": db}
        return dx


class LastStep:
    """Lấy trạng thái ẩn ở bước cuối; tính ngược thì trả gradient về đúng bước đó, các bước khác bằng 0."""
    p: dict = {}

    def forward(self, x):
        self.shape = x.shape
        return x[:, -1]

    def backward(self, d):
        out = np.zeros(self.shape)
        out[:, -1] = d
        return out


class DeepLSTM:
    """f = D6 ∘ R ∘ D5 ∘ last ∘ LSTM4 ∘ LSTM3 ∘ LSTM2 ∘ R ∘ D1 : sáu lớp có tham số, đầu ra một số."""

    def __init__(self, d_in: int, hidden: int = 24, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.layers = [Dense(d_in, hidden, rng), ReLU(), LSTM(hidden, hidden, rng), LSTM(hidden, hidden, rng),
                       LSTM(hidden, hidden, rng), LastStep(), Dense(hidden, hidden // 2, rng), ReLU(), Dense(hidden // 2, 1, rng)]

    def trainable(self) -> list:
        return [layer for layer in self.layers if layer.p]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x[:, 0]

    def backward(self, y_hat, y):
        """Mất mát MSE = trung bình (ŷ − y)²; đạo hàm theo ŷ là 2(ŷ − y)/N, rồi đi ngược qua từng hàm."""
        d = (2 * (y_hat - y) / len(y))[:, None]
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def n_params(self) -> int:
        return sum(a.size for layer in self.trainable() for a in layer.p.values())


class Adam:
    """Adam viết tay, có cắt chuẩn gradient (tổng chuẩn không quá `clip`) để tránh bùng nổ gradient."""

    def __init__(self, net: DeepLSTM, lr: float, eps: float = 1e-7, clip: float = 1.0):
        self.net, self.lr, self.eps, self.clip, self.t = net, lr, eps, clip, 0
        self.m = [{k: np.zeros_like(a) for k, a in layer.p.items()} for layer in net.trainable()]
        self.v = [{k: np.zeros_like(a) for k, a in layer.p.items()} for layer in net.trainable()]

    def step(self):
        self.t += 1
        layers = self.net.trainable()
        norm = np.sqrt(sum((g ** 2).sum() for layer in layers for g in layer.g.values()))
        scale = min(1.0, self.clip / (norm + 1e-6))
        for layer, m, v in zip(layers, self.m, self.v):
            for k, a in layer.p.items():
                g = layer.g[k] * scale
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g ** 2
                a -= self.lr * (m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(v[k] / (1 - 0.999 ** self.t)) + self.eps)


def gradient_check(seed: int = 0, h: float = 1e-5, n_each: int = 12) -> dict:
    """So BPTT tự viết với đạo hàm số (sai phân trung tâm) ở các tham số chọn ngẫu nhiên của cả sáu lớp."""
    rng = np.random.default_rng(seed)
    net, x, y = DeepLSTM(3, hidden=6, seed=seed), rng.normal(size=(8, 7, 3)), rng.normal(size=8)
    loss = lambda: float(np.mean((net.forward(x) - y) ** 2))           # noqa: E731
    net.backward(net.forward(x), y)
    grads, errors = [{k: g.copy() for k, g in layer.g.items()} for layer in net.trainable()], []
    for layer, g in zip(net.trainable(), grads):
        for k, a in layer.p.items():
            for flat in rng.choice(a.size, min(n_each, a.size), replace=False):
                idx = np.unravel_index(flat, a.shape)
                old = a[idx]
                a[idx] = old + h
                up = loss()
                a[idx] = old - h
                down = loss()
                a[idx] = old
                num = (up - down) / (2 * h)
                errors.append(abs(num - g[k][idx]) / max(abs(num) + abs(g[k][idx]), 1e-8))
    return {"n_params": len(errors), "max_rel_error": float(max(errors)), "mean_rel_error": float(np.mean(errors))}
