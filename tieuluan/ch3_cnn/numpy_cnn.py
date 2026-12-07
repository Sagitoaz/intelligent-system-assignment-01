"""CNN nhỏ viết hoàn toàn bằng NumPy: tích chập (im2col), ReLU, max-pooling, lớp kết nối đầy đủ, softmax và lan truyền ngược.

Nói đơn giản: thư viện như PyTorch hay Keras làm sẵn mọi bước dưới đây. Viết lại bằng tay giúp thấy rõ một lớp
tích chập thực chất là "trượt bộ lọc trên ảnh, nhân rồi cộng", và đạo hàm của nó được tính ngược lại thế nào.

Kỹ thuật im2col: thay vì 4 vòng lặp lồng nhau, ta "trải" mọi ô cửa sổ k×k của ảnh thành các hàng của một ma trận,
rồi cả phép tích chập trở thành MỘT phép nhân ma trận (nhanh vì NumPy dùng BLAS).
"""

from __future__ import annotations

import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ------------------------------------------------------------------------------------------ im2col / col2im
def conv_output_size(n: int, k: int, stride: int, pad: int) -> int:
    """Kích thước đầu ra: floor((n + 2p − k) / s) + 1."""
    return (n + 2 * pad - k) // stride + 1


def im2col(x: np.ndarray, k: int, stride: int, pad: int) -> np.ndarray:
    """(N, C, H, W) -> ma trận (N·Ho·Wo, C·k·k): mỗi hàng là một ô cửa sổ k×k trên mọi kênh."""
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(xp, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]   # (N, C, Ho, Wo, k, k)
    n, c, ho, wo = win.shape[:4]
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * k * k)


def col2im(cols: np.ndarray, x_shape: tuple, k: int, stride: int, pad: int) -> np.ndarray:
    """Ngược của im2col: cộng dồn gradient của từng ô cửa sổ về đúng vị trí điểm ảnh (ô chồng nhau thì cộng)."""
    n, c, h, w = x_shape
    ho, wo = conv_output_size(h, k, stride, pad), conv_output_size(w, k, stride, pad)
    cols = cols.reshape(n, ho, wo, c, k, k)
    dxp = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride] += cols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:pad + h, pad:pad + w]


# ------------------------------------------------------------------------------------------------- Các lớp
class Conv2D:
    """Lớp tích chập: F bộ lọc kích thước C×k×k, bước trượt `stride`, đệm `pad` điểm 0 quanh ảnh."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1, pad: int = 1, rng=None):
        rng = rng or np.random.default_rng(0)
        fan_in = c_in * k * k
        self.W = (rng.standard_normal((c_out, c_in, k, k)) * np.sqrt(2.0 / fan_in)).astype(np.float32)  # khởi tạo He
        self.b = np.zeros(c_out, dtype=np.float32)
        self.k, self.stride, self.pad = k, stride, pad

    def forward(self, x):
        self.x_shape = x.shape
        n, _, h, w = x.shape
        ho, wo = conv_output_size(h, self.k, self.stride, self.pad), conv_output_size(w, self.k, self.stride, self.pad)
        self.cols = im2col(x, self.k, self.stride, self.pad)
        out = self.cols @ self.W.reshape(len(self.W), -1).T + self.b        # (N·Ho·Wo, F)
        return out.reshape(n, ho, wo, -1).transpose(0, 3, 1, 2)

    def backward(self, dout):
        f = dout.shape[1]
        d = dout.transpose(0, 2, 3, 1).reshape(-1, f)                         # (N·Ho·Wo, F)
        self.dW = (d.T @ self.cols).reshape(self.W.shape)
        self.db = d.sum(axis=0)
        return col2im(d @ self.W.reshape(f, -1), self.x_shape, self.k, self.stride, self.pad)

    def params(self):
        return [(self.W, "dW"), (self.b, "db")]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask

    def params(self):
        return []


class MaxPool2:
    """Max-pooling 2×2 bước 2: giữ giá trị lớn nhất mỗi ô 2×2; gradient chỉ chảy về đúng vị trí lớn nhất đó."""

    def forward(self, x):
        n, c, h, w = x.shape
        win = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.arg = win.argmax(axis=-1)
        self.x_shape = x.shape
        return np.take_along_axis(win, self.arg[..., None], axis=-1)[..., 0]

    def backward(self, dout):
        n, c, h, w = self.x_shape
        win = np.zeros((n, c, h // 2, w // 2, 4), dtype=dout.dtype)
        np.put_along_axis(win, self.arg[..., None], dout[..., None], axis=-1)
        return win.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)

    def params(self):
        return []


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, dout):
        return dout.reshape(self.shape)

    def params(self):
        return []


class Dense:
    """Lớp kết nối đầy đủ y = xW + b."""

    def __init__(self, d_in: int, d_out: int, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = (rng.standard_normal((d_in, d_out)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        self.b = np.zeros(d_out, dtype=np.float32)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW, self.db = self.x.T @ dout, dout.sum(axis=0)
        return dout @ self.W.T

    def params(self):
        return [(self.W, "dW"), (self.b, "db")]


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mất mát entropy chéo trung bình và gradient theo logits: (softmax − one-hot) / N."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    grad = p.copy()
    grad[np.arange(n), y] -= 1
    return float(loss), grad / n


# ------------------------------------------------------------------------------------------- Mạng hoàn chỉnh
class NumpyCNN:
    """Conv(1→8, 3×3) – ReLU – MaxPool – Conv(8→16, 3×3) – ReLU – MaxPool – Flatten – Dense(784→10)."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.layers = [Conv2D(1, 8, rng=rng), ReLU(), MaxPool2(),
                       Conv2D(8, 16, rng=rng), ReLU(), MaxPool2(),
                       Flatten(), Dense(16 * 7 * 7, 10, rng=rng)]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)

    def parameters(self):
        """Danh sách (mảng tham số, mảng gradient tương ứng) để bộ tối ưu cập nhật."""
        return [(p, getattr(layer, g)) for layer in self.layers for p, g in layer.params()]

    def n_params(self) -> int:
        return sum(p.size for layer in self.layers for p, _ in layer.params())

    def weights(self) -> dict:
        """Trọng số hiện tại, để chép sang Keras / PyTorch (cùng điểm xuất phát)."""
        c1, c2, fc = self.layers[0], self.layers[3], self.layers[7]
        return {"conv1.W": c1.W, "conv1.b": c1.b, "conv2.W": c2.W, "conv2.b": c2.b, "fc.W": fc.W, "fc.b": fc.b}


class Adam:
    """Bộ tối ưu Adam (Kingma & Ba, 2015) viết tay: trung bình động của gradient và bình phương gradient."""

    def __init__(self, model: NumpyCNN, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-7):
        self.model, self.lr, self.b1, self.b2, self.eps, self.t = model, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for layer in model.layers for p, _ in layer.params()]
        self.v = [np.zeros_like(p) for p in self.m]

    def step(self):
        self.t += 1
        for i, (p, g) in enumerate(self.model.parameters()):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            m_hat = self.m[i] / (1 - self.b1 ** self.t)
            v_hat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def accuracy(model: NumpyCNN, x: np.ndarray, y: np.ndarray, batch: int = 1000) -> float:
    pred = np.concatenate([model.forward(x[i:i + batch]).argmax(1) for i in range(0, len(x), batch)])
    return float((pred == y).mean())


def train(model: NumpyCNN, x, y, x_val, y_val, epochs: int, batch: int, lr: float, orders: list[np.ndarray]) -> dict:
    """Huấn luyện theo mini-batch. `orders[e]` là thứ tự xáo trộn của epoch e (dùng chung với Keras/PyTorch)."""
    opt = Adam(model, lr)
    history = {"train_loss": [], "val_acc": [], "seconds": []}
    for e in range(epochs):
        start, losses = time.perf_counter(), []
        for i in range(0, len(x), batch):
            idx = orders[e][i:i + batch]
            loss, grad = softmax_cross_entropy(model.forward(x[idx]), y[idx])
            model.backward(grad)
            opt.step()
            losses.append(loss)
        history["seconds"].append(time.perf_counter() - start)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_acc"].append(accuracy(model, x_val, y_val))
        print(f"  [NumPy] epoch {e + 1}: loss={history['train_loss'][-1]:.4f} val_acc={history['val_acc'][-1]:.4f} "
              f"({history['seconds'][-1]:.1f}s)")
    return history
