"""Các mô hình chuỗi của Chương 4 (PyTorch) và hàm đọc cổng LSTM / trạng thái ẩn RNN từng bước.

Mọi mô hình nhận đầu vào dạng [batch, số phiên, số đặc trưng] và trả về MỘT số cho mỗi mẫu:
lợi suất dự báo (bài hồi quy) hoặc logit của xác suất "tăng" (bài phân loại hướng).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

HIDDEN = 32


def set_forget_bias(lstm: nn.LSTM, value: float) -> None:
    """Khởi tạo bias cổng quên = value (PyTorch có hai vector bias cộng nhau nên mỗi vector giữ một nửa).

    Với value = 1, lúc đầu cổng quên ≈ σ(1) ≈ 0,73: mạng nghiêng về "giữ trí nhớ", giống mặc định của Keras.
    """
    H = lstm.hidden_size
    with torch.no_grad():
        for bias in (lstm.bias_ih_l0, lstm.bias_hh_l0):
            bias[H:2 * H] = value / 2


class RecurrentNet(nn.Module):
    """SimpleRNN, LSTM hoặc GRU một lớp: đọc hết cửa sổ, lấy trạng thái ẩn ở bước CUỐI rồi qua lớp tuyến tính."""

    def __init__(self, kind: str, n_features: int, hidden: int = HIDDEN, dropout: float = 0.1):
        super().__init__()
        layer = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.kind = kind
        self.rnn = layer(n_features, hidden, batch_first=True)
        if kind == "lstm":
            set_forget_bias(self.rnn, 1.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        states, _ = self.rnn(x)                 # states: [batch, số phiên, hidden] = h_1 ... h_T
        return self.head(states[:, -1]).squeeze(-1)


class CNN1D(nn.Module):
    """Hai lớp tích chập 1 chiều (lớp sau giãn cách 2) quét dọc trục thời gian; gộp trung bình toàn cửa sổ và bước cuối."""

    def __init__(self, n_features: int, channels: int = HIDDEN, kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=kernel // 2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=2 * (kernel // 2), dilation=2), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * channels, 1))

    def forward(self, x):
        z = self.conv(x.transpose(1, 2))        # Conv1d cần [batch, kênh, thời gian]
        return self.head(torch.cat([z.mean(dim=2), z[:, :, -1]], dim=1)).squeeze(-1)


class AttentionBlock(nn.Module):
    """Một khối Transformer (chuẩn hóa trước): self-attention nhiều đầu rồi mạng truyền thẳng, mỗi phần có nối tắt.

    Viết tay bằng scaled_dot_product_attention vì trên CPU nhanh gấp ~3 lần nn.TransformerEncoderLayer với mô hình nhỏ.
    """

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.proj = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        # softmax(Q Kᵀ / √d) V: mỗi phiên "nhìn" mọi phiên khác trong cửa sổ cùng lúc, không phải đi tuần tự như RNN
        attended = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(attended))
        return x + self.drop(self.mlp(self.norm2(x)))


class SmallTransformer(nn.Module):
    """Transformer encoder nhỏ: chiếu đặc trưng lên d chiều, cộng vị trí học được, 2 khối self-attention, lấy token cuối."""

    def __init__(self, n_features: int, window: int, d_model: int = HIDDEN, heads: int = 4, layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*[AttentionBlock(d_model, heads, dropout) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        z = self.blocks(self.embed(x) + self.position[:, -x.shape[1]:])
        return self.head(z[:, -1]).squeeze(-1)


MODEL_NAMES = {"rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU", "cnn": "CNN-1D", "transformer": "Transformer"}


def build(kind: str, n_features: int, window: int) -> nn.Module:
    """Tạo mô hình theo tên ngắn: rnn, lstm, gru, cnn, transformer."""
    if kind in ("rnn", "lstm", "gru"):
        return RecurrentNet(kind, n_features)
    if kind == "cnn":
        return CNN1D(n_features)
    if kind == "transformer":
        return SmallTransformer(n_features, window)
    raise ValueError(kind)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_keras_lstm(window: int, n_features: int, hidden: int = HIDDEN, seed: int = 0):
    """Cùng kiến trúc LSTM(32) → Dropout → Dense(1) viết bằng Keras để đối chiếu với PyTorch."""
    import keras

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input((window, n_features)), keras.layers.LSTM(hidden),
                              keras.layers.Dropout(0.1), keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0), loss="mse")
    return model


# ----------------------------------------------------------------------------------- đọc bên trong RNN / LSTM
@torch.no_grad()
def lstm_trace(lstm: nn.LSTM, x: np.ndarray) -> dict[str, np.ndarray]:
    """Chạy lại lớp nn.LSTM (lớp 0) TỪNG BƯỚC bằng đúng công thức LSTM trong báo cáo và trả về giá trị mọi cổng.

    x: [số bước, số đặc trưng]. PyTorch xếp 4 khối trọng số theo thứ tự (i, f, g, o).
    Kết quả: i, f, g, o, c, h, mỗi mảng [số bước, hidden].
    """
    W, U = lstm.weight_ih_l0, lstm.weight_hh_l0
    b = lstm.bias_ih_l0 + lstm.bias_hh_l0
    H = U.shape[1]
    h, c = torch.zeros(H), torch.zeros(H)
    out = {k: [] for k in "ifgoch"}
    for xt in torch.as_tensor(x, dtype=torch.float32):
        z = W @ xt + U @ h + b
        i, f = torch.sigmoid(z[:H]), torch.sigmoid(z[H:2 * H])
        g, o = torch.tanh(z[2 * H:3 * H]), torch.sigmoid(z[3 * H:])
        c = f * c + i * g                  # ô nhớ: giữ phần cũ theo cổng quên, ghi phần mới theo cổng vào
        h = o * torch.tanh(c)              # trạng thái ẩn: phần ô nhớ được cổng ra cho phép đi ra ngoài
        for k, v in zip("ifgoch", (i, f, g, o, c, h)):
            out[k].append(v.clone())
    return {k: torch.stack(v).numpy() for k, v in out.items()}


@torch.no_grad()
def rnn_trace(rnn: nn.RNN, x: np.ndarray) -> np.ndarray:
    """Trạng thái ẩn h_t của SimpleRNN qua từng bước: h_t = tanh(W x_t + U h_{t-1} + b). Trả về [số bước, hidden]."""
    W, U = rnn.weight_ih_l0, rnn.weight_hh_l0
    b = rnn.bias_ih_l0 + rnn.bias_hh_l0
    h, states = torch.zeros(U.shape[0]), []
    for xt in torch.as_tensor(x, dtype=torch.float32):
        h = torch.tanh(W @ xt + U @ h + b)
        states.append(h.clone())
    return torch.stack(states).numpy()
