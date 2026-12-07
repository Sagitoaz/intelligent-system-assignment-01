"""Thí nghiệm nhớ xa trên dữ liệu tổng hợp: tiêu biến và bùng nổ gradient (Câu 16), cổng LSTM khi phải nhớ (Câu 17).

Bài toán "nhớ ký hiệu đầu tiên": bước 1 là một trong 4 ký hiệu (mã one-hot) kèm cờ đánh dấu; T − 1 bước sau là
ký hiệu ngẫu nhiên gây nhiễu. Ở bước cuối mạng phải nói lại ký hiệu ĐẦU TIÊN. Đoán bừa đúng 25%.
Muốn làm được, thông tin của bước 1 phải sống sót qua T − 1 lần cập nhật trạng thái, và khi huấn luyện, gradient
từ bước cuối phải đi ngược về tận bước 1. Tăng T là tăng độ khó một cách có kiểm soát.

Chạy:  python -m tieuluan.ch4_rnn.memory
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

from common.paths import MODELS, RESULTS
from tieuluan.ch4_rnn.models import lstm_trace, set_forget_bias
from tieuluan.ch4_rnn.train import set_seed

OUT = RESULTS / "tieuluan" / "ch4_rnn"
MODEL_DIR = MODELS / "tieuluan" / "ch4_rnn"
SYMBOLS, HIDDEN = 4, 32
LENGTHS = [5, 10, 20, 50, 100, 200]
STEPS, LR = 4000, 3e-3        # số bước tối đa và tốc độ học của Adam cho bài nhớ ký hiệu đầu
FORGET_BIAS_HIGH = 4.0   # σ(4) ≈ 0,98: cổng quên khởi tạo thiên hẳn về "giữ"
KINDS = {"rnn": "SimpleRNN", "lstm": "LSTM", "gru": "GRU", "lstm_fb": "LSTM (b_f = 4)"}
GAIN = 1.05      # RNN ReLU với ma trận hồi quy GAIN·I: mỗi bước nhân gradient với ~GAIN, sau T bước ~GAIN^T


def make_batch(n: int, T: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """n chuỗi dài T: kênh 0–3 là ký hiệu one-hot, kênh 4 là cờ "đây là bước đầu". Nhãn là ký hiệu ở bước đầu."""
    symbols = rng.integers(0, SYMBOLS, size=(n, T))
    x = np.zeros((n, T, SYMBOLS + 1), dtype=np.float32)
    x[np.arange(n)[:, None], np.arange(T)[None, :], symbols] = 1.0
    x[:, 0, SYMBOLS] = 1.0
    return torch.from_numpy(x), torch.from_numpy(symbols[:, 0])


class MemoryNet(nn.Module):
    """Một lớp hồi quy (RNN tanh, RNN ReLU, LSTM hoặc GRU) + lớp tuyến tính ra 4 lớp ở bước cuối."""

    def __init__(self, kind: str, hidden: int = HIDDEN, recurrent_gain: float | None = None, forget_bias: float = 1.0):
        super().__init__()
        if kind == "lstm_fb":                # LSTM có độ lệch cổng quên lớn; mọi chỗ khác xử lý như LSTM thường
            kind, forget_bias = "lstm", FORGET_BIAS_HIGH
        self.kind = kind
        if kind in ("rnn", "relu_rnn"):
            self.rnn = nn.RNN(SYMBOLS + 1, hidden, batch_first=True, nonlinearity="tanh" if kind == "rnn" else "relu")
        else:
            self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind](SYMBOLS + 1, hidden, batch_first=True)
        if kind == "lstm":                   # cổng quên khởi tạo nghiêng về "giữ" (σ(1) ≈ 0,73), như mặc định của Keras
            set_forget_bias(self.rnn, forget_bias)
        if recurrent_gain is not None:       # ma trận hồi quy = gain × I: mỗi bước nhân trạng thái với gain
            with torch.no_grad():
                self.rnn.weight_hh_l0.copy_(recurrent_gain * torch.eye(hidden))
        self.out = nn.Linear(hidden, SYMBOLS)

    def forward(self, x):
        states, _ = self.rnn(x)
        return self.out(states[:, -1])


def unroll(net: MemoryNet, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Chạy lớp hồi quy từng bước bằng công thức (cùng trọng số với nn.RNN/LSTM/GRU) và giữ lại mọi h_t.

    Mục đích: đọc được gradient ∂L/∂h_t ở MỌI bước, điều mà lớp nn.LSTM gộp sẵn không cho xem.
    """
    r = net.rnn
    W, U, b_i, b_h = r.weight_ih_l0, r.weight_hh_l0, r.bias_ih_l0, r.bias_hh_l0
    H = U.shape[1]
    h = torch.zeros(x.shape[0], H)
    c = torch.zeros_like(h)
    states = []
    for t in range(x.shape[1]):
        a, u = x[:, t] @ W.T + b_i, h @ U.T + b_h
        if net.kind == "rnn":
            h = torch.tanh(a + u)
        elif net.kind == "relu_rnn":
            h = torch.relu(a + u)
        elif net.kind == "lstm":
            z = a + u
            i, f, g, o = torch.sigmoid(z[:, :H]), torch.sigmoid(z[:, H:2 * H]), torch.tanh(z[:, 2 * H:3 * H]), torch.sigmoid(z[:, 3 * H:])
            c = f * c + i * g
            h = o * torch.tanh(c)
        else:                                                     # GRU, thứ tự khối của PyTorch: (r, z, n)
            reset, update = torch.sigmoid(a[:, :H] + u[:, :H]), torch.sigmoid(a[:, H:2 * H] + u[:, H:2 * H])
            n = torch.tanh(a[:, 2 * H:] + reset * u[:, 2 * H:])
            h = (1 - update) * n + update * h
        h.retain_grad()
        states.append(h)
    return net.out(h), states


def gradient_profile(net: MemoryNet, T: int, n: int = 256, seed: int = 123) -> list[float]:
    """Chuẩn trung bình của ∂L/∂h_t cho t = 1..T (L là entropy chéo ở bước cuối), tính trên n chuỗi."""
    x, y = make_batch(n, T, np.random.default_rng(seed))
    net.zero_grad()
    logits, states = unroll(net, x)
    nn.functional.cross_entropy(logits, y, reduction="sum").backward()   # tổng theo mẫu: chuẩn gradient của từng chuỗi
    return [float(h.grad.norm(dim=1).mean()) for h in states]


def accuracy(net: MemoryNet, T: int, n: int = 2000, seed: int = 999) -> float:
    x, y = make_batch(n, T, np.random.default_rng(seed))
    with torch.no_grad():
        return float((net(x).argmax(1) == y).float().mean())


def train_memory(kind: str, T: int, seed: int, steps: int = 2000, batch: int = 64, lr: float = 3e-3,
                 clip: float | None = 1.0, optimizer: str = "adam", recurrent_gain: float | None = None,
                 forget_bias: float = 1.0) -> dict:
    """Huấn luyện trên dữ liệu sinh mới mỗi bước; ghi loss và chuẩn gradient (trước khi cắt) theo bước.

    Cứ 100 bước kiểm tra trên 512 chuỗi mới; đạt ≥ 99% thì coi là đã giải xong và dừng (tiết kiệm thời gian CPU).
    """
    set_seed(seed)
    net = MemoryNet(kind, recurrent_gain=recurrent_gain, forget_bias=forget_bias)
    opt = (torch.optim.Adam(net.parameters(), lr=lr) if optimizer == "adam"
           else torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9))
    rng = np.random.default_rng(seed)
    losses, norms, start = [], [], time.perf_counter()
    for _ in range(steps):
        x, y = make_batch(batch, T, rng)
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(x), y)
        loss.backward()
        total = nn.utils.clip_grad_norm_(net.parameters(), clip if clip else float("inf"))
        opt.step()
        losses.append(loss.item())
        norms.append(float(total))
        if not np.isfinite(losses[-1]):
            break
        if len(losses) % 100 == 0 and accuracy(net, T, n=512, seed=len(losses)) >= 0.99:
            break
    return {"net": net, "loss": losses, "grad_norm": norms, "seconds": time.perf_counter() - start, "steps": len(losses),
            "accuracy": accuracy(net, T) if np.isfinite(losses[-1]) else float("nan")}


def run_kind(kind: str, seeds: tuple[int, ...]) -> list[dict]:
    """Huấn luyện một kiến trúc trên mọi độ dài T và mọi hạt giống. Lưu mô hình T=100 (hạt giống 0) để phân tích tiếp."""
    torch.set_num_threads(1)
    rows = []
    for T in LENGTHS:
        for seed in seeds:
            run = train_memory(kind, T, seed, steps=STEPS, lr=LR)
            rows.append({"model": KINDS[kind], "kind": kind, "T": T, "seed": seed, "accuracy": run["accuracy"],
                         "steps": run["steps"], "final_loss": float(np.mean(run["loss"][-50:])), "seconds": run["seconds"]})
            print(rows[-1], flush=True)
            if T == 100 and seed == 0:
                torch.save(run["net"].state_dict(), MODEL_DIR / f"memory_{kind}_T100.pt")
    return rows


def accuracy_vs_length(seeds=(0, 1)) -> list[dict]:
    """Độ chính xác trên chuỗi mới theo độ dài T cho SimpleRNN, LSTM, GRU và LSTM có b_f = 4 (bốn tiến trình song song, mỗi tiến trình một luồng)."""
    with ProcessPoolExecutor(max_workers=len(KINDS)) as pool:
        parts = list(pool.map(run_kind, KINDS, [tuple(seeds)] * len(KINDS)))
    return [row for part in parts for row in part]


def gradient_profiles(T: int = 100) -> dict:
    """∂L/∂h_t theo t lúc khởi tạo (trung bình 3 hạt giống) và sau huấn luyện (mô hình T=100 đã lưu)."""
    out = {"T": T, "init": {}, "trained": {}}
    for kind in list(KINDS) + ["relu_rnn"]:
        profiles = []
        for seed in range(3):
            set_seed(seed)
            profiles.append(gradient_profile(MemoryNet(kind, recurrent_gain=GAIN if kind == "relu_rnn" else None), T))
        out["init"][kind] = np.mean(profiles, axis=0).tolist()
    for kind in KINDS:
        net = MemoryNet(kind)
        net.load_state_dict(torch.load(MODEL_DIR / f"memory_{kind}_T100.pt"))
        out["trained"][kind] = gradient_profile(net, T)
    return out


def clipping_experiment(T: int = 30, steps: int = 500) -> dict:
    """Bùng nổ gradient: RNN ReLU với ma trận hồi quy 1,05·I, huấn luyện bằng SGD có / không cắt chuẩn gradient (c = 1)."""
    out = {"T": T, "gain": GAIN, "lr": 0.01}
    for name, clip in (("no_clip", None), ("clip_1", 1.0)):
        run = train_memory("relu_rnn", T, seed=0, steps=steps, lr=0.01, clip=clip, optimizer="sgd", recurrent_gain=GAIN)
        out[name] = {"loss": run["loss"], "grad_norm": run["grad_norm"], "accuracy": run["accuracy"],
                     "steps_done": len(run["loss"])}
        print(name, len(run["loss"]), run["accuracy"], max(run["grad_norm"]), flush=True)
    return out


def memory_gates(T: int = 100, kind: str = "lstm_fb") -> dict:
    """Giá trị cổng LSTM (đã huấn luyện, T=100) trên một chuỗi: cổng vào mở ở bước 1, cổng quên giữ ~1 về sau."""
    net = MemoryNet(kind)
    net.load_state_dict(torch.load(MODEL_DIR / f"memory_{kind}_T{T}.pt"))
    x, y = make_batch(1, T, np.random.default_rng(7))
    trace = lstm_trace(net.rnn, x[0].numpy())
    # đơn vị nhớ: những đơn vị có ô nhớ c_t gần như không đổi suốt chuỗi và lớn ở cuối
    keep = np.argsort(-np.abs(trace["c"][-1]))[:6]
    return {"kind": kind, "symbol": int(y[0]), "predicted": int(net(x).argmax(1)[0]), "units": keep.tolist(),
            **{k: v.tolist() for k, v in trace.items()}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    start = time.perf_counter()
    result = {"lengths": LENGTHS, "accuracy": accuracy_vs_length(),
              "config": {"hidden": HIDDEN, "max_steps": STEPS, "lr": LR, "batch": 64, "clip": 1.0, "seeds": 2, "forget_bias": 1.0, "forget_bias_high": FORGET_BIAS_HIGH, "gain": GAIN,
                         "stop_at": 0.99}}
    result["gradients"] = gradient_profiles()
    result["clipping"] = clipping_experiment()
    result["gates"] = memory_gates()
    result["seconds"] = time.perf_counter() - start
    (OUT / "memory.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("xong", round(result["seconds"]), "giây")


if __name__ == "__main__":
    main()
