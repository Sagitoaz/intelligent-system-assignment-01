"""Đổi SỐ LỚP của MLP và LSTM, giữ nguyên dữ liệu và cách huấn luyện, để biết thêm lớp có giúp không (Bảng 2.10, Hình 2.8 của báo cáo).

- MLP: 0–8 lớp ẩn trên BRFSS 2025, đúng quy trình train/train_dl.py (14 epoch, giữ epoch có AUC validation cao nhất).
- LSTM: 1–4 lớp LSTM trên CGMacros, đúng quy trình tieuluan/ch4_rnn/exp_deep.py (10 epoch, lấy epoch cuối), bản PyTorch.
Mỗi cấu hình chạy với 3 hạt giống khởi tạo; tập kiểm tra không dùng để chọn gì. Không ghi đè mô hình đang triển khai.

Chạy từng hạt giống (có thể chạy song song), rồi gộp:
    python -m project01.report.depth_experiment mlp 42      # tương tự: 7, 1; và lstm 42, 7, 1
    python -m project01.report.depth_experiment merge       # -> results/project01/depth.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from common.paths import RESULTS

OUT = RESULTS / "project01"
SEEDS = [42, 7, 1]
MLP_HIDDEN = [[], [128], [128, 64], [128, 64, 32], [128, 64, 64, 32, 32], [128, 128, 64, 64, 64, 32, 32, 32]]
LSTM_LAYERS = [1, 2, 3, 4]


def part(kind: str, seed: int):
    return OUT / f"depth_part_{kind}_{seed}.json"


def run_mlp(seed: int) -> list[dict]:
    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    from project01.train import brfss, train_dl as T
    torch.set_num_threads(2)
    X, y, _ = brfss.load(2025)
    a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)        # cùng cách chia với mô hình đang dùng
    mean, std = a.mean(axis=0), a.std(axis=0) + 1e-6
    f, v, yf, yv = train_test_split((a - mean) / std, ya, test_size=0.15, random_state=42, stratify=ya)
    test, rows = torch.tensor((b - mean) / std), []
    T.SEED = seed                                                                            # chỉ đổi khởi tạo và thứ tự lô
    for hidden in MLP_HIDDEN:
        def build(n, hidden=hidden):
            seq = []
            for i, u in enumerate(hidden):
                seq += [torch.nn.Linear(n, u), torch.nn.ReLU()] + ([torch.nn.Dropout((0.15, 0.1)[i])] if i < 2 else [])
                n = u
            return torch.nn.Sequential(*seq, torch.nn.Linear(n, 3))
        T.build_model = build
        net, _, epoch, seconds = T.fit(f, yf, v, yv)
        with torch.no_grad():
            p = torch.softmax(net(test), 1).numpy()
        rows.append(dict(hidden=hidden, layers=len(hidden) + 1, n_params=sum(w.numel() for w in net.parameters()), best_epoch=epoch,
                         seconds=seconds, score=float(roc_auc_score(yb, p, multi_class="ovr"))))
        print("==", rows[-1], flush=True)
    return rows


def run_lstm(seed: int) -> list[dict]:
    import torch
    from torch import nn

    from tieuluan.ch4_rnn import exp_deep as E
    torch.set_num_threads(2)
    d = E.load("cgm")
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(d["train"]["y"])) for _ in range(E.EPOCHS["cgm"])]
    H, rows = E.HIDDEN, []

    class Net(nn.Module):
        """Cùng khuôn với mạng sáu lớp của Chương 4: Dense, k lớp LSTM, hai Dense."""

        def __init__(self, k: int):
            super().__init__()
            self.first, self.mid, self.last = nn.Linear(1, H), nn.Linear(H, H // 2), nn.Linear(H // 2, 1)
            self.lstms = nn.ModuleList(nn.LSTM(H, H, batch_first=True) for _ in range(k))
            for m in self.lstms:                                # khóa một trong hai vector bias, như exp_deep.torch_deep
                nn.init.zeros_(m.bias_hh_l0)
                m.bias_hh_l0.requires_grad_(False)

        def forward(self, x):
            h = torch.relu(self.first(x))
            for m in self.lstms:
                h, _ = m(h)
            return self.last(torch.relu(self.mid(h[:, -1])))[:, 0]

    for k in LSTM_LAYERS:
        torch.manual_seed(seed)
        net = Net(k)
        z, _, seconds = E.run_torch(net, d, orders)
        s = E.score(d["test"]["y_raw"], E.restore(d, "test", z), d["test"]["last"])
        rows.append(dict(lstm=k, layers=k + 3, n_params=sum(w.numel() for w in net.parameters() if w.requires_grad), seconds=round(seconds, 1),
                         score=s["rmse"]))
        print("==", rows[-1], flush=True)
    return rows


def merge() -> None:
    out = {"seeds": SEEDS}
    for kind in ("mlp", "lstm"):
        runs = [json.loads(part(kind, s).read_text(encoding="utf-8")) for s in SEEDS]
        out[kind] = []
        for rows in zip(*runs):
            v = [r["score"] for r in rows]
            keep = {k: x for k, x in rows[0].items() if k not in ("score", "seconds", "best_epoch")}
            out[kind].append({**keep, "scores": v, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                              "seconds": float(np.mean([r["seconds"] for r in rows]))})
    (OUT / "depth.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for kind in ("mlp", "lstm"):
        for s in SEEDS:
            part(kind, s).unlink()
        for r in out[kind]:
            print(kind, r["layers"], "lớp", r["n_params"], round(r["mean"], 4), "±", round(r["std"], 4), round(r["seconds"], 1), "s")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        kind, seed = sys.argv[1], int(sys.argv[2])
        part(kind, seed).write_text(json.dumps({"mlp": run_mlp, "lstm": run_lstm}[kind](seed)), encoding="utf-8")
