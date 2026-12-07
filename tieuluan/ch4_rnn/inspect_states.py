"""Nhìn vào bên trong mạng đã huấn luyện trên một chuỗi giá thật (Câu 15 và 17).

Lấy cửa sổ 60 phiên của S&P 500 kết thúc ngày 30/04/2025 (có cú sập đầu tháng 4/2025 do công bố thuế quan),
cho LSTM và SimpleRNN đã huấn luyện ở bài hồi quy đọc từng phiên, ghi lại:
- SimpleRNN: trạng thái ẩn h_t (32 số) sau mỗi phiên;
- LSTM: cổng quên f_t, cổng vào i_t, cổng ra o_t, ứng viên g_t, ô nhớ c_t và trạng thái ẩn h_t.

Chạy:  python -m tieuluan.ch4_rnn.inspect_states   (cần mô hình đã lưu bởi experiments.py)
"""

from __future__ import annotations

import json

import numpy as np
import torch

from common.paths import MODELS, RESULTS
from tieuluan.ch4_rnn import data as D
from tieuluan.ch4_rnn.models import RecurrentNet, lstm_trace, rnn_trace

OUT = RESULTS / "tieuluan" / "ch4_rnn"
MODEL_DIR = MODELS / "tieuluan" / "ch4_rnn"
TICKER, END_DATE = "^GSPC", "2025-04-30"


def real_window(ticker: str = TICKER, end: str = END_DATE, window: int = D.WINDOW):
    """Bảng đặc trưng (chưa chuẩn hóa) và ma trận đã chuẩn hóa của `window` phiên kết thúc ngày `end`."""
    prices = D.load_prices()
    f = D.add_features(prices[prices.ticker == ticker])
    Z, _ = D.normalize(f)
    last = int(np.flatnonzero(f.date <= end)[-1])
    rows = slice(last - window + 1, last + 1)
    return f.iloc[rows].reset_index(drop=True), Z[rows]


def load_recurrent(kind: str) -> RecurrentNet:
    net = RecurrentNet(kind, len(D.FEATURES))
    net.load_state_dict(torch.load(MODEL_DIR / f"stock_regression_{kind}.pt"))
    return net.eval()


def main() -> dict:
    frame, Z = real_window()
    lstm, rnn = load_recurrent("lstm"), load_recurrent("rnn")
    gates = lstm_trace(lstm.rnn, Z)
    hidden_rnn = rnn_trace(rnn.rnn, Z)
    with torch.no_grad():                                # đối chiếu: chạy tay phải khớp nn.LSTM / nn.RNN của PyTorch
        x = torch.from_numpy(Z[None])
        gap_lstm = float(np.abs(lstm.rnn(x)[0][0].numpy() - gates["h"]).max())
        gap_rnn = float(np.abs(rnn.rnn(x)[0][0].numpy() - hidden_rnn).max())
    result = {
        "ticker": TICKER, "dates": frame.date.dt.strftime("%Y-%m-%d").tolist(),
        "close": frame.close.tolist(), "ret": frame.ret.tolist(),
        "lstm": {k: v.tolist() for k, v in gates.items()}, "rnn_h": hidden_rnn.tolist(),
        "check_max_abs_diff": {"lstm_vs_pytorch": gap_lstm, "rnn_vs_pytorch": gap_rnn},
    }
    (OUT / "states.json").write_text(json.dumps(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    r = main()
    print(r["check_max_abs_diff"])
