"""Sinh và chạy notebook Chương 4: notebooks/tieuluan/ch4_rnn_lstm.ipynb

Notebook nạp dữ liệu và kết quả đã lưu (không huấn luyện lại toàn bộ), chỉ huấn luyện một LSTM nhỏ để minh họa.
Chạy:  python -m tieuluan.ch4_rnn.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch4_rnn_lstm.ipynb"

CELLS = [
    ("md", """
# Chương 4 – Mạng nơ-ron hồi quy RNN và LSTM

Notebook đi lại từng bước của Chương 4 trên dữ liệu giá cổ phiếu thật (2015 – 12/2026) và bài toán nhớ xa tổng hợp.

| Phần | Nội dung | Câu hỏi thi |
|---|---|---|
| 1 | Dữ liệu 19 mã, chia theo thời gian, cửa sổ trượt | 18 |
| 2 | Trạng thái ẩn của SimpleRNN tính tay từng bước | 15 |
| 3 | Tiêu biến / bùng nổ gradient: đo ∂L/∂hₜ theo bước thời gian | 16 |
| 4 | Cổng LSTM và ô nhớ trên chuỗi S&P 500 thật | 17 |
| 5 | Huấn luyện thử một LSTM nhỏ | 17, 18 |
| 6 | Kết quả so sánh 5 kiến trúc với baseline, kiểm định ý nghĩa | 18 |

Toàn bộ thí nghiệm đầy đủ chạy bằng `python -m tieuluan.ch4_rnn.experiments` và `python -m tieuluan.ch4_rnn.memory`;
notebook chỉ đọc lại kết quả đã lưu trong `results/tieuluan/ch4_rnn/` nên chạy trong vài phút.
"""),
    ("md", """
## 1. Dữ liệu: 19 chuỗi giá ngày

Bảng `data/processed/stocks_daily_2015_2026.csv` (tạo bởi `tieuluan/ch4_rnn/data.py` từ Yahoo Finance) có một dòng cho mỗi
mã × phiên. Ô dưới đọc bảng và in thống kê mô tả từng mã: lợi suất trung bình năm, biến động năm, **tự tương quan bậc 1**
(lợi suất hôm nay có liên quan tới hôm qua không) và tỉ lệ phiên tăng.
"""),
    ("code", """
import json
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(3)

from tieuluan.ch4_rnn import data as D

prices = D.load_prices()
print(f"{len(prices):,} dòng, {prices.ticker.nunique()} mã, từ {prices.date.min().date()} đến {prices.date.max().date()}")
D.summary_table(prices).round(3)
"""),
    ("md", """
**Cửa sổ trượt và chia theo thời gian.** Mỗi mẫu là 60 phiên gần nhất của một mã, mỗi phiên 4 đặc trưng (lợi suất log,
biên độ cao–thấp, đóng/mở, khối lượng so với trung bình 20 phiên), đã chuẩn hóa bằng thống kê **của tập train**.
Nhãn là lợi suất phiên kế tiếp. Train: nhãn đến hết 2022; validation: 2023–2024; test: 2025 đến phiên gần nhất.
"""),
    ("code", """
splits = D.make_splits()
for name, sp in splits.items():
    print(f"{name:5s}: X {sp.X.shape}, nhãn từ {sp.meta.date.min().date()} đến {sp.meta.date.max().date()}, "
          f"tỉ lệ tăng {sp.up.mean():.3f}, độ lệch chuẩn lợi suất {sp.y.std() * 100:.2f}%")
sample = splits["test"]
print("Mẫu test đầu tiên:", sample.meta.iloc[0][["ticker", "input_end", "date", "target"]].to_dict())
"""),
    ("md", """
## 2. Trạng thái ẩn của SimpleRNN (Câu 15)

SimpleRNN cập nhật trạng thái ẩn theo công thức hₜ = tanh(W xₜ + U hₜ₋₁ + b). Hàm `rnn_trace` tính đúng công thức này
từng bước bằng tay với trọng số của mô hình đã huấn luyện; ta đối chiếu với lớp `nn.RNN` của PyTorch để thấy hai cách
cho cùng kết quả. Chuỗi đầu vào là 60 phiên S&P 500 kết thúc ngày 30/04/2025 (có cú sập đầu tháng 4/2025).
"""),
    ("code", """
from tieuluan.ch4_rnn.inspect_states import load_recurrent, real_window
from tieuluan.ch4_rnn.models import lstm_trace, rnn_trace

frame, Z = real_window()                       # 60 phiên S&P 500, đã chuẩn hóa
rnn = load_recurrent("rnn")
h_by_hand = rnn_trace(rnn.rnn, Z)              # [60 bước, 32 đơn vị]
with torch.no_grad():
    h_torch = rnn.rnn(torch.from_numpy(Z[None]))[0][0].numpy()
print("Sai khác lớn nhất giữa tính tay và nn.RNN:", np.abs(h_by_hand - h_torch).max())
print("h_t của 4 đơn vị đầu trong 5 phiên quanh cú sập:")
pd.DataFrame(h_by_hand[40:47, :4], index=frame.date.dt.date[40:47], columns=[f"h[{j}]" for j in range(4)]).round(3)
"""),
    ("md", """
Hình dưới đặt lợi suất từng phiên (trên) cạnh bản đồ nhiệt của hₜ (dưới): mỗi cột là một phiên, mỗi hàng một đơn vị ẩn,
đỏ là giá trị dương, xanh là giá trị âm. Quanh cú sập đầu tháng 4/2025 nhiều đơn vị đổi dấu rồi mới trở lại dần.
"""),
    ("code", """
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
axes[0].bar(range(60), frame.ret * 100); axes[0].set_ylabel("Lợi suất (%)")
axes[1].imshow(h_by_hand.T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1); axes[1].set_ylabel("Đơn vị ẩn")
axes[1].set_xlabel("Phiên trong cửa sổ"); plt.show()
"""),
    ("md", """
## 3. Tiêu biến và bùng nổ gradient (Câu 16)

Bài toán tổng hợp: bước đầu là một trong 4 ký hiệu, T − 1 bước sau là ký hiệu nhiễu; ở bước cuối mạng phải nói lại ký hiệu
đầu. Hàm `gradient_profile` chạy mạng từng bước, giữ lại mọi hₜ và đo ‖∂L/∂hₜ‖: nếu giá trị ở bước 1 nhỏ hơn bước T
hàng chục bậc thì tín hiệu học từ bước 1 gần như bằng 0 (tiêu biến). RNN ReLU với ma trận hồi quy 1,05·I minh họa
trường hợp ngược lại (bùng nổ).
"""),
    ("code", """
from tieuluan.ch4_rnn.memory import GAIN, MemoryNet, gradient_profile
from tieuluan.ch4_rnn.train import set_seed

T = 50
for kind, gain in (("rnn", None), ("lstm", None), ("lstm_fb", None), ("gru", None), ("relu_rnn", GAIN)):
    set_seed(0)
    prof = gradient_profile(MemoryNet(kind, recurrent_gain=gain), T)
    print(f"{kind:9s} lúc khởi tạo: ‖∂L/∂h_T‖ = {prof[-1]:.2e},  ‖∂L/∂h_1‖ = {prof[0]:.2e},  tỉ số = {prof[0] / prof[-1]:.1e}")
"""),
    ("md", """
**Huấn luyện thử ở quy mô nhỏ.** Hai LSTM chỉ khác độ lệch khởi tạo của cổng quên: b_f = 1 (mặc định của Keras, σ(1) ≈ 0,73)
và b_f = 4 (σ(4) ≈ 0,98). Ta huấn luyện cả hai tối đa 300 bước trên chuỗi dài T = 50 (khoảng 10 giây mỗi mạng) để thấy
khác biệt ngay trong notebook. Đoán bừa đúng 25%.
"""),
    ("code", """
from tieuluan.ch4_rnn.memory import accuracy, train_memory

for kind in ("lstm", "lstm_fb"):
    run = train_memory(kind, T=50, seed=0, steps=300)
    print(f"{kind:8s}: loss {run['loss'][0]:.3f} -> {np.mean(run['loss'][-20:]):.3f}, độ chính xác trên chuỗi mới = {run['accuracy']:.1%}")
"""),
    ("md", """
Kết quả đầy đủ (6 độ dài chuỗi, 4 kiến trúc, 2 hạt giống, mô hình đã huấn luyện) được lưu trong `memory.json`:
độ chính xác theo độ dài và tỉ số gradient sau huấn luyện.
"""),
    ("code", """
memory = json.loads(open("results/tieuluan/ch4_rnn/memory.json", encoding="utf-8").read())
acc = pd.DataFrame(memory["accuracy"]).groupby(["model", "T"]).accuracy.mean().unstack("T")
display(acc.round(3))
g = memory["gradients"]
pd.DataFrame({phase: {k: v[0] / v[-1] for k, v in g[phase].items()} for phase in ("init", "trained")}).map(lambda x: f"{x:.1e}")
"""),
    ("md", """
**Cắt chuẩn gradient.** RNN ReLU với ma trận hồi quy 1,05·I có gradient nhân lên khoảng 1,05 mỗi bước, nên bùng nổ. Ta huấn luyện
nó 60 bước bằng SGD, một lần không cắt và một lần cắt chuẩn gradient về 1, rồi so sánh chuẩn gradient lớn nhất và loss.
"""),
    ("code", """
for name, clip in (("không cắt", None), ("cắt c = 1", 1.0)):
    run = train_memory("relu_rnn", T=30, seed=0, steps=60, lr=0.01, clip=clip, optimizer="sgd", recurrent_gain=GAIN)
    finite = [x for x in run["grad_norm"] if np.isfinite(x)]
    print(f"{name:10s}: chuẩn gradient lớn nhất = {max(finite):.2e}, loss cuối = {np.mean(run['loss'][-10:]):.3f}")
"""),
    ("md", """
## 4. Cổng LSTM và ô nhớ trên chuỗi thật (Câu 17)

`lstm_trace` tính lại LSTM từng bước theo đúng bốn phương trình cổng: fₜ (quên), iₜ (vào), gₜ (ứng viên), oₜ (ra), rồi
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ và hₜ = oₜ ⊙ tanh(cₜ). Ta xem trung bình các cổng trước, trong và sau cú sập 04/04/2025.
"""),
    ("code", """
lstm = load_recurrent("lstm")
gates = lstm_trace(lstm.rnn, Z)
with torch.no_grad():
    h_torch = lstm.rnn(torch.from_numpy(Z[None]))[0][0].numpy()
print("Sai khác lớn nhất giữa tính tay và nn.LSTM:", np.abs(gates["h"] - h_torch).max())
table = pd.DataFrame({k: gates[k].mean(axis=1) for k in "fio"}, index=frame.date.dt.date)
table["|c| TB"] = np.abs(gates["c"]).mean(axis=1)
table.iloc[38:50].round(3)
"""),
    ("md", """
**Ô nhớ giữ thông tin lâu hơn trạng thái ẩn của SimpleRNN.** Hệ số tự tương quan bậc 1 (giá trị hôm nay giống hôm qua tới
đâu) của cₜ trong LSTM cao hơn hẳn của hₜ trong SimpleRNN: cú sốc được "ghi" vào ô nhớ và mờ dần qua nhiều phiên.
"""),
    ("code", """
def lag1(a):
    return np.mean([np.corrcoef(a[1:, j], a[:-1, j])[0, 1] for j in range(a.shape[1])])
print(f"Tự tương quan bậc 1: c_t (LSTM) = {lag1(gates['c']):.2f}, h_t (LSTM) = {lag1(gates['h']):.2f}, "
      f"h_t (SimpleRNN) = {lag1(h_by_hand):.2f}")
"""),
    ("md", """
## 5. Huấn luyện thử một LSTM nhỏ

Để thấy vòng huấn luyện (Adam, cắt gradient, dừng sớm theo validation) hoạt động, ta huấn luyện một LSTM trên 6.000 mẫu
train ngẫu nhiên trong tối đa 3 epoch. Đích là lợi suất phiên kế tiếp đã chuẩn hóa. Loss validation gần như không giảm:
đó chính là phát hiện chính của chương — chuỗi giá quá khứ chứa rất ít thông tin về lợi suất ngày mai.
"""),
    ("code", """
from tieuluan.ch4_rnn.models import build
from tieuluan.ch4_rnn.train import fit, predict
from tieuluan.ch4_rnn.stats import regression_metrics

rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(splits["train"]), 6000, replace=False))
tr, va, te = splits["train"], splits["val"], splits["test"]
model = build("lstm", 4, 60)
res = fit(model, tr.X[idx], tr.y_z[idx], va.X, va.y_z, "regression", epochs=3, patience=2)
print("Loss train theo epoch:", np.round(res.history["train"], 4), "| loss val:", np.round(res.history["val"], 4))
pred = te.meta.mu.to_numpy() + te.meta.sd.to_numpy() * predict(model, te.X)
print("LSTM nhỏ trên test:", {k: round(v, 4) for k, v in regression_metrics(te.y, pred).items()})
print("Dự báo 0 trên test:", {k: v for k, v in regression_metrics(te.y, np.zeros(len(te.y))).items()})
"""),
    ("md", """
## 6. Kết quả đầy đủ và kiểm định ý nghĩa (Câu 18)

`stocks.json` chứa kết quả của 5 kiến trúc sâu (mỗi kiến trúc 3 hạt giống, dự báo = trung bình), các baseline và
LSTM viết bằng Keras. R² ngoài mẫu = 1 − SSE(mô hình)/SSE(dự báo 0): dương nghĩa là tốt hơn dự báo "ngày mai lợi suất bằng 0".
Kiểm định Diebold–Mariano trả lời: chênh lệch sai số có khác 0 một cách có ý nghĩa thống kê không?
"""),
    ("code", """
stocks = json.loads(open("results/tieuluan/ch4_rnn/stocks.json", encoding="utf-8").read())
reg = pd.DataFrame({name: {"RMSE (%)": r["test"]["rmse"], "R2 ngoài mẫu (%)": 100 * r["test"]["r2_oos"],
                           "p DM so với 0": r.get("dm_vs_zero", {}).get("p_value")}
                    for name, r in stocks["regression"].items()}).T
reg.round(4)
"""),
    ("md", """
Bài toán phụ: dự đoán ngày mai tăng hay giảm. So sánh độ chính xác với **lớp đa số** (luôn đoán "tăng") và ROC-AUC;
khoảng tin cậy 95% và p lấy từ bootstrap theo khối.
"""),
    ("code", """
direction = pd.DataFrame({name: {"Độ chính xác": r["test"]["accuracy"], "ROC-AUC": r["test"]["auc"],
                                 "CI 95% dưới": r["vs_majority"]["ci95"][0], "CI 95% trên": r["vs_majority"]["ci95"][1],
                                 "p so với lớp đa số": r["vs_majority"]["p_value"]}
                          for name, r in stocks["direction"].items()}).T
direction.round(4)
"""),
    ("md", """
Tự kiểm tra lại kiểm định DM từ tệp dự báo đã lưu (`test_predictions.csv`), cho LSTM so với dự báo 0:
"""),
    ("code", """
from tieuluan.ch4_rnn.stats import diebold_mariano
p = pd.read_csv("results/tieuluan/ch4_rnn/test_predictions.csv", parse_dates=["date"])
y = p.actual_return.to_numpy()
print(diebold_mariano((p["reg::LSTM"].to_numpy() - y) ** 2, y ** 2, p.date))
print(json.dumps(json.loads(open("results/tieuluan/ch4_rnn/summary.json", encoding="utf-8").read()), ensure_ascii=False, indent=1))
"""),
    ("md", """
## 7. LSTM sáu lớp, ba cách cài, ba bộ dữ liệu

Mạng `f = D6 ∘ R ∘ D5 ∘ last ∘ LSTM4 ∘ LSTM3 ∘ LSTM2 ∘ R ∘ D1` được viết bằng NumPy (`numpy_lstm.py`), Keras và PyTorch.
Ô dưới kiểm tra BPTT tự viết bằng đạo hàm số, cho một lô đường huyết đi qua từng hàm, rồi đọc kết quả trên ba bộ:
đường huyết CGMacros, PM2.5 Hà Nội và 19 mã cổ phiếu (`exp_deep.py`). Điểm kỹ năng bằng 0 là ngang mốc ngây thơ, bằng 1 là hoàn hảo.
"""),
    ("code", """
from IPython.display import Image, display
from tieuluan.ch4_rnn.data_series import cgm_dataset
from tieuluan.ch4_rnn.numpy_lstm import DeepLSTM, gradient_check
print("Kiểm tra gradient:", gradient_check())
cgm = cgm_dataset()
net, a = DeepLSTM(1), cgm["train"]["X"][:4].astype(np.float64)
print("x".ljust(9), a.shape)
for layer in net.layers:
    a = layer.forward(a)
    print(type(layer).__name__.ljust(9), a.shape)
print("Tổng tham số:", net.n_params())
for name in ("cgm", "pm25", "stocks"):
    res = json.loads(open(f"results/tieuluan/ch4_rnn/deep_{name}.json", encoding="utf-8").read())
    print(name)
    display(pd.DataFrame({**res["runs"], **res["baselines"]}).T[["rmse", "mae", "skill", "seconds"]].round(3))
display(Image("figures/tieuluan/ch4_rnn/ch4_deep_forecast.png", width=900))
"""),
    ("md", """
## Câu hỏi thi và ô tương ứng

| Câu | Nội dung | Phần notebook | Mục báo cáo |
|---|---|---|---|
| 15 | RNN, trạng thái ẩn, lan truyền thông tin | 2 | 4.2 |
| 16 | Tiêu biến / bùng nổ gradient | 3 | 4.3 |
| 17 | Kiến trúc LSTM, các cổng, ô nhớ | 4, 5 | 4.4 |
| 18 | So sánh RNN, LSTM, CNN; vì sao dùng cho chuỗi cổ phiếu | 1, 6 | 4.6–4.9 |
"""),
]


if __name__ == "__main__":
    print(build_notebook(CELLS, OUT))
