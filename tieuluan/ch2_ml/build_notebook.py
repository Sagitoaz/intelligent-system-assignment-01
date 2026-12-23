"""Sinh và chạy notebook Chương 2: notebooks/tieuluan/ch2_hoc_may.ipynb

Notebook nạp kết quả và mô hình đã lưu (results/, models/), chỉ huấn luyện lại các phiên bản nhỏ để minh họa,
nên chạy xong trong vài phút. Cần chạy trước các thí nghiệm: exp_house, exp_diabetes, exp_mlp, exp_deep, exp_training, deploy.
Chạy:  python -m tieuluan.ch2_ml.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch2_hoc_may.ipynb"

CELLS = [
    ("md", """
# Chương 2 – Các kỹ thuật học máy và học sâu cơ bản

Notebook đi lại các bước của Chương 2 trên hai bộ dữ liệu công khai:

- **Giá nhà Hoa Kỳ** (USA Real Estate, realtor.com, hơn 2,2 triệu tin đăng) – bài toán **hồi quy**;
- **Tiểu đường** (CDC BRFSS 2025, kiểm định thêm trên BRFSS 2024) – bài toán **phân loại** mất cân bằng lớp.

| Phần | Nội dung | Câu hỏi thi |
|---|---|---|
| 1 | Dữ liệu và làm sạch | 1, 2 |
| 2 | Đặc trưng: mã hóa mục tiêu cho mã bưu chính | 2 |
| 3 | Hồi quy giá nhà: so sánh mô hình, kiểm định theo thời gian | 3 |
| 4 | Mạng nơ-ron viết bằng NumPy: lan truyền tiến, ngược, kiểm tra gradient | 4, 5 |
| 5 | Một MLP, ba cách cài: NumPy, PyTorch, Keras | 5 |
| 6 | Hàm mất mát MSE, BCE, CCE | 6 |
| 7 | Batch / SGD / mini-batch, tốc độ học | 7 |
| 8 | Quá khớp và chính quy hóa | 8 |
| 9 | Đánh giá phân loại: accuracy đánh lừa, ngưỡng | 9 |
| 10 | Triển khai: API FastAPI, độ trễ, trôi dữ liệu | 10 |

Các thí nghiệm đầy đủ (khoảng 20 phút CPU) nằm trong `tieuluan/ch2_ml/exp_*.py`; notebook này đọc kết quả của chúng
và chỉ chạy lại các phiên bản nhỏ để minh họa.
"""),
    ("md", """
## 0. Chuẩn bị

Nạp thư viện, giới hạn số luồng CPU, và đọc các tệp kết quả JSON do thí nghiệm ghi ra.
"""),
    ("code", """
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display

from tieuluan.ch2_ml.data import OUT, MODEL_DIR, HOUSE_CSV, load_brfss, split_diabetes, diabetes_matrices
from tieuluan.ch2_ml.models import (NumpyMLP, he_init, gradient_check, classification_metrics, best_f1_threshold,
                                    torch_mlp, torch_fit, torch_predict, set_threads)

set_threads(3)
pd.set_option("display.max_colwidth", 80)
R = {name: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
     for name in ("house", "diabetes", "deep_brfss", "deep_nhanes", "deep_house", "training", "deploy", "summary")}
FIG = "figures/tieuluan/ch2_ml/"
print("Đã nạp:", list(R))
"""),
    ("md", """
## 1. Dữ liệu và làm sạch (câu 1, 2)

**Giá nhà.** Đọc vài dòng đầu của tệp gốc. Cột `prev_sold_date` là ngày bán gần nhất: gần như toàn bộ rơi vào
2021–2022, nên dữ liệu phản ánh thị trường giai đoạn đó dù tệp được cập nhật năm 2024.
Bảng sau là số dòng còn lại sau từng bước làm sạch (hàm `clean_house`).
"""),
    ("code", """
display(pd.read_csv(HOUSE_CSV, nrows=5))
print("Năm của prev_sold_date (từ 2015):", R["house"]["info"]["prev_sold_years"])
pd.DataFrame(R["house"]["cleaning"])
"""),
    ("md", """
**Tiểu đường.** Mỗi dòng BRFSS là một người trả lời khảo sát. Nhãn `y = 1` khi đã được chẩn đoán tiểu đường.
Chỉ khoảng 15% người mắc: dữ liệu **mất cân bằng**. Hai cột huyết áp cao, cholesterol cao chỉ được hỏi ở năm lẻ,
nên trống hoàn toàn trong BRFSS 2024.
"""),
    ("code", """
split = split_diabetes()
print({k: len(getattr(split, k)) for k in ("train", "val", "test", "test2024")})
print("Tỉ lệ mắc (train 2025):", round(split.train["y"].mean(), 4), " | 2024:", round(split.test2024["y"].mean(), 4))
print("Tỉ lệ thiếu huyết áp cao: 2025 =", split.train["high_blood_pressure"].isna().mean().round(3),
      " 2024 =", split.test2024["high_blood_pressure"].isna().mean().round(3))
split.train.head()
"""),
    ("md", """
## 2. Đặc trưng: mã hóa mục tiêu (target encoding) cho mã bưu chính (câu 2)

Có gần 28 nghìn mã bưu chính, không thể one-hot. Ta thay mỗi mã bằng "mức giá điển hình của khu vực" theo công thức
(2.2) trong báo cáo: trung bình log(giá) của mã đó, **co** về trung bình của bang khi khu vực có ít căn (m = 20).
Ví dụ dưới tính tay cho ba khu vực giả định có 2, 20 và 2.000 căn.
"""),
    ("code", """
m, state_mean = 20, np.log(300_000)
for n, zip_mean in ((2, np.log(900_000)), (20, np.log(900_000)), (2000, np.log(900_000))):
    te = (n * zip_mean + m * state_mean) / (n + m)
    print(f"n = {n:5d}: giá điển hình sau khi co = {np.exp(te):,.0f} USD (trung bình riêng 900,000; bang 300,000)")
"""),
    ("md", """
## 3. Hồi quy giá nhà (câu 3)

Kết quả trên tập test (chia theo **căn nhà** để một căn không nằm ở cả train lẫn test). MAPE là sai số phần trăm
trung bình; R² tính trên log(giá).
"""),
    ("code", """
rows = [{"mô hình": k, "MAE (USD)": round(v["test"]["mae_usd"]), "MAPE": round(v["test"]["mape"], 3),
         "R² log": round(v["test"]["r2_log"], 3), "giây": v["fit_seconds"]} for k, v in R["house"]["models"].items()]
display(pd.DataFrame(rows))
display(Image(FIG + "ch2_house_scatter.png", width=420))
"""),
    ("md", """
**Kiểm định theo thời gian:** học trên giao dịch 10/2021–01/2022, kiểm tra trên 03–05/2022. Cột cuối là trung vị của
(giá dự báo / giá thật): nhỏ hơn 1 nghĩa là mô hình định giá thấp, vì thị trường đang tăng nhanh.
Ô sau cũng dùng mô hình đã lưu để định giá một căn nhà.
"""),
    ("code", """
import joblib
rows = [{"mô hình": k, "MAPE": round(v["test"]["mape"], 3), "dự báo/thật (trung vị)": round(v["test"]["median_ratio"], 3)}
        for k, v in R["house"]["temporal"]["models"].items()]
display(pd.DataFrame(rows))

house = joblib.load(MODEL_DIR / "house_hgb.joblib")
one = pd.DataFrame([{"bed": 3, "bath": 2, "house_size": 1800, "acre_lot": 0.2, "state": "Texas", "zip_code": 78701,
                     "city": "Austin", "status": "for_sale"}])
print("Giá dự báo:", round(float(np.exp(house["model"].predict(house["features"].transform(one))[0])), -3), "USD")
"""),
    ("md", """
## 4. Mạng nơ-ron viết bằng NumPy (câu 4, 5)

`NumpyMLP` cài đúng các công thức của báo cáo: lan truyền tiến (2.5), δ ở lớp ra = p − y (2.9), truyền ngược (2.7),
gradient (2.8). Trước hết là **ví dụ tính tay** một nơ-ron, sau đó **kiểm tra gradient**: so gradient lan truyền ngược
với gradient số (sai phân trung tâm). Sai số tương đối cỡ 1e-7 trở xuống nghĩa là cài đúng.
"""),
    ("code", """
x, w, b, y = 2.0, 0.5, -0.5, 1.0
z = w * x + b; p = 1 / (1 + np.exp(-z)); loss = -np.log(p)
delta = p - y                                  # ∂L/∂z với sigmoid + BCE
w2, b2 = w - 0.1 * delta * x, b - 0.1 * delta  # một bước gradient descent, η = 0,1
p2 = 1 / (1 + np.exp(-(w2 * x + b2)))
print(f"p = {p:.3f}, L = {loss:.3f}, dL/dw = {delta * x:.3f} -> w = {w2:.4f}, L mới = {-np.log(p2):.3f}")
print("Kiểm tra gradient:", gradient_check())
"""),
    ("md", """
Mạng **sáu lớp có tham số** cho tiểu đường: 52 → 64 → 64 → 32 → 32 → 16 → 1, là hợp của các hàm
`f = σ ∘ L6 ∘ R ∘ L5 ∘ R ∘ L4 ∘ R ∘ L3 ∘ R ∘ L2 ∘ R ∘ L1` (L: tuyến tính, R: ReLU, σ: sigmoid).
Ô dưới đếm tham số từng lớp, rồi **tự ghép các hàm** và kiểm tra rằng kết quả trùng với `NumpyMLP`.
"""),
    ("code", """
M, pre = diabetes_matrices(split, common=False)
sizes = [M["train"].shape[1], 64, 64, 32, 32, 16, 1]
for k, (W, bias) in enumerate(he_init(sizes), 1):
    print(f"L{k}: W {W.shape}, b {bias.shape} -> {W.size + bias.size} tham số")
print("Tổng:", sum(W.size + bias.size for W, bias in he_init(sizes)))

linear = lambda W, b: (lambda a: a @ W + b)                 # hàm L
relu = lambda z: np.maximum(z, 0)                           # hàm R
sigmoid = lambda z: 1 / (1 + np.exp(-z))                    # hàm σ
functions = []
for W, bias in he_init(sizes):
    functions += [linear(W, bias), relu]
functions[-1] = sigmoid                                     # sau L6 là σ thay cho R
a = M["test"][:5].astype(np.float64)
for g in functions:                                         # hợp các hàm: đầu ra của hàm trước là đầu vào của hàm sau
    a = g(a)
print("Hợp các hàm:", a.ravel().round(6))
print("NumpyMLP   :", NumpyMLP(sizes, params=he_init(sizes)).predict(M["test"][:5].astype(np.float64)).round(6))
display(Image(FIG + "ch2_chain.png", width=900))
"""),
    ("md", """
## 5. Mạng sáu lớp, ba cách cài, ba bộ dữ liệu (câu 5)

Thí nghiệm đầy đủ (NumPy, Keras, PyTorch trên BRFSS, NHANES và giá nhà) nằm trong `exp_deep.py`; kết quả ở bảng dưới.
Ô tiếp theo chạy lại phiên bản nhỏ (20 nghìn người, 3 epoch) với NumPy và PyTorch, **chung trọng số khởi tạo và
thứ tự lô**: hai bản cho xác suất gần như trùng nhau.
"""),
    ("code", """
for name in ("deep_brfss", "deep_nhanes", "deep_house"):
    runs = pd.DataFrame({**R[name]["runs"], **R[name]["baselines"]}).T
    print(name)
    display(runs[["r2_log", "mape", "seconds"] if name == "deep_house" else ["auc", "pr_auc", "seconds"]])

rng = np.random.default_rng(0)
idx = rng.choice(len(M["train"]), 20_000, replace=False)
X, yy = M["train"][idx], split.train["y"].to_numpy()[idx]
init = he_init(sizes, seed=0)
order = [rng.permutation(len(X)) for _ in range(3)]
net = NumpyMLP(sizes, params=init)
net.fit(X.astype(np.float64), yy.astype(np.float64), 3, 256, 1e-3, "adam", order=order)
tm = torch_mlp(sizes, params=init)
torch_fit(tm, X, yy.astype(np.float32), "bce", 3, 256, 1e-3, order=order)
p_np, p_t = net.predict(M["test"].astype(np.float64)), torch_predict(tm, M["test"])
y_test = split.test["y"].to_numpy()
print("AUC NumPy:", round(classification_metrics(y_test, p_np)["auc"], 4),
      "| AUC PyTorch:", round(classification_metrics(y_test, p_t)["auc"], 4),
      "| chênh xác suất lớn nhất:", float(np.abs(p_np - p_t).max()))
"""),
    ("md", """
## 6. Hàm mất mát (câu 6)

Với một người thực sự mắc (y = 1), so mức phạt của MSE và BCE khi mô hình dự báo xác suất p:
BCE phạt rất nặng dự báo **tự tin mà sai**, MSE bị chặn trên bởi 1. CCE là bản nhiều lớp của BCE.
"""),
    ("code", """
for p in (0.9, 0.5, 0.1, 0.01):
    print(f"p = {p:4}: MSE = {(1 - p) ** 2:.3f}   BCE = {-np.log(p):.3f}")
L = R["training"]["losses"]
print("AUC validation sau 20 epoch – học bằng MSE:", round(L["mse"]["val_auc"][-1], 3), "| học bằng BCE:", round(L["bce"]["val_auc"][-1], 3))
tc = R["diabetes"]["three_class"]
print("Ba lớp (CCE) – recall [không, tiền TĐ, TĐ]:", np.round(tc["argmax"]["recall"], 3),
      "| sau điều chỉnh theo tần suất lớp:", np.round(tc["argmax_p_over_prior"]["recall"], 3))
display(Image(FIG + "ch2_loss_functions.png", width=900))
"""),
    ("md", """
## 7. Batch / SGD / mini-batch và tốc độ học (câu 7)

Ba biến thể chỉ khác **số mẫu cho mỗi lần cập nhật**. Bản nhỏ: 5.000 người, 5 epoch, η = 0,05.
Batch GD chỉ cập nhật 5 lần nên mất mát giảm chậm nhất; mini-batch và SGD giảm nhanh hơn nhiều.
"""),
    ("code", """
Xs, ys = X[:5000].astype(np.float64), yy[:5000].astype(np.float64)
Xv, yv = M["val"][:5000].astype(np.float64), split.val["y"].to_numpy()[:5000].astype(np.float64)
small = [Xs.shape[1], 16, 1]
init_s = he_init(small, seed=0)
for name, bs in (("Batch GD", len(Xs)), ("Mini-batch 64", 64), ("SGD (1 mẫu)", 1)):
    h = NumpyMLP(small, params=init_s).fit(Xs, ys, 5, bs, 0.05, "sgd", Xv, yv)
    print(f"{name:14s}: BCE val {h['val'][0]:.4f} -> {h['val'][-1]:.4f}, {h['updates'][-1]} lần cập nhật, {h['seconds'][-1]:.1f} giây")
display(Image(FIG + "ch2_gd_variants.png", width=900))
display(Image(FIG + "ch2_learning_rate.png", width=600))
"""),
    ("md", """
## 8. Quá khớp và chính quy hóa (câu 8)

Cây quyết định càng sâu, sai số train càng giảm nhưng validation giảm rồi tăng. MLP lớn trên 3.000 người cũng quá
khớp; bảng dưới so năm cấu hình chính quy hóa (thí nghiệm đầy đủ trong `exp_training.py`).
"""),
    ("code", """
display(Image(FIG + "ch2_tree_depth.png", width=600))
reg = R["training"]["regularization"]
display(pd.DataFrame({k: {"epoch tốt nhất": v["best_epoch"], "BCE val nhỏ nhất": round(min(v["val"]), 4),
                          "BCE val cuối": round(v["val"][-1], 4), "AUC test": round(v["test_auc"], 4)}
                      for k, v in reg.items()}).T)
display(Image(FIG + "ch2_regularization.png", width=900))
"""),
    ("md", """
## 9. Đánh giá phân loại: accuracy đánh lừa (câu 9)

Nạp mô hình tiểu đường đã lưu (pipeline tiền xử lý + mô hình), dự báo trên test 2025, so với mô hình
"luôn đoán không" ở ngưỡng 0,5 và ở ngưỡng chọn trên validation.
"""),
    ("code", """
from tieuluan.ch2_ml.data import as_str
dia = joblib.load(MODEL_DIR / "diabetes_model.joblib")
p_test = dia["pipeline"].predict_proba(as_str(split.test, common=False))[:, 1]
rows = {"Luôn đoán không": classification_metrics(y_test, np.zeros(len(y_test)), 0.5),
        f"{dia['name']}, ngưỡng 0,5": classification_metrics(y_test, p_test, 0.5),
        f"{dia['name']}, ngưỡng {dia['threshold']:.3f}".replace(".", ","): classification_metrics(y_test, p_test, dia["threshold"])}
pd.DataFrame(rows).T[["accuracy", "precision", "recall", "f1", "auc", "pr_auc", "confusion"]]
"""),
    ("md", """
Ma trận nhầm lẫn cho thấy cụ thể mô hình đúng/sai bao nhiêu người ở từng ngưỡng; đường ROC và PR đánh giá chất lượng
xếp hạng của mô hình, không phụ thuộc ngưỡng.
"""),
    ("code", """
display(Image(FIG + "ch2_confusion.png", width=750))
display(Image(FIG + "ch2_roc_pr.png", width=900))
"""),
    ("md", """
## 10. Triển khai: API, độ trễ, trôi dữ liệu (câu 10)

`tieuluan/ch2_ml/api.py` là một API FastAPI. Ở đây gọi thử bằng `TestClient` (không cần mở cổng mạng);
độ trễ đo qua HTTP thật bằng `deploy.py` ở bảng tiếp theo. Một yêu cầu sai (BMI âm) bị từ chối với mã 422.
"""),
    ("code", """
from fastapi.testclient import TestClient
from tieuluan.ch2_ml.api import app
client = TestClient(app)
person = {"age_code": 10, "sex": "male", "bmi": 31.2, "general_health": 3, "high_blood_pressure": 1,
          "high_cholesterol": 1, "physical_activity": 0, "smoker_status": "former", "difficulty_walking": 0}
print(client.post("/predict/diabetes", json=person).json())
print(client.post("/predict/house", json={"bed": 3, "bath": 2, "house_size": 1800, "state": "Texas",
                                          "zip_code": 78701, "city": "Austin"}).json())
print("BMI âm ->", client.post("/predict/diabetes", json={**person, "bmi": -5}).status_code)
pd.DataFrame({k: R["deploy"]["http"][k] for k in ("diabetes", "house")}).T[["p50", "p95", "p99", "requests_per_second"]]
"""),
    ("md", """
**Trôi dữ liệu 2025 → 2024.** Mô hình đặc trưng chung (không dùng huyết áp, cholesterol) học trên 2025, chấm trên 2024.
PSI > 0,1 là dấu hiệu phân bố đặc trưng đã đổi đáng kể.
"""),
    ("code", """
c = R["diabetes"]["common"]
display(pd.DataFrame({k: {"AUC 2025": round(v["test"]["at_val_threshold"]["auc"], 4),
                          "AUC 2024": round(v["test2024"]["at_val_threshold"]["auc"], 4),
                          "F1 2025": round(v["test"]["at_val_threshold"]["f1"], 4),
                          "F1 2024": round(v["test2024"]["at_val_threshold"]["f1"], 4)} for k, v in c.items()}).T)
print("PSI lớn nhất:", list(R["diabetes"]["drift"]["psi"].items())[:5])
display(Image(FIG + "ch2_calibration_drift.png", width=900))
print(json.dumps(R["summary"], ensure_ascii=False, indent=1))
"""),
    ("md", """
## Tổng kết: câu hỏi thi và phần tương ứng

| Câu thi | Phần | Ý chính |
|---|---|---|
| 1 | 1 | Học có giám sát (hai bài toán của chương), không giám sát, tăng cường |
| 2 | 1, 2 | Làm sạch, tiền xử lý, đặc trưng, chia train/val/test theo căn nhà và theo thời gian |
| 3 | 3, 9 | Hồi quy giá nhà (MAE, MAPE, R²) và phân loại tiểu đường (AUC, F1) |
| 4 | 4 | Lớp vào – ẩn – ra, trọng số, bias, đếm tham số |
| 5 | 4, 5 | Lan truyền tiến/ngược, kiểm tra gradient, ba cách cài cho kết quả trùng |
| 6 | 6 | MSE cho hồi quy, BCE cho nhị phân, CCE cho nhiều lớp |
| 7 | 7 | Batch / SGD / mini-batch, ảnh hưởng của tốc độ học |
| 8 | 8 | Quá khớp, L2, dropout, dừng sớm |
| 9 | 9 | Accuracy của mô hình "luôn đoán không" cao nhưng recall = 0; chọn ngưỡng |
| 10 | 10 | API FastAPI, độ trễ, trôi dữ liệu, hiệu chỉnh |
"""),
]


if __name__ == "__main__":
    print(build_notebook(CELLS, OUT))
