"""Sinh và chạy notebook Chương 3: notebooks/tieuluan/ch3_cnn.ipynb

Notebook nạp kết quả và mô hình đã huấn luyện (python -m tieuluan.ch3_cnn.experiments ...), chỉ huấn luyện lại
một bản rất nhỏ để minh họa, nên Run All xong trong vài phút trên CPU.
Chạy:  python -m tieuluan.ch3_cnn.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch3_cnn.ipynb"

CELLS = [
    ("md", """
# Chương 3 – Mạng nơ-ron tích chập (CNN)

Notebook đi lại các bước của Chương 3 theo đúng thứ tự trong báo cáo:

| Phần | Nội dung | Mục báo cáo | Câu hỏi thi |
|---|---|---|---|
| 1 | Phép tích chập tính tay và bằng im2col; công thức kích thước đầu ra | 3.4 | 12 |
| 2 | CNN nhỏ: kiến trúc, số tham số từng lớp | 3.3 | 11 |
| 3 | CNN viết bằng NumPy: kiểm tra gradient, huấn luyện thử | 3.4.5, 3.6 | 11, 12 |
| 4 | Ba cách cài đặt (NumPy, Keras, PyTorch) và CNN so với MLP | 3.6 | 13 |
| 5 | CIFAR-10: so sánh kiến trúc, đặc trưng phân cấp, Grad-CAM | 3.7 | 13 |
| 6 | MedMNIST: bệnh võng mạc tiểu đường, đối chiếu benchmark | 3.8 | 14 |
| 7 | Quy trình ứng dụng: đọc ảnh mới, suy luận bằng ONNX, đo thời gian | 3.9 | 14 |

Mô hình đã được huấn luyện trước bằng `python -m tieuluan.ch3_cnn.experiments fashion | cifar | medmnist | pipeline`;
notebook chỉ nạp lại kết quả và huấn luyện lại một phiên bản rất nhỏ để minh họa.
"""),
    ("md", """
## 0. Chuẩn bị

Giới hạn 3 luồng CPU, nạp các mô-đun của chương và hàm đọc kết quả đã lưu trong `results/tieuluan/ch3_cnn/`.
"""),
    ("code", """
import json, time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

from common.paths import FIGURES, MODELS, RESULTS
from tieuluan.ch3_cnn.train import set_threads

set_threads(3)
RES = RESULTS / "tieuluan" / "ch3_cnn"
FIG = FIGURES / "tieuluan" / "ch3_cnn"
MOD = MODELS / "tieuluan" / "ch3_cnn"
load = lambda name: json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))
print("Các tệp kết quả:", sorted(p.name for p in RES.glob("*.json")))
"""),
    ("md", """
## 1. Phép tích chập – câu 12

Ảnh 5×5 và bộ lọc 3×3 phát hiện cạnh dọc (cột trái +1, cột phải −1). Ta tính bằng hai vòng lặp (đúng như tính tay)
và bằng **im2col** (trải mọi cửa sổ 3×3 thành hàng của một ma trận rồi nhân ma trận) – hai cách phải cho cùng kết quả.
Kích thước đầu ra theo công thức n_out = ⌊(n + 2p − k)/s⌋ + 1.
"""),
    ("code", """
from tieuluan.ch3_cnn.figures import EX_INPUT, EX_KERNEL, conv2d_numbers
from tieuluan.ch3_cnn.numpy_cnn import conv_output_size, im2col

out_loop = conv2d_numbers(EX_INPUT, EX_KERNEL, stride=1, pad=0)
cols = im2col(EX_INPUT[None, None].astype(float), k=3, stride=1, pad=0)     # (9 cửa sổ, 9 phần tử)
out_im2col = (cols @ EX_KERNEL.ravel()).reshape(3, 3)
print("Hai vòng lặp:\\n", out_loop)
print("im2col:\\n", out_im2col.astype(int))
print("Ô đầu tiên = (1+0+2)·1 + (2+1+0)·0 + (0+3+1)·(−1) =", out_loop[0, 0])
print("Bước 2, đệm 1:\\n", conv2d_numbers(EX_INPUT, EX_KERNEL, stride=2, pad=1))
for n, k, s, p in [(32, 3, 1, 0), (32, 3, 1, 1), (32, 5, 1, 2), (32, 3, 2, 1)]:
    print(f"n={n}, k={k}, s={s}, p={p} -> đầu ra {conv_output_size(n, k, s, p)}×{conv_output_size(n, k, s, p)}")
display(Image(FIG / "ch3_conv_example.png", width=900))
"""),
    ("md", """
## 2. Kiến trúc CNN nhỏ – câu 11

Conv(1→8, 3×3) – ReLU – MaxPool – Conv(8→16, 3×3) – ReLU – MaxPool – Dense(784→10).
Ô dưới in kích thước tensor sau từng lớp (chạy thử một ảnh giả) và số tham số; so với Bảng 3.3 trong báo cáo.
"""),
    ("code", """
from tieuluan.ch3_cnn.models import SmallCNN, count_params

model = SmallCNN()
x = torch.zeros(1, 1, 28, 28)
for layer in list(model.features) + [torch.nn.Flatten(), model.fc]:
    x = layer(x)
    n = sum(p.numel() for p in layer.parameters())
    print(f"{layer.__class__.__name__:10s} -> {tuple(x.shape[1:])!s:14s} tham số: {n}")
print("Tổng số tham số:", count_params(model))
"""),
    ("md", """
## 3. CNN viết bằng NumPy – câu 11, 12

`NumpyCNN` cài tay tích chập (im2col), ReLU, max-pooling, Dense, softmax và lan truyền ngược.
Bước 1: **kiểm tra gradient** – với cùng trọng số và cùng lô ảnh, gradient của NumPy phải trùng gradient do PyTorch
tự tính. Bước 2: huấn luyện thử 1 epoch trên 3.000 ảnh để thấy mạng học được (bản đầy đủ: mục 3.6).
"""),
    ("code", """
from tieuluan.ch3_cnn import numpy_cnn as npc
from tieuluan.ch3_cnn.data import load_fashion_mnist

d = load_fashion_mnist()
x = d["train"][0][:3000].astype(np.float32) / 255
y = d["train"][1][:3000]
xv, yv = d["val"][0][:2000].astype(np.float32) / 255, d["val"][1][:2000]

net_np = npc.NumpyCNN(seed=1)
net_t = SmallCNN().load_numpy(net_np.weights())
_, g = npc.softmax_cross_entropy(net_np.forward(x[:64]), y[:64])
net_np.backward(g)
torch.nn.functional.cross_entropy(net_t(torch.from_numpy(x[:64])), torch.from_numpy(y[:64])).backward()
print("Sai lệch gradient lớn nhất (conv1):", np.abs(net_np.layers[0].dW - net_t.features[0].weight.grad.numpy()).max())

order = [np.random.default_rng(0).permutation(len(x))]
start = time.perf_counter()
npc.train(net_np, x, y, xv, yv, epochs=1, batch=64, lr=1e-3, orders=order)
print(f"1 epoch trên 3.000 ảnh mất {time.perf_counter() - start:.1f} giây")
"""),
    ("md", """
## 4. Ba cách cài đặt và CNN so với MLP – câu 13

CNN **sáu lớp có tham số** là hợp của các hàm `softmax ∘ D6 ∘ R ∘ D5 ∘ F ∘ P ∘ R ∘ C4 ∘ R ∘ C3 ∘ P ∘ R ∘ C2 ∘ R ∘ C1`.
Ô dưới cho một lô ảnh đi qua từng hàm và in kích thước, so gradient tự viết với PyTorch, rồi đọc kết quả đầy đủ trên
ba bộ ảnh (`exp_deep.py`). Sau đó là bảng CNN so với MLP và phép thử dịch ảnh: CNN giữ độ chính xác tốt hơn khi vật bị dịch.
"""),
    ("code", """
from tieuluan.ch3_cnn.exp_deep import DeepCNN, gradient_gap
deep = DeepCNN(1, 28, 10)
a = x[:4]
print("x".ljust(10), a.shape)
for layer in deep.layers:                              # hợp các hàm: đi lần lượt qua từng hàm
    a = layer.forward(a)
    print(type(layer).__name__.ljust(10), a.shape)
print("Tổng tham số:", deep.n_params(), "| lệch gradient lớn nhất so với PyTorch:", gradient_gap(deep, x[:32], y[:32]))
display(Image(FIG / "ch3_chain.png", width=900))
for name in ("fashion", "cifar", "derma"):
    res = load(f"deep_{name}")
    print(name)
    display(pd.DataFrame({**res["runs"], **res["baselines"]}).T[["accuracy", "macro_f1", "seconds"]])
display(Image(FIG / "ch3_deep_curves.png", width=900))

r = load("fashion")
rows = {k: {"tham số": v["n_params"], "ĐCX kiểm tra": v["test"]["acc"], **{f"dịch {s} px": v["shift_acc"][s] for s in "1234"}}
        for k, v in r["cnn_vs_mlp"].items() if k != "normalizer"}
display(pd.DataFrame(rows).T.round(3))
display(Image(FIG / "ch3_shift.png", width=650))
"""),
    ("md", """
## 5. CIFAR-10: kiến trúc, đặc trưng phân cấp, Grad-CAM – câu 13

Bảng so sánh bốn cấu hình (CNN nông, VGG có BatchNorm/Dropout, thêm tăng cường dữ liệu, ResNet-8) đọc từ `cifar.json`.
Sau đó nạp mô hình C, tính vùng tiếp nhận của ba khối (6 → 16 → 32 điểm ảnh) và vẽ Grad-CAM cho vài ảnh.
"""),
    ("code", """
c = load("cifar")
display(pd.DataFrame({k: {"tham số": v["n_params"], "epoch tốt nhất": v["history"]["best_epoch"],
                          "ĐCX huấn luyện": v["history"]["train_acc"][v["history"]["best_epoch"] - 1],
                          "ĐCX kiểm tra": v["test"]["acc"]} for k, v in c["runs"].items()}).T.round(3))
display(Image(FIG / "ch3_cifar_curves.png", width=900))
"""),
    ("md", """
Ô dưới nạp mô hình C đã huấn luyện, in vùng tiếp nhận của ba khối và vẽ **Grad-CAM** cho 6 ảnh kiểm tra đầu tiên:
vùng đỏ là nơi mạng "nhìn" để đưa ra dự đoán. Hình cuối là các mảnh ảnh làm từng kênh kích hoạt mạnh nhất (Hình 3.11 trong báo cáo).
"""),
    ("code", """
from tieuluan.ch3_cnn.data import CIFAR_CLASSES
from tieuluan.ch3_cnn.figures import _cifar_vgg
from tieuluan.ch3_cnn.interpret import VGG_BLOCK_RF, grad_cam

print("Vùng tiếp nhận:", {k: v["rf"] for k, v in VGG_BLOCK_RF.items()})
vgg, (xc, yc), norm_c = _cifar_vgg()
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
for ax, i in zip(axes, range(6)):
    cam, target, proba = grad_cam(vgg, vgg.block3, norm_c(xc[i:i + 1]))
    ax.imshow(xc[i].transpose(1, 2, 0)); ax.imshow(cam, cmap="jet", alpha=0.45); ax.axis("off")
    ax.set_title(f"thật: {CIFAR_CLASSES[yc[i]]}\\nđoán: {CIFAR_CLASSES[target]}", fontsize=9)
plt.show()
display(Image(FIG / "ch3_cifar_top_patches.png", width=900))
"""),
    ("md", """
## 6. MedMNIST: bệnh võng mạc tiểu đường – câu 14

Kết quả trên tập kiểm tra chính thức của RetinaMNIST và DermaMNIST (trung bình qua các seed), đặt cạnh kết quả công bố
trong bài báo MedMNIST v2 (Yang và cộng sự, 2023).
"""),
    ("code", """
from tieuluan.ch3_cnn.values import MEDMNIST_V2_BENCHMARK

med = load("medmnist")
display(pd.DataFrame({k: {"số lần chạy": len(v["runs"]),
                          "ACC": np.mean([x["test"]["acc"] for x in v["runs"]]),
                          "AUC": np.mean([x["test"]["auc"] for x in v["runs"]])} for k, v in med.items()}).T.round(3))
display(pd.DataFrame({f"{ds} – {m}": {"AUC": a, "ACC": b} for ds, ms in MEDMNIST_V2_BENCHMARK.items()
                      for m, (a, b) in ms.items()}).T)
"""),
    ("md", """
## 7. Quy trình ứng dụng: suy luận một ảnh mới bằng ONNX – câu 14

Mô hình triển khai gồm `retina_classifier.onnx` và `retina_config.json` (kích thước ảnh, trung bình, độ lệch chuẩn,
tên lớp). `RetinaClassifier` đọc ảnh PNG, tiền xử lý đúng như lúc huấn luyện và chạy bằng ONNX Runtime – không cần
PyTorch. Ô dưới đo thời gian trung vị cho 50 lần dự đoán.
"""),
    ("code", """
from tieuluan.ch3_cnn.inference import RetinaClassifier

clf = RetinaClassifier(MOD / "large", engine="onnx")
img = MOD / "new_fundus_example.png"
display(Image(img, width=160))
clf.predict(img)
times = []
for _ in range(50):
    t0 = time.perf_counter(); pred = clf.predict(img); times.append(1000 * (time.perf_counter() - t0))
print(pred)
print(f"Thời gian trung vị: {np.median(times):.1f} ms/ảnh (gồm đọc ảnh + tiền xử lý + mô hình)")
p = load("pipeline")
print("Mức thật của ảnh:", p["true_label"], "| ACC/AUC kiểm tra qua ONNX:", round(p["onnx_test"]["acc"], 3), round(p["onnx_test"]["auc"], 3))
"""),
    ("md", """
Cuối cùng là hai hình đánh giá mô hình triển khai: ma trận nhầm lẫn trên tập kiểm tra và Grad-CAM trên ảnh đáy mắt
(mô hình có nhìn vào vùng tổn thương hay chỉ nhìn nền ảnh).
"""),
    ("code", """
display(Image(FIG / "ch3_retina_confusion.png", width=420))
display(Image(FIG / "ch3_retina_gradcam.png", width=800))
"""),
    ("md", """
## Câu hỏi thi và ô tương ứng

| Câu | Nội dung | Ô trong notebook | Mục báo cáo |
|---|---|---|---|
| 11 | Kiến trúc CNN: lớp tích chập, bộ lọc, feature map, kích hoạt, gộp | Phần 2, 3 | 3.3 |
| 12 | Phép tích chập, kernel, stride, padding, số bộ lọc | Phần 1, 3 | 3.4 |
| 13 | Vì sao CNN hiệu quả; học đặc trưng phân cấp | Phần 4, 5 | 3.6, 3.7 |
| 14 | Quy trình phát triển ứng dụng phân loại ảnh | Phần 6, 7 | 3.8, 3.9 |
"""),
]


if __name__ == "__main__":
    print(build_notebook(CELLS, OUT))
