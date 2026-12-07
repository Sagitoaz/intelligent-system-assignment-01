"""Các thí nghiệm của Chương 3. Mỗi phần ghi kết quả ra results/tieuluan/ch3_cnn/<phần>.json và mô hình ra models/.

Chạy:  python -m tieuluan.ch3_cnn.experiments fashion | cifar | medmnist | pipeline
(thời gian trên CPU 3 luồng: fashion ~10 phút, cifar ~100 phút, medmnist ~60 phút, pipeline ~1 phút)
"""

from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch

from common.paths import MODELS, RESULTS
from tieuluan.ch3_cnn import data as D
from tieuluan.ch3_cnn import numpy_cnn as npc
from tieuluan.ch3_cnn.models import (MLP, ResNetSmall, ShallowCNN, SmallCNN, VGGStyle, count_params, keras_small_cnn,
                                     resnet18_transfer)
from tieuluan.ch3_cnn.train import IMAGENET_MEAN, IMAGENET_STD, Normalizer, evaluate, fit, predict_proba, set_threads

OUT = RESULTS / "tieuluan" / "ch3_cnn"
MODEL_DIR = MODELS / "tieuluan" / "ch3_cnn"
LARGE_DIR = MODEL_DIR / "large"          # ResNet-18 và ONNX (~45 MB/tệp): không đưa lên git, tạo lại bằng lệnh trên


def save_json(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def load_json(name: str):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


# ======================================================================================== 1. Fashion-MNIST
def three_implementations(d: dict, n_train: int = 20000, epochs: int = 5, batch: int = 64, lr: float = 1e-3) -> dict:
    """Cùng một CNN, cùng trọng số ban đầu, cùng thứ tự mini-batch, cài bằng NumPy, Keras và PyTorch."""
    x, y = d["train"][0][:n_train].astype(np.float32) / 255, d["train"][1][:n_train]
    xv, yv = d["val"][0].astype(np.float32) / 255, d["val"][1]
    xt, yt = d["test"][0].astype(np.float32) / 255, d["test"][1]
    rng = np.random.default_rng(0)
    orders = [rng.permutation(n_train) for _ in range(epochs)]
    model_np = npc.NumpyCNN(seed=0)
    w0 = copy.deepcopy(model_np.weights())
    out = {"n_train": n_train, "epochs": epochs, "batch": batch, "lr": lr, "n_params": model_np.n_params()}

    # (a) NumPy
    hist = npc.train(model_np, x, y, xv, yv, epochs, batch, lr, orders)
    out["numpy"] = {**hist, "test_acc": npc.accuracy(model_np, xt, yt)}
    np.savez(MODEL_DIR / "fashion_numpy_cnn.npz", **model_np.weights())

    # (b) Keras: dữ liệu NHWC, mỗi epoch đưa đúng thứ tự `orders[e]`
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import keras
    km = keras_small_cnn(w0)
    km.compile(optimizer=keras.optimizers.Adam(lr, epsilon=1e-7),
               loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    xk, xvk, xtk = (a.transpose(0, 2, 3, 1) for a in (x, xv, xt))
    hist = {"train_loss": [], "val_acc": [], "seconds": []}
    for e in range(epochs):
        start = time.perf_counter()
        h = km.fit(xk[orders[e]], y[orders[e]], batch_size=batch, epochs=1, shuffle=False, verbose=0)
        hist["seconds"].append(time.perf_counter() - start)
        hist["train_loss"].append(float(h.history["loss"][0]))
        hist["val_acc"].append(float(km.evaluate(xvk, yv, verbose=0)[1]))
        print(f"  [Keras] epoch {e + 1}: val_acc={hist['val_acc'][-1]:.4f} ({hist['seconds'][-1]:.1f}s)")
    out["keras"] = {**hist, "test_acc": float(km.evaluate(xtk, yt, verbose=0)[1])}
    km.save(MODEL_DIR / "fashion_keras_cnn.keras")

    # (c) PyTorch
    tm = SmallCNN().load_numpy(w0)
    opt = torch.optim.Adam(tm.parameters(), lr=lr, eps=1e-7)
    hist = {"train_loss": [], "val_acc": [], "seconds": []}
    acc = lambda a, b: float((tm(torch.from_numpy(a)).argmax(1).numpy() == b).mean())   # noqa: E731
    for e in range(epochs):
        start, losses = time.perf_counter(), []
        tm.train()
        for i in range(0, n_train, batch):
            idx = orders[e][i:i + batch]
            loss = torch.nn.functional.cross_entropy(tm(torch.from_numpy(x[idx])), torch.from_numpy(y[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        hist["seconds"].append(time.perf_counter() - start)
        hist["train_loss"].append(float(np.mean(losses)))
        with torch.no_grad():
            hist["val_acc"].append(acc(xv, yv))
        print(f"  [PyTorch] epoch {e + 1}: val_acc={hist['val_acc'][-1]:.4f} ({hist['seconds'][-1]:.1f}s)")
    with torch.no_grad():
        out["pytorch"] = {**hist, "test_acc": acc(xt, yt)}
    torch.save(tm.state_dict(), MODEL_DIR / "fashion_pytorch_cnn.pt")

    # Kiểm tra gradient: cùng trọng số, cùng batch -> gradient NumPy phải trùng PyTorch
    check_np, check_t = npc.NumpyCNN(seed=1), SmallCNN()
    check_t.load_numpy(check_np.weights())
    xb, yb = x[:64], y[:64]
    _, g = npc.softmax_cross_entropy(check_np.forward(xb), yb)
    check_np.backward(g)
    torch.nn.functional.cross_entropy(check_t(torch.from_numpy(xb)), torch.from_numpy(yb)).backward()
    diffs = [np.abs(check_np.layers[0].dW - check_t.features[0].weight.grad.numpy()).max(),
             np.abs(check_np.layers[3].dW - check_t.features[3].weight.grad.numpy()).max(),
             np.abs(check_np.layers[7].dW - check_t.fc.weight.grad.numpy().T).max()]
    out["grad_check_max_abs_diff"] = float(max(diffs))
    return out


def shift_images(x: np.ndarray, d: int) -> list[np.ndarray]:
    """Dịch ảnh d điểm ảnh theo 4 hướng (lên, xuống, trái, phải), phần trống điền 0 (nền đen)."""
    if d == 0:
        return [x]
    out = []
    for axis, sign in ((2, 1), (2, -1), (3, 1), (3, -1)):
        s = np.roll(x, sign * d, axis=axis)
        sl = [slice(None)] * 4
        sl[axis] = slice(0, d) if sign > 0 else slice(-d, None)
        s[tuple(sl)] = 0
        out.append(s)
    return out


def cnn_vs_mlp(d: dict, epochs: int = 10) -> dict:
    """Huấn luyện đầy đủ (55.000 ảnh) CNN và MLP, so độ chính xác, số tham số và độ bền khi ảnh bị dịch chuyển."""
    norm = Normalizer.fit(d["train"][0])
    configs = {"CNN nhỏ (8–16 bộ lọc)": lambda: SmallCNN(),
               "CNN vừa (32–64 bộ lọc)": lambda: SmallCNN(width=32),
               "MLP 784–128–10": lambda: MLP(784, (128,)),
               "MLP 784–512–256–10": lambda: MLP(784, (512, 256))}
    out = {}
    for name, build in configs.items():
        torch.manual_seed(0)
        model = build()
        hist = fit(model, d, norm, epochs=epochs, lr=2e-3, batch=128, weight_decay=1e-4, label=name)
        xt, yt = d["test"]
        res = evaluate(yt, predict_proba(model, xt, norm))
        shifts = {}
        for s in range(5):
            shifts[s] = float(np.mean([(predict_proba(model, xs, norm).argmax(1) == yt).mean() for xs in shift_images(xt, s)]))
        out[name] = {"n_params": count_params(model), "history": hist, "test": res, "shift_acc": shifts}
        if name.startswith("CNN nhỏ"):
            torch.save(model.state_dict(), MODEL_DIR / "fashion_small_cnn_full.pt")
    out["normalizer"] = norm.to_dict()
    return out


def run_fashion() -> None:
    d = D.load_fashion_mnist()
    res = {"three_impl": three_implementations(d), "cnn_vs_mlp": cnn_vs_mlp(d),
           "sizes": {k: len(d[k][1]) for k in ("train", "val", "test")}}
    save_json("fashion", res)


# ============================================================================================= 2. CIFAR-10
CIFAR_CONFIGS = {
    "A. CNN nông (2 conv 5×5, không BN/Dropout)": {"model": "shallow", "aug": None},
    "B. CNN sâu kiểu VGG (6 conv, BN + Dropout)": {"model": "vgg16", "aug": None},
    "C. CNN sâu kiểu VGG + tăng cường dữ liệu": {"model": "vgg16", "aug": {"pad": 4, "flip": True}},
    "D. ResNet-8 nhỏ + tăng cường dữ liệu": {"model": "resnet8", "aug": {"pad": 4, "flip": True}},
}


def cifar_model(name: str):
    torch.manual_seed(0)
    return {"shallow": lambda: ShallowCNN(), "vgg16": lambda: VGGStyle(width=16),
            "resnet8": lambda: ResNetSmall(width=16, n=1)}[name]()


def run_cifar(only: list[str] | None = None, epochs: int = 10) -> None:
    """Bốn cấu hình trên CIFAR-10; `only` cho phép chạy từng cấu hình (ghép kết quả vào cifar.json)."""
    d = D.load_cifar10()
    norm = Normalizer.fit(d["train"][0])
    path = OUT / "cifar.json"
    res = load_json("cifar") if path.exists() else {"runs": {}}
    res["normalizer"], res["epochs"] = norm.to_dict(), epochs
    res["sizes"] = {k: len(d[k][1]) for k in ("train", "val", "test")}
    for i, (name, cfg) in enumerate(CIFAR_CONFIGS.items()):
        if only and name[0] not in only:
            continue
        model = cifar_model(cfg["model"])
        hist = fit(model, d, norm, epochs=epochs, lr=2e-3, batch=128, weight_decay=5e-4, aug=cfg["aug"], label=name[:2])
        proba = predict_proba(model, d["test"][0], norm)
        res = load_json("cifar") if path.exists() else res        # đọc lại: có thể có tiến trình khác vừa ghi
        res["runs"][name] = {**cfg, "n_params": count_params(model), "history": hist, "test": evaluate(d["test"][1], proba)}
        res["normalizer"], res["epochs"], res["sizes"] = norm.to_dict(), epochs, {k: len(d[k][1]) for k in ("train", "val", "test")}
        save_json("cifar", res)
        torch.save(model.state_dict(), MODEL_DIR / f"cifar_{name[0]}_{cfg['model']}.pt")


# ============================================================================================= 3. MedMNIST
MED_RUNS = [
    # (bộ dữ liệu, kích thước ảnh, mô hình, số seed, số epoch tối đa, patience)
    ("retinamnist", 28, "vgg16", 3, 40, 10),
    ("retinamnist", 64, "vgg16", 3, 40, 10),
    ("retinamnist", 64, "resnet18_scratch", 1, 20, 6),
    ("retinamnist", 64, "resnet18_imagenet", 3, 20, 6),
    ("dermamnist", 28, "vgg16", 1, 30, 8),
    ("dermamnist", 64, "resnet18_imagenet", 1, 10, 4),
]


def med_model(name: str, n_classes: int, seed: int = 0):
    """vgg16: CNN kiểu VGG độ rộng 16 học từ đầu; resnet18_scratch / resnet18_imagenet: ResNet-18 khởi tạo ngẫu nhiên / từ ImageNet."""
    torch.manual_seed(seed)
    if name == "vgg16":
        return VGGStyle(n_classes, width=16)
    return resnet18_transfer(n_classes, pretrained=name == "resnet18_imagenet")


def checkpoint(flag: str, size: int, model_name: str):
    """Đường dẫn tệp trọng số: mô hình nhỏ ở models/, ResNet-18 (lớn) ở models/.../large/."""
    folder = LARGE_DIR if "resnet18" in model_name else MODEL_DIR
    return folder / f"{flag}{size}_{model_name}.pt"


def med_settings(model_name: str, size: int) -> dict:
    """Siêu tham số huấn luyện dùng chung cho thí nghiệm MedMNIST và quy trình ứng dụng."""
    return {"lr": 5e-4 if model_name == "resnet18_imagenet" else 2e-3, "batch": 64, "weight_decay": 1e-4,
            "monitor": "auc", "aug": {"pad": 2 if size == 28 else 4, "flip": True, "vflip": True}}


def run_medmnist(only: str | None = None) -> None:
    """Huấn luyện trên RetinaMNIST / DermaMNIST theo đúng cách chia và thước đo (ACC, AUC) của MedMNIST v2."""
    path = OUT / "medmnist.json"
    for flag, size, model_name, seeds, epochs, patience in MED_RUNS:
        if only and only != flag:
            continue
        d = D.load_medmnist(flag, size)
        n_classes = len(d["classes"])
        # Mạng học từ đầu: chuẩn hóa theo thống kê tập train; mạng ImageNet: dùng đúng thống kê ImageNet
        norm = Normalizer(IMAGENET_MEAN, IMAGENET_STD) if "resnet18" in model_name else Normalizer.fit(d["train"][0])
        runs = []
        for seed in range(seeds):
            model = med_model(model_name, n_classes, seed)
            hist = fit(model, d, norm, epochs=epochs, patience=patience, seed=seed, label=f"{flag}{size}-{model_name}-s{seed}",
                       **med_settings(model_name, size))
            test = evaluate(d["test"][1], predict_proba(model, d["test"][0], norm))
            runs.append({"seed": seed, "history": hist, "test": test})
            print(f"  -> test acc={test['acc']:.3f} auc={test['auc']:.3f}", flush=True)
            if seed == 0:
                torch.save(model.state_dict(), checkpoint(flag, size, model_name))
        key = f"{flag}|{size}|{model_name}"
        res = load_json("medmnist") if path.exists() else {}
        res[key] = {"dataset": flag, "size": size, "model": model_name, "n_params": count_params(model),
                    "normalizer": norm.to_dict(), "runs": runs,
                    "sizes": {k: len(d[k][1]) for k in ("train", "val", "test")},
                    "train_counts": np.bincount(d["train"][1], minlength=n_classes).tolist(),
                    "test_counts": np.bincount(d["test"][1], minlength=n_classes).tolist()}
        save_json("medmnist", res)


# ======================================================================================== 4. Quy trình ứng dụng
def run_pipeline(flag: str = "retinamnist", size: int = 64, model_name: str = "resnet18_imagenet") -> None:
    """Quy trình đầy đủ cho mô hình triển khai: chọn cấu hình theo tập kiểm định → huấn luyện có dừng sớm → đánh giá
    → lưu cấu hình tiền xử lý → xuất ONNX → suy luận một ảnh mới và đo thời gian."""
    from PIL import Image

    from tieuluan.ch3_cnn.inference import RetinaClassifier, export_onnx

    key = f"{flag}|{size}|{model_name}"
    med = load_json("medmnist")[key]
    # Chọn seed có AUC kiểm định tốt nhất (không nhìn tập kiểm tra)
    best = max(med["runs"], key=lambda r: max(r["history"]["val_auc"]))
    epochs, patience = next((e, p) for f, s, m, _, e, p in MED_RUNS if (f, s, m) == (flag, size, model_name))
    d = D.load_medmnist(flag, size)
    norm = Normalizer(**med["normalizer"])
    model = med_model(model_name, len(d["classes"]), best["seed"])
    hist = fit(model, d, norm, epochs=epochs, patience=patience, seed=best["seed"], label="triển khai",
               **med_settings(model_name, size))
    torch_test = evaluate(d["test"][1], predict_proba(model, d["test"][0], norm))
    LARGE_DIR.mkdir(parents=True, exist_ok=True)
    pt_path = LARGE_DIR / "retina_classifier.pt"
    torch.save(model.state_dict(), pt_path)
    config = {"dataset": flag, "size": size, "model": model_name, "classes": d["classes"], **med["normalizer"]}
    (LARGE_DIR / "retina_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    onnx_path = export_onnx(model, size, LARGE_DIR / "retina_classifier.onnx")

    # "Ảnh mới": một ảnh của tập kiểm tra ghi ra tệp PNG, đọc lại như ảnh người dùng tải lên
    idx = int(np.flatnonzero(d["test"][1] == 2)[0])
    img_path = MODEL_DIR / "new_fundus_example.png"
    Image.fromarray(d["test"][0][idx].transpose(1, 2, 0)).save(img_path)
    out = {"seed": best["seed"], "history": hist, "image_index": idx, "true_label": int(d["test"][1][idx]),
           "onnx_mb": onnx_path.stat().st_size / 2 ** 20, "pt_mb": pt_path.stat().st_size / 2 ** 20,
           "torch_test": {k: v for k, v in torch_test.items()}}
    for engine in ("pytorch", "onnx"):
        clf = RetinaClassifier(LARGE_DIR, engine=engine, torch_model=model)
        clf.predict(img_path)                                           # lần đầu: khởi động
        times = []
        for _ in range(100):
            start = time.perf_counter()
            pred = clf.predict(img_path)
            times.append(1000 * (time.perf_counter() - start))
        out[engine] = {"ms_median": float(np.median(times)), "ms_p95": float(np.percentile(times, 95)), **pred}
    out["max_abs_diff_proba"] = float(np.abs(np.array(out["pytorch"]["proba"]) - np.array(out["onnx"]["proba"])).max())
    # Toàn bộ tập kiểm tra qua ONNX: phải cho cùng ACC/AUC với PyTorch
    proba = RetinaClassifier(LARGE_DIR, engine="onnx").predict_batch(d["test"][0])
    out["onnx_test"] = {k: v for k, v in evaluate(d["test"][1], proba).items() if k != "confusion"}
    save_json("pipeline", out)


if __name__ == "__main__":
    set_threads(3)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    part = sys.argv[1]
    start = time.perf_counter()
    if part == "fashion":
        run_fashion()
    elif part == "cifar":
        run_cifar(sys.argv[2:] or None)
    elif part == "medmnist":
        run_medmnist(sys.argv[2] if len(sys.argv) > 2 else None)
    elif part == "pipeline":
        run_pipeline()
    print(f"Xong phần {part} trong {(time.perf_counter() - start) / 60:.1f} phút")
