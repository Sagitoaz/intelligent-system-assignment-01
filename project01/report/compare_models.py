"""Gom số liệu so sánh mô hình cho báo cáo (Hình 2.5–2.7, Bảng 2.9) vào results/project01/model_comparison.json.

- Đoán nguy cơ: đọc điểm MLP đã lưu; tính lại hồi quy logistic đúng như train/train_dl.py để có thêm recall từng lớp
  (lúc huấn luyện chỉ lưu accuracy, macro-F1, AUC). Dừng ngay nếu ba điểm này không khớp bản đã lưu.
- Đường huyết và ảnh đáy mắt: đọc kết quả đã lưu của tiểu luận (Chương 4 và Chương 3), không huấn luyện lại.

Chạy (khoảng 20 giây, không ghi đè mô hình nào):  python -m project01.report.compare_models
"""
from __future__ import annotations

import json
import math
import re
import struct

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from common.paths import RESULTS, ROOT
from project01.train import brfss

SEED = 42   # cùng hạt giống với train/train_dl.py nên cùng tập kiểm tra


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scores(y, label, auc) -> dict:
    return dict(accuracy=float(accuracy_score(y, label)), macro_f1=float(f1_score(y, label, average="macro", zero_division=0)), auc=float(auc),
                recall_per_class=recall_score(y, label, average=None, zero_division=0).tolist())


def risk() -> dict:
    saved = read(RESULTS / "project01" / "dl_model.json")
    X, y, _ = brfss.load(2025)
    a, b, ya, yb = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    mean, std = a.mean(axis=0), a.std(axis=0) + 1e-6
    model = LogisticRegression(max_iter=300, class_weight="balanced").fit((a - mean) / std, ya)
    p = model.predict_proba((b - mean) / std)
    logistic = scores(yb, p.argmax(1), roc_auc_score(yb, p, multi_class="ovr"))
    old = saved["baseline"]
    for new_key, old_key in (("accuracy", "accuracy"), ("macro_f1", "macro_f1"), ("auc", "auc_ovr")):
        assert abs(logistic[new_key] - old[old_key]) < 1e-3, (new_key, logistic[new_key], old[old_key])
    raw = saved["argmax_without_scale"]
    return {"always_none": scores(yb, np.zeros_like(yb), 0.5), "logistic": logistic,      # xác suất hằng số nên AUC = 0,5
            "mlp_argmax": dict(accuracy=raw["accuracy"], macro_f1=raw["macro_f1"], auc=saved["auc_ovr"], recall_per_class=raw["recall_per_class"]),
            "mlp": dict(accuracy=saved["accuracy"], macro_f1=saved["macro_f1"], auc=saved["auc_ovr"], recall_per_class=saved["recall_per_class"])}


def glucose() -> dict:
    d = read(RESULTS / "tieuluan" / "ch4_rnn" / "deep_cgm.json")
    return {"keep_last": d["baselines"]["Giữ nguyên giá trị cuối"]["rmse"], "ridge": d["baselines"]["Hồi quy Ridge"]["rmse"],
            "lstm": d["runs"]["NumPy (tự viết)"]["rmse"], "n_train": d["n"]["train"], "n_test": d["n"]["test"]}


def retina() -> dict:
    d = read(RESULTS / "tieuluan" / "ch3_cnn" / "medmnist.json")
    out = {"n_train": d["retinamnist|64|vgg16"]["sizes"]["train"]}
    for key, name in (("vgg16", "cnn"), ("resnet18_scratch", "resnet_scratch"), ("resnet18_imagenet", "resnet_transfer")):
        runs = [r["test"] for r in d[f"retinamnist|64|{key}"]["runs"]]
        for m in ("auc", "acc"):
            v = [r[m] for r in runs]
            out.setdefault(name, {"runs": len(runs)})[m] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else None}
    return out


def ready_made() -> dict:
    """Số lớp và số tham số của ba mô hình có sẵn, đếm từ tệp mô hình trên máy (không gõ tay)."""
    from safetensors import safe_open
    out = {}
    for name, folder in (("minilm", ROOT / "models" / "chapter04" / "embedding"), ("qwen", ROOT / "models" / "chapter05" / "llm")):
        n = 0
        for f in folder.glob("*.safetensors"):
            with safe_open(str(f), "np") as h:
                n += sum(math.prod(h.get_slice(k).get_shape()) for k in h.keys())
        out[name] = {"layers": read(folder / "config.json")["num_hidden_layers"], "n_params": n}
    # envit5 ở định dạng CTranslate2: đọc tên và kích thước từng ma trận trong model.bin, bỏ qua phần số
    encoder, decoder, n = set(), set(), 0
    with open(ROOT / "models" / "project01" / "envit5_ct2" / "model.bin", "rb") as f:
        def u(code, size):
            return struct.unpack("<" + code, f.read(size))[0]

        def text():
            return f.read(u("H", 2)).rstrip(b"\0").decode()
        u("I", 4), text(), u("I", 4)
        for _ in range(u("I", 4)):
            key = text()
            dims = [u("I", 4) for _ in range(u("B", 1))]
            u("B", 1)
            f.seek(u("I", 4), 1)
            if key.endswith(("weight", "bias", "gamma", "beta")):
                n += math.prod(dims)
            m = re.search(r"(encoder|decoder)/layer_(\d+)/", key)
            if m:
                (encoder if m[1] == "encoder" else decoder).add(int(m[2]))
    out["envit5"] = {"layers": len(encoder) + len(decoder), "encoder": len(encoder), "decoder": len(decoder), "n_params": n}
    return out


def own() -> dict:
    """Số lớp có tham số và số tham số của ba mạng tự huấn luyện."""
    lstm = read(RESULTS / "tieuluan" / "ch4_rnn" / "deep_cgm.json")
    eye = read(RESULTS / "tieuluan" / "ch3_cnn" / "medmnist.json")
    with np.load(ROOT / "project01" / "artifacts" / "dl_model.npz") as z:
        mlp = int(z["n_layers"])
    return {"mlp": {"layers": mlp, "n_params": read(RESULTS / "project01" / "dl_model.json")["n_params"]},
            "lstm": {"layers": len(lstm["layer_params"]), "n_params": lstm["n_params"]},
            "cnn": {"layers": 7, "n_params": eye["retinamnist|64|vgg16"]["n_params"]},          # 6 tích chập + 1 lớp ra (models.VGGStyle)
            "resnet": {"layers": 18, "n_params": eye["retinamnist|64|resnet18_imagenet"]["n_params"]}}   # 17 tích chập + 1 lớp ra


def main() -> None:
    out = {"risk": risk(), "glucose_rmse": glucose(), "retina": retina(), "models": {**own(), **ready_made()}}
    path = RESULTS / "project01" / "model_comparison.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
