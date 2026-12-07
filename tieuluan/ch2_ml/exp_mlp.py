"""Một MLP, ba cách cài: NumPy (tự viết lan truyền tiến/ngược + Adam), PyTorch và Keras, trên cùng dữ liệu tiểu đường.

Ba bản dùng chung: kiến trúc (vào → 32 → 16 → 1), trọng số khởi tạo (sinh bằng NumPy rồi chép sang),
thứ tự các lô trong mỗi epoch, Adam (η = 0,001, β₁ = 0,9, β₂ = 0,999, ε = 1e-8), hàm mất mát BCE.
Trước đó kiểm tra gradient (gradient check) cho bản NumPy.
Huấn luyện trên mẫu con 100 nghìn người của tập train BRFSS 2025 để ba bản chạy trong vài phút.

Chạy:  python -m tieuluan.ch2_ml.exp_mlp
"""

from __future__ import annotations

import json
import time

import numpy as np

from tieuluan.ch2_ml.data import OUT, SEED, diabetes_matrices, split_diabetes
from tieuluan.ch2_ml.models import (NumpyMLP, classification_metrics, gradient_check, he_init, keras_fit, keras_mlp,
                                    set_threads, torch_fit, torch_mlp, torch_predict)

N_SUB, HIDDEN, EPOCHS, BATCH, LR = 100_000, (32, 16), 12, 256, 1e-3


def load(n_sub: int = N_SUB):
    """Ma trận đủ đặc trưng của BRFSS 2025; train lấy mẫu con n_sub người."""
    split = split_diabetes()
    M, _ = diabetes_matrices(split, common=False)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(M["train"]), size=n_sub, replace=False)
    y = {"train": split.train["y"].to_numpy()[sub], "val": split.val["y"].to_numpy(), "test": split.test["y"].to_numpy()}
    return {"train": M["train"][sub], "val": M["val"], "test": M["test"]}, y


def main() -> None:
    set_threads(3)
    t0 = time.perf_counter()
    check = gradient_check()
    print("Gradient check:", check, flush=True)

    X, y = load()
    sizes = [X["train"].shape[1], *HIDDEN, 1]
    init = he_init(sizes, seed=SEED)
    rng = np.random.default_rng(SEED)
    order = [rng.permutation(len(X["train"])) for _ in range(EPOCHS)]
    runs = {}

    # 1) NumPy: forward, backward, Adam đều tự viết
    t = time.perf_counter()
    net = NumpyMLP(sizes, params=init)
    h = net.fit(X["train"].astype(np.float64), y["train"].astype(np.float64), EPOCHS, BATCH, LR, "adam",
                X["val"].astype(np.float64), y["val"].astype(np.float64), order=order)
    runs["NumPy (tự viết)"] = {"seconds": time.perf_counter() - t, "val_loss": h["val"][1:],
                               "p": net.predict(X["test"].astype(np.float64))}

    # 2) PyTorch: autograd tính gradient
    t = time.perf_counter()
    tm = torch_mlp(sizes, params=init)
    h = torch_fit(tm, X["train"], y["train"].astype(np.float32), "bce", EPOCHS, BATCH, LR, X["val"],
                  y["val"].astype(np.float32), order=order)
    runs["PyTorch"] = {"seconds": time.perf_counter() - t, "val_loss": h["val"], "p": torch_predict(tm, X["test"])}

    # 3) Keras (TensorFlow): model.compile + model.fit
    t = time.perf_counter()
    km = keras_mlp(sizes, params=init)
    h = keras_fit(km, X["train"], y["train"].astype(np.float32), EPOCHS, BATCH, LR, X["val"], y["val"].astype(np.float32),
                  order)
    runs["Keras (TensorFlow)"] = {"seconds": time.perf_counter() - t, "val_loss": h["val"],
                                  "p": km.predict(X["test"], batch_size=65536, verbose=0).ravel()}

    ref = runs["NumPy (tự viết)"]["p"]
    out = {"gradient_check": check, "architecture": sizes, "n_train": int(len(X["train"])), "epochs": EPOCHS,
           "batch_size": BATCH, "lr": LR, "n_params": int(sum(W.size + b.size for W, b in init)), "runs": {}}
    for name, r in runs.items():
        m = classification_metrics(y["test"], r["p"], 0.5)
        out["runs"][name] = {"seconds": round(r["seconds"], 1), "val_loss": [float(v) for v in r["val_loss"]],
                             "test_auc": m["auc"], "test_pr_auc": m["pr_auc"], "test_brier": m["brier"],
                             "max_abs_diff_vs_numpy": float(np.max(np.abs(r["p"] - ref))),
                             "mean_abs_diff_vs_numpy": float(np.mean(np.abs(r["p"] - ref)))}
        print(name, out["runs"][name]["test_auc"], out["runs"][name]["seconds"], flush=True)
    out["seconds_total"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mlp_three.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
