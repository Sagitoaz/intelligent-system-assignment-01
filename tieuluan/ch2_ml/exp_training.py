"""Các thí nghiệm minh họa cách huấn luyện mạng nơ-ron (dữ liệu tiểu đường BRFSS 2025):

1. Batch GD, SGD (lô 1 mẫu), mini-batch GD (lô 64) với cùng tốc độ học – NumPy tự viết.
2. Ảnh hưởng của tốc độ học η – mini-batch GD.
3. Hàm mất mát: sigmoid + MSE so với sigmoid + BCE, cùng khởi tạo.
4. Quá khớp và chính quy hóa: MLP lớn trên 3.000 người, so không chính quy hóa, L2, dropout, dừng sớm.

Chạy:  python -m tieuluan.ch2_ml.exp_training
"""

from __future__ import annotations

import json
import time

import numpy as np

from tieuluan.ch2_ml.data import OUT, SEED, diabetes_matrices, split_diabetes
from tieuluan.ch2_ml.models import NumpyMLP, bce, classification_metrics, he_init, set_threads, torch_fit, torch_mlp, torch_predict

N_GD = 20_000            # mẫu con cho thí nghiệm gradient descent (vòng lặp Python của SGD lô 1 mẫu khá chậm)
N_SMALL = 3_000          # tập train nhỏ để mạng lớn dễ quá khớp


def subsets():
    split = split_diabetes()
    M, _ = diabetes_matrices(split, common=False)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(M["train"]))
    y_tr = split.train["y"].to_numpy()
    data = {"gd": (M["train"][perm[:N_GD]].astype(np.float64), y_tr[perm[:N_GD]].astype(np.float64)),
            "small": (M["train"][perm[:N_SMALL]], y_tr[perm[:N_SMALL]])}
    val_idx = rng.choice(len(M["val"]), size=20_000, replace=False)
    data["val_gd"] = (M["val"][val_idx].astype(np.float64), split.val["y"].to_numpy()[val_idx].astype(np.float64))
    data["val"] = (M["val"], split.val["y"].to_numpy())
    data["test"] = (M["test"], split.test["y"].to_numpy())
    return data


def gd_variants(data, epochs: int = 20, lr: float = 0.05) -> dict:
    """Ba biến thể chỉ khác KÍCH THƯỚC LÔ: n (batch), 1 (stochastic), 64 (mini-batch)."""
    (X, y), (Xv, yv) = data["gd"], data["val_gd"]
    sizes = [X.shape[1], 16, 1]
    init = he_init(sizes, seed=SEED)
    out = {}
    for name, bs in (("Batch GD (lô = 20.000)", len(X)), ("Mini-batch GD (lô = 64)", 64), ("SGD (lô = 1)", 1)):
        net = NumpyMLP(sizes, params=init)
        h = net.fit(X, y, epochs, bs, lr, "sgd", Xv, yv, seed=SEED)
        out[name] = {"batch_size": bs, **h, "updates_per_epoch": int(np.ceil(len(X) / bs))}
        print(name, round(h["val"][-1], 4), round(h["seconds"][-1], 1), flush=True)
    return out


def learning_rates(data, epochs: int = 20) -> dict:
    """Mini-batch GD (lô 64) với η từ rất nhỏ tới rất lớn."""
    (X, y), (Xv, yv) = data["gd"], data["val_gd"]
    sizes = [X.shape[1], 16, 1]
    init = he_init(sizes, seed=SEED)
    out = {}
    for lr in (0.0005, 0.005, 0.05, 0.5, 5.0):
        net = NumpyMLP(sizes, params=init)
        with np.errstate(all="ignore"):
            h = net.fit(X, y, epochs, 64, lr, "sgd", Xv, yv, seed=SEED)
        out[str(lr)] = {"val": [float(v) if np.isfinite(v) else None for v in h["val"]],
                        "train": [float(v) if np.isfinite(v) else None for v in h["train"]]}
        print("lr", lr, out[str(lr)]["val"][-1], flush=True)
    return out


def loss_functions(data, epochs: int = 20, lr: float = 0.05) -> dict:
    """Cùng mạng, cùng khởi tạo, chỉ đổi hàm mất mát của lớp ra sigmoid: MSE hay BCE."""
    (X, y), (Xv, yv) = data["gd"], data["val_gd"]
    sizes = [X.shape[1], 16, 1]
    init = he_init(sizes, seed=SEED)
    out = {}
    for loss in ("mse", "bce"):
        net = NumpyMLP(sizes, output="sigmoid", loss=loss, params=init)
        rng = np.random.default_rng(SEED)
        bce_curve, auc_curve = [], []
        for _ in range(epochs):
            net.fit(X, y, 1, 64, lr, "sgd", seed=int(rng.integers(1e9)))
            p = net.predict(Xv)
            bce_curve.append(bce(yv, p))
            auc_curve.append(classification_metrics(yv.astype(int), p)["auc"])
        out[loss] = {"val_bce": bce_curve, "val_auc": auc_curve}
    # Đường cong lý thuyết cho một ca dương tính (y = 1): mất mát và độ lớn gradient theo z
    p = np.linspace(0.001, 0.999, 200)
    out["theory"] = {"p": p.tolist(), "mse": ((1 - p) ** 2).tolist(), "bce": (-np.log(p)).tolist(),
                     "grad_mse": (2 * (1 - p) * p * (1 - p)).tolist(), "grad_bce": (1 - p).tolist()}
    return out


def regularization(data, epochs: int = 150) -> dict:
    """MLP 256-256 trên 3.000 người: không chính quy hóa, L2, dropout, dừng sớm, và kết hợp."""
    (X, y), (Xv, yv), (Xt, yt) = data["small"], data["val"], data["test"]
    configs = {"Không chính quy hóa": {}, "L2 (λ = 1e-3)": {"weight_decay": 1e-3},
               "Dropout (p = 0,5)": {"dropout": 0.5}, "Dừng sớm (patience = 10)": {"patience": 10},
               "Dropout + L2 + dừng sớm": {"dropout": 0.5, "weight_decay": 1e-3, "patience": 10}}
    out = {}
    for name, cfg in configs.items():
        model = torch_mlp([X.shape[1], 256, 256, 1], dropout=cfg.get("dropout", 0.0))
        t = time.perf_counter()
        h = torch_fit(model, X, y.astype(np.float32), "bce", epochs, 64, 1e-3, Xv, yv.astype(np.float32),
                      weight_decay=cfg.get("weight_decay", 0.0), patience=cfg.get("patience"), seed=SEED)
        m = classification_metrics(yt, torch_predict(model, Xt))
        train_m = classification_metrics(y, torch_predict(model, X))
        out[name] = {"train": h["train"], "val": h["val"], "best_epoch": h["best_epoch"], "epochs_run": len(h["train"]),
                     "test_auc": m["auc"], "test_bce": bce(yt, torch_predict(model, Xt)), "train_auc": train_m["auc"],
                     "seconds": round(time.perf_counter() - t, 1)}
        print(name, round(m["auc"], 3), len(h["train"]), flush=True)
    return out


def main() -> None:
    set_threads(3)
    t0 = time.perf_counter()
    data = subsets()
    out = {"n_gd": N_GD, "n_small": N_SMALL, "gd": gd_variants(data), "lr": learning_rates(data),
           "losses": loss_functions(data), "regularization": regularization(data)}
    out["seconds_total"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "training.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Xong sau", out["seconds_total"], "giây")


if __name__ == "__main__":
    main()
