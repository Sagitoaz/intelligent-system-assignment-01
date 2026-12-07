"""Thí nghiệm chính của Chương 4: dự báo lợi suất ngày kế tiếp (hồi quy) và hướng tăng/giảm (phân loại) của 19 mã.

So sánh trên CÙNG dữ liệu, cùng cách chia theo thời gian:
- đường cơ sở ngây thơ: lợi suất 0 (giá đi ngẫu nhiên), trung bình lịch sử, lớp đa số, lặp lại hướng hôm nay;
- mô hình tuyến tính: Ridge (hồi quy), Logistic (phân loại) trên cửa sổ đã duỗi phẳng;
- mạng sâu PyTorch: SimpleRNN, LSTM, GRU, CNN-1D, Transformer nhỏ (3 hạt giống, dự báo = trung bình 3 hạt giống);
- LSTM viết bằng Keras để đối chiếu với LSTM PyTorch;
- độ nhạy của LSTM theo độ dài cửa sổ (10, 20, 60, 120 phiên).

Chạy:  python -m tieuluan.ch4_rnn.experiments      (khoảng 1 giờ trên CPU 3 luồng)
Kết quả: results/tieuluan/ch4_rnn/stocks.json, test_predictions.csv, summary.json; mô hình: models/tieuluan/ch4_rnn/
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from common.paths import MODELS, RAW, RESULTS
from tieuluan.ch4_rnn import data as D
from tieuluan.ch4_rnn.models import MODEL_NAMES, build, build_keras_lstm, n_params
from tieuluan.ch4_rnn.stats import accuracy_test, classification_metrics, diebold_mariano, regression_metrics
from tieuluan.ch4_rnn.train import fit, predict

OUT = RESULTS / "tieuluan" / "ch4_rnn"
MODEL_DIR = MODELS / "tieuluan" / "ch4_rnn"
CACHE = RAW / "ch4_rnn_cache"            # dự báo của từng lần chạy, để chạy tiếp được nếu bị ngắt (gitignored)
SEEDS = (0, 1, 2)
DEEP = ["rnn", "lstm", "gru", "cnn", "transformer"]
WINDOWS = [10, 20, 60, 120]
KEEP = ("params", "seconds", "best_epoch", "history_seed0")     # thông tin huấn luyện giữ lại trong stocks.json


def flat(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


def to_return(z: np.ndarray, split: D.Split) -> np.ndarray:
    """Đổi dự báo đã chuẩn hóa về lợi suất log: r = μ + σ·z (μ, σ của mã đó trên tập train)."""
    return split.meta.mu.to_numpy() + split.meta.sd.to_numpy() * z


# ------------------------------------------------------------------------------------------------ đường cơ sở
def baseline_predictions(s: dict[str, D.Split]) -> tuple[dict, dict]:
    """Dự báo của các đường cơ sở và mô hình tuyến tính trên val và test. Siêu tham số chọn trên val."""
    reg, cls = {}, {}
    for part in ("val", "test"):
        sp = s[part]
        last_return = sp.X[:, -1, 0] * sp.meta.sd.to_numpy() + sp.meta.mu.to_numpy()
        reg.setdefault("Lợi suất 0 (ngây thơ)", {})[part] = np.zeros(len(sp))
        reg.setdefault("Trung bình lịch sử", {})[part] = sp.meta.mu.to_numpy()
        cls.setdefault("Lớp đa số", {})[part] = np.full(len(sp), s["train"].up.mean())
        cls.setdefault("Lặp lại hướng hôm nay", {})[part] = (last_return > 0).astype(float)
    best = min((1.0, 10.0, 100.0, 1000.0, 10000.0), key=lambda a: np.mean(
        (to_return(Ridge(alpha=a).fit(flat(s["train"].X), s["train"].y_z).predict(flat(s["val"].X)), s["val"]) - s["val"].y) ** 2))
    ridge = Ridge(alpha=best).fit(flat(s["train"].X), s["train"].y_z)
    reg["Hồi quy tuyến tính (Ridge)"] = {p: to_return(ridge.predict(flat(s[p].X)), s[p]) for p in ("val", "test")}
    best_c = max((1e-4, 1e-3, 1e-2, 1e-1), key=lambda c: (LogisticRegression(C=c, max_iter=500).fit(
        flat(s["train"].X), s["train"].up).predict(flat(s["val"].X)) == s["val"].up).mean())
    logit = LogisticRegression(C=best_c, max_iter=500).fit(flat(s["train"].X), s["train"].up)
    cls["Hồi quy logistic"] = {p: logit.predict_proba(flat(s[p].X))[:, 1] for p in ("val", "test")}
    return reg, cls


# ------------------------------------------------------------------------------------------------ mạng sâu
def run_deep(kind: str, task: str, seed: int, s: dict[str, D.Split], window: int, tag: str = "") -> dict:
    """Huấn luyện một mạng (hoặc đọc lại từ bộ đệm) và trả về dự báo val/test cùng lịch sử loss."""
    name = f"{task}_{kind}_w{window}_s{seed}{tag}"
    cache = CACHE / f"{name}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    target = (lambda sp: sp.y_z) if task == "regression" else (lambda sp: sp.up)
    model = build(kind, s["train"].X.shape[2], window)
    res = fit(model, s["train"].X, target(s["train"]), s["val"].X, target(s["val"]), task, seed=seed,
              epochs=25, patience=4)
    out = {"best_epoch": res.best_epoch, "seconds": res.seconds, "history": res.history, "params": n_params(model)}
    for part in ("val", "test"):
        raw = predict(model, s[part].X)
        out[part] = (to_return(raw, s[part]) if task == "regression" else 1 / (1 + np.exp(-raw))).tolist()
    if seed == 0 and window == D.WINDOW:
        torch.save(model.state_dict(), MODEL_DIR / f"stock_{task}_{kind}.pt")
    cache.write_text(json.dumps(out))
    print(f"{name}: epoch tốt nhất {res.best_epoch}, {res.seconds:.0f} s", flush=True)
    return out


def run_keras(seed: int, s: dict[str, D.Split]) -> dict:
    """LSTM bằng Keras, cùng kiến trúc, cùng dữ liệu, bài hồi quy."""
    cache = CACHE / f"regression_keras_lstm_s{seed}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import keras
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = build_keras_lstm(D.WINDOW, s["train"].X.shape[2], seed=seed)
    stop = keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
    start = time.perf_counter()
    hist = model.fit(s["train"].X, s["train"].y_z, validation_data=(s["val"].X, s["val"].y_z), epochs=25,
                     batch_size=256, callbacks=[stop], verbose=0)
    out = {"seconds": time.perf_counter() - start, "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
           "params": int(model.count_params()), "history": {"train": hist.history["loss"], "val": hist.history["val_loss"]}}
    for part in ("val", "test"):
        out[part] = to_return(model.predict(s[part].X, batch_size=2048, verbose=0).ravel(), s[part]).tolist()
    cache.write_text(json.dumps(out))
    print(f"keras lstm s{seed}: {out['seconds']:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ đánh giá
def evaluate_regression(preds: dict, s: dict[str, D.Split]) -> dict:
    """Chỉ số val/test, kiểm định DM so với dự báo 0, và chỉ số tách theo thị trường Mỹ / Việt Nam."""
    test, zero = s["test"], np.zeros(len(s["test"]))
    out = {}
    for name, p in preds.items():
        row = {"val": regression_metrics(s["val"].y, np.asarray(p["val"])),
               "test": regression_metrics(test.y, np.asarray(p["test"]))}
        if np.any(np.asarray(p["test"]) != 0):
            row["dm_vs_zero"] = diebold_mariano((np.asarray(p["test"]) - test.y) ** 2, (zero - test.y) ** 2, test.meta.date)
        row["by_market"] = {m: regression_metrics(test.y[test.meta.market == m], np.asarray(p["test"])[test.meta.market == m])
                            for m in ("US", "VN")}
        out[name] = {**row, **{k: p[k] for k in KEEP if k in p}}
    return out


def evaluate_direction(preds: dict, s: dict[str, D.Split]) -> dict:
    """Độ chính xác hướng, ROC-AUC, khoảng tin cậy bootstrap và kiểm định so với lớp đa số."""
    test = s["test"]
    majority = np.full(len(test), float(s["train"].up.mean() >= 0.5))
    out = {}
    for name, p in preds.items():
        prob = np.asarray(p["test"])
        row = {"val": classification_metrics(s["val"].up, np.asarray(p["val"])),
               "test": classification_metrics(test.up, prob),
               "vs_majority": accuracy_test((prob >= 0.5) == test.up, majority == test.up, test.meta.date),
               "by_market": {m: classification_metrics(test.up[test.meta.market == m], prob[test.meta.market == m])
                             for m in ("US", "VN")}}
        out[name] = {**row, **{k: p[k] for k in KEEP if k in p}}
    return out


def ensemble(runs: list[dict]) -> dict:
    """Dự báo cuối của một kiến trúc = trung bình dự báo của các hạt giống; giữ thêm chỉ số từng hạt giống."""
    return {"val": np.mean([r["val"] for r in runs], axis=0), "test": np.mean([r["test"] for r in runs], axis=0),
            "params": runs[0]["params"], "seconds": float(np.mean([r["seconds"] for r in runs])),
            "best_epoch": [r["best_epoch"] for r in runs], "history_seed0": runs[0]["history"], "seeds": runs}


def seed_spread(runs: list[dict], s: dict[str, D.Split], task: str) -> dict:
    """Trung bình và độ lệch chuẩn giữa các hạt giống của chỉ số chính trên test."""
    if task == "regression":
        vals = [regression_metrics(s["test"].y, np.asarray(r["test"]))["rmse"] for r in runs]
    else:
        vals = [classification_metrics(s["test"].up, np.asarray(r["test"]))["accuracy"] for r in runs]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}


def window_sensitivity(prices: pd.DataFrame) -> list[dict]:
    """LSTM hồi quy với cửa sổ 10, 20, 60, 120 phiên: nhìn xa hơn có giúp dự báo không?"""
    rows = []
    for window in WINDOWS:
        s = D.make_splits(window, prices)
        runs = [run_deep("lstm", "regression", seed, s, window) for seed in SEEDS]
        m = ensemble(runs)
        rows.append({"window": window, "n_train": len(s["train"]),
                     "val": regression_metrics(s["val"].y, m["val"]), "test": regression_metrics(s["test"].y, m["test"])})
    return rows


def price_level_r2(prices: pd.DataFrame) -> dict:
    """R² khi dự báo MỨC GIÁ ^GSPC ngày mai bằng giá hôm nay (không học gì) trên giai đoạn test: luôn rất cao."""
    g = prices[prices.ticker == "^GSPC"].set_index("date").adj_close
    actual, naive = g[g.index > D.VAL_END], g.shift(1)[g.index > D.VAL_END]
    return {"r2_price_naive": float(1 - ((actual - naive) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
            "rmse_points": float(np.sqrt(((actual - naive) ** 2).mean())), "mean_level": float(actual.mean())}


def save_predictions(s: dict[str, D.Split], reg: dict, cls: dict) -> None:
    """Dự báo trên test của mọi mô hình (để vẽ hình và để notebook đọc lại mà không cần huấn luyện)."""
    test = s["test"]
    frame = test.meta[["date", "ticker", "market"]].copy()
    frame["actual_return"] = test.y
    for name, p in reg.items():
        frame[f"reg::{name}"] = np.round(np.asarray(p["test"]), 7)
    for name, p in cls.items():
        frame[f"prob::{name}"] = np.round(np.asarray(p["test"]), 5)
    frame.to_csv(OUT / "test_predictions.csv", index=False, date_format="%Y-%m-%d")


def pick_best(evaluated: dict, exclude: set, key: str, lower: bool) -> str:
    """Chọn mô hình tốt nhất theo VALIDATION (không nhìn test) trong các mô hình có học."""
    names = [n for n in evaluated if n not in exclude]
    return (min if lower else max)(names, key=lambda n: evaluated[n]["val"][key])


def main() -> None:
    for folder in (OUT, MODEL_DIR, CACHE):
        folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    prices = D.load_prices()
    s = D.make_splits(D.WINDOW, prices)
    reg, cls = baseline_predictions(s)
    spread = {"regression": {}, "direction": {}}
    for task, store in (("regression", reg), ("direction", cls)):
        for kind in DEEP:
            runs = [run_deep(kind, task, seed, s, D.WINDOW) for seed in SEEDS]
            store[MODEL_NAMES[kind]] = ensemble(runs)
            spread[task][MODEL_NAMES[kind]] = seed_spread(runs, s, task)
    keras_runs = [run_keras(seed, s) for seed in SEEDS]
    reg["LSTM (Keras)"] = ensemble(keras_runs)
    spread["regression"]["LSTM (Keras)"] = seed_spread(keras_runs, s, "regression")

    regression = evaluate_regression(reg, s)
    direction = evaluate_direction(cls, s)
    for task, table in (("regression", regression), ("direction", direction)):
        for name, row in table.items():
            if name in spread[task]:
                row["seed_spread"] = spread[task][name]
    save_predictions(s, reg, cls)

    result = {
        "tickers": D.TICKERS, "window": D.WINDOW, "features": D.FEATURES,
        "split": {p: {"n": len(s[p]), "first": str(s[p].meta.date.min().date()), "last": str(s[p].meta.date.max().date()),
                      "up_share": float(s[p].up.mean()), "ret_sd": float(s[p].y.std())} for p in s},
        "regression": regression, "direction": direction,
        "windows": window_sensitivity(prices), "price_level": price_level_r2(prices),
        "seconds": time.perf_counter() - start}
    (OUT / "stocks.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary(prices, s, regression, direction)
    print("xong", round(result["seconds"]), "giây")


def write_summary(prices: pd.DataFrame, s: dict, regression: dict, direction: dict) -> None:
    """Tóm tắt cho báo cáo Project: mô hình tốt nhất (chọn trên validation) và đường cơ sở, đo trên test."""
    naive = {"Lợi suất 0 (ngây thơ)", "Trung bình lịch sử"}
    best_reg = pick_best(regression, naive, "rmse", lower=True)
    best_dir = pick_best(direction, {"Lớp đa số", "Lặp lại hướng hôm nay"}, "accuracy", lower=False)
    summary = {
        "tickers": D.TICKERS,
        "period": f"{prices.date.min().date()}..{prices.date.max().date()}",
        "n_rows": int(len(prices)),
        "test_period": f"{s['test'].meta.date.min().date()}..{s['test'].meta.date.max().date()}",
        "best_model_regression": best_reg,
        "rmse": regression[best_reg]["test"]["rmse"], "mae": regression[best_reg]["test"]["mae"],
        "naive_rmse": regression["Lợi suất 0 (ngây thơ)"]["test"]["rmse"],
        "dm_p_value_vs_naive": regression[best_reg].get("dm_vs_zero", {}).get("p_value"),
        "best_model_direction": best_dir,
        "direction_accuracy": direction[best_dir]["test"]["accuracy"],
        "majority_accuracy": direction["Lớp đa số"]["test"]["accuracy"],
        "direction_p_value_vs_majority": direction[best_dir]["vs_majority"]["p_value"],
        "units": "rmse, mae: % lợi suất log ngày kế tiếp; accuracy: tỉ lệ đoán đúng hướng",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
