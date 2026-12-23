"""MLP sâu 6 lớp cài bằng ba cách (NumPy tự viết, Keras, PyTorch), chấm trên ba bộ dữ liệu bảng.

    BRFSS 2025   phân loại: đã được chẩn đoán tiểu đường hay chưa (khảo sát, không xét nghiệm)
    NHANES 21–23 phân loại: có tiểu đường theo xét nghiệm hoặc chẩn đoán (đầu vào không gồm A1C, đường huyết)
    Giá nhà Mỹ   hồi quy log(giá)

Mạng là hợp của các hàm:  f = g ∘ L6 ∘ R ∘ L5 ∘ R ∘ L4 ∘ R ∘ L3 ∘ R ∘ L2 ∘ R ∘ L1,
L là phép biến đổi tuyến tính xW + b, R là ReLU, g là sigmoid (phân loại) hoặc hàm đồng nhất (hồi quy).
Ba bản dùng chung trọng số khởi tạo, thứ tự lô và bộ tối ưu Adam, nên kết quả phải gần như trùng nhau.

Chạy:  python -m tieuluan.ch2_ml.exp_deep brfss|nhanes|house
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.paths import PROCESSED
from tieuluan.ch2_ml import data as D
from tieuluan.ch2_ml.models import (NumpyMLP, classification_metrics, he_init, keras_fit, keras_mlp,
                                    regression_metrics, set_threads, torch_fit, torch_mlp, torch_predict)

HIDDEN = [64, 64, 32, 32, 16]                       # năm lớp ẩn + một lớp ra = 6 lớp có tham số
LR = 1e-3
NHANES_NUM = ["age", "income_poverty_ratio", "bmi", "waist_cm", "sbp", "dbp", "total_cholesterol", "hdl"]
NHANES_CAT = ["sex", "race", "told_high_bp", "told_high_cholesterol", "ever_smoked", "current_smoker", "physically_active"]


# ------------------------------------------------------------------------------------------------ dữ liệu
def load_brfss(n_train: int = 100_000):
    split = D.split_diabetes()
    M, _ = D.diabetes_matrices(split, common=False)
    keep = np.random.default_rng(D.SEED).choice(len(M["train"]), n_train, replace=False)
    y = {k: getattr(split, k)["y"].to_numpy() for k in ("train", "val", "test")}
    return {**M, "train": M["train"][keep]}, {**y, "train": y["train"][keep]}


def load_nhanes_table() -> pd.DataFrame:
    """Người từ 20 tuổi có đo A1C; nhãn 1 nếu đã được chẩn đoán hoặc xét nghiệm đạt ngưỡng tiểu đường."""
    df = pd.read_csv(PROCESSED / "nhanes_2021_2023.csv")
    df = df[(df.age >= 20) & df.hba1c.notna()].reset_index(drop=True)
    df["y"] = ((df.diagnosed_diabetes == 1) | (df.undiagnosed_diabetes == 1)).astype(int)
    return df


def load_nhanes():
    df = load_nhanes_table()
    X = df[NHANES_NUM + NHANES_CAT].copy()
    X[NHANES_CAT] = X[NHANES_CAT].astype(object).where(X[NHANES_CAT].notna(), "missing").astype(str)
    tr, rest = train_test_split(np.arange(len(df)), test_size=0.4, stratify=df.y, random_state=D.SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=df.y[rest], random_state=D.SEED)
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NHANES_NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NHANES_CAT)]).fit(X.iloc[tr])
    parts = {"train": tr, "val": va, "test": te}
    return ({k: pre.transform(X.iloc[i]).astype(np.float32) for k, i in parts.items()},
            {k: df.y.to_numpy()[i] for k, i in parts.items()})


def load_house(n_train: int = 200_000):
    """Đặc trưng HouseFeatures (mục 2.3.3); huấn luyện trên mẫu con 200 nghìn căn để bản NumPy chạy trong vài phút."""
    df, _ = D.clean_house(D.load_house_raw())
    parts = D.split_by_property(df)
    parts["train"] = parts["train"].sample(n_train, random_state=D.SEED)
    hf = D.HouseFeatures()
    F = {"train": hf.fit_transform_oof(parts["train"])}
    F |= {k: hf.transform(parts[k]) for k in ("val", "test")}
    scaler = StandardScaler().fit(F["train"][hf.NUMERIC])
    return ({k: scaler.transform(v[hf.NUMERIC]).astype(np.float32) for k, v in F.items()},
            {k: parts[k]["log_price"].to_numpy() for k in F})


# tên: (hàm nạp, kiểu bài toán, số epoch, cỡ lô)
TASKS = {"brfss": (load_brfss, "cls", 8, 256), "nhanes": (load_nhanes, "cls", 12, 64), "house": (load_house, "reg", 8, 256)}


# ------------------------------------------------------------------------------------------------ ba bản cài đặt
def train_three(X, y, task: str, epochs: int, batch: int) -> tuple[dict, list[int]]:
    """Trả về {tên bản: (dự báo trên test, mất mát validation từng epoch, số giây)}."""
    sizes = [X["train"].shape[1], *HIDDEN, 1]
    init = he_init(sizes, seed=D.SEED)
    rng = np.random.default_rng(D.SEED)
    order = [rng.permutation(len(X["train"])) for _ in range(epochs)]
    reg = task == "reg"
    yt, yv, runs = y["train"].astype(np.float32), y["val"].astype(np.float32), {}

    t = time.perf_counter()
    net = NumpyMLP(sizes, output="linear" if reg else "sigmoid", loss="mse" if reg else "bce", params=init)
    h = net.fit(X["train"].astype(np.float64), yt.astype(np.float64), epochs, batch, LR, "adam",
                X["val"].astype(np.float64), yv.astype(np.float64), order=order)
    runs["NumPy (tự viết)"] = (net.predict(X["test"].astype(np.float64)), h["val"][1:], time.perf_counter() - t)

    t = time.perf_counter()
    km = keras_mlp(sizes, params=init, output="linear" if reg else "sigmoid")
    h = keras_fit(km, X["train"], yt, epochs, batch, LR, X["val"], yv, order, loss="mse" if reg else "binary_crossentropy")
    runs["Keras"] = (km.predict(X["test"], batch_size=65536, verbose=0).ravel().astype(np.float64), h["val"], time.perf_counter() - t)

    t = time.perf_counter()
    tm = torch_mlp(sizes, params=init)
    h = torch_fit(tm, X["train"], yt, "mse" if reg else "bce", epochs, batch, LR, X["val"], yv, order=order)
    runs["PyTorch"] = (torch_predict(tm, X["test"], "linear" if reg else "sigmoid").astype(np.float64), h["val"], time.perf_counter() - t)
    return runs, sizes


def baselines(X, y, task: str) -> dict:
    """Hai mốc so sánh trên đúng tập huấn luyện đó: mô hình tuyến tính và cây tăng cường gradient."""
    if task == "reg":
        fits = {"Hồi quy tuyến tính": LinearRegression(), "HistGradientBoosting": HistGradientBoostingRegressor(random_state=0)}
        return {k: m.fit(X["train"], y["train"]).predict(X["test"]) for k, m in fits.items()}
    fits = {"Hồi quy logistic": LogisticRegression(max_iter=1000), "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0)}
    return {k: m.fit(X["train"], y["train"]).predict_proba(X["test"])[:, 1] for k, m in fits.items()}


def main(name: str) -> None:
    set_threads(3)
    loader, task, epochs, batch = TASKS[name]
    X, y = loader()
    shift, scale = (y["train"].mean(), y["train"].std()) if task == "reg" else (0.0, 1.0)     # hồi quy: chuẩn hóa nhãn
    runs, sizes = train_three(X, {k: (v - shift) / scale for k, v in y.items()}, task, epochs, batch)
    score = (lambda p: regression_metrics(y["test"], p)) if task == "reg" else (lambda p: classification_metrics(y["test"], p))
    ref = runs["NumPy (tự viết)"][0]
    out = {"task": task, "sizes": sizes, "epochs": epochs, "batch": batch, "lr": LR,
           "n": {k: len(v) for k, v in y.items()}, "n_params": int(sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))),
           "positive_rate": float(y["train"].mean()) if task == "cls" else None, "runs": {}, "baselines": {}}
    for k, (p, val, sec) in runs.items():
        out["runs"][k] = {**score(p * scale + shift), "val_loss": [float(v) for v in val], "seconds": sec,
                          "mean_abs_diff_vs_numpy": float(np.abs(p - ref).mean())}
        print(name, k, {m: round(out["runs"][k][m], 4) for m in (("r2_log", "mape") if task == "reg" else ("auc", "pr_auc"))}, round(sec), flush=True)
    for k, p in baselines(X, y, task).items():
        out["baselines"][k] = score(p)
    (D.OUT / f"deep_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
