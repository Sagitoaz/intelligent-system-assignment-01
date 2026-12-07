"""Thực nghiệm hồi quy giá nhà Hoa Kỳ (USA Real Estate, realtor.com): dự báo log(giá).

So sánh: trung vị (đường cơ sở), trung bình khu vực, hồi quy tuyến tính (Ridge), rừng ngẫu nhiên,
HistGradientBoosting và MLP (PyTorch). Hai cách chia:
  (A) theo căn nhà 80/10/10 trên toàn bộ dữ liệu đã làm sạch;
  (B) theo thời gian trên các căn đã bán: học 10/2021–01/2022, kiểm tra 03–05/2022.
Kết quả: results/tieuluan/ch2_ml/house.json, mô hình tốt nhất: models/tieuluan/ch2_ml/house_hgb.joblib

Chạy:  python -m tieuluan.ch2_ml.exp_house
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from tieuluan.ch2_ml.data import MODEL_DIR, OUT, SEED, HouseFeatures, clean_house, load_house_raw, split_by_property, split_by_time
from tieuluan.ch2_ml.models import regression_metrics, set_threads, torch_fit, torch_mlp, torch_predict

SUBSAMPLE = 200_000            # rừng ngẫu nhiên và quét độ sâu cây dùng mẫu con 200 nghìn căn để vừa thời gian CPU


def linear_pipeline():
    """Bang → one-hot; các cột số → chuẩn hóa; rồi hồi quy tuyến tính có phạt L2 nhẹ (Ridge)."""
    pre = ColumnTransformer([("state", OneHotEncoder(handle_unknown="ignore"), ["state_code"]),
                             ("num", StandardScaler(), HouseFeatures.NUMERIC)])
    return make_pipeline(pre, Ridge(alpha=1.0))


def hgb_model():
    """Cây tăng cường gradient theo histogram; cột bang (cột cuối) là biến phân loại."""
    return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features=[len(HouseFeatures.NUMERIC)],
                                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                         random_state=SEED)


def mlp_design(train_x: pd.DataFrame):
    """Bộ biến đổi cho MLP: one-hot bang + chuẩn hóa cột số (fit trên train)."""
    return ColumnTransformer([("state", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["state_code"]),
                              ("num", StandardScaler(), HouseFeatures.NUMERIC)]).fit(train_x)


def fit_mlp(X: dict, y: dict) -> tuple[object, dict, object, float, float]:
    """MLP 2 lớp ẩn (128, 64), hàm mất mát MSE trên log(giá) đã chuẩn hóa, Adam, dừng sớm theo validation."""
    design = mlp_design(X["train"])
    mats = {k: design.transform(v).astype(np.float32) for k, v in X.items()}
    mu, sd = y["train"].mean(), y["train"].std()
    model = torch_mlp([mats["train"].shape[1], 128, 64, 1])
    hist = torch_fit(model, mats["train"], ((y["train"] - mu) / sd).astype(np.float32), "mse", epochs=25,
                     batch_size=2048, lr=1e-3, X_val=mats["val"], y_val=((y["val"] - mu) / sd).astype(np.float32),
                     patience=4)
    return model, hist, design, mu, sd


def evaluate_models(split: dict[str, pd.DataFrame], with_slow: bool) -> tuple[dict, dict]:
    """Huấn luyện mọi mô hình trên một cách chia; trả về chỉ số trên val/test và các mô hình đã huấn luyện."""
    feats = HouseFeatures()
    X = {"train": feats.fit_transform_oof(split["train"]), "val": feats.transform(split["val"]),
         "test": feats.transform(split["test"])}
    y = {k: v["log_price"].to_numpy() for k, v in split.items()}
    results, fitted = {}, {"features": feats}

    def record(name, predict, seconds):
        results[name] = {"val": regression_metrics(y["val"], predict(X["val"])),
                         "test": regression_metrics(y["test"], predict(X["test"])), "fit_seconds": round(seconds, 1)}
        print(name, {k: round(v, 3) for k, v in results[name]["test"].items()}, flush=True)

    med = float(np.median(y["train"]))
    record("Trung vị toàn bộ (đường cơ sở)", lambda x: np.full(len(x), med), 0.0)
    record("Trung bình theo mã bưu chính", lambda x: x["zip_te_price"].to_numpy(), 0.0)

    t = time.perf_counter()
    lin = linear_pipeline().fit(X["train"], y["train"])
    record("Hồi quy tuyến tính (Ridge)", lin.predict, time.perf_counter() - t)

    if with_slow:
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(X["train"]), size=min(SUBSAMPLE, len(X["train"])), replace=False)
        t = time.perf_counter()
        rf = RandomForestRegressor(n_estimators=100, max_features=0.5, min_samples_leaf=3, n_jobs=3,
                                   random_state=SEED).fit(X["train"].iloc[sub], y["train"][sub])
        record("Rừng ngẫu nhiên (mẫu 200 nghìn)", rf.predict, time.perf_counter() - t)

    t = time.perf_counter()
    hgb = hgb_model().fit(X["train"], y["train"])
    record("HistGradientBoosting", hgb.predict, time.perf_counter() - t)
    results["HistGradientBoosting"]["n_iter"] = int(hgb.n_iter_)
    fitted["hgb"] = hgb

    if with_slow:
        t = time.perf_counter()
        mlp, hist, design, mu, sd = fit_mlp(X, y)
        record("MLP (PyTorch, 128-64)",
               lambda x: torch_predict(mlp, design.transform(x).astype(np.float32), "linear") * sd + mu,
               time.perf_counter() - t)
        results["MLP (PyTorch, 128-64)"]["history"] = hist
    return results, {**fitted, "X": X, "y": y}


def depth_sweep(X: dict, y: dict) -> list[dict]:
    """Cây quyết định với độ sâu tăng dần: sai số train giảm mãi, sai số validation giảm rồi tăng (quá khớp)."""
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(X["train"]), size=min(SUBSAMPLE, len(X["train"])), replace=False)
    rows = []
    for depth in (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(X["train"].iloc[sub], y["train"][sub])
        rows.append({"depth": depth, "leaves": int(tree.get_n_leaves()),
                     "train_rmse_log": float(np.sqrt(np.mean((tree.predict(X["train"].iloc[sub]) - y["train"][sub]) ** 2))),
                     "val_rmse_log": float(np.sqrt(np.mean((tree.predict(X["val"]) - y["val"]) ** 2)))})
    return rows


def describe(raw: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Thống kê mô tả cho báo cáo: năm dữ liệu, trạng thái tin, phân bố giá, giá trung vị theo tháng bán."""
    years = raw["sold_date"].dt.year.value_counts().sort_index()
    sold = clean[(clean["status"] == "sold") & clean["sold_date"].between("2021-10-01", "2022-05-31")]
    monthly = sold.groupby(sold["sold_date"].dt.to_period("M"))["price"].agg(["median", "size"])
    bins = np.linspace(np.log10(clean["price"].min()), np.log10(clean["price"].max()), 61)
    counts, _ = np.histogram(np.log10(clean["price"]), bins=bins)
    return {
        "raw_rows": int(len(raw)), "raw_status": raw["status"].value_counts().to_dict(),
        "prev_sold_years": {str(int(k)): int(v) for k, v in years.items() if k >= 2015},
        "prev_sold_max_valid": str(raw.loc[raw["sold_date"] <= "2026-12-31", "sold_date"].max().date()),
        "clean_status": clean["status"].value_counts().to_dict(),
        "n_states": int(clean["state"].nunique()), "n_zip": int(clean["zip_code"].nunique()),
        "n_cities": int(clean[["state", "city"]].drop_duplicates().shape[0]),
        "price_quantiles": {q: float(clean["price"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "hist_log10_bins": bins.tolist(), "hist_counts": counts.tolist(),
        "monthly_sold": [{"month": str(m), "median": float(r["median"]), "n": int(r["size"])} for m, r in monthly.iterrows()],
        "file_modified": "2024-03-30",
    }


def main() -> None:
    set_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    raw = load_house_raw()
    df, log = clean_house(raw)
    info = describe(raw, df)
    del raw
    print(log, flush=True)

    split = split_by_property(df)
    sizes = {k: int(len(v)) for k, v in split.items()}
    results, fitted = evaluate_models(split, with_slow=True)
    sweep = depth_sweep(fitted["X"], fitted["y"])

    # Lưu mô hình tốt nhất (HistGB) cùng bộ biến đổi đặc trưng để API dùng lại đúng cách xử lý
    hgb = fitted["hgb"]
    joblib.dump({"features": fitted["features"], "model": hgb, "trained_on": "USA Real Estate (realtor.com), 80% căn nhà",
                 "version": "house-hgb-1"}, MODEL_DIR / "house_hgb.joblib", compress=3)
    pred = hgb.predict(fitted["X"]["test"])
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(pred), size=6000, replace=False)
    scatter = {"actual": np.exp(fitted["y"]["test"][pick]).round(0).tolist(), "pred": np.exp(pred[pick]).round(0).tolist()}
    abs_pct = np.abs(np.exp(pred) - np.exp(fitted["y"]["test"])) / np.exp(fitted["y"]["test"])
    within = {f"within_{p}": float(np.mean(abs_pct <= p / 100)) for p in (10, 20, 30)}

    tsplit = split_by_time(df)
    tsizes = {k: int(len(v)) for k, v in tsplit.items()}
    tresults, tfitted = evaluate_models(tsplit, with_slow=False)
    test_months = tsplit["test"]["sold_date"].dt.to_period("M").astype(str).to_numpy()
    tpred = tfitted["hgb"].predict(tfitted["X"]["test"])
    by_month = [{"month": m, **regression_metrics(tfitted["y"]["test"][test_months == m], tpred[test_months == m])}
                for m in sorted(set(test_months))]

    out = {"info": info, "cleaning": log, "n_rows": int(len(df)), "split_sizes": sizes, "models": results,
           "depth_sweep": sweep, "scatter": scatter, "best_within": within,
           "temporal": {"split_sizes": tsizes, "models": tresults, "hgb_by_month": by_month},
           "seconds_total": round(time.perf_counter() - t0, 1)}
    (OUT / "house.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Xong sau", out["seconds_total"], "giây")


if __name__ == "__main__":
    main()
