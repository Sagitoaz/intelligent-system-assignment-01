"""Thực nghiệm phân loại tiểu đường trên CDC BRFSS 2025, kiểm định theo thời gian trên BRFSS 2024.

1. Mô hình đủ đặc trưng (có huyết áp cao, cholesterol cao) – chấm trên tập test 2025.
2. Mô hình đặc trưng chung (bỏ hai câu chỉ hỏi năm lẻ) – chấm trên test 2025 VÀ toàn bộ BRFSS 2024.
3. Bài ba lớp (không / tiền tiểu đường / tiểu đường) bằng softmax + entropy chéo nhiều lớp.
4. Độ hiệu chỉnh xác suất và độ trôi dữ liệu 2025 → 2024 (PSI).
Mọi ngưỡng quyết định được chọn trên validation 2025. Mô hình tốt nhất lưu ở models/tieuluan/ch2_ml/diabetes_model.joblib.

Chạy:  python -m tieuluan.ch2_ml.exp_diabetes
"""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_curve
from sklearn.pipeline import make_pipeline

from tieuluan.ch2_ml.data import (CLASSES_3, MODEL_DIR, OUT, SEED, as_str, diabetes_columns, diabetes_matrices,
                                  diabetes_preprocessor, split_diabetes)
from tieuluan.ch2_ml.models import (best_f1_threshold, classification_metrics, set_threads, torch_fit, torch_mlp,
                                    torch_predict)


def sklearn_models() -> dict:
    """Các mô hình sklearn (đầu vào là ma trận đã tiền xử lý)."""
    return {
        "Hồi quy logistic": LogisticRegression(max_iter=2000),
        "Hồi quy logistic (trọng số lớp)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                               early_stopping=True, n_iter_no_change=30,
                                                               random_state=SEED),
        "HistGradientBoosting (trọng số lớp)": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True, n_iter_no_change=30,
            class_weight="balanced", random_state=SEED),
    }


def fit_mlp(M: dict, y_tr, y_va, pos_weight=None):
    """MLP (PyTorch) 64-32, BCE, Adam, dừng sớm theo mất mát validation."""
    model = torch_mlp([M["train"].shape[1], 64, 32, 1], dropout=0.1)
    torch_fit(model, M["train"], y_tr.astype(np.float32), "bce", epochs=30, batch_size=512, lr=1e-3,
              X_val=M["val"], y_val=y_va.astype(np.float32), patience=4, pos_weight=pos_weight)
    return model


def score_models(M: dict, split, test_sets: list[str]) -> tuple[dict, dict]:
    """Huấn luyện mọi mô hình trên train, chọn ngưỡng F1 trên val, chấm trên các tập test; trả về chỉ số và xác suất."""
    y = {"train": split.train["y"].to_numpy(), "val": split.val["y"].to_numpy(), "test": split.test["y"].to_numpy(),
         "test2024": split.test2024["y"].to_numpy()}
    results, probs = {}, {}

    def record(name, predict, seconds):
        p_val = predict(M["val"])
        thr = best_f1_threshold(y["val"], p_val)
        results[name] = {"fit_seconds": round(seconds, 1), "threshold": thr,
                         "val": classification_metrics(y["val"], p_val, thr)}
        probs[name] = {"val": p_val}
        for s in test_sets:
            p = predict(M[s])
            probs[name][s] = p
            results[name][s] = {"at_0.5": classification_metrics(y[s], p, 0.5),
                                "at_val_threshold": classification_metrics(y[s], p, thr)}
        print(name, round(results[name][test_sets[0]]["at_val_threshold"]["f1"], 3),
              round(results[name][test_sets[0]]["at_0.5"]["auc"], 3), flush=True)

    record("Luôn đoán \"không\" (đường cơ sở)", lambda X: np.zeros(len(X)), 0.0)
    for name, model in sklearn_models().items():
        t = time.perf_counter()
        model.fit(M["train"], y["train"])
        record(name, lambda X, m=model: m.predict_proba(X)[:, 1], time.perf_counter() - t)
    for name, pw in (("MLP (PyTorch, 64-32)", None),
                     ("MLP (PyTorch, trọng số lớp)", float((y["train"] == 0).sum() / (y["train"] == 1).sum()))):
        t = time.perf_counter()
        mlp = fit_mlp(M, y["train"], y["val"], pw)
        record(name, lambda X, m=mlp: torch_predict(m, X), time.perf_counter() - t)
    # Đường cơ sở có ngưỡng 0,5 cố định (không chọn ngưỡng) để minh họa "nghịch lý accuracy"
    results["Luôn đoán \"không\" (đường cơ sở)"]["threshold"] = 0.5
    for s in test_sets:
        base = results["Luôn đoán \"không\" (đường cơ sở)"][s]
        base["at_val_threshold"] = base["at_0.5"]
    return results, probs


def curves(y, probs: dict) -> dict:
    """Điểm của đường ROC và Precision–Recall (thưa bớt còn ~200 điểm mỗi đường để lưu JSON gọn)."""
    out = {}
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        k1, k2 = max(1, len(fpr) // 200), max(1, len(prec) // 200)
        out[name] = {"fpr": fpr[::k1].tolist(), "tpr": tpr[::k1].tolist(),
                     "precision": prec[::k2].tolist(), "recall": rec[::k2].tolist()}
    return out


def threshold_sweep(y, p) -> list[dict]:
    """Precision, recall, F1 theo ngưỡng (trên validation) – cơ sở để chọn ngưỡng."""
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        pred = (p >= t).astype(int)
        rows.append({"threshold": float(t), "precision": float(precision_score(y, pred, zero_division=0)),
                     "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred, zero_division=0))})
    return rows


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index: Σ (a − e)·ln(a/e) trên các nhóm; < 0,1 ổn định, 0,1–0,25 trôi vừa, > 0,25 trôi mạnh."""
    e, a = expected.dropna(), actual.dropna()
    if e.dtype == object or e.nunique() <= 12:
        cats = sorted(set(e.unique()) | set(a.unique()), key=str)
        pe = e.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
        pa = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        pe = np.histogram(e, edges)[0] / len(e)
        pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(split) -> dict:
    """So phân bố đặc trưng và tỉ lệ bệnh giữa BRFSS 2025 (train) và BRFSS 2024."""
    num, cat = diabetes_columns(common=True)
    rows = {c: psi(split.train[c], split.test2024[c]) for c in num + cat}
    prev = {}
    for name, df in (("2025", split.train), ("2024", split.test2024)):
        w = df["survey_weight"]
        prev[name] = {"unweighted": float(df["y"].mean()), "weighted": float((df["y"] * w).sum() / w.sum())}
    return {"psi": dict(sorted(rows.items(), key=lambda kv: -kv[1])), "prevalence": prev}


def three_class(split) -> dict:
    """Bài ba lớp: MLP softmax huấn luyện bằng entropy chéo nhiều lớp (CCE)."""
    M, _ = diabetes_matrices(split, common=False)
    y = {k: getattr(split, k)["y3"].to_numpy() for k in ("train", "val", "test")}
    model = torch_mlp([M["train"].shape[1], 64, 32, 3], dropout=0.1)
    hist = torch_fit(model, M["train"], y["train"], "cce", epochs=30, batch_size=512, lr=1e-3,
                     X_val=M["val"], y_val=y["val"], patience=4)
    P = torch_predict(model, M["test"], "softmax")
    prior = np.bincount(y["train"], minlength=3) / len(y["train"])
    out = {"classes": CLASSES_3, "prior": prior.tolist(), "history": hist,
           "test_cce": float(-np.mean(np.log(np.clip(P[np.arange(len(P)), y["test"]], 1e-7, 1))))}
    for rule, pred in (("argmax", P.argmax(1)), ("argmax_p_over_prior", (P / prior).argmax(1))):
        out[rule] = {"confusion": confusion_matrix(y["test"], pred, labels=[0, 1, 2]).tolist(),
                     "recall": recall_score(y["test"], pred, average=None, labels=[0, 1, 2]).tolist(),
                     "precision": precision_score(y["test"], pred, average=None, labels=[0, 1, 2], zero_division=0).tolist(),
                     "macro_f1": float(f1_score(y["test"], pred, average="macro")),
                     "accuracy": float((pred == y["test"]).mean())}
    return out


def main() -> None:
    set_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    split = split_diabetes()
    sizes = {k: int(len(getattr(split, k))) for k in ("train", "val", "test", "test2024")}
    rates = {k: float(getattr(split, k)["y"].mean()) for k in ("train", "val", "test", "test2024")}

    print("== Đủ đặc trưng (2025)", flush=True)
    M_full, pre_full = diabetes_matrices(split, common=False)
    full, probs_full = score_models(M_full, split, ["test"])
    print("== Đặc trưng chung (2025 → 2024)", flush=True)
    M_common, _ = diabetes_matrices(split, common=True)
    common, probs_common = score_models(M_common, split, ["test", "test2024"])

    best = max((n for n in full if "cơ sở" not in n), key=lambda n: full[n]["val"]["pr_auc"])
    # Mô hình triển khai: tốt nhất (PR-AUC validation) trong các mô hình sklearn – gói gọn thành một pipeline, chạy CPU nhanh
    deployed = max(sklearn_models(), key=lambda n: full[n]["val"]["pr_auc"])
    best_common = max((n for n in common if "cơ sở" not in n), key=lambda n: common[n]["val"]["pr_auc"])
    y_test, y24 = split.test["y"].to_numpy(), split.test2024["y"].to_numpy()

    # Lưu pipeline hoàn chỉnh (tiền xử lý + mô hình sklearn tốt nhất) cho API: nhận cột thô, tự điền thiếu, tự one-hot
    num, cat = diabetes_columns(common=False)
    pipe = make_pipeline(diabetes_preprocessor(common=False), sklearn_models()[deployed])
    pipe.fit(as_str(split.train, common=False), split.train["y"])
    joblib.dump({"pipeline": pipe, "threshold": full[deployed]["threshold"], "columns": num + cat, "name": deployed,
                 "trained_on": "CDC BRFSS 2025 (70%)", "version": "diabetes-1"},
                MODEL_DIR / "diabetes_model.joblib", compress=3)

    calib = {}
    for name, (y, p) in {"2025 (test)": (y_test, probs_common[best_common]["test"]),
                         "2024 (kiểm định thời gian)": (y24, probs_common[best_common]["test2024"])}.items():
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        calib[name] = {"mean_pred": mean.tolist(), "frac_pos": frac.tolist(), "mean_p": float(p.mean()),
                       "rate": float(y.mean())}

    out = {
        "sizes": sizes, "positive_rate": rates, "n_features_full": int(M_full["train"].shape[1]),
        "n_features_common": int(M_common["train"].shape[1]),
        "full": full, "common": common, "best_full": best, "best_common": best_common,
        "roc_pr_test2025": curves(y_test, {n: probs_full[n]["test"] for n in full if "cơ sở" not in n}),
        "threshold_sweep_val": threshold_sweep(split.val["y"].to_numpy(), probs_full[deployed]["val"]),
        "deployed": deployed, "calibration": calib, "drift": drift_report(split), "three_class": three_class(split),
        "seconds_total": 0.0,
    }
    out["seconds_total"] = round(time.perf_counter() - t0, 1)
    (OUT / "diabetes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Xong sau", out["seconds_total"], "giây; tốt nhất:", best, "/", best_common)


if __name__ == "__main__":
    main()
