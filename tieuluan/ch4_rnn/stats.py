"""Chỉ số đánh giá và kiểm định ý nghĩa thống kê cho dự báo chuỗi thời gian.

Nói đơn giản: một mô hình có RMSE thấp hơn dự báo ngây thơ 0,1% chưa chắc đã "giỏi hơn" — có thể chỉ do may.
Hai công cụ để trả lời câu hỏi "chênh lệch có thật không":
- Kiểm định Diebold–Mariano: so sai số bình phương của hai dự báo trên cùng các ngày.
- Bootstrap theo khối ngày: lấy mẫu lại các khối 20 ngày liên tiếp để có khoảng tin cậy cho độ chính xác,
  giữ được tương quan giữa các mã trong cùng ngày và giữa các ngày gần nhau.
Mọi phép tính gom theo NGÀY trước (trung bình trên các mã), vì các mã cùng ngày biến động cùng chiều, không độc lập.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import roc_auc_score


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """RMSE, MAE (đơn vị % lợi suất ngày), R² ngoài mẫu so với dự báo 0, và tỉ lệ đoán đúng dấu."""
    err = pred - y
    moved = y != 0
    same_sign = np.sign(pred[moved]) == np.sign(y[moved])
    return {"rmse": float(np.sqrt(np.mean(err ** 2)) * 100), "mae": float(np.mean(np.abs(err)) * 100),
            "r2_oos": float(1 - np.sum(err ** 2) / np.sum(y ** 2)),
            "dir_acc": float(same_sign.mean()) if np.any(pred != 0) else None}


def classification_metrics(up: np.ndarray, prob: np.ndarray) -> dict:
    """Độ chính xác (ngưỡng 0,5), ROC-AUC và tỉ lệ dự báo "tăng"."""
    pred = prob >= 0.5
    auc = roc_auc_score(up, prob) if len(np.unique(prob)) > 1 else 0.5
    return {"accuracy": float((pred == up).mean()), "auc": float(auc), "share_pred_up": float(pred.mean())}


def by_date(values: np.ndarray, dates: pd.Series) -> pd.Series:
    """Trung bình một đại lượng theo ngày (gộp các mã cùng ngày)."""
    return pd.Series(values).groupby(dates.to_numpy()).mean()


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, dates: pd.Series, lags: int = 5) -> dict:
    """Kiểm định DM hai phía cho H0: hai dự báo có cùng sai số kỳ vọng.

    d_t = (loss_a − loss_b) trung bình theo ngày; thống kê DM = trung bình(d) / sai số chuẩn Newey–West.
    DM < 0 nghĩa là A có sai số nhỏ hơn B. p-value theo phân phối Student với n − 1 bậc tự do (hiệu chỉnh HLN).
    """
    d = by_date(loss_a - loss_b, dates).to_numpy()
    n, mean = len(d), d.mean()
    centered = d - mean
    variance = centered @ centered / n
    for k in range(1, lags + 1):                         # cộng hiệp phương sai trễ k với trọng số Bartlett
        variance += 2 * (1 - k / (lags + 1)) * (centered[k:] @ centered[:-k]) / n
    dm = mean / np.sqrt(variance / n)
    dm *= np.sqrt((n - 1) / n)                           # hiệu chỉnh Harvey–Leybourne–Newbold cho dự báo 1 bước
    return {"dm": float(dm), "p_value": float(2 * st.t.sf(abs(dm), df=n - 1)), "n_days": int(n)}


def block_bootstrap(per_date: pd.DataFrame, statistic, block: int = 20, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Bootstrap khối chuyển động trên các ngày: ghép ngẫu nhiên các khối `block` ngày liên tiếp đến đủ số ngày."""
    rng = np.random.default_rng(seed)
    n = len(per_date)
    starts = np.arange(n - block + 1)
    values = per_date.to_numpy()
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, size=int(np.ceil(n / block)))[:, None] + np.arange(block)).ravel()[:n]
        out[b] = statistic(values[idx])
    return out


def accuracy_test(correct: np.ndarray, baseline_correct: np.ndarray, dates: pd.Series, seed: int = 0) -> dict:
    """Khoảng tin cậy 95% cho độ chính xác và cho chênh lệch so với đường cơ sở; p-value một phía (mô hình > cơ sở)."""
    frame = pd.DataFrame({"n": 1.0, "c": correct.astype(float), "b": baseline_correct.astype(float)})
    per_date = frame.groupby(dates.to_numpy()).sum()[["n", "c", "b"]]
    acc = lambda v: v[:, 1].sum() / v[:, 0].sum()                        # noqa: E731
    diff = lambda v: (v[:, 1].sum() - v[:, 2].sum()) / v[:, 0].sum()    # noqa: E731
    boot_acc = block_bootstrap(per_date, acc, seed=seed)
    boot_diff = block_bootstrap(per_date, diff, seed=seed)
    return {"ci95": [float(np.quantile(boot_acc, 0.025)), float(np.quantile(boot_acc, 0.975))],
            "diff": float(diff(per_date.to_numpy())),
            "diff_ci95": [float(np.quantile(boot_diff, 0.025)), float(np.quantile(boot_diff, 0.975))],
            "p_value": float((boot_diff <= 0).mean())}
