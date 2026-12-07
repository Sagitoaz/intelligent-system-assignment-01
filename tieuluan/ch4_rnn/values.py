"""Số liệu và bảng điền vào docs/tieuluan/md/04_rnn_lstm.md (khóa {{v:ch4.*}} và {{t:ch4.*}}).

Mọi giá trị đọc từ results/tieuluan/ch4_rnn/*.json và data/processed/stocks_daily_2015_2026.csv.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.paths import RESULTS
from tieuluan.ch4_rnn import data as D
from tieuluan.ch4_rnn.memory_text import memory_values, sci
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

OUT = RESULTS / "tieuluan" / "ch4_rnn"
NAIVE = "Lợi suất 0 (ngây thơ)"
DEEP = ["SimpleRNN", "LSTM", "GRU", "CNN-1D", "Transformer"]


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def vdate(text: str) -> str:
    """2025-01-02 -> 02/01/2025."""
    return pd.Timestamp(text).strftime("%d/%m/%Y")


def signed(x: float, nd: int = 2) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + vn(abs(x), nd)


def pval(p: float) -> str:
    return "< 0,001" if p < 0.001 else vn(p, 3)


# ------------------------------------------------------------------------------------------------ dữ liệu
def data_values(v: dict, t: dict, stocks: dict) -> None:
    prices = D.load_prices()
    table = D.summary_table(prices)
    v["ch4.n_tickers"] = len(D.TICKERS)
    v["ch4.n_us"], v["ch4.n_vn"] = len(D.US_STOCKS), len(D.VN_STOCKS)
    v["ch4.n_rows"] = vn_int(len(prices))
    v["ch4.first"], v["ch4.last"] = vdate(prices.date.min()), vdate(prices.date.max())
    v["ch4.n_suspect"] = int(prices.suspect_jump.sum())
    v["ch4.window"] = D.WINDOW
    for part in ("train", "val", "test"):
        sp = stocks["split"][part]
        v[f"ch4.n_{part}"] = vn_int(sp["n"])
        v[f"ch4.{part}_first"], v[f"ch4.{part}_last"] = vdate(sp["first"]), vdate(sp["last"])
        v[f"ch4.{part}_up"] = vn_pct(sp["up_share"])
        v[f"ch4.{part}_sd"] = vn(sp["ret_sd"] * 100, 2)
    band = 1.96 / np.sqrt(table.n_days.mean())
    us = table[table.market == "US"]
    v["ch4.ac_band"] = vn(band, 3)
    v["ch4.ac_neg_sig"] = int((us.ac1 < -band).sum())
    v["ch4.n_us_series"] = len(us)
    v["ch4.ac_gspc"] = signed(table.set_index("ticker").loc["^GSPC", "ac1"], 3)
    vn_ac = table[table.market == "VN"].ac1
    v["ch4.ac_vn_min"], v["ch4.ac_vn_max"] = signed(vn_ac.min(), 3), signed(vn_ac.max(), 3)
    vn_flat = prices[(prices.market == "VN")].log_return.eq(0).mean()
    v["ch4.vn_flat"] = vn_pct(vn_flat)
    t["ch4.data"] = md_table(
        ["Mã", "Thị trường", "Số phiên", "Lợi suất TB năm", "Biến động năm", "Tự tương quan bậc 1", "Tỉ lệ phiên tăng"],
        [[r.ticker, "Mỹ" if r.market == "US" else "Việt Nam", vn_int(r.n_days), vn_pct(r.ann_return), vn_pct(r.ann_vol),
          signed(r.ac1, 3), vn_pct(r.up_share)] for r in table.itertuples()])
    v["ch4.stock_minutes"] = vn(stocks["seconds"] / 60, 0)
    pl = stocks["price_level"]
    v["ch4.price_r2"] = vn(pl["r2_price_naive"], 3)
    v["ch4.price_rmse"] = vn(pl["rmse_points"], 1)
    v["ch4.price_level"] = vn_int(round(pl["mean_level"]))


# ------------------------------------------------------------------------------------------------ dự báo
def regression_values(v: dict, t: dict, stocks: dict) -> None:
    reg = stocks["regression"]
    naive = reg[NAIVE]["test"]
    v["ch4.naive_rmse"], v["ch4.naive_mae"] = vn(naive["rmse"], 3), vn(naive["mae"], 3)
    rows = []
    for name, r in reg.items():
        te, dm = r["test"], r.get("dm_vs_zero")
        spread = r.get("seed_spread")
        rows.append([name, vn_int(r["params"]) if "params" in r else "–", vn(te["rmse"], 3), vn(te["mae"], 3),
                     signed(te["r2_oos"] * 100, 2) + "%" if name != NAIVE else "0",
                     vn_pct(te["dir_acc"]) if te["dir_acc"] is not None else "–",
                     f"{signed(dm['dm'], 2)} ({pval(dm['p_value'])})" if dm else "–",
                     vn(spread["sd"], 4) if spread else "–"])
    t["ch4.regression"] = md_table(["Mô hình", "Tham số", "RMSE (%)", "MAE (%)", "R² ngoài mẫu", "Đúng dấu",
                                    "DM so với 0 (p)", "SD giữa 3 hạt giống"], rows)
    deep = {n: reg[n] for n in DEEP + ["LSTM (Keras)"]}
    best = min(deep, key=lambda n: deep[n]["test"]["rmse"])
    v["ch4.best_test_reg"] = best
    v["ch4.best_test_r2"] = vn(deep[best]["test"]["r2_oos"] * 100, 2) + "%"
    v["ch4.best_test_rmse"] = vn(deep[best]["test"]["rmse"], 3)
    v["ch4.min_p_deep"] = vn(min(r["dm_vs_zero"]["p_value"] for r in deep.values()), 2)
    v["ch4.ridge_r2"] = signed(reg["Hồi quy tuyến tính (Ridge)"]["test"]["r2_oos"] * 100, 2) + "%"
    v["ch4.ridge_p"] = pval(reg["Hồi quy tuyến tính (Ridge)"]["dm_vs_zero"]["p_value"])
    v["ch4.rnn_r2"] = signed(reg["SimpleRNN"]["test"]["r2_oos"] * 100, 2) + "%"
    for name, key in (("LSTM", "lstm"), ("GRU", "gru"), ("Transformer", "tf"), ("CNN-1D", "cnn"), ("SimpleRNN", "rnn")):
        r = reg[name]
        v[f"ch4.{key}_rmse"] = vn(r["test"]["rmse"], 3)
        v[f"ch4.{key}_r2"] = signed(r["test"]["r2_oos"] * 100, 2) + "%"
        v[f"ch4.{key}_dm_p"] = vn(r["dm_vs_zero"]["p_value"], 2)
        v[f"ch4.{key}_epochs"] = ", ".join(str(e) for e in r["best_epoch"])
        v[f"ch4.{key}_seconds"] = vn(r["seconds"], 0)
        v[f"ch4.{key}_params"] = vn_int(r["params"])
        v[f"ch4.{key}_dir"] = vn_pct(r["test"]["dir_acc"])
    epochs = [e for n in DEEP for e in reg[n]["best_epoch"]]
    v["ch4.share_epoch_le2"] = vn_pct(np.mean(np.array(epochs) <= 2), 0)
    v["ch4.hist_mean_r2"] = signed(reg["Trung bình lịch sử"]["test"]["r2_oos"] * 100, 2) + "%"
    # thị trường
    rows = []
    for name in ["Hồi quy tuyến tính (Ridge)"] + DEEP:
        bm = reg[name]["by_market"]
        rows.append([name, signed(bm["US"]["r2_oos"] * 100, 2) + "%", signed(bm["VN"]["r2_oos"] * 100, 2) + "%"])
    t["ch4.market_reg"] = md_table(["Mô hình", "R² ngoài mẫu – Mỹ (15 mã)", "R² ngoài mẫu – Việt Nam (4 mã)"], rows)
    v["ch4.vn_all_negative"] = "đều âm" if all(reg[n]["by_market"]["VN"]["r2_oos"] < 0 for n in DEEP) else "phần lớn âm"
    # độ dài cửa sổ
    w = stocks["windows"]
    t["ch4.windows"] = md_table(["Cửa sổ (phiên)", "Mẫu train", "RMSE val (%)", "RMSE test (%)", "R² ngoài mẫu test"],
                                [[str(r["window"]), vn_int(r["n_train"]), vn(r["val"]["rmse"], 3), vn(r["test"]["rmse"], 3),
                                  signed(r["test"]["r2_oos"] * 100, 2) + "%"] for r in w])
    best_val = min(w, key=lambda r: r["val"]["rmse"])
    v["ch4.window_best_val"] = best_val["window"]
    v["ch4.window_r2_min"] = signed(min(r["test"]["r2_oos"] for r in w) * 100, 2) + "%"
    v["ch4.window_r2_max"] = signed(max(r["test"]["r2_oos"] for r in w) * 100, 2) + "%"


def keras_values(v: dict, t: dict, stocks: dict) -> None:
    reg = stocks["regression"]
    p = pd.read_csv(OUT / "test_predictions.csv")
    corr = np.corrcoef(p["reg::LSTM"], p["reg::LSTM (Keras)"])[0, 1]
    rows = []
    for name, lib in (("LSTM", "PyTorch"), ("LSTM (Keras)", "Keras")):
        r = reg[name]
        rows.append([lib, vn_int(r["params"]), ", ".join(map(str, r["best_epoch"])), vn(r["seconds"], 0),
                     vn(r["test"]["rmse"], 3), signed(r["test"]["r2_oos"] * 100, 2) + "%",
                     vn(r["seed_spread"]["sd"], 4)])
    t["ch4.keras"] = md_table(["Thư viện", "Tham số", "Epoch tốt nhất (3 hạt giống)", "Giây/lần huấn luyện",
                               "RMSE test (%)", "R² ngoài mẫu", "SD RMSE giữa hạt giống"], rows)
    v["ch4.keras_corr"] = vn(corr, 2)
    v["ch4.keras_params"] = vn_int(reg["LSTM (Keras)"]["params"])


def direction_values(v: dict, t: dict, stocks: dict) -> None:
    d = stocks["direction"]
    rows = []
    for name, r in d.items():
        te, vm = r["test"], r["vs_majority"]
        rows.append([name, f"{vn_pct(te['accuracy'])} [{vn_pct(vm['ci95'][0])}; {vn_pct(vm['ci95'][1])}]",
                     vn(te["auc"], 3), vn_pct(te["share_pred_up"], 0),
                     signed(vm["diff"] * 100, 2) + " điểm %" if name != "Lớp đa số" else "–",
                     vn(vm["p_value"], 3) if name != "Lớp đa số" else "–"])
    t["ch4.direction"] = md_table(["Mô hình", "Độ chính xác [CI 95%]", "ROC-AUC", "Dự báo \"tăng\"",
                                   "Hơn lớp đa số", "p (bootstrap)"], rows)
    v["ch4.majority_acc"] = vn_pct(d["Lớp đa số"]["test"]["accuracy"])
    v["ch4.majority_val"] = vn_pct(d["Lớp đa số"]["val"]["accuracy"])
    learned = {n: r for n, r in d.items() if n not in ("Lớp đa số", "Lặp lại hướng hôm nay")}
    best = max(learned, key=lambda n: learned[n]["test"]["accuracy"])
    v["ch4.best_dir"] = best
    v["ch4.best_dir_acc"] = vn_pct(learned[best]["test"]["accuracy"])
    v["ch4.best_dir_p"] = vn(learned[best]["vs_majority"]["p_value"], 3)
    v["ch4.best_dir_diff"] = vn(learned[best]["vs_majority"]["diff"] * 100, 2)
    auc_best = max(learned, key=lambda n: learned[n]["test"]["auc"])
    v["ch4.best_auc_model"], v["ch4.best_auc"] = auc_best, vn(learned[auc_best]["test"]["auc"], 3)
    v["ch4.persist_acc"] = vn_pct(d["Lặp lại hướng hôm nay"]["test"]["accuracy"])
    v["ch4.dir_vn_majority"] = vn_pct(d["Lớp đa số"]["by_market"]["VN"]["accuracy"])
    v["ch4.dir_us_majority"] = vn_pct(d["Lớp đa số"]["by_market"]["US"]["accuracy"])
    v["ch4.lstm_dir_acc"] = vn_pct(d["LSTM"]["test"]["accuracy"])
    v["ch4.lstm_dir_p"] = vn(d["LSTM"]["vs_majority"]["p_value"], 3)
    v["ch4.lstm_share_up"] = vn_pct(d["LSTM"]["test"]["share_pred_up"], 0)


def summary_values(v: dict) -> None:
    s = load("summary")
    v["ch4.sum_best_reg"], v["ch4.sum_best_dir"] = s["best_model_regression"], s["best_model_direction"]
    v["ch4.sum_rmse"], v["ch4.sum_naive_rmse"] = vn(s["rmse"], 3), vn(s["naive_rmse"], 3)
    v["ch4.sum_dm_p"] = vn(s["dm_p_value_vs_naive"], 2)
    v["ch4.sum_dir_acc"], v["ch4.sum_majority"] = vn_pct(s["direction_accuracy"]), vn_pct(s["majority_accuracy"])
    v["ch4.sum_dir_p"] = vn(s["direction_p_value_vs_majority"], 2)


def lag1(a: np.ndarray) -> float:
    """Tự tương quan bậc 1 trung bình theo đơn vị của một ma trận trạng thái [bước, đơn vị]."""
    return float(np.nanmean([np.corrcoef(a[1:, j], a[:-1, j])[0, 1] for j in range(a.shape[1])]))


def state_values(v: dict) -> None:
    s = load("states")
    c, h = np.array(s["lstm"]["c"]), np.array(s["rnn_h"])
    v["ch4.state_first"], v["ch4.state_last"] = vdate(s["dates"][0]), vdate(s["dates"][-1])
    v["ch4.c_ac1"], v["ch4.h_rnn_ac1"] = vn(lag1(c), 2), vn(lag1(h), 2)
    v["ch4.h_lstm_ac1"] = vn(lag1(np.array(s["lstm"]["h"])), 2)
    for k in "fio":
        v[f"ch4.gate_{k}_mean"] = vn(np.mean(s["lstm"][k]), 2)
    f_mean = np.mean(s["lstm"]["f"], axis=1)
    v["ch4.gate_f_min"], v["ch4.gate_f_min_date"] = vn(f_mean.min(), 2), vdate(s["dates"][int(f_mean.argmin())])
    i_mean = np.mean(s["lstm"]["i"], axis=1)
    v["ch4.gate_i_max"], v["ch4.gate_i_max_date"] = vn(i_mean.max(), 2), vdate(s["dates"][int(i_mean.argmax())])
    ret = np.array(s["ret"])
    v["ch4.shock_date"], v["ch4.shock_ret"] = vdate(s["dates"][int(ret.argmin())]), signed(ret.min() * 100, 1)
    v["ch4.rebound_date"], v["ch4.rebound_ret"] = vdate(s["dates"][int(ret.argmax())]), signed(ret.max() * 100, 1)
    gap = max(s["check_max_abs_diff"].values())
    v["ch4.trace_gap"] = sci(gap)


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    stocks = load("stocks")
    data_values(v, t, stocks)
    regression_values(v, t, stocks)
    keras_values(v, t, stocks)
    direction_values(v, t, stocks)
    summary_values(v)
    if (OUT / "states.json").exists():
        state_values(v)
    if (OUT / "memory.json").exists():
        memory_values(v, t)
    return v, t
