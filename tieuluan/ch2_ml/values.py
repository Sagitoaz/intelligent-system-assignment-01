"""Số liệu và bảng điền vào docs/tieuluan/md/02_hoc_may.md (khóa bắt đầu bằng "ch2.").

Mọi giá trị đọc từ results/tieuluan/ch2_ml/*.json, nên chạy lại thí nghiệm thì báo cáo tự cập nhật.
"""

from __future__ import annotations

import json
import re

from tieuluan.ch2_ml.data import OUT
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

BASE = "Luôn đoán \"không\" (đường cơ sở)"


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def usd(x: float) -> str:
    return vn_int(round(x, -2)) + " USD"


def house_values(v: dict, t: dict) -> None:
    h = load("house")
    info, models = h["info"], h["models"]
    v["ch2.house.raw_rows"], v["ch2.house.n_rows"] = vn_int(info["raw_rows"]), vn_int(h["n_rows"])
    v["ch2.house.n_rows_m"] = vn(h["n_rows"] / 1e6, 2)
    v["ch2.house.n_states"], v["ch2.house.n_zip"] = info["n_states"], vn_int(info["n_zip"])
    v["ch2.house.n_cities"] = vn_int(info["n_cities"])
    v["ch2.house.median_price"] = usd(info["price_quantiles"]["0.5"])
    v["ch2.house.p05"], v["ch2.house.p95"] = usd(info["price_quantiles"]["0.05"]), usd(info["price_quantiles"]["0.95"])
    years = info["prev_sold_years"]
    v["ch2.house.sold_2122"] = vn_pct((years.get("2021", 0) + years.get("2022", 0)) / sum(years.values()))
    v["ch2.house.n_2023"] = vn_int(years.get("2023", 0))
    v["ch2.house.n_2024"] = vn_int(years.get("2024", 0))
    for k, s in h["split_sizes"].items():
        v[f"ch2.house.{k}"] = vn_int(s)
    t["ch2.house_cleaning"] = md_table(["Bước làm sạch", "Số dòng còn lại", "Bỏ đi"], [
        [re.sub(r"(\d),(?=\d{3})", lambda m: m[1] + ".", r["step"]), vn_int(r["rows"]),
         "–" if i == 0 else vn_int(h["cleaning"][i - 1]["rows"] - r["rows"])]
        for i, r in enumerate(h["cleaning"])])

    rows = []
    for name, r in models.items():
        m = r["test"]
        rows.append([name, usd(m["rmse_usd"]), usd(m["mae_usd"]), vn_pct(m["mape"]), vn(m["r2_log"]), vn(m["r2_usd"]),
                     vn(r["fit_seconds"], 0)])
    t["ch2.house_models"] = md_table(["Mô hình", "RMSE", "MAE", "MAPE", "R² (log giá)", "R² (USD)", "Huấn luyện (giây)"], rows)
    key = {"base": "Trung vị toàn bộ (đường cơ sở)", "zip": "Trung bình theo mã bưu chính", "lin": "Hồi quy tuyến tính (Ridge)",
           "rf": "Rừng ngẫu nhiên (mẫu 200 nghìn)", "hgb": "HistGradientBoosting", "mlp": "MLP (PyTorch, 128-64)"}
    for k, name in key.items():
        m = models[name]["test"]
        v[f"ch2.house.{k}.rmse"], v[f"ch2.house.{k}.mae"] = usd(m["rmse_usd"]), usd(m["mae_usd"])
        v[f"ch2.house.{k}.mape"], v[f"ch2.house.{k}.r2"] = vn_pct(m["mape"]), vn(m["r2_log"])
        v[f"ch2.house.{k}.r2usd"] = vn(m["r2_usd"])
    v["ch2.house.hgb.iter"] = models["HistGradientBoosting"]["n_iter"]
    v["ch2.house.mlp.epochs"] = len(models["MLP (PyTorch, 128-64)"]["history"]["train"])
    for k, x in h["best_within"].items():
        v[f"ch2.house.{k}"] = vn_pct(x)

    sweep = h["depth_sweep"]
    best = min(sweep, key=lambda r: r["val_rmse_log"])
    deep = sweep[-1]
    v["ch2.tree.best_depth"], v["ch2.tree.best_val"] = best["depth"], vn(best["val_rmse_log"])
    v["ch2.tree.best_train"] = vn(best["train_rmse_log"])
    v["ch2.tree.deep_depth"], v["ch2.tree.deep_train"] = deep["depth"], vn(deep["train_rmse_log"])
    v["ch2.tree.deep_val"], v["ch2.tree.deep_leaves"] = vn(deep["val_rmse_log"]), vn_int(deep["leaves"])
    v["ch2.tree.d1_train"], v["ch2.tree.d1_val"] = vn(sweep[0]["train_rmse_log"]), vn(sweep[0]["val_rmse_log"])

    tm = h["temporal"]
    for k, s in tm["split_sizes"].items():
        v[f"ch2.house.t.{k}"] = vn_int(s)
    t["ch2.house_temporal"] = md_table(
        ["Mô hình", "MAE", "MAPE", "R² (log giá)", "Trung vị (dự báo / thực tế)"],
        [[n, usd(r["test"]["mae_usd"]), vn_pct(r["test"]["mape"]), vn(r["test"]["r2_log"]), vn(r["test"]["median_ratio"])]
         for n, r in tm["models"].items()])
    th = tm["models"]["HistGradientBoosting"]["test"]
    v["ch2.house.t.hgb.mape"], v["ch2.house.t.hgb.r2"] = vn_pct(th["mape"]), vn(th["r2_log"])
    v["ch2.house.t.hgb.ratio"] = vn(th["median_ratio"])
    v["ch2.house.t.hgb.under"] = vn_pct(1 - th["median_ratio"])
    bm = tm["hgb_by_month"]
    v["ch2.house.t.first_ratio"], v["ch2.house.t.last_ratio"] = vn(bm[0]["median_ratio"]), vn(bm[-1]["median_ratio"])
    v["ch2.house.t.first_month"], v["ch2.house.t.last_month"] = bm[0]["month"], bm[-1]["month"]
    ms = [x for x in info["monthly_sold"] if x["n"] >= 5000]            # 05/2022 chỉ có khoảng một nghìn giao dịch
    v["ch2.house.m_first"], v["ch2.house.m_last"] = usd(ms[0]["median"]), usd(ms[-1]["median"])
    v["ch2.house.m_growth"] = vn_pct(ms[-1]["median"] / ms[0]["median"] - 1)
    v["ch2.house.m_last_month"] = ms[-1]["month"]
    v["ch2.house.may_n"] = vn_int(info["monthly_sold"][-1]["n"])


def diabetes_values(v: dict, t: dict) -> None:
    d = load("diabetes")
    for k, s in d["sizes"].items():
        v[f"ch2.diab.n_{k}"] = vn_int(s)
    for k, r in d["positive_rate"].items():
        v[f"ch2.diab.rate_{k}"] = vn_pct(r)
    v["ch2.diab.n_feat_full"], v["ch2.diab.n_feat_common"] = d["n_features_full"], d["n_features_common"]

    rows = []
    for name, r in d["full"].items():
        m = r["test"]["at_val_threshold"]
        rows.append([name, vn(m["threshold"]), vn_pct(m["accuracy"]), vn(m["precision"]), vn(m["recall"]), vn(m["f1"]),
                     vn(m["auc"]), vn(m["pr_auc"])])
    t["ch2.diab_models"] = md_table(["Mô hình", "Ngưỡng", "Accuracy", "Precision", "Recall", "F1", "AUC", "PR-AUC"], rows)
    rows = []
    for name, r in d["full"].items():
        if name == BASE:
            continue
        m = r["test"]["at_0.5"]
        rows.append([name, vn_pct(m["accuracy"]), vn(m["precision"]), vn(m["recall"]), vn(m["f1"])])
    t["ch2.diab_at05"] = md_table(["Mô hình (ngưỡng 0,5)", "Accuracy", "Precision", "Recall", "F1"], rows)

    base = d["full"][BASE]["test"]["at_0.5"]
    v["ch2.diab.base.acc"] = vn_pct(base["accuracy"])
    v["ch2.diab.base.fn"] = vn_int(base["confusion"]["fn"])
    dep = d["deployed"]
    v["ch2.diab.deployed"] = dep
    v["ch2.diab.best"] = d["best_full"]
    m = d["full"][dep]["test"]["at_val_threshold"]
    m5 = d["full"][dep]["test"]["at_0.5"]
    for k in ("precision", "recall", "f1", "auc", "pr_auc", "brier", "specificity"):
        v[f"ch2.diab.dep.{k}"] = vn(m[k])
        v[f"ch2.diab.dep05.{k}"] = vn(m5[k])
    v["ch2.diab.dep.acc"], v["ch2.diab.dep05.acc"] = vn_pct(m["accuracy"]), vn_pct(m5["accuracy"])
    v["ch2.diab.dep.thr"] = vn(m["threshold"])
    for k in ("tp", "fp", "fn", "tn"):
        v[f"ch2.diab.dep.{k}"], v[f"ch2.diab.dep05.{k}"] = vn_int(m["confusion"][k]), vn_int(m5["confusion"][k])
    v["ch2.diab.dep.recall_pct"], v["ch2.diab.dep05.recall_pct"] = vn_pct(m["recall"]), vn_pct(m5["recall"])
    v["ch2.diab.dep.prec_pct"] = vn_pct(m["precision"])
    lr = d["full"]["Hồi quy logistic"]["test"]["at_val_threshold"]
    v["ch2.diab.lr.auc"], v["ch2.diab.lr.f1"] = vn(lr["auc"]), vn(lr["f1"])
    lrw = d["full"]["Hồi quy logistic (trọng số lớp)"]
    v["ch2.diab.lrw.recall05"] = vn(lrw["test"]["at_0.5"]["recall"])
    v["ch2.diab.lrw.prec05"] = vn(lrw["test"]["at_0.5"]["precision"])
    v["ch2.diab.lrw.f1_05"] = vn(lrw["test"]["at_0.5"]["f1"])
    v["ch2.diab.lrw.f1"] = vn(lrw["test"]["at_val_threshold"]["f1"])
    mlp = d["full"]["MLP (PyTorch, 64-32)"]["test"]["at_val_threshold"]
    v["ch2.diab.mlp.auc"], v["ch2.diab.mlp.f1"] = vn(mlp["auc"]), vn(mlp["f1"])
    hg = d["full"]["HistGradientBoosting"]["test"]["at_val_threshold"]
    v["ch2.diab.hgb.auc"], v["ch2.diab.hgb.f1"] = vn(hg["auc"]), vn(hg["f1"])
    v["ch2.diab.hgb_fit"] = vn(d["full"]["HistGradientBoosting"]["fit_seconds"], 0)
    v["ch2.diab.mlp_fit"] = vn(d["full"]["MLP (PyTorch, 64-32)"]["fit_seconds"], 0)

    rows = []
    for name, r in d["common"].items():
        a, b = r["test"]["at_val_threshold"], r["test2024"]["at_val_threshold"]
        rows.append([name, vn(a["auc"]), vn(b["auc"]), vn(a["pr_auc"]), vn(b["pr_auc"]), vn(a["f1"]), vn(b["f1"]),
                     vn(a["recall"]), vn(b["recall"])])
    t["ch2.diab_temporal"] = md_table(["Mô hình (đặc trưng chung)", "AUC 2025", "AUC 2024", "PR-AUC 2025", "PR-AUC 2024",
                                       "F1 2025", "F1 2024", "Recall 2025", "Recall 2024"], rows)
    bc = d["common"][d["best_common"]]
    v["ch2.diab.common.best"] = d["best_common"]
    for yr, s in (("25", "test"), ("24", "test2024")):
        mm = bc[s]["at_val_threshold"]
        for k in ("auc", "pr_auc", "f1", "recall", "precision"):
            v[f"ch2.diab.common.{k}{yr}"] = vn(mm[k])
        v[f"ch2.diab.common.acc{yr}"] = vn_pct(mm["accuracy"])
    full_auc = d["full"][d["best_common"]]["test"]["at_val_threshold"]["auc"]
    v["ch2.diab.common.auc_drop_bp"] = vn(full_auc - bc["test"]["at_val_threshold"]["auc"])

    cal = d["calibration"]
    c25, c24 = cal["2025 (test)"], cal["2024 (kiểm định thời gian)"]
    v["ch2.cal.p25"], v["ch2.cal.r25"] = vn_pct(c25["mean_p"]), vn_pct(c25["rate"])
    v["ch2.cal.p24"], v["ch2.cal.r24"] = vn_pct(c24["mean_p"]), vn_pct(c24["rate"])
    psi = d["drift"]["psi"]
    top = list(psi.items())
    v["ch2.drift.max_feat"], v["ch2.drift.max_psi"] = top[0][0], vn(top[0][1])
    v["ch2.drift.n_over01"] = sum(x > 0.1 for x in psi.values())
    v["ch2.drift.times_below"] = vn_int(0.1 / top[0][1])
    prev = d["drift"]["prevalence"]
    v["ch2.prev.w25"], v["ch2.prev.w24"] = vn_pct(prev["2025"]["weighted"]), vn_pct(prev["2024"]["weighted"])
    v["ch2.prev.u25"], v["ch2.prev.u24"] = vn_pct(prev["2025"]["unweighted"]), vn_pct(prev["2024"]["unweighted"])

    tc = d["three_class"]
    names = ["không", "tiền tiểu đường", "tiểu đường"]
    rows = []
    for rule, label in (("argmax", "argmax p (mặc định)"), ("argmax_p_over_prior", "argmax p / tần suất lớp")):
        r = tc[rule]
        rows.append([label] + [vn(x) for x in r["recall"]] + [vn(r["macro_f1"]), vn_pct(r["accuracy"])])
    t["ch2.three_class"] = md_table(["Quy tắc quyết định"] + [f"Recall – {n}" for n in names] + ["Macro-F1", "Accuracy"], rows)
    v["ch2.cce.test"] = vn(tc["test_cce"])
    v["ch2.cce.prior_pre"] = vn_pct(tc["prior"][1])
    v["ch2.cce.pre_recall"] = vn(tc["argmax"]["recall"][1])
    v["ch2.cce.pre_recall_adj"] = vn(tc["argmax_p_over_prior"]["recall"][1])


def mlp_values(v: dict, t: dict) -> None:
    m = load("mlp_three")
    g = m["gradient_check"]
    v["ch2.gc.n"], v["ch2.gc.max"] = g["n_params"], f"{g['max_rel_error']:.1e}".replace(".", ",")
    v["ch2.gc.mean"] = f"{g['mean_rel_error']:.1e}".replace(".", ",")
    v["ch2.mlp3.n_train"], v["ch2.mlp3.n_params"] = vn_int(m["n_train"]), vn_int(m["n_params"])
    v["ch2.mlp3.epochs"], v["ch2.mlp3.batch"] = m["epochs"], m["batch_size"]
    v["ch2.mlp3.arch"] = "–".join(str(x) for x in m["architecture"])
    rows = []
    for name, r in m["runs"].items():
        rows.append([name, vn(r["val_loss"][-1], 4), vn(r["test_auc"], 4), vn(r["test_pr_auc"], 4), vn(r["test_brier"], 4),
                     "–" if name.startswith("NumPy") else vn(r["mean_abs_diff_vs_numpy"], 4),
                     "–" if name.startswith("NumPy") else vn(r["max_abs_diff_vs_numpy"], 3),
                     vn(r["seconds"], 1)])
    t["ch2.mlp_three"] = md_table(["Cách cài", "BCE val (epoch cuối)", "AUC test", "PR-AUC test", "Brier test",
                                   "Chênh xác suất TB so với NumPy", "Chênh lớn nhất", "Thời gian (giây)"], rows)
    aucs = [r["test_auc"] for r in m["runs"].values()]
    v["ch2.mlp3.auc_min"], v["ch2.mlp3.auc_max"] = vn(min(aucs), 4), vn(max(aucs), 4)
    v["ch2.mlp3.maxdiff"] = vn(max(r["max_abs_diff_vs_numpy"] for r in m["runs"].values()), 3)
    v["ch2.mlp3.meandiff"] = vn(max(r["mean_abs_diff_vs_numpy"] for r in m["runs"].values()), 4)
    v["ch2.mlp3.updates"] = vn_int(m["epochs"] * -(-m["n_train"] // m["batch_size"]))
    sec = {n.split(" ")[0]: r["seconds"] for n, r in m["runs"].items()}
    v["ch2.mlp3.sec_numpy"], v["ch2.mlp3.sec_torch"], v["ch2.mlp3.sec_keras"] = (vn(sec["NumPy"], 1), vn(sec["PyTorch"], 1),
                                                                                vn(sec["Keras"], 1))


def training_values(v: dict, t: dict) -> None:
    tr = load("training")
    v["ch2.gd.n"], v["ch2.reg.n"] = vn_int(tr["n_gd"]), vn_int(tr["n_small"])
    rows = []
    for name, r in tr["gd"].items():
        if name.startswith("_"):
            continue
        rows.append([name, vn_int(r["updates_per_epoch"]), vn_int(r["updates"][-1]), vn(r["val"][1], 4), vn(r["val"][-1], 4),
                     vn(r["seconds"][-1], 1)])
    t["ch2.gd"] = md_table(["Biến thể", "Cập nhật / epoch", "Tổng cập nhật", "BCE val sau 1 epoch",
                            "BCE val sau 20 epoch", "Thời gian (giây)"], rows)
    g = {n.split(" ")[0]: r for n, r in tr["gd"].items() if not n.startswith("_")}
    v["ch2.gd.batch_final"], v["ch2.gd.mini_final"] = vn(g["Batch"]["val"][-1], 4), vn(g["Mini-batch"]["val"][-1], 4)
    v["ch2.gd.sgd_final"] = vn(g["SGD"]["val"][-1], 4)
    v["ch2.gd.init"] = vn(g["Batch"]["val"][0], 4)
    v["ch2.gd.sgd_time"], v["ch2.gd.mini_time"] = vn(g["SGD"]["seconds"][-1], 1), vn(g["Mini-batch"]["seconds"][-1], 1)
    v["ch2.gd.batch_time"] = vn(g["Batch"]["seconds"][-1], 1)

    rows = []
    for lr, r in tr["lr"].items():
        vals = [x for x in r["val"] if x is not None]
        final = r["val"][-1]
        rows.append([lr.replace(".", ","), vn(r["val"][1], 4) if r["val"][1] is not None else "phân kỳ",
                     vn(final, 4) if final is not None and final < 50 else "phân kỳ (NaN/rất lớn)",
                     vn(min(vals), 4) if vals else "–"])
    t["ch2.lr"] = md_table(["Tốc độ học η", "BCE val sau 1 epoch", "BCE val sau 20 epoch", "BCE val nhỏ nhất"], rows)

    L = tr["losses"]
    v["ch2.loss.mse_auc1"], v["ch2.loss.bce_auc1"] = vn(L["mse"]["val_auc"][0]), vn(L["bce"]["val_auc"][0])
    v["ch2.loss.mse_auc"], v["ch2.loss.bce_auc"] = vn(L["mse"]["val_auc"][-1]), vn(L["bce"]["val_auc"][-1])
    v["ch2.loss.mse_bce"], v["ch2.loss.bce_bce"] = vn(L["mse"]["val_bce"][-1]), vn(L["bce"]["val_bce"][-1])

    R = tr["regularization"]
    rows = []
    for name, r in R.items():
        rows.append([name, vn_int(r["epochs_run"]), vn_int(r["best_epoch"]), vn(r["train"][-1]), vn(min(r["val"])),
                     vn(r["val"][-1]), vn(r["train_auc"]), vn(r["test_auc"])])
    t["ch2.reg"] = md_table(["Cấu hình", "Số epoch chạy", "Epoch val tốt nhất", "BCE train cuối", "BCE val nhỏ nhất",
                             "BCE val cuối", "AUC train", "AUC test"], rows)
    base = R["Không chính quy hóa"]
    v["ch2.reg.base_best"], v["ch2.reg.base_epochs"] = base["best_epoch"], base["epochs_run"]
    v["ch2.reg.base_train"], v["ch2.reg.base_val_min"] = vn(base["train"][-1]), vn(min(base["val"]))
    v["ch2.reg.base_val_end"], v["ch2.reg.base_auc"] = vn(base["val"][-1]), vn(base["test_auc"])
    v["ch2.reg.base_train_auc"] = vn(base["train_auc"])
    best = max(R, key=lambda n: R[n]["test_auc"])
    v["ch2.reg.best"], v["ch2.reg.best_auc"] = best, vn(R[best]["test_auc"])
    for key, name in (("l2", "L2 (λ = 1e-3)"), ("drop", "Dropout (p = 0,5)"), ("es", "Dừng sớm (patience = 10)"),
                      ("all", "Dropout + L2 + dừng sớm")):
        v[f"ch2.reg.{key}_auc"], v[f"ch2.reg.{key}_val_end"] = vn(R[name]["test_auc"]), vn(R[name]["val"][-1])
        v[f"ch2.reg.{key}_epochs"], v[f"ch2.reg.{key}_best"] = R[name]["epochs_run"], R[name]["best_epoch"]


def deploy_values(v: dict, t: dict) -> None:
    dp = load("deploy")
    rows = []
    for name, label in (("diabetes", "Tiểu đường (POST /predict/diabetes)"), ("house", "Giá nhà (POST /predict/house)")):
        a, b = dp["in_process"][name], dp["http"][name]
        rows.append([label, vn(a["p50"], 2), vn(a["p95"], 2), vn(b["p50"], 2), vn(b["p95"], 2), vn(b["p99"], 2),
                     vn(b["requests_per_second"], 0), f"{b['ok']}/{b['n']}"])
        v[f"ch2.lat.{name}.p50"], v[f"ch2.lat.{name}.p95"] = vn(b["p50"], 1), vn(b["p95"], 1)
        v[f"ch2.lat.{name}.inproc"] = vn(a["p50"], 1)
        v[f"ch2.lat.{name}.rps"] = vn(b["requests_per_second"], 0)
    t["ch2.latency"] = md_table(["Điểm cuối", "Trong tiến trình p50 (ms)", "Trong tiến trình p95 (ms)", "HTTP p50 (ms)",
                                 "HTTP p95 (ms)", "HTTP p99 (ms)", "Yêu cầu/giây", "Thành công"], rows)
    v["ch2.lat.n"] = dp["http"]["diabetes"]["n"]
    v["ch2.api.invalid_code"] = dp["http"]["invalid_request"]["status_code"]
    ex = dp["http"]["diabetes"]["example_response"]
    v["ch2.api.example_p"] = vn(ex["probability"], 4)
    sizes = dp["model_files_kb"]
    v["ch2.api.size_diab"] = vn_int(sizes.get("diabetes_model.joblib", 0))
    v["ch2.api.size_house"] = vn_int(sizes.get("house_hgb.joblib", 0))


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    for fn, name in ((house_values, "house"), (diabetes_values, "diabetes"), (mlp_values, "mlp_three"),
                     (training_values, "training"), (deploy_values, "deploy")):
        if (OUT / f"{name}.json").exists():
            fn(v, t)
    return v, t
