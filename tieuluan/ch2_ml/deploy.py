"""Đo độ trễ khi phục vụ mô hình qua API thật (uvicorn + FastAPI) và ghi tệp tổng hợp summary.json.

Các bước: (1) đo thời gian dự báo một mẫu ngay trong tiến trình Python; (2) bật máy chủ uvicorn ở tiến trình
riêng, gửi 500 yêu cầu HTTP cho mỗi điểm cuối bằng các bản ghi thật của tập test, đo p50/p95/p99;
(3) gửi một yêu cầu sai (BMI âm) để kiểm tra API từ chối đúng; (4) ghi results/tieuluan/ch2_ml/deploy.json
và summary.json (báo cáo Project đọc tệp này).

Chạy:  python -m tieuluan.ch2_ml.deploy
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from common.paths import ROOT
from tieuluan.ch2_ml.data import (MODEL_DIR, OUT, SEED, clean_house, diabetes_columns, load_house_raw,
                                  split_by_property, split_diabetes)

PORT, N_REQUESTS, WARMUP = 8765, 500, 30


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "mean": float(a.mean()), "n": int(a.size)}


def sample_payloads(n: int) -> tuple[list[dict], list[dict]]:
    """Lấy n người (test BRFSS 2025) và n căn nhà (test giá nhà) thật làm nội dung yêu cầu."""
    split = split_diabetes()
    num, cat = diabetes_columns(common=False)
    people = split.test.sample(n, random_state=SEED)[num + cat]
    persons = []
    for _, r in people.iterrows():
        d = {k: (None if pd.isna(v) else v) for k, v in r.items()}
        for k in cat:
            if isinstance(d[k], float):
                d[k] = int(d[k])
        d["age_code"] = int(d["age_code"])
        d["general_health"] = None if d["general_health"] is None else int(d["general_health"])
        persons.append(d)
    df, _ = clean_house(load_house_raw())
    test = split_by_property(df)["test"].sample(n, random_state=SEED)
    houses = [{"bed": int(r.bed), "bath": float(r.bath), "house_size": float(r.house_size),
               "acre_lot": None if pd.isna(r.acre_lot) else float(r.acre_lot), "state": r.state,
               "zip_code": int(r.zip_code), "city": str(r.city), "status": "sold" if r.status == "sold" else "for_sale"}
              for r in test.itertuples()]
    return persons, houses


def in_process_latency(persons: list[dict], houses: list[dict]) -> dict:
    """Thời gian chỉ riêng mô hình (không có HTTP): một mẫu mỗi lần gọi."""
    from tieuluan.ch2_ml import api
    out = {}
    for name, fn, payloads, cls in (("diabetes", api.predict_diabetes, persons, api.Person),
                                    ("house", api.predict_house, houses, api.House)):
        ms = []
        for p in payloads[:200]:
            obj = cls(**p)
            t = time.perf_counter()
            fn(obj)
            ms.append(1000 * (time.perf_counter() - t))
        out[name] = percentiles(ms[10:])
    return out


def http_latency(persons: list[dict], houses: list[dict]) -> dict:
    """Bật uvicorn ở tiến trình riêng, gửi yêu cầu tuần tự, đo thời gian khứ hồi của từng yêu cầu."""
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "tieuluan.ch2_ml.api:app", "--port", str(PORT),
                               "--log-level", "warning"], cwd=ROOT)
    base = f"http://127.0.0.1:{PORT}"
    try:
        with httpx.Client(base_url=base, timeout=30) as client:
            for _ in range(120):                                  # chờ máy chủ nạp mô hình
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.5)
            health = client.get("/health").json()
            out = {"health": health}
            for name, path, payloads in (("diabetes", "/predict/diabetes", persons), ("house", "/predict/house", houses)):
                for p in payloads[:WARMUP]:
                    client.post(path, json=p)
                ms, codes = [], []
                t0 = time.perf_counter()
                for p in payloads[:N_REQUESTS]:
                    t = time.perf_counter()
                    r = client.post(path, json=p)
                    ms.append(1000 * (time.perf_counter() - t))
                    codes.append(r.status_code)
                out[name] = {**percentiles(ms), "ok": int(sum(c == 200 for c in codes)),
                             "requests_per_second": len(ms) / (time.perf_counter() - t0), "example_response": r.json()}
            bad = client.post("/predict/diabetes", json={**persons[0], "bmi": -5})
            out["invalid_request"] = {"status_code": bad.status_code, "detail": bad.json()["detail"][0]["msg"]}
    finally:
        server.terminate()
        server.wait(timeout=30)
    return out


def write_summary(deploy: dict) -> dict:
    """Tổng hợp số liệu chính của hai bài toán vào summary.json cho báo cáo Project."""
    house = json.loads((OUT / "house.json").read_text(encoding="utf-8"))
    diab = json.loads((OUT / "diabetes.json").read_text(encoding="utf-8"))
    h = house["models"]["HistGradientBoosting"]["test"]
    dep = diab["deployed"]
    d = diab["full"][dep]["test"]["at_val_threshold"]
    c24 = diab["common"][diab["best_common"]]["test2024"]["at_val_threshold"]
    keys = ("auc", "pr_auc", "f1", "recall", "precision", "accuracy")
    summary = {
        "house": {"best_model": "HistGradientBoosting", "rmse_usd": h["rmse_usd"], "mae_usd": h["mae_usd"],
                  "r2": h["r2_log"], "r2_usd": h["r2_usd"], "mape": h["mape"], "n_rows": house["n_rows"],
                  "test_set": "10% căn nhà (chia theo căn)", "latency_ms_p50": deploy["http"]["house"]["p50"]},
        "diabetes": {"best_model": dep, **{k: d[k] for k in keys}, "threshold": d["threshold"],
                     "test_set": "BRFSS 2025, 15% giữ lại", "n_train": diab["sizes"]["train"],
                     "n_test_2024": diab["sizes"]["test2024"],
                     "test_2024": {"model": diab["best_common"] + " (đặc trưng chung)", **{k: c24[k] for k in keys}},
                     "latency_ms_p50": deploy["http"]["diabetes"]["p50"]},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    persons, houses = sample_payloads(N_REQUESTS)
    deploy = {"in_process": in_process_latency(persons, houses), "http": http_latency(persons, houses),
              "model_files_kb": {p.name: round(p.stat().st_size / 1024) for p in MODEL_DIR.glob("*.joblib")},
              "machine": "CPU 12 luồng, không GPU; máy chủ và máy khách cùng máy (localhost)"}
    (OUT / "deploy.json").write_text(json.dumps(deploy, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(write_summary(deploy), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
