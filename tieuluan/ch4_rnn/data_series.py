"""Hai bộ chuỗi thời gian dùng cùng với giá cổ phiếu ở Chương 4: đường huyết liên tục (CGMacros) và bụi mịn PM2.5 Hà Nội.

Nói đơn giản: mỗi mẫu là một đoạn quá khứ của chuỗi (đầu vào) và giá trị ở một thời điểm sắp tới (đầu ra).
    CGMacros   2 giờ đường huyết vừa qua (8 điểm, cách nhau 15 phút) → đường huyết sau 30 phút, chia theo NGƯỜI
    PM2.5      24 giờ vừa qua → nồng độ sau 6 giờ, chia theo THỜI GIAN
Trung bình và độ lệch chuẩn để chuẩn hóa chỉ tính trên tập train.

Chạy:  python -m tieuluan.ch4_rnn.data_series      (tải hai bộ dữ liệu và in thống kê)
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from common.paths import PROCESSED, RAW

CGM_URL = "https://physionet.org/files/cgmacros/1.0.0/CGMacros_dateshifted365.zip"
CGM_DIR, CGM_CSV = RAW / "cgmacros", PROCESSED / "cgmacros_glucose_15min.csv"
PM_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
PM_CSV = PROCESSED / "pm25_hanoi_hourly_2022_2026.csv"
PM_TRAIN_END, PM_VAL_END = "2025-06-30", "2025-12-31"          # test: cả năm 2026


class HttpFile(io.RawIOBase):
    """Tệp trên mạng đọc theo từng đoạn (HTTP Range): chỉ tải phần cần, không tải cả tệp zip 627 MB chứa ảnh món ăn."""

    def __init__(self, url: str):
        self.url, self.pos, self.http = url, 0, requests.Session()
        self.size = int(self.http.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        r = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        if r.status_code != 206:
            raise RuntimeError("Máy chủ không hỗ trợ tải từng đoạn")
        buffer[:len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


def download_cgm() -> None:
    """Lấy các tệp CSV (đường huyết từng người và bảng sinh hóa bio.csv) trong gói zip của PhysioNet."""
    if (CGM_DIR / "bio.csv").exists():
        return
    CGM_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BufferedReader(HttpFile(CGM_URL), 1 << 18)) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if "__MACOSX" not in name and (base.startswith("CGMacros-") and base.endswith(".csv") or base == "bio.csv"):
                (CGM_DIR / base).write_bytes(z.read(name))


def diabetes_group(a1c: float) -> str:
    """Nhóm theo HbA1c, ngưỡng ADA: dưới 5,7% khỏe mạnh, 5,7–6,4% tiền tiểu đường, từ 6,5% tiểu đường."""
    return "khỏe mạnh" if a1c < 5.7 else "tiền tiểu đường" if a1c < 6.5 else "tiểu đường"


def build_cgm() -> pd.DataFrame:
    """Bảng dài: người, nhóm, thời điểm, đường huyết (mg/dL) của cảm biến Libre lấy mỗi 15 phút."""
    download_cgm()
    bio = pd.read_csv(CGM_DIR / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    a1c = bio.set_index("subject")["A1c PDL (Lab)"]
    rows = []
    for path in sorted(CGM_DIR.glob("CGMacros-*.csv")):
        pid = int(path.stem.split("-")[1])
        g = pd.read_csv(path, parse_dates=["Timestamp"]).set_index("Timestamp")["Libre GL"].dropna()
        g = g.resample("15min").mean()                       # tệp gốc nội suy từng phút; cảm biến đo thật mỗi 15 phút
        rows.append(pd.DataFrame({"subject": pid, "group": diabetes_group(float(a1c[pid])), "time": g.index, "glucose": g.values}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(CGM_CSV, index=False, float_format="%.1f")
    return df


def build_pm25() -> pd.DataFrame:
    """PM2.5 theo giờ ở Hà Nội (21,03°B; 105,85°Đ) từ mô hình CAMS qua Open-Meteo, 08/2022 – 12/2026."""
    r = requests.get(PM_URL, timeout=120, params={"latitude": 21.03, "longitude": 105.85, "hourly": "pm2_5",
                     "timezone": "Asia/Bangkok", "start_date": "2022-08-01", "end_date": "2026-12-20"})
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(h["time"]), "pm25": h["pm2_5"]}).dropna()
    df.to_csv(PM_CSV, index=False)
    return df


def load_cgm() -> pd.DataFrame:
    return pd.read_csv(CGM_CSV, parse_dates=["time"]) if CGM_CSV.exists() else build_cgm()


def load_pm25() -> pd.DataFrame:
    return pd.read_csv(PM_CSV, parse_dates=["time"]) if PM_CSV.exists() else build_pm25()


def windows(values: np.ndarray, window: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cắt cửa sổ trượt: X[i] = `window` giá trị liên tiếp, y[i] = giá trị sau đó `horizon` bước, last[i] = giá trị cuối cửa sổ."""
    n = len(values) - window - horizon + 1
    X = np.lib.stride_tricks.sliding_window_view(values, window)[:n]
    y, last = values[window + horizon - 1:][:n], X[:, -1]
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    return X[ok], y[ok], last[ok]


def pack(parts: dict[str, tuple]) -> dict:
    """Chuẩn hóa theo train. Mạng học PHẦN THAY ĐỔI y − giá trị cuối; dự báo = giá trị cuối + phần thay đổi."""
    mu, sd = parts["train"][0].mean(), parts["train"][0].std()
    out = {"mu": float(mu), "sd": float(sd)}
    for name, (X, y, last) in parts.items():
        out[name] = {"X": ((X - mu) / sd)[..., None].astype(np.float32), "y": ((y - last) / sd).astype(np.float32),
                     "last": last.astype(np.float64), "y_raw": y.astype(np.float64)}
    return out


def cgm_dataset(window: int = 8, horizon: int = 2, seed: int = 0) -> dict:
    """Chia 45 người thành train/val/test 60/20/20 (theo người, phân tầng theo nhóm bệnh)."""
    df = load_cgm()
    rng, part = np.random.default_rng(seed), {}
    for _, ids in df.groupby("group").subject.unique().items():
        ids = rng.permutation(ids)
        a, b = round(0.6 * len(ids)), round(0.8 * len(ids))
        part |= {s: "train" for s in ids[:a]} | {s: "val" for s in ids[a:b]} | {s: "test" for s in ids[b:]}
    got = {"train": [], "val": [], "test": []}
    for s, one in df.groupby("subject"):
        got[part[s]].append(windows(one.glucose.to_numpy(), window, horizon))
    return pack({k: tuple(np.concatenate(c) for c in zip(*v)) for k, v in got.items()})


def pm25_dataset(window: int = 24, horizon: int = 6) -> dict:
    """Chia theo thời gian: train đến 30/06/2025, validation nửa cuối 2025, test năm 2026."""
    s = load_pm25().set_index("time").pm25.asfreq("h")
    cut = {"train": s[:PM_TRAIN_END], "val": s[PM_TRAIN_END:PM_VAL_END].iloc[24:], "test": s[PM_VAL_END:].iloc[24:]}
    return pack({k: windows(v.to_numpy(), window, horizon) for k, v in cut.items()})


if __name__ == "__main__":
    cgm, pm = build_cgm(), build_pm25()
    print(cgm.groupby("group").agg(people=("subject", "nunique"), n=("glucose", "count"), mean=("glucose", "mean"), sd=("glucose", "std")))
    print(pm.pm25.describe(), pm.time.min(), pm.time.max())
    for name, d in (("cgm", cgm_dataset()), ("pm25", pm25_dataset())):
        print(name, {k: d[k]["X"].shape for k in ("train", "val", "test")}, d["mu"], d["sd"])
