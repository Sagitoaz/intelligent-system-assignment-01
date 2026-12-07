"""Dữ liệu chuỗi giá cổ phiếu cho Chương 4: tải, làm sạch, tạo đặc trưng, chia theo thời gian và cắt cửa sổ trượt.

Nói đơn giản: mỗi mẫu là "60 phiên gần nhất của một mã" (đầu vào) và "lợi suất phiên kế tiếp" (đầu ra).
Ba quy tắc chống rò rỉ dữ liệu tương lai:
1. Chia train / validation / test theo NGÀY của nhãn, test là giai đoạn gần nhất.
2. Trung bình và độ lệch chuẩn dùng để chuẩn hóa chỉ tính trên tập train.
3. Đặc trưng của ngày t chỉ dùng thông tin đến hết ngày t (đường trung bình khối lượng nhìn về quá khứ).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.paths import PROCESSED, RAW

RAW_DIR = RAW / "yfinance"
CSV = PROCESSED / "stocks_daily_2015_2026.csv"

US_STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "V", "JNJ", "UNH", "XOM", "WMT", "PG", "KO"]
INDEX = ["^GSPC"]
VN_STOCKS = ["FPT.VN", "VNM.VN", "VCB.VN", "HPG.VN"]
TICKERS = US_STOCKS + INDEX + VN_STOCKS

START, END = "2015-01-01", "2026-12-06"          # END không tính: lấy tới phiên gần nhất trước 06/12/2026
TRAIN_END, VAL_END = "2022-12-31", "2024-12-31"  # train 2015–2022, validation 2023–2024, test 2025 → nay
VN_PRICE_LIMIT = 0.075                           # biên độ HOSE ±7%: |lợi suất log| lớn hơn ~7,5% là lỗi điều chỉnh giá
FEATURES = ["ret", "hl", "oc", "vlm"]
FEATURE_NAMES_VI = {"ret": "lợi suất log", "hl": "biên độ log(cao/thấp)", "oc": "log(đóng/mở)",
                    "vlm": "khối lượng so với TB 20 phiên"}
WINDOW = 60
CLIP = 8.0                                       # đặc trưng đã chuẩn hóa bị chặn trong [−8; 8] để vài phiên cực đoan không lấn át


# ----------------------------------------------------------------------------------------------- tải và làm sạch
def download(refresh: bool = False) -> None:
    """Tải giá ngày từng mã về data/raw/yfinance/<mã>.csv (bỏ qua mã đã có, trừ khi refresh=True)."""
    import yfinance as yf

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in TICKERS:
        path = RAW_DIR / f"{ticker}.csv"
        if path.exists() and not refresh:
            continue
        frame = yf.download(ticker, start=START, end=END, progress=False, auto_adjust=False, multi_level_index=False)
        if frame.empty:
            raise RuntimeError(f"yfinance không trả dữ liệu cho {ticker}")
        frame.rename_axis("date").to_csv(path)


def clean_one(ticker: str) -> pd.DataFrame:
    """Làm sạch một mã: bỏ ngày nghỉ (khối lượng 0), giá lỗi; tính lợi suất log; đánh dấu bước nhảy bất thường."""
    raw = pd.read_csv(RAW_DIR / f"{ticker}.csv", parse_dates=["date"])
    raw.columns = [c.lower().replace(" ", "_") for c in raw.columns]
    df = raw.dropna(subset=["open", "high", "low", "close", "adj_close"]).copy()
    df = df[(df[["open", "high", "low", "close", "adj_close"]] > 0).all(axis=1) & (df.high >= df.low)]
    if ticker != "^GSPC":
        df = df[df.volume > 0]              # cổ phiếu VN: yfinance chèn ngày lễ với khối lượng 0
    df = df.sort_values("date").drop_duplicates("date")
    df["ticker"] = ticker
    df["market"] = "VN" if ticker.endswith(".VN") else "US"
    df["log_return"] = np.log(df.adj_close).diff()
    # Sàn HOSE giới hạn ±7%/phiên: vượt ngưỡng nghĩa là giá chưa được điều chỉnh sau chia tách / cổ tức cổ phiếu
    df["suspect_jump"] = (df.market == "VN") & (df.log_return.abs() > VN_PRICE_LIMIT)
    cols = ["date", "ticker", "market", "open", "high", "low", "close", "adj_close", "volume", "log_return", "suspect_jump"]
    return df[cols]


def build_csv() -> pd.DataFrame:
    """Ghép mọi mã thành bảng dài (một dòng = một mã × một phiên) và ghi data/processed/stocks_daily_2015_2026.csv."""
    df = pd.concat([clean_one(t) for t in TICKERS], ignore_index=True)
    df.to_csv(CSV, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    return df


def load_prices() -> pd.DataFrame:
    """Đọc bảng giá đã làm sạch (tự dựng lại nếu chưa có)."""
    if not CSV.exists():
        download()
        build_csv()
    return pd.read_csv(CSV, parse_dates=["date"])


# ----------------------------------------------------------------------------------------------- đặc trưng và cửa sổ
def add_features(one: pd.DataFrame) -> pd.DataFrame:
    """Bốn đặc trưng mỗi phiên của một mã, cùng nhãn là lợi suất phiên KẾ TIẾP."""
    f = one.sort_values("date").reset_index(drop=True).copy()
    f["ret"] = f.log_return
    f["hl"] = np.log(f.high / f.low)
    f["oc"] = np.log(f.close / f.open)
    log_volume = np.log1p(f.volume.where(f.volume > 0))     # khối lượng 0 (lỗi dữ liệu của ^GSPC) thành giá trị thiếu
    f["vlm"] = log_volume - log_volume.rolling(20, min_periods=15).mean()   # 20 phiên kết thúc hôm nay: không nhìn tương lai
    f["target"] = f.ret.shift(-1)
    f["target_date"] = f.date.shift(-1)
    f["bad"] = f.suspect_jump.astype(bool)
    return f


@dataclass
class Split:
    """Một tập (train / val / test): X [n, cửa sổ, đặc trưng], nhãn lợi suất y (log, chưa chuẩn hóa) và thông tin mẫu."""
    X: np.ndarray
    y: np.ndarray
    y_z: np.ndarray          # nhãn đã chuẩn hóa theo thống kê train của mã đó (dùng làm đích huấn luyện hồi quy)
    meta: pd.DataFrame       # ticker, market, date (ngày của nhãn), mu, sd

    def __len__(self) -> int:
        return len(self.y)

    @property
    def up(self) -> np.ndarray:
        """Nhãn hướng: 1 nếu phiên kế tiếp tăng."""
        return (self.y > 0).astype(np.float32)


def normalize(f: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Chuẩn hóa z-score từng đặc trưng bằng trung bình, độ lệch chuẩn của CHÍNH mã đó trên tập train."""
    train = f[(f.target_date <= TRAIN_END) & ~f.bad]
    stats = {c: (train[c].mean(), train[c].std()) for c in FEATURES}
    Z = np.stack([(f[c].to_numpy() - stats[c][0]) / stats[c][1] for c in FEATURES], axis=1).astype(np.float32)
    return np.clip(Z, -CLIP, CLIP), stats             # np.clip giữ nguyên NaN nên dòng thiếu vẫn bị loại ở bước sau


def windows_for_ticker(f: pd.DataFrame, window: int) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Chuẩn hóa đặc trưng của một mã, rồi cắt mọi cửa sổ hợp lệ dài `window` phiên."""
    Z, stats = normalize(f)
    ok_row = np.isfinite(Z).all(axis=1) & ~f.bad.to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(Z, (window, Z.shape[1]))[:, 0]       # [n-window+1, window, k]
    ok_window = np.lib.stride_tricks.sliding_window_view(ok_row, window).all(axis=1)
    end = np.arange(window - 1, len(f))                                                    # chỉ số ngày cuối cửa sổ
    tgt_bad = f.bad.shift(-1, fill_value=True).to_numpy()[end]
    keep = ok_window & np.isfinite(f.target.to_numpy()[end]) & ~tgt_bad
    meta = f.loc[end[keep], ["ticker", "market", "target_date", "date", "target"]].rename(
        columns={"target_date": "date", "date": "input_end"}).reset_index(drop=True)
    meta["mu"], meta["sd"] = stats["ret"]
    return windows[keep], meta, stats


def make_splits(window: int = WINDOW, prices: pd.DataFrame | None = None) -> dict[str, Split]:
    """Tạo ba tập train / val / test gộp mọi mã, chia theo ngày của nhãn."""
    prices = load_prices() if prices is None else prices
    xs, metas = [], []
    for _, one in prices.groupby("ticker", sort=False):
        X, meta, _ = windows_for_ticker(add_features(one), window)
        xs.append(X)
        metas.append(meta)
    X, meta = np.concatenate(xs), pd.concat(metas, ignore_index=True)
    part = np.where(meta.date <= TRAIN_END, "train", np.where(meta.date <= VAL_END, "val", "test"))
    out = {}
    for name in ("train", "val", "test"):
        idx = np.flatnonzero(part == name)
        m = meta.iloc[idx].reset_index(drop=True)
        y = m.target.to_numpy(np.float32)
        out[name] = Split(np.ascontiguousarray(X[idx]), y, ((y - m.mu) / m.sd).to_numpy(np.float32), m)
    return out


def summary_table(prices: pd.DataFrame) -> pd.DataFrame:
    """Thống kê mô tả từng mã: số phiên, lợi suất TB năm, biến động năm, tự tương quan bậc 1, tỉ lệ phiên tăng."""
    rows = []
    for ticker, g in prices.groupby("ticker", sort=False):
        r = g.loc[~g.suspect_jump, "log_return"].dropna()
        rows.append({"ticker": ticker, "market": g.market.iloc[0], "first": g.date.min(), "last": g.date.max(),
                     "n_days": len(g), "ann_return": r.mean() * 252, "ann_vol": r.std() * np.sqrt(252),
                     "ac1": r.autocorr(1), "up_share": (r > 0).mean(), "n_suspect": int(g.suspect_jump.sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    download()
    table = build_csv()
    print(table.groupby("ticker").date.agg(["min", "max", "count"]))
    print("suspect jumps:", int(table.suspect_jump.sum()))
