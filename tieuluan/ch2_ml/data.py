"""Nạp, làm sạch và chia dữ liệu cho hai bài toán của Chương 2.

1. Giá nhà Hoa Kỳ (USA Real Estate, realtor.com): hồi quy log(giá).
2. Tiểu đường (CDC BRFSS 2025, kiểm định theo thời gian trên BRFSS 2024): phân loại nhị phân và ba lớp.

Nói đơn giản: mọi bước "biến dữ liệu thô thành ma trận số cho mô hình" nằm ở đây, để các thí nghiệm
khác chỉ việc gọi hàm và luôn dùng đúng cùng một cách xử lý.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common.paths import DATA, MODELS, PROCESSED, RESULTS

CHAPTER = "ch2_ml"
OUT = RESULTS / "tieuluan" / CHAPTER
MODEL_DIR = MODELS / "tieuluan" / CHAPTER
HOUSE_CSV = DATA / "house_price" / "realtor-data.zip.csv"
SEED = 42

# ============================================================================================ GIÁ NHÀ
# Ngưỡng làm sạch: bỏ giá trị phi thực tế (nhà 0 đô, 200 phòng ngủ, rộng 1 triệu foot vuông...).
PRICE_RANGE = (0.005, 0.995)            # giữ giá trong khoảng phân vị 0,5% – 99,5%
SIZE_RANGE = (300, 15_000)              # diện tích sàn (foot vuông)
BED_MAX, BATH_MAX, ACRE_MAX = 12, 12, 100
PPSF_RANGE = (10, 5_000)                # giá mỗi foot vuông (USD)


def load_house_raw() -> pd.DataFrame:
    """Đọc nguyên tệp CSV của realtor.com (khoảng 2,2 triệu dòng)."""
    df = pd.read_csv(HOUSE_CSV, dtype={"zip_code": "float64"})
    df["sold_date"] = pd.to_datetime(df["prev_sold_date"], errors="coerce")
    return df


def clean_house(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Làm sạch từng bước và ghi lại số dòng còn lại sau mỗi bước (để báo cáo minh bạch)."""
    log = [{"step": "Dữ liệu gốc", "rows": len(raw)}]
    df = raw.dropna(subset=["price", "state", "zip_code"])
    log.append({"step": "Bỏ dòng thiếu giá, bang hoặc mã bưu chính", "rows": len(df)})
    df = df.dropna(subset=["bed", "bath", "house_size"])
    log.append({"step": "Chỉ giữ nhà ở có đủ số phòng ngủ, phòng tắm, diện tích", "rows": len(df)})
    key = ["street", "city", "state", "zip_code", "bed", "bath", "acre_lot", "house_size", "price"]
    df = df.drop_duplicates(subset=key)
    log.append({"step": "Bỏ tin đăng trùng lặp", "rows": len(df)})
    lo, hi = df["price"].quantile(PRICE_RANGE)
    ppsf = df["price"] / df["house_size"]
    ok = (df["price"].between(lo, hi) & df["house_size"].between(*SIZE_RANGE) & (df["bed"] <= BED_MAX)
          & (df["bath"] <= BATH_MAX) & (df["acre_lot"].fillna(0) <= ACRE_MAX) & ppsf.between(*PPSF_RANGE))
    df = df[ok].copy()
    log.append({"step": f"Bỏ ngoại lai (giá ngoài {lo:,.0f}–{hi:,.0f} USD, diện tích, giá/foot vuông bất thường)",
                "rows": len(df)})
    df["zip_code"] = df["zip_code"].astype(int)
    df["log_price"] = np.log(df["price"])
    # Mã căn nhà để chia nhóm: một căn có thể vừa "đã bán" vừa "đang rao", không được nằm ở cả train lẫn test.
    df["group"] = df["street"].fillna(-df.index.to_series()).astype("int64")
    return df.reset_index(drop=True), log


def split_by_property(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Chia 80/10/10 theo CĂN NHÀ (GroupShuffleSplit), tránh rò rỉ khi một căn xuất hiện nhiều lần."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, rest = next(gss.split(df, groups=df["group"]))
    rest_df = df.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    va, te = next(gss2.split(rest_df, groups=rest_df["group"]))
    return {"train": df.iloc[tr], "val": rest_df.iloc[va], "test": rest_df.iloc[te]}


def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Kiểm định theo thời gian trên các căn ĐÃ BÁN: học 10/2021–01/2022, chọn mô hình 02/2022, kiểm tra 03–05/2022."""
    sold = df[(df["status"] == "sold") & df["sold_date"].between("2021-10-01", "2022-05-31")]
    month = sold["sold_date"].dt.to_period("M")
    return {"train": sold[month <= "2022-01"], "val": sold[month == "2022-02"], "test": sold[month >= "2022-03"]}


class HouseFeatures:
    """Biến một bảng tin đăng thành bảng đặc trưng số.

    Đặc trưng chính:
    - bed, bath, log(diện tích), log(1 + diện tích lô đất), có/không có thông tin lô đất;
    - bang (mã số nguyên, mô hình cây dùng trực tiếp như biến phân loại);
    - mã hóa mục tiêu (target encoding) cho mã bưu chính và thành phố: trung bình log(giá) và
      log(giá/foot vuông) của khu vực, "co" về trung bình của bang khi khu vực có ít căn.
    Nói đơn giản: thay mã bưu chính 90210 (vô nghĩa với máy) bằng "nhà ở khu này thường đắt cỡ nào".
    Để không rò rỉ nhãn, giá trị mã hóa cho chính tập train được tính theo kiểu chéo 5 phần (out-of-fold).
    """

    SMOOTH = 20                         # khu vực có n căn thì tin vào trung bình riêng theo tỉ lệ n/(n+20)
    NUMERIC = ["bed", "bath", "log_size", "log_acre", "acre_missing", "is_sold",
               "zip_te_price", "zip_te_ppsf", "zip_log_n", "city_te_price", "city_te_ppsf"]

    def fit(self, df: pd.DataFrame) -> "HouseFeatures":
        self.states_ = sorted(df["state"].unique())
        self.global_ = (df["log_price"].mean(), self._ppsf(df).mean())
        self.state_stats_ = self._means(df, ["state"])
        self.zip_stats_ = self._means(df, ["state", "zip_code"])
        self.city_stats_ = self._means(df, ["state", "city"])
        return self

    @staticmethod
    def _ppsf(df):
        return df["log_price"] - np.log(df["house_size"])

    def _means(self, df, keys):
        g = df.assign(ppsf=self._ppsf(df)).groupby(keys)
        return pd.DataFrame({"n": g.size(), "price": g["log_price"].mean(), "ppsf": g["ppsf"].mean()})

    def _encode(self, df, stats, keys, prior):
        """Trung bình đã "co": (n·tb_khu_vực + m·tb_bang) / (n + m)."""
        joined = df[keys].join(stats, on=keys)
        n = joined["n"].fillna(0).to_numpy()
        out = {}
        for col in ("price", "ppsf"):
            local = joined[col].fillna(0).to_numpy()
            out[col] = (n * local + self.SMOOTH * prior[col]) / (n + self.SMOOTH)
        return out, n

    def _state_prior(self, df):
        s = df[["state"]].join(self.state_stats_, on="state")
        return {"price": s["price"].fillna(self.global_[0]).to_numpy(), "ppsf": s["ppsf"].fillna(self.global_[1]).to_numpy()}

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        prior = self._state_prior(df)
        z, n_zip = self._encode(df, self.zip_stats_, ["state", "zip_code"], prior)
        c, _ = self._encode(df, self.city_stats_, ["state", "city"], prior)
        acre = df["acre_lot"].to_numpy(dtype=float)
        return pd.DataFrame({
            "bed": df["bed"].to_numpy(float), "bath": df["bath"].to_numpy(float),
            "log_size": np.log(df["house_size"].to_numpy(float)),
            "log_acre": np.log1p(np.nan_to_num(acre, nan=0.0)), "acre_missing": np.isnan(acre).astype(float),
            "is_sold": (df["status"] == "sold").to_numpy(float),
            "zip_te_price": z["price"], "zip_te_ppsf": z["ppsf"], "zip_log_n": np.log1p(n_zip),
            "city_te_price": c["price"], "city_te_ppsf": c["ppsf"],
            "state_code": df["state"].map({s: i for i, s in enumerate(self.states_)}).fillna(-1).to_numpy(int),
        })

    def fit_transform_oof(self, df: pd.DataFrame, folds: int = 5) -> pd.DataFrame:
        """Mã hóa tập train theo kiểu chéo: mỗi phần được mã hóa bằng thống kê của 4 phần còn lại."""
        parts = []
        for fit_idx, enc_idx in KFold(folds, shuffle=True, random_state=SEED).split(df):
            fold = HouseFeatures().fit(df.iloc[fit_idx])
            parts.append(fold.transform(df.iloc[enc_idx]).set_index(df.index[enc_idx]))
        self.fit(df)
        return pd.concat(parts).loc[df.index].reset_index(drop=True)


# ============================================================================================ TIỂU ĐƯỜNG
NUMERIC_DIAB = ["age_code", "bmi", "general_health", "mental_health_days", "physical_health_days"]
CATEGORICAL_DIAB = ["sex", "smoker_status", "income_group", "education", "physical_activity", "heavy_alcohol",
                    "heart_disease", "stroke", "kidney_disease", "difficulty_walking"]
ODD_YEAR_ONLY = ["high_blood_pressure", "high_cholesterol"]   # BRFSS chỉ hỏi vào năm lẻ (2025 có, 2024 không)
CLASSES_3 = ["no", "prediabetes", "yes"]


def load_brfss(year: int) -> pd.DataFrame:
    """Đọc BRFSS đã làm sạch; nhãn nhị phân y = 1 khi đã được chẩn đoán tiểu đường (không tính thai kỳ)."""
    df = pd.read_csv(PROCESSED / f"brfss{year}.csv", low_memory=False)
    df["y"] = (df["diabetes_status"] == "yes").astype(int)
    status = df["diabetes_status"].replace({"gestational_only": "no"})
    df["y3"] = status.map({c: i for i, c in enumerate(CLASSES_3)}).astype(int)
    return df


def diabetes_columns(common: bool) -> tuple[list[str], list[str]]:
    """Danh sách cột số và cột phân loại; common=True bỏ hai câu chỉ có ở năm lẻ để chấm được trên 2024."""
    cat = CATEGORICAL_DIAB if common else CATEGORICAL_DIAB + ODD_YEAR_ONLY
    return NUMERIC_DIAB, cat


def diabetes_preprocessor(common: bool) -> ColumnTransformer:
    """Cột số: điền trung vị + cờ thiếu + chuẩn hóa; cột phân loại: thiếu thành một nhóm riêng rồi one-hot."""
    num, cat = diabetes_columns(common)
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("num", numeric, num), ("cat", categorical, cat)])


def as_str(df: pd.DataFrame, common: bool) -> pd.DataFrame:
    """Đổi cột phân loại sang chuỗi (0.0 → "0.0") để OneHotEncoder xử lý đồng nhất cả số lẫn chữ."""
    num, cat = diabetes_columns(common)
    out = df[num + cat].copy()
    for c in cat:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan).astype(str).replace("nan", np.nan)
    return out


@dataclass
class DiabetesSplit:
    """Ba tập của BRFSS 2025 (70/15/15, giữ tỉ lệ lớp) và toàn bộ BRFSS 2024 làm tập kiểm tra theo thời gian."""
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    test2024: pd.DataFrame


def split_diabetes() -> DiabetesSplit:
    d25, d24 = load_brfss(2025), load_brfss(2024)
    train, rest = train_test_split(d25, test_size=0.30, stratify=d25["y3"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["y3"], random_state=SEED)
    return DiabetesSplit(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), d24)


def diabetes_matrices(split: DiabetesSplit, common: bool = True):
    """Ma trận số (float32) dùng chung cho NumPy, Keras, PyTorch: X_train, X_val, X_test, X_2024 và bộ tiền xử lý."""
    pre = diabetes_preprocessor(common).fit(as_str(split.train, common))
    mats = {name: pre.transform(as_str(getattr(split, name), common)).astype(np.float32)
            for name in ("train", "val", "test")}
    if common:
        mats["test2024"] = pre.transform(as_str(split.test2024, common)).astype(np.float32)
    return mats, pre
