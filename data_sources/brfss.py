"""CDC BRFSS: khảo sát sức khỏe qua điện thoại lớn nhất thế giới (khoảng 400.000 người Mỹ mỗi năm).

Lấy hai năm MỚI NHẤT:
    2025: đủ mọi yếu tố nguy cơ (câu hỏi huyết áp cao và cholesterol cao chỉ hỏi vào năm lẻ)
    2024: thiếu hai câu hỏi trên, dùng để kiểm tra mô hình trên một năm khác (kiểm định theo thời gian)

Kết quả: data/processed/brfss2025.csv, brfss2024.csv (mỗi dòng một người trả lời hợp lệ) 
Giấy phép: dữ liệu công khai của chính phủ Hoa Kỳ.
Chạy:  python -m data_sources.brfss
"""

from __future__ import annotations

import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from common.paths import BRFSS, PROCESSED

URL = "https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"
COLUMNS = ["DIABETE4", "DIABTYPE", "_AGEG5YR", "_SEX", "_BMI5", "_TOTINDA", "_RFHYPE6", "_RFCHOL3", "_SMOKER3",
           "_RFDRHV9", "GENHLTH", "MENTHLTH", "PHYSHLTH", "_STATE", "_INCOMG1", "_EDUCAG", "_MICHD", "CVDSTRK3",
           "CHCKDNY2", "DIFFWALK", "_LLCPWT"]

# Bảng giải mã: mã số trong file gốc -> chữ dễ đọc
DIABETES = {1: "yes", 2: "gestational_only", 3: "no", 4: "prediabetes"}
DIAB_TYPE = {1: "type1", 2: "type2"}
AGE = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64",
       10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
SMOKER = {1: "daily", 2: "some_days", 3: "former", 4: "never"}
INCOME = {1: "<15k", 2: "15-25k", 3: "25-35k", 4: "35-50k", 5: "50-100k", 6: "100-200k", 7: "200k+"}
EDUCATION = {1: "less_than_high_school", 2: "high_school", 3: "some_college", 4: "college_graduate"}
STATES = {1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California", 8: "Colorado", 9: "Connecticut",
          10: "Delaware", 11: "District of Columbia", 12: "Florida", 13: "Georgia", 15: "Hawaii", 16: "Idaho",
          17: "Illinois", 18: "Indiana", 19: "Iowa", 20: "Kansas", 21: "Kentucky", 22: "Louisiana", 23: "Maine",
          24: "Maryland", 25: "Massachusetts", 26: "Michigan", 27: "Minnesota", 28: "Mississippi", 29: "Missouri",
          30: "Montana", 31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey", 35: "New Mexico",
          36: "New York", 37: "North Carolina", 38: "North Dakota", 39: "Ohio", 40: "Oklahoma", 41: "Oregon",
          42: "Pennsylvania", 44: "Rhode Island", 45: "South Carolina", 46: "South Dakota", 47: "Tennessee",
          48: "Texas", 49: "Utah", 50: "Vermont", 51: "Virginia", 53: "Washington", 54: "West Virginia",
          55: "Wisconsin", 56: "Wyoming", 66: "Guam", 72: "Puerto Rico", 78: "Virgin Islands"}


def xpt_path(year: int):
    """Tải và giải nén file gốc nếu chưa có. File .XPT là định dạng SAS mà CDC dùng."""
    BRFSS.mkdir(parents=True, exist_ok=True)
    xpt = BRFSS / f"LLCP{year}.XPT"
    if not xpt.exists():
        zip_path = BRFSS / f"LLCP{year}XPT.zip"
        if not zip_path.exists():
            urllib.request.urlretrieve(URL.format(year=year), zip_path)
        with zipfile.ZipFile(zip_path) as z:
            member = next(n for n in z.namelist() if n.strip().upper().endswith(".XPT"))
            with z.open(member) as src, open(xpt, "wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    return xpt


def read_raw(year: int) -> pd.DataFrame:
    """Đọc file gốc theo từng khối 50.000 dòng, chỉ giữ các cột cần dùng (tiết kiệm bộ nhớ)."""
    parts = []
    with pd.read_sas(xpt_path(year), format="xport", encoding="latin1", chunksize=50_000) as reader:
        for chunk in reader:
            parts.append(chunk[[c for c in COLUMNS if c in chunk.columns]])
    return pd.concat(parts, ignore_index=True)


def days(series: pd.Series) -> pd.Series:
    """Số ngày sức khỏe kém trong 30 ngày: 88 nghĩa là 0 ngày; 77/99 là không biết/từ chối -> bỏ trống."""
    s = series.where(series.between(1, 30) | (series == 88))
    return s.replace(88, 0)


def clean(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Giữ người trả lời hợp lệ và đổi mã số sang chữ. Cột không có trong năm đó để trống."""
    ok = raw.DIABETE4.isin(DIABETES) & raw._AGEG5YR.between(1, 13) & raw._SEX.isin([1, 2]) & raw._BMI5.notna()
    r = raw[ok].reset_index(drop=True)
    has = lambda c: c in r.columns                            # noqa: E731  (năm 2024 thiếu vài cột)
    yes = lambda c, code=1: np.where(r[c].isin([1, 2]), (r[c] == code).astype(float), np.nan)  # noqa: E731
    df = pd.DataFrame({
        "year": year,
        "diabetes_status": r.DIABETE4.astype(int).map(DIABETES),
        "diabetes_type": r.DIABTYPE.map(DIAB_TYPE) if has("DIABTYPE") else None,
        "age_group": r._AGEG5YR.astype(int).map(AGE),
        "age_code": r._AGEG5YR.astype(int),
        "sex": r._SEX.astype(int).map({1: "male", 2: "female"}),
        "bmi": (r._BMI5 / 100).round(2),
        "physical_activity": yes("_TOTINDA", 1),
        "high_blood_pressure": yes("_RFHYPE6", 2) if has("_RFHYPE6") else np.nan,
        "high_cholesterol": yes("_RFCHOL3", 2) if has("_RFCHOL3") else np.nan,
        "smoker_status": r._SMOKER3.map(SMOKER),
        "heavy_alcohol": yes("_RFDRHV9", 2),
        "general_health": r.GENHLTH.where(r.GENHLTH.between(1, 5)),
        "mental_health_days": days(r.MENTHLTH),
        "physical_health_days": days(r.PHYSHLTH),
        "heart_disease": yes("_MICHD", 1),
        "stroke": yes("CVDSTRK3", 1),
        "kidney_disease": yes("CHCKDNY2", 1),
        "difficulty_walking": yes("DIFFWALK", 1),
        "income_group": r._INCOMG1.map(INCOME),
        "education": r._EDUCAG.map(EDUCATION),
        "state": r._STATE.map(STATES),
        "survey_weight": r._LLCPWT.round(3),    # trọng số khảo sát: dùng khi muốn ước lượng tỉ lệ cho toàn dân số
    })
    return df


def main(force: bool = False) -> None:
    """Tạo CSV; nếu CSV đã có thì bỏ qua (thêm force=True hoặc --force để làm lại từ dữ liệu gốc)."""
    import sys
    if (PROCESSED / "brfss2025.csv").exists() and not (force or "--force" in sys.argv):
        print("Đã có", (PROCESSED / "brfss2025.csv").name, "- bỏ qua")
        return
    for year in (2025, 2024):
        raw = read_raw(year)
        df = clean(raw, year)
        df.to_csv(PROCESSED / f"brfss{year}.csv", index=False)
        weighted = (df.diabetes_status == "yes").mul(df.survey_weight).sum() / df.survey_weight.sum()
        summary = {"source": f"CDC BRFSS {year}", "url": URL.format(year=year), "license": "public domain (US government)",
                    "raw_rows": len(raw), "valid_rows": len(df), "columns": list(df.columns),
                    "diabetes_status_counts": df.diabetes_status.value_counts().to_dict(),
                    "diabetes_prevalence_weighted": round(float(weighted), 4)}
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
