"""CDC NHANES 08/2021–08/2023: khảo sát có KHÁM và XÉT NGHIỆM MÁU thật (chu kỳ mới nhất đã công bố).

Khác BRFSS (người dân tự khai), NHANES đo trực tiếp: HbA1c, đường huyết lúc đói, insulin, huyết áp,
cholesterol, BMI, vòng eo. Nhờ vậy ta xác định được cả người MẮC TIỂU ĐƯỜNG MÀ CHƯA ĐƯỢC CHẨN ĐOÁN.

Quy tắc phân loại (theo ngưỡng ADA):
    tiểu đường        = đã được bác sĩ chẩn đoán, HOẶC HbA1c ≥ 6,5%, HOẶC đường huyết đói ≥ 126 mg/dL
    chưa chẩn đoán    = thuộc nhóm trên nhưng chưa từng được bác sĩ nói là bị tiểu đường
    tiền tiểu đường   = HbA1c 5,7–6,4% hoặc đường huyết đói 100–125 mg/dL (và không phải tiểu đường)

Kết quả: data/processed/nhanes_2021_2023.csv (người lớn ≥ 18 tuổi có HbA1c).
Chạy:  python -m data_sources.nhanes
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from common.paths import NHANES, PROCESSED

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt"
TABLES = ["DEMO_L", "GHB_L", "GLU_L", "INS_L", "DIQ_L", "BMX_L", "BPXO_L", "TCHOL_L", "HDL_L", "TRIGLY_L",
          "SMQ_L", "PAQ_L", "ALQ_L", "MCQ_L", "BPQ_L"]


def table(name: str) -> pd.DataFrame:
    """Đọc một bảng NHANES (tải về nếu chưa có). Mọi bảng nối với nhau qua mã người tham gia SEQN."""
    path = NHANES / f"{name}.xpt"
    if not path.exists():
        NHANES.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(name=name), path)
    return pd.read_sas(path, format="xport", encoding="latin1").set_index("SEQN")


def flag(series: pd.Series) -> pd.Series:
    """Câu hỏi có/không của NHANES: 1 = có, 2 = không, còn lại (7, 9: từ chối/không biết) = bỏ trống."""
    return series.map({1: 1.0, 2: 0.0})


def build() -> pd.DataFrame:
    t = {name: table(name) for name in TABLES}
    df = t["DEMO_L"][["RIAGENDR", "RIDAGEYR", "RIDRETH3", "INDFMPIR", "WTMEC2YR"]].join(
        [t["GHB_L"][["LBXGH"]], t["GLU_L"][["LBXGLU"]], t["INS_L"][["LBXIN"]],
         t["BMX_L"][["BMXBMI", "BMXWAIST"]], t["TCHOL_L"][["LBXTC"]], t["HDL_L"][["LBDHDD"]],
         t["TRIGLY_L"][["LBXTLG", "LBDLDL"]], t["DIQ_L"][["DIQ010", "DIQ160", "DIQ050", "DIQ070"]],
         t["BPQ_L"][["BPQ020", "BPQ080"]], t["SMQ_L"][["SMQ020", "SMQ040"]], t["PAQ_L"][["PAD790Q", "PAD810Q"]],
         t["MCQ_L"][["MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]]], how="left")
    bp = t["BPXO_L"]
    df["sbp"] = bp[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)     # huyết áp tâm thu: trung bình 3 lần đo
    df["dbp"] = bp[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    df = df[(df.RIDAGEYR >= 18) & df.LBXGH.notna()].copy()

    diagnosed = df.DIQ010 == 1
    lab_diabetes = (df.LBXGH >= 6.5) | (df.LBXGLU >= 126)
    lab_pre = df.LBXGH.between(5.7, 6.4) | df.LBXGLU.between(100, 125)
    status = np.select([diagnosed | lab_diabetes, lab_pre], ["diabetes", "prediabetes"], "normal")

    out = pd.DataFrame({
        "seqn": df.index.astype(int),
        "sex": df.RIAGENDR.map({1: "male", 2: "female"}),
        "age": df.RIDAGEYR.astype(int),
        "race": df.RIDRETH3.map({1: "Mexican American", 2: "Other Hispanic", 3: "White", 4: "Black", 6: "Asian", 7: "Other"}),
        "income_poverty_ratio": df.INDFMPIR.round(2),
        "hba1c": df.LBXGH, "fasting_glucose": df.LBXGLU, "insulin": df.LBXIN.round(2),
        "bmi": df.BMXBMI, "waist_cm": df.BMXWAIST, "sbp": df.sbp.round(1), "dbp": df.dbp.round(1),
        "total_cholesterol": df.LBXTC, "hdl": df.LBDHDD, "ldl": df.LBDLDL, "triglycerides": df.LBXTLG,
        "diabetes_status": status,
        "diagnosed_diabetes": diagnosed.astype(int),
        "undiagnosed_diabetes": (lab_diabetes & ~diagnosed).astype(int),
        "told_prediabetes": flag(df.DIQ160),
        "takes_insulin": flag(df.DIQ050), "takes_diabetes_pills": flag(df.DIQ070),
        "told_high_bp": flag(df.BPQ020), "told_high_cholesterol": flag(df.BPQ080),
        "ever_smoked": flag(df.SMQ020), "current_smoker": df.SMQ040.isin([1, 2]).astype(int),
        "physically_active": ((df.PAD790Q > 0) | (df.PAD810Q > 0)).astype(int),
        "heart_failure": flag(df.MCQ160B), "coronary_disease": flag(df.MCQ160C),
        "heart_attack": flag(df.MCQ160E), "stroke": flag(df.MCQ160F),
        "exam_weight": df.WTMEC2YR.round(2),
    })
    return out.reset_index(drop=True)


def main(force: bool = False) -> None:
    """Tạo CSV; nếu CSV đã có thì bỏ qua (thêm force=True hoặc --force để làm lại từ dữ liệu gốc)."""
    import sys
    if (PROCESSED / "nhanes_2021_2023.csv").exists() and not (force or "--force" in sys.argv):
        print("Đã có", (PROCESSED / "nhanes_2021_2023.csv").name, "- bỏ qua")
        return
    df = build()
    df.to_csv(PROCESSED / "nhanes_2021_2023.csv", index=False)
    summary = {"source": "CDC NHANES August 2021–August 2023", "url": URL.format(name="<TABLE>"),
                "license": "public domain (US government)", "rows": len(df),
                "diabetes_status_counts": df.diabetes_status.value_counts().to_dict(),
                "undiagnosed_diabetes": int(df.undiagnosed_diabetes.sum()),
                "with_fasting_glucose": int(df.fasting_glucose.notna().sum())}
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
