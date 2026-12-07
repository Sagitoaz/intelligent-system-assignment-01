"""Đọc khảo sát CDC BRFSS 2025 / 2024 (data/processed/brfss*.csv) và đổi sang ma trận đặc trưng của agent Deep Learning.

Nói đơn giản: file CSV đã làm sạch ghi chữ ("former", "50-100k", "college_graduate"); mô hình cần số. File này
đổi mỗi cột sang đúng con số mà biểu mẫu web (mas/data.py -> to_vector) tạo ra, nên lúc huấn luyện và lúc dùng thật
mô hình nhìn thấy cùng một kiểu dữ liệu.

Ánh xạ cột CSV -> đặc trưng (thứ tự theo mas/data.py FEATURES):
    high_blood_pressure -> HighBP          high_cholesterol -> HighChol        bmi -> BMI
    smoker_status (daily/some_days/former = 1, never = 0) -> Smoker  (đã hút >= 100 điếu trong đời, đúng câu hỏi của biểu mẫu)
    stroke -> Stroke   heart_disease -> HeartDiseaseorAttack   kidney_disease -> KidneyDisease
    physical_activity -> PhysActivity      heavy_alcohol -> HvyAlcoholConsump
    general_health -> GenHlth (1 rất tốt .. 5 kém)   mental/physical_health_days -> MentHlth / PhysHlth (0..30)
    difficulty_walking -> DiffWalk   sex (male = 1) -> Sex   age_code (1..13) -> Age
    education (4 bậc) -> Education 1..4   income_group (7 nhóm) -> Income 1..7
Nhãn 3 lớp: 0 = không tiểu đường (gồm "chỉ bị khi mang thai"), 1 = tiền tiểu đường, 2 = tiểu đường.
Dòng thiếu bất kỳ đặc trưng nào bị bỏ (phân tích trên ca đầy đủ, complete-case).
BRFSS 2024 không hỏi huyết áp cao và cholesterol cao (hai câu này chỉ hỏi năm lẻ), nên khi kiểm định theo thời gian
phải dùng biến thể mô hình bỏ hai cột đó (TEMPORAL_FEATURES).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from project01.mas.data import FEATURES  # noqa: E402

PROCESSED = os.path.join(ROOT, "data", "processed")
LABEL = {"no": 0, "gestational_only": 0, "prediabetes": 1, "yes": 2}
EDUCATION = {"less_than_high_school": 1, "high_school": 2, "some_college": 3, "college_graduate": 4}
INCOME = {"<15k": 1, "15-25k": 2, "25-35k": 3, "35-50k": 4, "50-100k": 5, "100-200k": 6, "200k+": 7}
SMOKER = {"never": 0, "former": 1, "some_days": 1, "daily": 1}
TEMPORAL_FEATURES = [f for f in FEATURES if f not in ("HighBP", "HighChol")]


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng CSV đã làm sạch -> bảng số với các cột FEATURES (giá trị thiếu để NaN) và cột nhãn y."""
    return pd.DataFrame({
        "HighBP": df.high_blood_pressure, "HighChol": df.high_cholesterol, "BMI": df.bmi,
        "Smoker": df.smoker_status.map(SMOKER), "Stroke": df.stroke, "HeartDiseaseorAttack": df.heart_disease,
        "KidneyDisease": df.kidney_disease, "PhysActivity": df.physical_activity, "HvyAlcoholConsump": df.heavy_alcohol,
        "GenHlth": df.general_health, "MentHlth": df.mental_health_days, "PhysHlth": df.physical_health_days,
        "DiffWalk": df.difficulty_walking, "Sex": (df.sex == "male").astype(float), "Age": df.age_code,
        "Education": df.education.map(EDUCATION), "Income": df.income_group.map(INCOME),
        "y": df.diabetes_status.map(LABEL),
    })


def load(year: int, features: list[str] = FEATURES) -> tuple[np.ndarray, np.ndarray, dict]:
    """Đọc brfss<year>.csv, giữ các dòng đủ `features`. Trả (X float32, y int, thông tin số dòng)."""
    raw = pd.read_csv(os.path.join(PROCESSED, f"brfss{year}.csv"), low_memory=False)
    table = to_features(raw)
    full = table.dropna(subset=features + ["y"])
    info = dict(year=year, csv=f"data/processed/brfss{year}.csv", raw_rows=int(len(raw)), complete_rows=int(len(full)))
    return full[features].to_numpy("float32"), full["y"].to_numpy("int64"), info
