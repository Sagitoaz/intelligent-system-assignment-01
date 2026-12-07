"""API dự báo nhỏ (FastAPI) phục vụ hai mô hình của Chương 2: nguy cơ tiểu đường và giá nhà.

Nói đơn giản: chương trình này mở một "cửa sổ" HTTP; ứng dụng web hay điện thoại gửi một gói JSON mô tả
một người (hoặc một căn nhà), API trả lại xác suất mắc tiểu đường (hoặc giá dự báo) kèm phiên bản mô hình.

Các điểm cuối:  GET /health · POST /predict/diabetes · POST /predict/house
Chạy:  uvicorn tieuluan.ch2_ml.api:app --port 8765
"""

from __future__ import annotations

from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from threadpoolctl import threadpool_limits

from tieuluan.ch2_ml.data import CATEGORICAL_DIAB, MODEL_DIR, ODD_YEAR_ONLY, as_str

# Mỗi yêu cầu chỉ dự báo một dòng: chia việc cho nhiều luồng OpenMP không nhanh hơn mà còn chậm hẳn khi CPU bận
# (các luồng chờ nhau). Máy chủ thật mở rộng bằng nhiều tiến trình (uvicorn --workers), mỗi tiến trình một luồng.
threadpool_limits(1)
DIABETES = joblib.load(MODEL_DIR / "diabetes_model.joblib")     # nạp một lần khi khởi động, không nạp lại mỗi yêu cầu
HOUSE = joblib.load(MODEL_DIR / "house_hgb.joblib")
BINARY = [c for c in CATEGORICAL_DIAB + ODD_YEAR_ONLY if c not in ("sex", "smoker_status", "income_group", "education")]

app = FastAPI(title="Chương 2 – API dự báo", version="1.0")


class Person(BaseModel):
    """Một người trả lời khảo sát kiểu BRFSS. Trường để trống (null) được mô hình tự điền như lúc huấn luyện."""
    age_code: int = Field(ge=1, le=13, description="Nhóm tuổi BRFSS: 1 = 18–24, ..., 13 = 80+")
    sex: Literal["female", "male"]
    bmi: float = Field(ge=12, le=80)
    general_health: int | None = Field(None, ge=1, le=5, description="1 = rất tốt ... 5 = kém")
    mental_health_days: float | None = Field(None, ge=0, le=30)
    physical_health_days: float | None = Field(None, ge=0, le=30)
    smoker_status: Literal["never", "former", "some_days", "daily"] | None = None
    income_group: Literal["<15k", "15-25k", "25-35k", "35-50k", "50-100k", "100-200k", "200k+"] | None = None
    education: Literal["less_than_high_school", "high_school", "some_college", "college_graduate"] | None = None
    physical_activity: Literal[0, 1] | None = None
    heavy_alcohol: Literal[0, 1] | None = None
    heart_disease: Literal[0, 1] | None = None
    stroke: Literal[0, 1] | None = None
    kidney_disease: Literal[0, 1] | None = None
    difficulty_walking: Literal[0, 1] | None = None
    high_blood_pressure: Literal[0, 1] | None = None
    high_cholesterol: Literal[0, 1] | None = None


class House(BaseModel):
    """Một căn nhà rao bán / đã bán ở Hoa Kỳ."""
    bed: int = Field(ge=1, le=12)
    bath: float = Field(ge=1, le=12)
    house_size: float = Field(ge=300, le=15000, description="Diện tích sàn, foot vuông")
    acre_lot: float | None = Field(None, ge=0, le=100)
    state: str
    zip_code: int = Field(ge=0, le=99999)
    city: str
    status: Literal["for_sale", "sold"] = "for_sale"


def person_frame(person: Person) -> pd.DataFrame:
    """Đổi JSON thành đúng một dòng bảng với cùng kiểu dữ liệu như lúc huấn luyện (0/1 → 0.0/1.0)."""
    row = person.model_dump()
    for c in BINARY:
        row[c] = np.nan if row[c] is None else float(row[c])
    return as_str(pd.DataFrame([row]).astype({c: float for c in BINARY}), common=False)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "diabetes_model": DIABETES["version"], "house_model": HOUSE["version"]}


@app.post("/predict/diabetes")
def predict_diabetes(person: Person) -> dict:
    p = float(DIABETES["pipeline"].predict_proba(person_frame(person))[0, 1])
    return {"probability": round(p, 4), "high_risk": p >= DIABETES["threshold"],
            "threshold": round(DIABETES["threshold"], 4), "model_version": DIABETES["version"],
            "note": "Ước lượng sàng lọc từ khảo sát, không thay thế xét nghiệm A1C/đường huyết."}


@app.post("/predict/house")
def predict_house(house: House) -> dict:
    frame = pd.DataFrame([house.model_dump()])
    frame["acre_lot"] = frame["acre_lot"].astype(float)
    price = float(np.exp(HOUSE["model"].predict(HOUSE["features"].transform(frame))[0]))
    return {"price_usd": round(price, -2), "model_version": HOUSE["version"]}
