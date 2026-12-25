"""Tab Chương 2: hai mô hình học máy đã huấn luyện (nguy cơ tiểu đường, giá nhà) và câu hỏi "nếu đổi một yếu tố thì sao?"."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tieuluan.ch2_ml.api import DIABETES, HOUSE, House, Person, person_frame

BMI_GRID = list(range(18, 51, 2))
SIZE_GRID = list(range(600, 5001, 400))
# Đổi MỘT câu trả lời, giữ nguyên phần còn lại (chỉ áp dụng khi câu trả lời hiện tại khác giá trị mới)
CHANGES = [("Có tập thể dục", "physical_activity", 1), ("Không hút thuốc", "smoker_status", "never"),
           ("Không tăng huyết áp", "high_blood_pressure", 0), ("Không mỡ máu cao", "high_cholesterol", 0),
           ("Tự thấy sức khỏe tốt", "general_health", 2)]
PLACES = [("Houston, Texas", "Texas", "Houston", 77084), ("Miami, Florida", "Florida", "Miami", 33186),
          ("Chicago, Illinois", "Illinois", "Chicago", 60657), ("Phoenix, Arizona", "Arizona", "Phoenix", 85041),
          ("New York, New York", "New York", "New York", 10025), ("Los Angeles, California", "California", "Los Angeles", 90044),
          ("Seattle, Washington", "Washington", "Seattle", 98103)]


def proba(frame: pd.DataFrame) -> np.ndarray:
    return DIABETES["pipeline"].predict_proba(frame)[:, 1]


def risk_map(person: dict) -> list[list[float]]:
    """Xác suất ở mọi cặp (nhóm tuổi, BMI), các câu trả lời khác giữ nguyên. Mỗi hàng là một nhóm tuổi."""
    n = 13 * len(BMI_GRID)
    frame = pd.concat([person_frame(Person(**person))] * n, ignore_index=True)
    frame["age_code"], frame["bmi"] = np.repeat(np.arange(1, 14), len(BMI_GRID)), np.tile(np.array(BMI_GRID, dtype=float), 13)
    return proba(frame).reshape(13, -1).round(4).tolist()


def diabetes(body: dict) -> dict:
    person = Person(**body).model_dump()
    changes = [(label, {**person, key: value}) for label, key, value in CHANGES if person[key] not in (None, value)]
    if person["general_health"] in (None, 1, 2):
        changes = [c for c in changes if c[0] != "Tự thấy sức khỏe tốt"]
    if person["bmi"] >= 26:
        changes.insert(0, ("Giảm BMI 10%", {**person, "bmi": round(person["bmi"] * 0.9, 1)}))
    p = proba(pd.concat([person_frame(Person(**q)) for q in [person] + [c[1] for c in changes]], ignore_index=True)).tolist()
    grid = risk_map(person)
    return {"probability": p[0], "threshold": float(DIABETES["threshold"]), "high_risk": p[0] >= DIABETES["threshold"],
            "changes": [{"label": c[0], "probability": q} for c, q in zip(changes, p[1:])],
            "map": {"bmi": BMI_GRID, "rows": grid}, "model": DIABETES["name"], "trained_on": DIABETES["trained_on"]}


def house(body: dict) -> dict:
    _, state, city, zip_code = PLACES[int(body.get("place", 0))]
    base = House(**{**body, "state": state, "city": city, "zip_code": zip_code}).model_dump()
    rows = [base] + [{**base, "house_size": s} for s in SIZE_GRID] + [
        {**base, "state": s, "city": c, "zip_code": z} for _, s, c, z in PLACES]
    frame = pd.DataFrame(rows)
    frame["acre_lot"] = frame["acre_lot"].astype(float)
    price = np.exp(HOUSE["model"].predict(HOUSE["features"].transform(frame))).round(-2).tolist()
    k = 1 + len(SIZE_GRID)
    return {"price": price[0], "curve": {"x": SIZE_GRID, "y": price[1:k]},
            "places": [{"label": p[0], "price": v} for p, v in zip(PLACES, price[k:])]}


ROUTES = {"diabetes": diabetes, "house": house, "places": lambda _: {"places": [p[0] for p in PLACES]}}
