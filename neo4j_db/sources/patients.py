"""Nguồn 4: bệnh nhân thật (đã ẩn danh) từ hai bộ dữ liệu MỚI NHẤT của CDC Hoa Kỳ.

    BRFSS 2025         khảo sát qua điện thoại, 319.444 người hợp lệ  -> lấy mẫu phân tầng ~91.600 người
    NHANES 2021–2023   khám và xét nghiệm máu thật, 6.002 người lớn   -> lấy toàn bộ

Mỗi người là một nút Patient, nối vào các khái niệm của lõi tri thức:
    (Patient)-[:DIAGNOSED_WITH]->(Disease)              đã được bác sĩ chẩn đoán (típ 1/típ 2 nếu biết)
    (Patient)-[:HAS_RISK_FACTOR]->(RiskFactor)          huyết áp cao, hút thuốc, thừa cân...
    (Patient)-[:HAS_MEASUREMENT {value}]->(Measurement) BMI, HbA1c, đường huyết đói, huyết áp...
    (Patient)-[:HAS_CONDITION]->(Complication)          bệnh tim, đột quỵ, bệnh thận
    (Patient)-[:RECEIVES]->(Recommendation)             đang dùng insulin / thuốc viên trị tiểu đường
    (Patient)-[:LIVES_IN]->(State)                      bang nơi sống (BRFSS)

Lưu ý: người NHANES có HbA1c ≥ 6,5% nhưng chưa được chẩn đoán thì KHÔNG có cạnh DIAGNOSED_WITH.
Việc phát hiện họ là một bài toán suy luận làm bằng Cypher (xem neo4j_db/cypher_exam/Q24).

Chạy (sau data_sources.brfss và data_sources.nhanes):  python -m neo4j_db.sources.patients
"""

from __future__ import annotations

import pandas as pd

from neo4j_db.graph import GraphBundle
from neo4j_db.paths import PROCESSED

SEED = 2026
BRFSS_SAMPLE = {"prediabetes": None, "gestational_only": None, "yes": 40_000, "no": 40_000}  # None = lấy hết nhóm


def value(x) -> float | None:
    """Đổi NaN thành None để GraphBundle bỏ qua giá trị thiếu."""
    return None if pd.isna(x) else float(x)


def stratified(df: pd.DataFrame, column: str, sizes: dict) -> pd.DataFrame:
    """Lấy mẫu theo từng nhóm; nhóm hiếm (tiền tiểu đường, thai kỳ) lấy hết để không bị lấn át."""
    parts = []
    for group, n in sizes.items():
        rows = df[df[column] == group]
        parts.append(rows if n is None or n >= len(rows) else rows.sample(n, random_state=SEED))
    return pd.concat(parts)


def link(g: GraphBundle, p: str, rel: str, targets: list[str], **props) -> None:
    for t in targets:
        g.edge(p, rel, t, **props)


def add_brfss(g: GraphBundle) -> None:
    df = stratified(pd.read_csv(PROCESSED / "brfss2025.csv"), "diabetes_status", BRFSS_SAMPLE)
    for i, r in enumerate(df.itertuples(index=False)):
        p = g.node(f"patient:brfss2025:{i}", "Patient", name=f"BN {i} (BRFSS 2025)", dataset="BRFSS 2025",
                   sex=r.sex, age_group=r.age_group, income_group=r.income_group if isinstance(r.income_group, str) else None,
                   education=r.education if isinstance(r.education, str) else None, smoker_status=r.smoker_status
                   if isinstance(r.smoker_status, str) else None)
        if r.diabetes_status == "yes":
            g.edge(p, "DIAGNOSED_WITH", {"type1": "disease:type1", "type2": "disease:type2"}.get(r.diabetes_type, "disease:diabetes"))
        elif r.diabetes_status == "prediabetes":
            g.edge(p, "DIAGNOSED_WITH", "disease:prediabetes")
        elif r.diabetes_status == "gestational_only":
            g.edge(p, "DIAGNOSED_WITH", "disease:gestational")
        link(g, p, "HAS_RISK_FACTOR", [risk for ok, risk in (
            (r.high_blood_pressure == 1, "risk:high_bp"), (r.high_cholesterol == 1, "risk:high_chol"),
            (r.smoker_status in ("daily", "some_days"), "risk:smoking"), (r.heavy_alcohol == 1, "risk:heavy_alcohol"),
            (r.physical_activity == 0, "risk:inactivity"), (r.bmi >= 25, "risk:overweight"), (r.age_code >= 4, "risk:age")) if ok])
        link(g, p, "HAS_CONDITION", [c for ok, c in ((r.heart_disease == 1, "complication:heart"),
                                                    (r.stroke == 1, "complication:stroke"),
                                                    (r.kidney_disease == 1, "complication:kidney")) if ok])
        for measure, x in (("bmi", r.bmi), ("general_health", r.general_health),
                           ("mental_health_days", r.mental_health_days), ("physical_health_days", r.physical_health_days)):
            if value(x) is not None:
                g.edge(p, "HAS_MEASUREMENT", f"measure:{measure}", value=value(x))
        if isinstance(r.state, str):
            g.edge(p, "LIVES_IN", g.node(f"state:{r.state}", "State", name=r.state))


def add_nhanes(g: GraphBundle) -> None:
    df = pd.read_csv(PROCESSED / "nhanes_2021_2023.csv")
    for r in df.itertuples(index=False):
        p = g.node(f"patient:nhanes:{r.seqn}", "Patient", name=f"BN {r.seqn} (NHANES)", dataset="NHANES 2021-2023",
                   sex=r.sex, age=int(r.age), race=r.race, lab_status=r.diabetes_status)
        if r.diagnosed_diabetes == 1:
            g.edge(p, "DIAGNOSED_WITH", "disease:diabetes")
        elif r.told_prediabetes == 1:
            g.edge(p, "DIAGNOSED_WITH", "disease:prediabetes")
        high_bp = r.told_high_bp == 1 or (value(r.sbp) or 0) >= 130 or (value(r.dbp) or 0) >= 80
        link(g, p, "HAS_RISK_FACTOR", [risk for ok, risk in (
            (high_bp, "risk:high_bp"), (r.told_high_cholesterol == 1 or (value(r.ldl) or 0) >= 160, "risk:high_chol"),
            (r.current_smoker == 1, "risk:smoking"), (r.physically_active == 0, "risk:inactivity"),
            ((value(r.bmi) or 0) >= 25, "risk:overweight"), (r.age >= 35, "risk:age")) if ok])
        link(g, p, "HAS_CONDITION", [c for ok, c in (
            (r.coronary_disease == 1 or r.heart_attack == 1 or r.heart_failure == 1, "complication:heart"),
            (r.stroke == 1, "complication:stroke")) if ok])
        link(g, p, "RECEIVES", [rec for ok, rec in ((r.takes_insulin == 1, "rec:insulin_tx"),
                                                   (r.takes_diabetes_pills == 1, "rec:medicines")) if ok])
        for measure, x in (("hba1c", r.hba1c), ("glucose_fasting", r.fasting_glucose), ("insulin", r.insulin),
                           ("bmi", r.bmi), ("waist", r.waist_cm), ("cholesterol", r.total_cholesterol),
                           ("ldl", r.ldl), ("hdl", r.hdl), ("triglycerides", r.triglycerides)):
            if value(x) is not None:
                g.edge(p, "HAS_MEASUREMENT", f"measure:{measure}", value=round(value(x), 2))
        if value(r.sbp) is not None:
            g.edge(p, "HAS_MEASUREMENT", "measure:blood_pressure", value=value(r.sbp), diastolic=value(r.dbp))


def build() -> GraphBundle:
    g = GraphBundle("patients")
    add_brfss(g)
    add_nhanes(g)
    return g


if __name__ == "__main__":
    bundle = build()
    bundle.save()
    print(bundle.summary())
