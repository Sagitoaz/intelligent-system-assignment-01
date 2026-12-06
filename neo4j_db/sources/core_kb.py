"""Nguồn 0: lõi tri thức về bệnh tiểu đường do nhóm biên soạn (41 khái niệm) và 720 đoạn tài liệu có nguồn.

Lõi này là "bộ xương" của đồ thị: các bệnh, triệu chứng, yếu tố nguy cơ, xét nghiệm, chỉ số đo, biến chứng
và lời khuyên. Các nguồn khác (Hetionet, PubMed, bệnh nhân) đều nối vào các nút của lõi này.

Đầu vào:
    project01/artifacts/kg.json                        41 khái niệm, 54 quan hệ (đã có từ Project 01)
    data/chapter04/diabetes_corpus.jsonl               492 đoạn từ 28 trang NIDDK, CDC, MedlinePlus
    project01/artifacts/diabetes_pdf_passages.jsonl    228 đoạn từ 3 tệp PDF của NIDDK
Đầu ra:  data/tieuluan/ch5_graph/core_nodes.jsonl, core_edges.jsonl

Chạy:  python -m neo4j_db.sources.core_kb
"""

from __future__ import annotations

import json

from neo4j_db.graph import GraphBundle
from neo4j_db.paths import ROOT

KG_FILE = ROOT / "project01" / "artifacts" / "kg.json"
CORPORA = [ROOT / "data" / "chapter04" / "diabetes_corpus.jsonl",
           ROOT / "project01" / "artifacts" / "diabetes_pdf_passages.jsonl"]

# Loại khái niệm trong kg.json  ->  nhãn (label) trong Neo4j
LABEL = {"condition": "Disease", "symptom": "Symptom", "complication": "Complication",
         "risk_factor": "RiskFactor", "test": "Test", "lifestyle": "Recommendation", "treatment": "Recommendation"}
PREFIX = {"Disease": "disease", "Symptom": "symptom", "Complication": "complication", "RiskFactor": "risk",
          "Test": "test", "Recommendation": "rec"}

# Ngưỡng chẩn đoán theo Hiệp hội Đái tháo đường Hoa Kỳ (ADA, Standards of Care 2024), gắn lên cạnh DIAGNOSED_BY.
THRESHOLDS = {
    ("diabetes", "a1c"): "A1C ≥ 6,5%", ("prediabetes", "a1c"): "A1C 5,7–6,4%",
    ("diabetes", "fpg"): "FPG ≥ 126 mg/dL", ("prediabetes", "fpg"): "FPG 100–125 mg/dL",
    ("diabetes", "ogtt"): "Glucose 2 giờ ≥ 200 mg/dL", ("gestational", "ogtt"): "theo ngưỡng thai kỳ",
    ("diabetes", "rpg"): "Glucose ngẫu nhiên ≥ 200 mg/dL kèm triệu chứng",
}

# Chỉ số đo (Measurement): thứ đo được bằng con số trên một người.
MEASUREMENTS = {
    "bmi": ("BMI", "Chỉ số khối cơ thể", "kg/m²"),
    "hba1c": ("HbA1c", "Đường huyết trung bình 3 tháng (A1C)", "%"),
    "glucose_fasting": ("Fasting glucose", "Đường huyết lúc đói", "mg/dL"),
    "glucose_2h": ("2-hour glucose", "Đường huyết 2 giờ sau uống glucose", "mg/dL"),
    "glucose_random": ("Random glucose", "Đường huyết ngẫu nhiên", "mg/dL"),
    "blood_pressure": ("Blood pressure", "Huyết áp", "mmHg"),
    "cholesterol": ("Cholesterol", "Mỡ máu (cholesterol)", "mg/dL"),
    "general_health": ("General health", "Tự đánh giá sức khỏe (1 tốt nhất – 5 kém nhất)", "điểm"),
    "mental_health_days": ("Poor mental health days", "Số ngày tinh thần kém / 30 ngày", "ngày"),
    "physical_health_days": ("Poor physical health days", "Số ngày thể chất kém / 30 ngày", "ngày"),
    "insulin": ("Fasting insulin", "Insulin máu lúc đói", "µU/mL"),
    "waist": ("Waist circumference", "Vòng eo", "cm"),
    "ldl": ("LDL cholesterol", "Cholesterol xấu (LDL)", "mg/dL"),
    "hdl": ("HDL cholesterol", "Cholesterol tốt (HDL)", "mg/dL"),
    "triglycerides": ("Triglycerides", "Mỡ trung tính (triglyceride)", "mg/dL"),
}
TEST_MEASURES = {"a1c": "hba1c", "fpg": "glucose_fasting", "ogtt": "glucose_2h", "rpg": "glucose_random"}
RISK_DEFINED_BY = {"overweight": ("bmi", "BMI ≥ 25"), "high_bp": ("blood_pressure", "≥ 130/80 mmHg"),
                   "high_chol": ("cholesterol", "LDL/cholesterol cao theo bác sĩ")}


def concept_id(kg_node: dict) -> str:
    """Đổi mã ngắn trong kg.json (ví dụ 'type2') thành mã toàn cục (ví dụ 'disease:type2')."""
    return f"{PREFIX[LABEL[kg_node['type']]]}:{kg_node['id']}"


def add_concepts(g: GraphBundle, kg: dict) -> dict[str, str]:
    """Tạo 41 nút khái niệm. Trả về bảng tra mã ngắn -> mã toàn cục."""
    ids = {}
    for n in kg["nodes"]:
        label = LABEL[n["type"]]
        extra = {"kind": n["type"]} if label == "Recommendation" else {}
        ids[n["id"]] = g.node(concept_id(n), label, "Concept", name=n["label"], name_vi=n["vi"],
                              description=n.get("desc"), aliases=n.get("aliases", []) + n.get("aliases_en", []), **extra)
    return ids


def add_relations(g: GraphBundle, kg: dict, ids: dict[str, str], types: dict[str, str]) -> None:
    """Dịch 54 quan hệ của kg.json sang tên quan hệ Neo4j, đặt chiều mũi tên cho dễ đọc."""
    for e in kg["edges"]:
        s, t, rel = e["source"], e["target"], e["rel"]
        a, b = ids[s], ids[t]
        if rel == "is_a":
            g.edge(a, "IS_A", b)                                     # típ 2  -IS_A->  tiểu đường
        elif rel == "symptom_of":
            g.edge(b, "HAS_SYMPTOM", a)                              # bệnh   -HAS_SYMPTOM-> khát nước
        elif rel == "complication_of" or (rel == "causes" and types[t] == "complication" and types[s] == "condition"):
            g.edge(b if rel == "complication_of" else a, "HAS_COMPLICATION", a if rel == "complication_of" else b)
        elif rel == "raises_risk":
            if types[s] == "complication":                           # kg.json ghi ngược: tim mạch -> huyết áp cao
                g.edge(b, "INCREASES_RISK_OF", a)
            else:
                g.edge(a, "INCREASES_RISK_OF", b)                    # thừa cân -INCREASES_RISK_OF-> típ 2
        elif rel == "causes":
            g.edge(a, "CAUSES", b)                                   # kháng insulin -CAUSES-> típ 2
        elif rel == "diagnosed_by":
            g.edge(a, "DIAGNOSED_BY", b, criterion=THRESHOLDS.get((s, t)))
        elif rel == "prevented_by":
            g.edge(a, "PREVENTED_BY", b)
        elif rel == "treated_by":
            g.edge(a, "MANAGED_BY", b)
        elif rel == "monitors":
            g.edge(a, "MONITORED_BY", b) if types[s] == "condition" else g.edge(a, "TRACKS", b)
        elif rel == "helps":
            g.edge(a, "REDUCES", b)                                  # vận động -REDUCES-> huyết áp cao


def add_measurements(g: GraphBundle, ids: dict[str, str]) -> None:
    """Thêm 10 chỉ số đo và nối: xét nghiệm -MEASURES-> chỉ số; yếu tố nguy cơ -DEFINED_BY-> chỉ số.

    Thêm luôn biến chứng "Đột quỵ" và yếu tố "Uống nhiều rượu bia" vì dữ liệu bệnh nhân (BRFSS) có hai cột này.
    """
    g.node("complication:stroke", "Complication", "Concept", name="Stroke", name_vi="Đột quỵ",
           description="Mạch máu não bị tắc hoặc vỡ; người bệnh tiểu đường có nguy cơ cao hơn.")
    g.edge("disease:diabetes", "HAS_COMPLICATION", "complication:stroke")
    g.edge("risk:high_bp", "INCREASES_RISK_OF", "complication:stroke")
    g.node("risk:heavy_alcohol", "RiskFactor", "Concept", name="Heavy alcohol use", name_vi="Uống nhiều rượu bia")
    g.edge("risk:heavy_alcohol", "INCREASES_RISK_OF", "disease:type2")
    for key, (name, vi, unit) in MEASUREMENTS.items():
        g.node(f"measure:{key}", "Measurement", "Concept", name=name, name_vi=vi, unit=unit)
    for test, measure in TEST_MEASURES.items():
        g.edge(ids[test], "MEASURES", f"measure:{measure}")
    for risk, (measure, rule) in RISK_DEFINED_BY.items():
        g.edge(ids[risk], "DEFINED_BY", f"measure:{measure}", rule=rule)


def add_passages(g: GraphBundle, kg: dict, ids: dict[str, str]) -> None:
    """Thêm nguồn (Source), đoạn tài liệu (Passage) và cạnh bằng chứng khái niệm -SUPPORTED_BY-> đoạn."""
    for path in CORPORA:
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            src = g.node(f"source:{row['source_url']}", "Source", url=row["source_url"], title=row.get("title"),
                         publisher=row.get("source_org"), kind=row.get("source_type", "web"))
            pid = g.node(f"passage:{row['id']}", "Passage", "Document", doc_id=row["id"], text=row["text"],
                         title=row.get("title"), section=row.get("section"), url=row["source_url"],
                         publisher=row.get("source_org"), corpus="niddk_cdc_web" if "pdf" not in row["id"] else "niddk_pdf")
            g.edge(src, "HAS_PASSAGE", pid)
    for n in kg["nodes"]:                                            # mỗi khái niệm có tối đa 3 đoạn bằng chứng (BM25)
        for doc_id in n.get("passages", []):
            if f"passage:{doc_id}" in g.nodes:
                g.edge(ids[n["id"]], "SUPPORTED_BY", f"passage:{doc_id}")


def build() -> GraphBundle:
    kg = json.loads(KG_FILE.read_text(encoding="utf-8"))
    g = GraphBundle("core")
    ids = add_concepts(g, kg)
    types = {n["id"]: n["type"] for n in kg["nodes"]}
    add_relations(g, kg, ids, types)
    add_measurements(g, ids)
    add_passages(g, kg, ids)
    return g


if __name__ == "__main__":
    bundle = build()
    bundle.save()
    print(bundle.summary())
