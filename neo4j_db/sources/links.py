"""Bước nối chéo: tạo các cạnh nối giữa các nguồn, sau khi từng nguồn đã được dựng riêng.

1. Lời khuyên "Dùng thuốc tiểu đường" / "Điều trị insulin"  -USES_DRUG->  thuốc cụ thể (Compound).
2. Đoạn tài liệu (Passage)  -MENTIONS->  khái niệm mà đoạn đó nhắc tới (tìm theo từ khóa tiếng Anh).
   Đây là cầu nối quan trọng nhất cho Graph-RAG: từ một khái niệm trong câu hỏi, đi theo MENTIONS
   ngược lại sẽ tới các đoạn tài liệu nói về khái niệm đó.

Chạy (sau khi đã chạy core_kb, primekg, pubmed, medquad, patients):  python -m neo4j_db.sources.links
"""

from __future__ import annotations

import re

from neo4j_db.graph import GraphBundle, read_bundle

# Các cách viết tiếng Anh thường gặp của từng khái niệm lõi (dùng để dò trong văn bản).
SYNONYMS = {
    "disease:type1": ["type 1 diabetes"], "disease:type2": ["type 2 diabetes"],
    "disease:prediabetes": ["prediabetes", "prediabetic"], "disease:gestational": ["gestational diabetes"],
    "disease:insulin_res": ["insulin resistance", "insulin resistant"],
    "symptom:thirst": ["thirst", "thirsty"], "symptom:urination": ["urinate often", "frequent urination", "urinating often"],
    "symptom:fatigue": ["fatigue", "very tired"], "symptom:blurred": ["blurry vision", "blurred vision"],
    "symptom:slow_heal": ["sores that heal slowly", "slow-healing", "heal slowly"],
    "symptom:weight_loss": ["weight loss", "lose weight without trying"],
    "complication:dka": ["ketoacidosis", "dka"], "complication:hypo": ["hypoglycemia", "low blood glucose", "low blood sugar"],
    "complication:hyper": ["hyperglycemia", "high blood glucose", "high blood sugar"],
    "complication:heart": ["heart disease", "heart attack", "cardiovascular"],
    "complication:kidney": ["kidney disease", "nephropathy", "kidney failure"],
    "complication:eye": ["retinopathy", "eye disease", "glaucoma", "cataract"],
    "complication:nerve": ["neuropathy", "nerve damage"], "complication:foot": ["foot problems", "foot ulcer", "amputation"],
    "complication:stroke": ["stroke"],
    "risk:overweight": ["overweight", "obesity", "obese"], "risk:inactivity": ["physically inactive", "inactivity", "sedentary"],
    "risk:age": ["age 45 or older", "age 35 or older", "older age"], "risk:family": ["family history"],
    "risk:high_bp": ["high blood pressure", "hypertension"], "risk:high_chol": ["high cholesterol", "cholesterol"],
    "risk:smoking": ["smoking", "smoke", "tobacco"], "risk:hx_gdm": ["history of gestational diabetes"],
    "risk:heavy_alcohol": ["alcohol"],
    "test:a1c": ["a1c test", "a1c"], "test:fpg": ["fasting plasma glucose", "fpg"],
    "test:ogtt": ["glucose tolerance test", "ogtt"], "test:rpg": ["random plasma glucose"],
    "rec:weight_mgmt": ["healthy weight", "lose weight"], "rec:activity": ["physical activity", "exercise"],
    "rec:healthy_eating": ["healthy eating", "meal plan", "healthy diet"], "rec:quit_smoking": ["quit smoking", "stop smoking"],
    "rec:glucose_monitor": ["blood glucose meter", "check your blood glucose", "glucose monitoring", "cgm"],
    "rec:time_in_range": ["time in range"], "rec:medicines": ["diabetes medicines", "metformin"],
    "rec:insulin_tx": ["insulin therapy", "insulin shots", "take insulin"],
    "measure:bmi": ["body mass index", "bmi"], "measure:hba1c": ["hemoglobin a1c", "hba1c"],
    "measure:blood_pressure": ["blood pressure"],
}


def pattern(phrases: list[str]) -> re.Pattern:
    """Ghép các cụm từ thành một biểu thức tìm kiếm, chỉ khớp nguyên từ (ví dụ "a1c" không khớp bên trong một từ dài hơn)."""
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")\b", re.IGNORECASE)


def build() -> GraphBundle:
    g = GraphBundle("links")
    pk_nodes, pk_edges = read_bundle("primekg")
    compounds = {n["props"]["name"].lower(): n["id"] for n in pk_nodes if "Compound" in n["labels"]}

    # 1) Lời khuyên dùng thuốc -> thuốc cụ thể: mọi thuốc PrimeKG ghi là điều trị (TREATS) tiểu đường.
    #    Thuốc tên bắt đầu bằng "Insulin" thuộc lời khuyên "Điều trị insulin", còn lại thuộc "Dùng thuốc tiểu đường".
    names = {n["id"]: n["props"]["name"] for n in pk_nodes}
    for e in pk_edges:
        if e["type"] == "TREATS" and e["dst"] in ("disease:type1", "disease:type2", "disease:gestational"):
            rec = "rec:insulin_tx" if names[e["src"]].lower().startswith("insulin") else "rec:medicines"
            g.edge(rec, "USES_DRUG", e["src"])

    # 2) Đoạn tài liệu -> khái niệm được nhắc tới (cả khái niệm lõi và tên thuốc)
    matchers = {cid: pattern(words) for cid, words in SYNONYMS.items()}
    matchers.update({cid: pattern([name]) for name, cid in compounds.items() if len(name) > 4})
    passages = [n for name in ("core", "medquad") for n in read_bundle(name)[0] if "Passage" in n["labels"]]
    for p in passages:
        text = p["props"]["text"]
        for cid, rx in matchers.items():
            hits = len(rx.findall(text))
            if hits:
                g.edge(p["id"], "MENTIONS", cid, count=hits)
    return g


if __name__ == "__main__":
    bundle = build()
    bundle.save()
    print(bundle.summary())
