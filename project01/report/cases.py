"""Chạy ba ca hội chẩn tiêu biểu (thường, khẩn, dữ liệu lỗi) và lưu vết để đưa vào mục 3.6 của báo cáo.

Chạy:  python -m project01.report.cases      (ghi results/project01/cases.json)
"""

from __future__ import annotations

import json

from common.paths import RESULTS
from tieuluan.report.fmt import md_table, vn

JSON = RESULTS / "project01" / "cases.json"
CASES = {
    "thường": dict(name="Bác Minh", age_years=52, sex="male", height_cm=168, weight_kg=78, high_bp=True, high_chol=False, phys_activity=False, gen_health=3),
    "khẩn": dict(name="Anh Tuấn", age_years=47, sex="male", height_cm=170, weight_kg=82, high_bp=False, phys_activity=True, gen_health=2,
                 fasting_glucose=290, symptoms=["thirst", "urination", "fatigue"]),
    "dữ liệu lỗi": dict(name="Hồ sơ hỏng", age_years="năm mươi", height_cm=168, weight_kg=78),
}


def short(text: str, n: int = 150) -> str:
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def main() -> None:
    from project01.mas.orchestrator import AGENTS, Clinic
    clinic, out = Clinic(), {}
    names = {a["id"]: a["name"] for a in AGENTS} if isinstance(AGENTS, list) else {k: v["name"] for k, v in AGENTS.items()}
    for case, profile in CASES.items():
        try:
            r = clinic.consult(profile)
        except (ValueError, TypeError, KeyError) as error:
            out[case] = {"error": f"{type(error).__name__}: {error}"}
            continue
        prof, dl, _ = clinic.patient(profile)
        out[case] = {"events": [{"agent": names.get(e["agent"], e["agent"]), "type": e["type"], "text": short(e.get("text", ""))} for e in r["events"]],
                     "level": r["summary"].get("level"), "risk": dl["risk"], "risk_index": dl["risk_index"], "timings": r["summary"].get("timings_ms"),
                     "summary_keys": list(r["summary"]), "vector": __import__("project01.mas.data", fromlist=["to_vector"]).to_vector(prof),
                     "rules": [{k: (short(v, 110) if isinstance(v, str) else v) for k, v in x.items()} for x in __import__("project01.mas.rules", fromlist=["evaluate"]).evaluate(prof, dl["risk_index"], dl["risk"]["diabetes"])]}
    JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def case_values(v: dict, t: dict) -> None:
    """Giá trị và bảng cho mục 3.6 của báo cáo."""
    d = json.loads(JSON.read_text(encoding="utf-8"))
    kinds = {"speak": "phát biểu", "tool": "kết quả công cụ", "cite": "trích dẫn", "alert": "cảnh báo", "debate": "tranh luận", "verdict": "phán quyết", "final": "kết luận"}
    for key, case in (("normal", "thường"), ("urgent", "khẩn")):
        c = d[case]
        t[f"p.case.{key}"] = md_table(["Agent", "Loại sự kiện", "Nội dung"], [[e["agent"], f"`{e['type']}` ({kinds.get(e['type'], e['type'])})", e["text"]]
                                                                              for e in c["events"] if e["type"] != "handoff"])
        v |= {f"p.case.{key}.level": c["level"], f"p.case.{key}.pd": f"{100 * c['risk']['diabetes']:.1f}%".replace(".", ","), f"p.case.{key}.r": vn(c["risk_index"], 2),
              f"p.case.{key}.vector": "[" + "; ".join(f"{x:g}".replace(".", ",") for x in c["vector"]) + "]"}
    v["p.case.bad.error"] = d["dữ liệu lỗi"]["error"]
    names = {"predictor": "Bác sĩ dữ liệu", "knowledge": "Thủ thư tri thức", "guardian": "Hộ lý an toàn", "critic": "Bác sĩ phản biện", "coach": "Huấn luyện viên", "reporter": "Thư ký báo cáo", "total": "**Toàn luồng**"}
    t["p.case.timing"] = md_table(["Agent", "Ca thường", "Ca khẩn"], [[n, vn(d["thường"]["timings"][k], 1), vn(d["khẩn"]["timings"][k], 1)] for k, n in names.items()])


if __name__ == "__main__":
    main()
