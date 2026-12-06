"""Chạy mọi truy vấn mẫu trong neo4j_db/cypher_exam/*.cypher và lưu kết quả để đưa vào báo cáo.

Mỗi truy vấn trong file .cypher được đánh dấu bằng dòng "// @title: ..." (và tùy chọn "// @explain: ...").
Kết quả từng file được ghi ra neo4j_db/cypher_exam/results/<tên file>.json.

Chạy:  python -m neo4j_db.exam_queries
"""

from __future__ import annotations

import json
import time

from neo4j_db.connect import open_driver, run
from neo4j_db.paths import EXAM

QUESTION = "Which test is used to diagnose gestational diabetes?"


def parse(path) -> list[dict]:
    """Tách file .cypher thành danh sách {title, explain, cypher}."""
    blocks, current = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("// @title:"):
            current = {"title": line.split(":", 1)[1].strip(), "explain": "", "cypher": []}
            blocks.append(current)
        elif line.startswith("// @explain:") and current:
            current["explain"] = line.split(":", 1)[1].strip()
        elif line.startswith("//   ") and current and current["explain"] and not current["cypher"]:
            current["explain"] += " " + line[2:].strip()     # phần giải thích viết tiếp ở dòng sau
        elif current and line.strip() and not line.startswith("//"):
            current["cypher"].append(line)
    for b in blocks:
        b["cypher"] = "\n".join(b["cypher"]).rstrip().rstrip(";")
    return blocks


def plain(value):
    """Đổi giá trị Neo4j (nút, quan hệ...) thành dạng in được."""
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if hasattr(value, "items") and hasattr(value, "labels"):  # nút Neo4j
        return {"labels": sorted(value.labels), **{k: v for k, v in value.items() if k != "embedding"}}
    if isinstance(value, float):
        return round(value, 4)
    return value


def main() -> None:
    from neo4j_db.embed import Encoder
    params = {"question": QUESTION, "question_vector": Encoder().encode([QUESTION])[0].tolist()}
    out_dir = EXAM / "results"
    out_dir.mkdir(exist_ok=True)
    with open_driver("local") as driver:
        for path in sorted(EXAM.glob("*.cypher")):
            results = []
            for block in parse(path):
                t0 = time.perf_counter()
                rows = run(driver, block["cypher"], **params)
                ms = (time.perf_counter() - t0) * 1000
                if block["cypher"].startswith("CALL db.schema.visualization"):
                    rows = [{"nhan": len(rows[0]["nodes"]), "loai_quan_he": len(rows[0]["relationships"])}]
                results.append({**block, "ms": round(ms, 1), "rows": plain(rows)})
                print(f"{block['title'][:70]:70s} {len(rows):4d} dòng  {ms:7.1f} ms")
            (out_dir / f"{path.stem}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
