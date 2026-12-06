"""Xuất đồ thị tài liệu tiểu đường của Chương 7 (tiểu luận) thành file Cypher.

Đọc : knowledge_graph/chapter04/diabetes_documents_graph.json.gz  (520 nút: 28 Document + 492 Passage; 492 cạnh HAS_PASSAGE)
Ghi : knowledge_graph/cypher/chapter07_diabetes_documents_graph.cypher
Chạy: python scripts/chapter04/export_chapter07_cypher.py

Đây là đồ thị mà GraphAgent của Chương 7 (scripts/tieuluan/complete_agents.py) tra khi biết một đoạn RAG thuộc tài liệu nào.
Lược đồ giống hệt scripts/push_to_neo4j.py (nhãn Ch4Node + Document/Passage, uid = "ch4_diabetes_docs|<id>", thuộc tính graph),
nên nạp file này hay chạy push_to_neo4j.py đều ra cùng một đồ thị (MERGE, chạy lại không nhân đôi).
Mỗi câu lệnh nằm trên đúng một dòng, kết thúc bằng ';' (cypher-shell -f hoặc scripts/push_to_neo4j.py đọc theo dòng đều được).
Nguồn dữ liệu: các trang NIDDK / CDC / MedlinePlus (url ghi ở thuộc tính source_url của từng Document và Passage).
"""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "knowledge_graph" / "chapter04" / "diabetes_documents_graph.json.gz"
OUT = ROOT / "knowledge_graph" / "cypher" / "chapter07_diabetes_documents_graph.cypher"
GRAPH = "ch4_diabetes_docs"


def lit(value) -> str:
    """Chuỗi Cypher an toàn: escape \\ và ' và xuống dòng."""
    s = str(value).replace("\\", "\\\\").replace("'", "\\'").replace("\r", " ").replace("\n", "\\n")
    return f"'{s}'"


def main() -> None:
    data = json.load(gzip.open(SRC, "rt", encoding="utf-8"))
    lines = [
        "// FILE CYPHER CỦA CHƯƠNG 7 (tiểu luận) - đồ thị tài liệu tiểu đường mà GraphAgent tra: 28 Document, 492 Passage, 492 cạnh HAS_PASSAGE.",
        "// Do scripts/chapter04/export_chapter07_cypher.py sinh ra từ knowledge_graph/chapter04/diabetes_documents_graph.json.gz. Đừng sửa tay.",
        "// Nạp: cypher-shell -f chapter07_diabetes_documents_graph.cypher  hoặc  python scripts/push_to_neo4j.py (cùng lược đồ, cùng kết quả).",
        "CREATE CONSTRAINT ch4_uid IF NOT EXISTS FOR (n:Ch4Node) REQUIRE n.uid IS UNIQUE;",
    ]
    for n in data["nodes"]:
        props = {k: v for k, v in n.items() if k not in ("id", "type")}
        body = ", ".join(f"n.{k} = {lit(v)}" for k, v in props.items())
        lines.append(
            f"MERGE (n:Ch4Node {{uid: {lit(GRAPH + '|' + n['id'])}}}) SET n:{n['type']}, n.id = {lit(n['id'])}, n.graph = {lit(GRAPH)}, {body};"
        )
    for e in data["edges"]:
        lines.append(
            f"MATCH (a:Ch4Node {{uid: {lit(GRAPH + '|' + e['source'])}}}), (b:Ch4Node {{uid: {lit(GRAPH + '|' + e['target'])}}}) "
            f"MERGE (a)-[:{e['relation']}]->(b);"
        )
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã ghi {OUT.relative_to(ROOT)}: {len(data['nodes'])} nút, {len(data['edges'])} cạnh, {len(lines)} dòng")


if __name__ == "__main__":
    main()
