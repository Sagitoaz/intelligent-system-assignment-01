"""Nạp toàn bộ đồ thị tri thức tiểu đường vào Neo4j.

Thứ tự: (1) xóa dữ liệu cũ  (2) tạo ràng buộc khóa  (3) nạp nút  (4) nạp cạnh  (5) tạo chỉ mục tìm kiếm.

Trong lúc nạp, mọi nút tạm mang thêm nhãn chung :Entity với thuộc tính id duy nhất (ví dụ "disease:type2"),
nhờ đó khi nạp cạnh ta tìm hai đầu mút rất nhanh bằng một chỉ mục. Nạp xong thì gỡ nhãn tạm này.

Chạy:
    python -m neo4j_db.load                    # nạp vào Neo4j trên máy (Docker), đủ mọi nguồn
    python -m neo4j_db.load --skip patients    # bỏ tầng bệnh nhân (nhẹ hơn nhiều)
"""

from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict

from neo4j_db.connect import open_driver, run, run_auto
from neo4j_db.graph import read_bundle

SOURCES = ["core", "primekg", "pubmed", "medquad", "patients", "links"]   # thứ tự nạp
BATCH = 10_000
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")    # chỉ cho phép tên nhãn/quan hệ an toàn khi ghép vào câu Cypher


def safe(name: str) -> str:
    if not NAME.match(name):
        raise ValueError(f"Tên không hợp lệ: {name}")
    return name


def batches(rows: list, size: int = BATCH):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def reset(driver) -> None:
    """Xóa sạch dữ liệu cũ (xóa theo từng khối nhỏ để không tràn bộ nhớ) và các chỉ mục cũ."""
    run_auto(driver, "MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 20000 ROWS")
    for row in run(driver, "SHOW INDEXES YIELD name, owningConstraint WHERE owningConstraint IS NULL RETURN name"):
        run(driver, f"DROP INDEX `{row['name']}` IF EXISTS")
    for row in run(driver, "SHOW CONSTRAINTS YIELD name RETURN name"):
        run(driver, f"DROP CONSTRAINT `{row['name']}` IF EXISTS")


# Nhãn phụ (gắn thêm cho tiện truy vấn) xếp SAU nhãn chính. Neo4j Browser tô màu nút theo nhãn đứng đầu,
# và thứ tự nhãn của một nút là thứ tự nhãn được tạo lần đầu trong cơ sở dữ liệu. Vì vậy ta "đăng ký" trước
# các nhãn chính, rồi mới tới nhãn phụ, cuối cùng là :Entity.
MAIN_LABELS = ["Patient", "Disease", "Symptom", "RiskFactor", "Measurement", "Test", "Recommendation",
               "Complication", "Compound", "Gene", "Pathway", "Phenotype", "SideEffect", "Exposure",
               "Article", "MeshTerm", "Passage", "Source", "Question", "State"]
HELPER_LABELS = ["Concept", "Document", "Entity"]


def register_labels(driver) -> None:
    """Tạo trước các nhãn theo đúng thứ tự mong muốn (tạo một nút tạm rồi xóa ngay)."""
    for label in MAIN_LABELS + HELPER_LABELS:
        run(driver, f"CREATE (x:{safe(label)}) DELETE x")


def load_nodes(driver, nodes: list[dict]) -> None:
    """Nạp nút theo nhóm có cùng bộ nhãn (vì nhãn phải viết thẳng trong câu Cypher)."""
    groups = defaultdict(list)
    for n in nodes:
        main = [x for x in n["labels"] if x not in HELPER_LABELS]
        helper = [x for x in HELPER_LABELS if x in n["labels"] and x != "Entity"]
        groups[tuple(main + helper + ["Entity"])].append({"id": n["id"], "props": n["props"]})
    for labels, rows in groups.items():
        label_text = "".join(f":{safe(x)}" for x in labels)
        cypher = f"UNWIND $rows AS r MERGE (n:Entity {{id: r.id}}) SET n += r.props, n{label_text}"
        for chunk in batches(rows):
            run(driver, cypher, rows=chunk)


def load_edges(driver, edges: list[dict]) -> None:
    """Nạp cạnh theo từng loại quan hệ. Hai đầu mút được tìm bằng chỉ mục Entity.id."""
    groups = defaultdict(list)
    for e in edges:
        groups[e["type"]].append(e)
    for rel, rows in groups.items():
        cypher = (f"UNWIND $rows AS r MATCH (a:Entity {{id: r.src}}) MATCH (b:Entity {{id: r.dst}}) "
                  f"CREATE (a)-[e:{safe(rel)}]->(b) SET e += r.props")
        for chunk in batches(rows):
            run(driver, cypher, rows=chunk)


def drop_helper_label(driver) -> None:
    """Nạp xong thì gỡ nhãn tạm :Entity, thay bằng ràng buộc khóa id cho từng nhãn chính.

    Nhãn :Entity chỉ để nạp cạnh cho nhanh. Nếu giữ lại, sơ đồ lược đồ của Neo4j sẽ vẽ một nút "Entity" nối với mọi
    thứ, rất rối. Sau bước này, mỗi nút chỉ còn nhãn có nghĩa (Patient, Disease...) cùng nhãn phụ Concept/Document.
    """
    for label in MAIN_LABELS:
        run(driver, f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")
    run(driver, "CREATE INDEX document_id IF NOT EXISTS FOR (n:Document) ON (n.id)")
    run(driver, "CREATE INDEX concept_id IF NOT EXISTS FOR (n:Concept) ON (n.id)")
    run_auto(driver, "MATCH (n:Entity) CALL (n) { REMOVE n:Entity } IN TRANSACTIONS OF 50000 ROWS")
    run(driver, "DROP CONSTRAINT entity_id IF EXISTS")


def create_indexes(driver) -> None:
    """Chỉ mục giúp tìm nhanh: theo tên, theo từ khóa (full-text) và theo nghĩa (vector, tạo ở embed.py)."""
    for label in ("Disease", "Symptom", "RiskFactor", "Complication", "Test", "Measurement", "Recommendation",
                  "Compound", "Gene", "MeshTerm", "Patient"):
        run(driver, f"CREATE INDEX {label.lower()}_name IF NOT EXISTS FOR (n:{label}) ON (n.name)")
    run(driver, "CREATE INDEX patient_dataset IF NOT EXISTS FOR (n:Patient) ON (n.dataset)")
    # Full-text = tìm theo từ khóa, Neo4j dùng Lucene và chấm điểm BM25 giống chương 5.
    run(driver, "CREATE FULLTEXT INDEX document_text IF NOT EXISTS FOR (n:Document) ON EACH [n.text, n.title]")
    run(driver, "CREATE FULLTEXT INDEX concept_names IF NOT EXISTS FOR (n:Concept|Compound|Symptom|Disease) "
                "ON EACH [n.name, n.name_vi]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nạp đồ thị tri thức tiểu đường vào Neo4j")
    parser.add_argument("--target", default="local", choices=["local", "aura"])
    parser.add_argument("--skip", nargs="*", default=[], help="bỏ qua nguồn, ví dụ: --skip patients")
    args = parser.parse_args()

    with open_driver(args.target) as driver:
        t0 = time.time()
        reset(driver)
        register_labels(driver)
        run(driver, "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
        bundles = {name: read_bundle(name) for name in SOURCES if name not in args.skip}
        for name, (nodes, _) in bundles.items():
            load_nodes(driver, nodes)
            print(f"  nút  {name:9s} {len(nodes):>9,}  ({time.time() - t0:.0f} s)")
        for name, (_, edges) in bundles.items():
            if args.skip and name == "links":     # cạnh nối chéo có thể trỏ tới nút của nguồn bị bỏ: lọc bớt
                known = {n["id"] for nodes, _ in bundles.values() for n in nodes}
                edges = [e for e in edges if e["src"] in known and e["dst"] in known]
            load_edges(driver, edges)
            print(f"  cạnh {name:9s} {len(edges):>9,}  ({time.time() - t0:.0f} s)")
        drop_helper_label(driver)
        create_indexes(driver)
        total = run(driver, "MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS rels")[0]
        print(f"Xong: {total['nodes']:,} nút, {total['rels']:,} cạnh trong {time.time() - t0:.0f} giây")


if __name__ == "__main__":
    main()
