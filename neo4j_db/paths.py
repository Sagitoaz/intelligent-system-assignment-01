"""Đường dẫn riêng của phần Neo4j; đường dẫn dữ liệu chung lấy từ common/paths.py."""

from common.paths import BRFSS, DATA, FIGURES, GRAPH, MEDQUAD, NHANES, PRIMEKG, PROCESSED, PUBMED, RAW, ROOT  # noqa: F401

CYPHER = ROOT / "neo4j_db" / "cypher"                # các file .cypher sinh ra từ đồ thị
EXAM = ROOT / "neo4j_db" / "cypher_exam"             # truy vấn mẫu theo câu hỏi thi
SHOTS = FIGURES / "neo4j"                            # ảnh chụp Neo4j Browser
SHOTS.mkdir(parents=True, exist_ok=True)
