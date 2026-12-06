"""Nguồn 2: PrimeKG, đồ thị tri thức y khoa chính xác của Đại học Harvard (Chandak và cộng sự, Scientific Data 2023).

PrimeKG gộp 20 cơ sở dữ liệu y sinh (DrugBank, DisGeNET, SIDER, MONDO, Reactome, CTD...) thành
129.375 nút và 8,1 triệu cạnh. Ta chỉ cắt phần quanh 4 bệnh: tiểu đường típ 1, típ 2, thai kỳ, tiền tiểu đường.

    vòng 1: mọi cạnh chạm vào 4 bệnh: thuốc điều trị (indication), thuốc CHỐNG CHỈ ĐỊNH (contraindication),
            gen/protein liên quan, yếu tố phơi nhiễm môi trường (exposure), bệnh liên quan, kiểu hình
    vòng 2: với các thuốc ở vòng 1: protein đích, tác dụng phụ, tương tác thuốc–thuốc (giữa các thuốc này)
            với các protein ở vòng 1: con đường sinh học (pathway) và tương tác protein–protein (giữa chúng)

Đầu vào:  data/raw/primekg/nodes.tab, edges.csv   (tải từ Harvard Dataverse, doi:10.7910/DVN/IXA7BM)
Đầu ra:   data/graph/primekg_*.jsonl (để nạp Neo4j) và data/processed/primekg_diabetes_subgraph.csv (để đọc)
Chạy:     python -m neo4j_db.sources.primekg      (đọc 8,1 triệu cạnh, khoảng 1 phút)
"""

from __future__ import annotations

import csv
import urllib.request

import pandas as pd

from neo4j_db.graph import GraphBundle
from neo4j_db.paths import PRIMEKG, PROCESSED

SUBGRAPH_CSV = PROCESSED / "primekg_diabetes_subgraph.csv"   # bản CSV của đồ thị con (mỗi dòng một cạnh)

FILES = {"nodes.tab": 6180617, "edges.csv": 6180616}          # mã tệp trên Harvard Dataverse
SEEDS = {"28208": "disease:type2", "28552": "disease:type1", "84167": "disease:gestational",
         "84173": "disease:prediabetes"}

# Loại nút PrimeKG -> (nhãn Neo4j, tiền tố mã)
KIND = {"gene/protein": ("Gene", "gene"), "drug": ("Compound", "compound"), "disease": ("Disease", "disease"),
        "effect/phenotype": ("Phenotype", "phenotype"), "exposure": ("Exposure", "exposure"),
        "pathway": ("Pathway", "pathway"), "anatomy": ("Anatomy", "anatomy"),
        "biological_process": ("BiologicalProcess", "process"), "molecular_function": ("MolecularFunction", "function"),
        "cellular_component": ("CellularComponent", "component")}

# Loại cạnh PrimeKG -> tên quan hệ Neo4j (đặt chiều: thuốc -> bệnh, bệnh -> gen ...)
RELATION = {"indication": "TREATS", "contraindication": "CONTRAINDICATED_FOR", "off-label use": "OFF_LABEL_FOR",
            "disease_protein": "ASSOCIATES", "disease_disease": "RELATED_TO", "exposure_disease": "LINKED_TO",
            "disease_phenotype_positive": "HAS_PHENOTYPE", "drug_protein": "TARGETS", "drug_effect": "CAUSES_SIDE_EFFECT",
            "drug_drug": "INTERACTS_WITH", "pathway_protein": "PARTICIPATES_IN", "protein_protein": "INTERACTS_WITH"}
# Loại nút đứng ở ĐẦU mũi tên cho từng quan hệ (PrimeKG lưu mỗi cạnh hai chiều, ta chỉ giữ một chiều)
HEAD = {"TREATS": "drug", "CONTRAINDICATED_FOR": "drug", "OFF_LABEL_FOR": "drug", "ASSOCIATES": "disease",
        "LINKED_TO": "exposure", "HAS_PHENOTYPE": "disease", "TARGETS": "drug", "CAUSES_SIDE_EFFECT": "drug",
        "PARTICIPATES_IN": "gene/protein"}


def download() -> None:
    """Tải hai tệp PrimeKG nếu chưa có (edges.csv khoảng 390 MB)."""
    PRIMEKG.mkdir(parents=True, exist_ok=True)
    for name, file_id in FILES.items():
        if not (PRIMEKG / name).exists():
            print("Tải", name)
            urllib.request.urlretrieve(f"https://dataverse.harvard.edu/api/access/datafile/{file_id}", PRIMEKG / name)


def read_nodes() -> dict[str, tuple[str, str, str]]:
    """{chỉ số nút: (loại, tên, nguồn gốc)}."""
    with open(PRIMEKG / "nodes.tab", encoding="utf-8") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows)
        return {idx: (kind, name, source) for idx, _, kind, name, source in rows}


def read_edges() -> list[tuple[str, str, str]]:
    """Danh sách (quan hệ, nút x, nút y). 8,1 triệu dòng."""
    with open(PRIMEKG / "edges.csv", encoding="utf-8") as f:
        rows = csv.reader(f)
        next(rows)
        return [(rel, x, y) for rel, _, x, y in rows]


def select(edges, nodes) -> list[tuple[str, str, str]]:
    """Giữ các cạnh của vòng 1 và vòng 2 (xem giải thích đầu file)."""
    ring1 = [e for e in edges if e[1] in SEEDS or e[2] in SEEDS]
    near = {n for _, x, y in ring1 for n in (x, y)} - set(SEEDS)
    drugs = {n for n in near if nodes[n][0] == "drug"}
    proteins = {n for n in near if nodes[n][0] == "gene/protein"}
    ring2 = []
    for rel, x, y in edges:
        if rel in ("drug_protein", "drug_effect") and (x in drugs or y in drugs):
            ring2.append((rel, x, y))
        elif rel == "drug_drug" and x in drugs and y in drugs:
            ring2.append((rel, x, y))
        elif rel == "pathway_protein" and (x in proteins or y in proteins):
            ring2.append((rel, x, y))
        elif rel == "protein_protein" and x in proteins and y in proteins:
            ring2.append((rel, x, y))
    return ring1 + ring2


def node_id(idx: str, nodes) -> tuple[str, str]:
    """Đổi chỉ số PrimeKG sang (mã toàn cục, nhãn). Bốn bệnh hạt giống trỏ thẳng vào nút của lõi tri thức."""
    if idx in SEEDS:
        return SEEDS[idx], "Disease"
    kind, _, _ = nodes[idx]
    label, prefix = KIND[kind]
    return f"{prefix}:pk{idx}", label


def build() -> GraphBundle:
    download()
    nodes = read_nodes()
    g = GraphBundle("primekg")
    for rel, x, y in select(read_edges(), nodes):
        name = RELATION[rel]
        head_kind = HEAD.get(name)
        if head_kind and nodes[x][0] != head_kind:      # đặt lại chiều mũi tên cho đúng nghĩa
            x, y = y, x
        elif not head_kind and x > y:                   # quan hệ đối xứng: chỉ giữ một chiều
            x, y = y, x
        a, la = node_id(x, nodes)
        b, lb = node_id(y, nodes)
        extra_b = ["SideEffect"] if name == "CAUSES_SIDE_EFFECT" else []
        g.node(a, la, name=nodes[x][1], primekg_index=x, source=f"PrimeKG ({nodes[x][2]})")
        g.node(b, lb, *extra_b, name=nodes[y][1], primekg_index=y, source=f"PrimeKG ({nodes[y][2]})")
        g.edge(a, name, b, source="PrimeKG 2023", primekg_relation=rel)
    pd.DataFrame([{"head_id": e["src"], "head_name": g.nodes[e["src"]]["props"]["name"],
                   "head_type": g.nodes[e["src"]]["labels"][0], "relation": e["type"], "tail_id": e["dst"],
                   "tail_name": g.nodes[e["dst"]]["props"]["name"], "tail_type": g.nodes[e["dst"]]["labels"][0]}
                  for e in g.edges.values()]).to_csv(SUBGRAPH_CSV, index=False)
    return g


if __name__ == "__main__":
    bundle = build()
    bundle.save()
    print(bundle.summary())
