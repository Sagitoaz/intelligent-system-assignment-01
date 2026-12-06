"""Một "túi đồ thị" (GraphBundle): nơi gom nút và cạnh trước khi nạp vào Neo4j.

Ý tưởng: mỗi nguồn dữ liệu (Hetionet, PubMed, MedQuAD, bệnh nhân...) đều được dịch về cùng một dạng:
    - nút  = {"id": mã duy nhất, "labels": ["Disease"], "props": {"name": ...}}
    - cạnh = {"src": mã nút đầu, "dst": mã nút cuối, "type": "HAS_SYMPTOM", "props": {...}}
rồi ghi ra hai file JSON Lines. Bước nạp (load.py) chỉ cần đọc các file này, không cần biết dữ liệu gốc ra sao.

Quy ước mã nút: "<loại>:<tên ngắn>", ví dụ "disease:type2", "symptom:thirst", "article:12187484".
Nhờ dùng chung mã, cạnh từ nguồn này có thể trỏ tới nút của nguồn khác (ví dụ bài báo PubMed trỏ tới bệnh típ 2).
"""

from __future__ import annotations

import json
from pathlib import Path

from neo4j_db.paths import GRAPH


class GraphBundle:
    """Gom nút và cạnh của một nguồn dữ liệu, bỏ trùng, rồi ghi ra file."""

    def __init__(self, name: str):
        self.name = name                  # tên nguồn, dùng làm tên file
        self.nodes: dict[str, dict] = {}  # mã nút -> nút (dict giúp tự bỏ trùng)
        self.edges: dict[tuple, dict] = {}

    def node(self, node_id: str, *labels: str, **props) -> str:
        """Thêm (hoặc bổ sung thuộc tính cho) một nút. Trả về mã nút để dùng khi nối cạnh."""
        clean = {k: v for k, v in props.items() if v is not None and v == v}  # bỏ giá trị rỗng/NaN
        if node_id in self.nodes:
            known = self.nodes[node_id]
            known["labels"] = sorted(set(known["labels"]) | set(labels))
            known["props"].update(clean)
        else:
            self.nodes[node_id] = {"id": node_id, "labels": sorted(set(labels)), "props": clean}
        return node_id

    def edge(self, src: str, rel: str, dst: str, **props) -> None:
        """Thêm một cạnh có hướng src -[rel]-> dst. Cùng (src, rel, dst) chỉ giữ một cạnh."""
        clean = {k: v for k, v in props.items() if v is not None and v == v}
        self.edges[(src, rel, dst)] = {"src": src, "type": rel, "dst": dst, "props": clean}

    def save(self, folder: Path = GRAPH) -> None:
        """Ghi ra <tên>_nodes.jsonl và <tên>_edges.jsonl, mỗi dòng một nút hoặc một cạnh."""
        for kind, items in (("nodes", self.nodes.values()), ("edges", self.edges.values())):
            with open(folder / f"{self.name}_{kind}.jsonl", "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[{self.name}] {len(self.nodes):,} nút, {len(self.edges):,} cạnh")

    def summary(self) -> dict:
        """Đếm nút theo nhãn và cạnh theo loại, để in báo cáo."""
        labels: dict[str, int] = {}
        for n in self.nodes.values():
            for label in n["labels"]:
                labels[label] = labels.get(label, 0) + 1
        rels: dict[str, int] = {}
        for e in self.edges.values():
            rels[e["type"]] = rels.get(e["type"], 0) + 1
        return {"nodes": labels, "edges": rels}


def read_bundle(name: str, folder: Path = GRAPH) -> tuple[list[dict], list[dict]]:
    """Đọc lại một túi đồ thị đã ghi: trả về (danh sách nút, danh sách cạnh)."""
    def read(kind):
        path = folder / f"{name}_{kind}.jsonl"
        return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []
    return read("nodes"), read("edges")
