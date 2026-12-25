"""Lớp mở rộng của cơ sở tri thức: THUỐC và GEN liên quan tới bệnh tiểu đường (đồ thị con PrimeKG, Harvard 2023).

Nói đơn giản: lõi kg.json có 41 khái niệm do nhóm biên soạn từ NIDDK/CDC, trả lời tốt "tiểu đường là gì" nhưng không biết thuốc
nào chống chỉ định. Lớp này thêm thuốc, gen và quan hệ giữa chúng để trả lời loại câu hỏi LIỆT KÊ đó bằng cách đi theo cạnh,
không cần đoán từ đoạn văn. Buổi hội chẩn (orchestrator.py) KHÔNG dùng lớp này: nó chỉ dùng phần lõi có trích dẫn.

Dữ liệu: data/processed/primekg_diabetes_subgraph.csv, cùng nguồn với phần thuốc và gen trong Neo4j của tiểu luận (Chương 5),
nên mỗi câu trả lời kèm câu Cypher tương đương để chạy thử trên Neo4j Browser.

Được gọi từ:  mas/ask.py (tab Hỏi bác sĩ), server.py (tab Bản đồ tri thức: GET /api/kg/full, POST /api/kg/search)
"""
from __future__ import annotations

import csv
import os
import re
from collections import defaultdict

import numpy as np

from project01.mas.kb import strip_accents
from project01.mas.translate import VI

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(ROOT, "data", "processed", "primekg_diabetes_subgraph.csv")
SOURCE = "PrimeKG (Harvard, 2023)"
CAUTION = ("Danh sách lấy từ " + SOURCE + ", có cả thuốc đã ngừng lưu hành ở một số nước. Chỉ để học tập, không dùng để tự chọn, đổi hay ngừng thuốc.")
CAUTION_EN = "The list comes from " + SOURCE + " and may include drugs withdrawn in some countries. For learning only; never use it to choose, change or stop a medicine."

# mã bệnh trong PrimeKG -> (mã nút lõi trong kg.json, tên tiếng Việt, mẫu nhận trong câu hỏi đã bỏ dấu)
DISEASES = {
    "disease:type1": ("type1", "Tiểu đường típ 1", r"(tip|type|tuyp|loai) ?(1|i)\b"),
    "disease:type2": ("type2", "Tiểu đường típ 2", r"(tip|type|tuyp|loai) ?(2|ii)\b"),
    "disease:gestational": ("gestational", "Tiểu đường thai kỳ", r"thai ky|mang thai|gestational|pregnan"),
    "disease:prediabetes": ("prediabetes", "Tiền tiểu đường", r"tien (tieu|dai thao) duong|prediabet"),
}
# quan hệ PrimeKG -> (tên cạnh trong giao diện, cách đọc tiếng Việt)
RELATIONS = {"TREATS": ("treats", "dùng để điều trị"), "CONTRAINDICATED_FOR": ("contraindicated_for", "chống chỉ định với"),
             "OFF_LABEL_FOR": ("off_label_for", "dùng ngoài chỉ định cho"), "TARGETS": ("targets", "tác động lên"),
             "ASSOCIATES": ("associated_with", "liên quan tới")}
DISEASE_EN = {"disease:type1": "Type 1 diabetes", "disease:type2": "Type 2 diabetes", "disease:gestational": "Gestational diabetes", "disease:prediabetes": "Prediabetes"}
RELATION_LABEL = {
    "vi": {**{k: v[1] for k, v in RELATIONS.items()}, "CAUSES_SIDE_EFFECT": "có thể gây"},
    "en": {"TREATS": "treats", "CONTRAINDICATED_FOR": "is contraindicated for", "OFF_LABEL_FOR": "is used off-label for", "TARGETS": "targets", "ASSOCIATES": "is associated with", "CAUSES_SIDE_EFFECT": "may cause"},
}
# Câu mở đầu của mỗi danh sách: {0} = tên thuốc hoặc bệnh, {1} = số mục
PHRASES = {
    "vi": {"side_effects": "{0} có {1} tác dụng phụ được ghi nhận (xếp theo bảng chữ cái, không theo mức hay gặp)", "targets": "{0} tác động lên {1} gen/protein", "genes": "{0} liên quan tới {1} gen",
           "contra_of": "{0} chống chỉ định với {1} bệnh trong đồ thị", "treats_of": "{0} được dùng để điều trị {1} bệnh trong đồ thị",
           "contra": "Với {0}, đồ thị ghi nhận {1} thuốc chống chỉ định", "treats": "Với {0}, đồ thị ghi nhận {1} thuốc điều trị",
           "more": " và {0} mục khác", "none": "Đồ thị không ghi nhận quan hệ này cho {0}. Không có trong đồ thị không có nghĩa là an toàn."},
    "en": {"side_effects": "{0} has {1} recorded side effects (in alphabetical order, not by frequency)", "targets": "{0} targets {1} genes/proteins", "genes": "{0} is associated with {1} genes",
           "contra_of": "{0} is contraindicated for {1} diseases in the graph", "treats_of": "{0} treats {1} diseases in the graph",
           "contra": "For {0}, the graph records {1} contraindicated drugs", "treats": "For {0}, the graph records {1} drugs used for treatment",
           "more": " and {0} more", "none": "The graph has no such relation for {0}. Missing from the graph does not mean safe."},
}
# Ý định theo thứ tự ưu tiên: (tên, mẫu nhận trong câu hỏi đã bỏ dấu, cần thực thể gì)
INTENTS = [
    ("side_effects", r"tac dung (phu|khong mong muon)|side effect|adverse", "drug"),
    ("contraindicated", r"chong chi dinh|khong (nen|duoc) (dung|uong)|contraindicat|should not (take|use)", "disease"),
    ("genes", r"\bgen(e|es|s)?\b", "any"),
    ("targets", r"tac dong len|dich tac dong|co che|\btargets?\b|mechanism", "drug"),
    ("treats", r"(thuoc|drugs?|medicines?|medications?).*(dieu tri|\btri\b|chua|treat|used for)|(dieu tri|treat).*(thuoc|drug|medicine)", "disease"),
    ("overview", r"thuoc|la gi|what is|drug", "drug"),
]


class DrugKB:
    """Thuốc, gen, bệnh và quan hệ giữa chúng; answer() trả lời câu hỏi liệt kê, merged() ghép với lõi để vẽ bản đồ."""

    def __init__(self, path: str = CSV):
        self.names: dict[str, str] = {}
        self.kind: dict[str, str] = {}
        self.out: dict[tuple[str, str], list[str]] = defaultdict(list)     # (đầu, quan hệ) -> các cuối
        self.into: dict[tuple[str, str], list[str]] = defaultdict(list)    # (cuối, quan hệ) -> các đầu
        self.edges: list[tuple[str, str, str]] = []
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                a, rel, b = r["head_id"], r["relation"], r["tail_id"]
                keep = rel in RELATIONS and not (rel == "ASSOCIATES" and a not in DISEASES)
                if not keep and rel != "CAUSES_SIDE_EFFECT":
                    continue
                for i, name, kind in ((a, r["head_name"], r["head_type"]), (b, r["tail_name"], r["tail_type"])):
                    self.names[i] = DISEASES[i][1] if i in DISEASES else name
                    self.kind[i] = kind
                self.out[a, rel].append(b)
                self.into[b, rel].append(a)
                if keep:
                    self.edges.append((a, rel, b))
        self.drugs = {i: re.compile(rf"\b{re.escape(strip_accents(n))}\b") for i, n in self.names.items() if self.kind[i] == "Compound"}

    def entities(self, plain: str) -> tuple[list[str], list[str]]:
        """(thuốc, bệnh) được nhắc trong câu hỏi đã bỏ dấu. Chỉ nói "tiểu đường" chung chung thì xét cả típ 1 và típ 2."""
        drugs = [i for i, rx in self.drugs.items() if rx.search(plain)]
        diseases = [i for i, (_, _, rx) in DISEASES.items() if re.search(rx, plain)]
        if not diseases and re.search(r"tieu duong|dai thao duong|diabet", plain):
            diseases = ["disease:type1", "disease:type2"]
        return drugs, diseases

    def label(self, i: str, lang: str) -> str:
        """Tên hiển thị theo ngôn ngữ. Tên thuốc và ký hiệu gen là tên quốc tế nên giữ nguyên; tên triệu chứng lấy từ bộ nhớ dịch."""
        if lang == "en":
            return DISEASE_EN.get(i, self.names[i])
        return VI.text(self.names[i]) if self.kind[i] == "Phenotype" else self.names[i]

    def answer(self, question: str, lang: str = "vi") -> dict | None:
        """Trả lời nếu câu hỏi thuộc dạng liệt kê về thuốc/gen; None nếu không, để RAG xử lý như cũ.

        Kết quả: {text, rows: [{s, p, o}], nodes: mã nút để làm sáng trên bản đồ, cypher, total}.
        """
        plain = strip_accents(question)
        drugs, diseases = self.entities(plain)
        for name, rx, need in INTENTS:
            if not re.search(rx, plain) or (need == "drug" and not drugs) or (need == "disease" and not (drugs or diseases)) or not (drugs or diseases):
                continue
            found = self._facts(name, drugs, diseases, lang)
            if found:
                return found
        return None

    def _facts(self, intent: str, drugs: list[str], diseases: list[str], lang: str) -> dict | None:
        parts, triples, cypher, say = [], [], [], PHRASES[lang]

        def collect(center: str, rel: str, inward: bool, phrase: str) -> None:
            hits = sorted((self.into if inward else self.out)[center, rel], key=lambda i: self.label(i, lang).lower())
            if not hits:
                return
            shown = ", ".join(self.label(i, lang) for i in hits[:12]) + (say["more"].format(len(hits) - 12) if len(hits) > 12 else "")
            parts.append(say[phrase].format(self.label(center, lang), len(hits)) + ": " + shown + ".")
            triples.extend((i, rel, center) if inward else (center, rel, i) for i in hits)
            arrow = f"(x)-[r:{rel}]->(c)" if inward else f"(c)-[r:{rel}]->(x)"
            cypher.append(f"MATCH {arrow} WHERE c.id = '{center}' RETURN x.name AS ten ORDER BY ten")

        if intent == "side_effects":
            for d in drugs:
                collect(d, "CAUSES_SIDE_EFFECT", False, "side_effects")
        elif intent == "targets" or (intent == "genes" and drugs):
            for d in drugs:
                collect(d, "TARGETS", False, "targets")
        elif intent == "genes":
            for d in diseases:
                collect(d, "ASSOCIATES", False, "genes")
        elif drugs:                                            # hỏi về một thuốc cụ thể: thuốc đó dùng / chống chỉ định cho bệnh nào
            for d in drugs:
                if intent != "treats":
                    collect(d, "CONTRAINDICATED_FOR", False, "contra_of")
                if intent != "contraindicated":
                    collect(d, "TREATS", False, "treats_of")
                if intent == "overview":
                    collect(d, "TARGETS", False, "targets")
            if not parts and intent != "overview":
                parts = [say["none"].format(", ".join(self.names[d] for d in drugs))]
        else:
            rel, phrase = ("CONTRAINDICATED_FOR", "contra") if intent == "contraindicated" else ("TREATS", "treats")
            for d in diseases:
                collect(d, rel, True, phrase)
        if not parts:
            return None
        nodes = dict.fromkeys(n for a, _, b in triples for n in (a, b))
        rows = [dict(s=self.label(a, lang), p=RELATION_LABEL[lang][r], o=self.label(b, lang)) for a, r, b in triples]
        return dict(text=" ".join(parts), rows=rows, total=len(triples), nodes=[self.map_id(n) for n in nodes if self.kind[n] != "Phenotype"],
                    cypher=";\n".join(cypher), source=SOURCE)

    @staticmethod
    def map_id(node: str) -> str:
        """Mã trên bản đồ: bốn bệnh dùng lại nút có sẵn trong lõi, thuốc và gen giữ mã PrimeKG."""
        return DISEASES[node][0] if node in DISEASES else node

    def merged(self, core: dict) -> dict:
        """Lõi + thuốc + gen, kèm tọa độ 3 chiều tính sẵn (cạnh kéo hai nút lại gần, mọi cặp nút đẩy nhau)."""
        nodes = [dict(n) for n in core["nodes"]]
        for i in dict.fromkeys(n for a, _, b in self.edges for n in (a, b)):
            if i in DISEASES:
                continue
            drug = self.kind[i] == "Compound"
            nodes.append(dict(id=i, label=self.names[i], vi=self.names[i], type="drug" if drug else "gene",
                              desc=f"{'Thuốc' if drug else 'Gen/protein'} trong {SOURCE}." + (" " + CAUTION if drug else "")))
        edges = core["edges"] + [dict(source=self.map_id(a), target=self.map_id(b), rel=RELATIONS[r][0]) for a, r, b in self.edges]
        for n, p in zip(nodes, layout(len(nodes), [(e["source"], e["target"]) for e in edges], [n["id"] for n in nodes])):
            n["pos"] = p
        return dict(nodes=nodes, edges=edges)


def layout(n: int, pairs: list[tuple[str, str]], ids: list[str], steps: int = 160) -> list[list[float]]:
    """Fruchterman–Reingold trong không gian 3 chiều, hạt giống cố định nên lần nào cũng ra cùng một hình; bán kính khoảng 1."""
    index = {i: k for k, i in enumerate(ids)}
    a, b = np.array(sorted({(index[s], index[t]) for s, t in pairs})).T
    p, k = np.random.default_rng(2).normal(size=(n, 3)), 1.7 / n ** (1 / 3)
    for step in range(steps):
        diff = p[:, None] - p[None]
        move = (diff * (k * k / ((diff ** 2).sum(-1, keepdims=True) + 1e-4))).sum(1) * .5 - .5 * p * k
        pull = (p[a] - p[b]) * np.linalg.norm(p[a] - p[b], axis=1, keepdims=True) / k * .35
        np.add.at(move, a, -pull)
        np.add.at(move, b, pull)
        size = np.linalg.norm(move, axis=1, keepdims=True) + 1e-9
        p += move / size * np.minimum(size, .25 * (1 - step / steps) + .005)
    p -= p.mean(0)
    p /= np.quantile(np.linalg.norm(p, axis=1), .96)
    return (p * np.minimum(1, 1.12 / np.linalg.norm(p, axis=1, keepdims=True))).round(3).tolist()      # nút lẻ quá xa thì kéo về rìa
