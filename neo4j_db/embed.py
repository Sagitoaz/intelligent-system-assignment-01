"""Tính vector nghĩa (embedding) cho mọi đoạn tài liệu và tạo chỉ mục vector ngay trong Neo4j.

Nói đơn giản: mỗi đoạn văn được mô hình MiniLM đổi thành một dãy 384 con số sao cho hai đoạn cùng ý nghĩa
có hai dãy số "gần nhau". Khi người dùng hỏi, câu hỏi cũng được đổi thành 384 số, rồi Neo4j tìm các đoạn
có vector gần nhất (độ tương đồng cosin). Nhờ vậy câu hỏi và tài liệu không cần trùng từ vẫn tìm được nhau.

Mô hình: sentence-transformers/all-MiniLM-L6-v2 (đã tải sẵn ở models/chapter04/embedding).
Kết quả lưu đệm ở data/tieuluan/ch5_graph/document_embeddings.npy để lần sau không phải tính lại.

Chạy:  python -m neo4j_db.embed            (lần đầu khoảng 5–10 phút trên CPU)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from neo4j_db.connect import open_driver, run
from neo4j_db.graph import read_bundle
from neo4j_db.paths import GRAPH, ROOT

MODEL = ROOT / "models" / "chapter04" / "embedding"
CACHE = GRAPH / "document_embeddings.npy"
CACHE_IDS = GRAPH / "document_embeddings.ids.json"
DIM = 384


class Encoder:
    """Bọc mô hình MiniLM: nhận danh sách câu, trả về ma trận vector đã chuẩn hóa độ dài = 1."""

    def __init__(self, path=MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True).eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt")
            with self.torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state          # vector của từng từ
                mask = batch["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)  # trung bình các từ = vector của câu
                mean = self.torch.nn.functional.normalize(mean, p=2, dim=1)
            out.append(mean.numpy().astype("float32"))
            if len(texts) > 1000 and start % (batch_size * 50) == 0:     # chỉ báo tiến độ khi mã hóa cả kho
                print(f"  {start + len(out[-1]):,}/{len(texts):,}")
        return np.concatenate(out) if out else np.empty((0, DIM), dtype="float32")


def documents() -> list[dict]:
    """Mọi nút có nhãn Document (đoạn web/PDF, câu trả lời MedQuAD, bài báo PubMed)."""
    docs = []
    for name in ("core", "medquad", "pubmed"):
        docs += [n for n in read_bundle(name)[0] if "Document" in n["labels"]]
    return docs


def compute() -> tuple[list[str], np.ndarray]:
    docs = documents()
    ids = [d["id"] for d in docs]
    if CACHE.exists() and CACHE_IDS.exists() and json.loads(CACHE_IDS.read_text()) == ids:
        return ids, np.load(CACHE)
    vectors = Encoder().encode([d["props"]["text"] for d in docs])
    np.save(CACHE, vectors)
    CACHE_IDS.write_text(json.dumps(ids))
    return ids, vectors


def upload(target: str, ids: list[str], vectors: np.ndarray) -> None:
    """Ghi vector lên thuộc tính `embedding` của từng nút rồi tạo chỉ mục vector (cosine, 384 chiều)."""
    with open_driver(target) as driver:
        for start in range(0, len(ids), 2000):
            rows = [{"id": i, "v": v.tolist()} for i, v in zip(ids[start:start + 2000], vectors[start:start + 2000])]
            run(driver, "UNWIND $rows AS r MATCH (d:Document {id: r.id}) "
                        "CALL db.create.setNodeVectorProperty(d, 'embedding', r.v)", rows=rows)
        run(driver, "CREATE VECTOR INDEX document_embedding IF NOT EXISTS FOR (d:Document) ON (d.embedding) "
                    f"OPTIONS {{indexConfig: {{`vector.dimensions`: {DIM}, `vector.similarity_function`: 'cosine'}}}}")
        run(driver, "CALL db.awaitIndexes(300)")
        print(f"Đã ghi {len(ids):,} vector và tạo chỉ mục document_embedding trên {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="local", choices=["local", "aura"])
    args = parser.parse_args()
    doc_ids, doc_vectors = compute()
    upload(args.target, doc_ids, doc_vectors)
