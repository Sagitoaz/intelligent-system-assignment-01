"""Một lệnh dựng lại TOÀN BỘ cơ sở tri thức tiểu đường trên Neo4j, theo đúng thứ tự.

    1. Làm sạch dữ liệu bảng       data_sources.brfss, data_sources.nhanes
    2. Dựng từng nguồn thành đồ thị  core_kb, primekg, pubmed, medquad, patients, links  -> data/graph/*.jsonl
    3. Nạp vào Neo4j               neo4j_db.load
    4. Tính vector + chỉ mục       neo4j_db.embed
    5. Chạy truy vấn mẫu thi       neo4j_db.exam_queries

Các bước dùng bộ đệm (file đã tải, vector đã tính) nên lần chạy sau nhanh hơn nhiều.
Chạy:  python -m neo4j_db.build_all            (thêm --only-load để bỏ qua bước 1–2 khi data/graph đã có)
"""

from __future__ import annotations

import argparse
import importlib
import time

PREPARE = ["data_sources.brfss", "data_sources.nhanes"]
SOURCES = ["core_kb", "primekg", "pubmed", "medquad", "patients", "links"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-load", action="store_true", help="chỉ nạp vào Neo4j từ data/graph có sẵn")
    args = parser.parse_args()
    t0 = time.time()
    if not args.only_load:
        for module in PREPARE:
            print(f"== {module}")
            importlib.import_module(module).main()
        for name in SOURCES:
            print(f"== neo4j_db.sources.{name}")
            module = importlib.import_module(f"neo4j_db.sources.{name}")
            if hasattr(module, "download"):
                module.download()
            module.build().save()
    import sys
    from neo4j_db import embed, exam_queries, load
    sys.argv = sys.argv[:1]
    load.main()
    ids, vectors = embed.compute()
    embed.upload("local", ids, vectors)
    exam_queries.main()
    print(f"Hoàn tất sau {time.time() - t0:.0f} giây")


if __name__ == "__main__":
    main()
