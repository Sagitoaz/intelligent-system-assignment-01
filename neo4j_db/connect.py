"""Kết nối tới Neo4j: bản chạy trên máy (Docker) hoặc bản đám mây (Neo4j Aura).

Nói đơn giản: đây là "dây cắm" giữa Python và cơ sở dữ liệu. Có hai nơi để cắm:
    target="local"  Neo4j trong Docker trên máy này (bolt://localhost:7687), không giới hạn dung lượng.
    target="aura"   Neo4j Aura trên mạng; địa chỉ và mật khẩu đọc từ file Neo4j-*.txt tải về từ Aura
                    (file này đã bị chặn trong .gitignore nên mật khẩu không lên git).

Ví dụ:
    from neo4j_db.connect import open_driver, run
    with open_driver("local") as driver:
        print(run(driver, "MATCH (n) RETURN count(n) AS so_nut"))
"""

from __future__ import annotations

import os

from neo4j import GraphDatabase

LOCAL = dict(uri="bolt://localhost:7687", user="neo4j",
             password=os.environ.get("NEO4J_LOCAL_PASSWORD", "tieuluan-local-2026"), database="neo4j")


def settings(target: str = "local") -> dict:
    """Trả về địa chỉ, tài khoản, mật khẩu của nơi cần kết nối (không bao giờ in mật khẩu ra màn hình)."""
    if target == "local":
        return dict(LOCAL)
    if target == "aura":
        from project01.mas.neo4j_kb import load_config   # dùng lại hàm đọc file Neo4j-*.txt của Project 01
        cfg = load_config()
        if cfg is None:
            raise RuntimeError("Không tìm thấy file Neo4j-*.txt của Aura ở thư mục gốc repo.")
        return cfg
    raise ValueError("target phải là 'local' hoặc 'aura'")


def open_driver(target: str = "local"):
    """Mở kết nối. Dùng trong khối `with` để kết nối tự đóng khi xong việc."""
    cfg = settings(target)
    if target == "aura":
        from project01.mas.neo4j_kb import make_driver   # Aura cần bộ chứng chỉ certifi trên Windows
        driver = make_driver(cfg)
    else:
        driver = GraphDatabase.driver(cfg["uri"], auth=(cfg["user"], cfg["password"]))
    driver.verify_connectivity()
    driver.database_name = cfg.get("database", "neo4j")  # ghi nhớ tên database để hàm run() dùng
    return driver


def run(driver, cypher: str, **params) -> list[dict]:
    """Chạy một câu Cypher và trả về kết quả dạng danh sách dict (mỗi dict là một dòng)."""
    records, _, _ = driver.execute_query(cypher, params, database_=driver.database_name)
    return [r.data() for r in records]


def run_auto(driver, cypher: str, **params) -> None:
    """Chạy câu Cypher trong giao dịch TỰ ĐỘNG (auto-commit).

    Bắt buộc với câu dạng `CALL { ... } IN TRANSACTIONS` (xóa/sửa hàng trăm nghìn nút theo từng khối),
    vì Neo4j tự chia khối giao dịch bên trong và không cho chạy lồng trong giao dịch do driver quản lý.
    """
    with driver.session(database=driver.database_name) as session:
        session.run(cypher, params).consume()
