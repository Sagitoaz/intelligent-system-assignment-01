"""Chụp ảnh đồ thị bằng chính giao diện Neo4j Browser (http://localhost:7474) để đưa vào báo cáo.

Script mở một trình duyệt Chromium ẩn, đăng nhập Neo4j trên máy, gõ từng câu Cypher, bấm Run,
chờ đồ thị vẽ xong rồi chụp khung kết quả. Ảnh lưu ở figures/neo4j/<tên>.png.

Chạy:  python -m neo4j_db.screenshots           (cần Neo4j Docker đang chạy)
"""

from __future__ import annotations

import os

from playwright.sync_api import sync_playwright

from neo4j_db.connect import LOCAL
from neo4j_db.paths import SHOTS

# Chromium có sẵn của Playwright trên máy (tránh phải tải bản mới).
CHROME = os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium-1255\chrome-win64\chrome.exe")
PATIENT = "patient:nhanes:135957"   # nữ, 53 tuổi, HbA1c 8,1%, chưa được chẩn đoán (xem cypher_exam/Q24g)

# (tên file ảnh, câu Cypher trả về nút và quan hệ để Browser vẽ đồ thị)
SHOTS_TO_TAKE = [
    ("01_core_kg", "MATCH (a:Concept)-[r]->(b:Concept) RETURN a, r, b"),
    ("02_patient_slice", f"MATCH (p:Patient {{id: '{PATIENT}'}})-[r]->(x) "
                         "WHERE NOT x:State OPTIONAL MATCH (x)-[r2:INCREASES_RISK_OF|MANAGED_BY]->(y:Concept) RETURN p, r, x, r2, y"),
    ("03_reasoning_path", "MATCH path = (:RiskFactor {id: 'risk:smoking'})-[:INCREASES_RISK_OF]->(:Disease)-[:IS_A]->(:Disease)"
                          "-[:HAS_COMPLICATION]->(:Complication) RETURN path"),
    ("04_drugs_type2", "MATCH (c:Compound)-[r:TREATS|CONTRAINDICATED_FOR]->(d:Disease {id: 'disease:type2'}) RETURN c, r, d"),
    ("05_drug_targets", "MATCH (c:Compound {name: 'Semaglutide'})-[r:TARGETS]->(g:Gene) OPTIONAL MATCH (g)-[r2:PARTICIPATES_IN]->(p:Pathway) "
                        "RETURN c, r, g, r2, p LIMIT 40"),
    ("06_evidence_trail", "MATCH (c:Concept {id: 'complication:eye'})<-[m:MENTIONS]-(p:Passage)<-[h:HAS_PASSAGE]-(s:Source) "
                          "RETURN c, m, p, h, s LIMIT 25"),
    ("07_pubmed_citations", "MATCH (a:Article)-[r:CITES]->(b:Article) WITH a, r, b LIMIT 60 "
                            "MATCH (a)-[t:ABOUT]->(d:Disease) RETURN a, r, b, t, d"),
    ("08_schema", "CALL db.schema.visualization()"),
    ("09_create_demo", "CREATE (p:Patient:Demo {name: 'Bệnh nhân An', age: 52})-[r:DIAGNOSED_WITH {year: 2026}]->"
                       "(d:Disease:Demo {name: 'Tiểu đường típ 2 (minh họa)'}) RETURN p, r, d"),
]


def close_popups(page) -> None:
    """Đóng các hộp hướng dẫn của Neo4j Browser (nếu đang hiện) để không che ảnh."""
    for label in ("Got it", "Dismiss", "Skip"):
        buttons = page.get_by_role("button", name=label)
        for i in range(buttons.count()):
            if buttons.nth(i).is_visible():
                buttons.nth(i).click()
                page.wait_for_timeout(300)


ZOOM_IN = {"01_core_kg": 2}                             # số lần bấm phóng to để hiện tên trên nút


def take(page, name: str, cypher: str) -> None:
    editor = page.locator("[data-testid=main-editor]")
    editor.click()
    page.keyboard.press("Control+A")
    page.keyboard.type(":clear")
    page.keyboard.press("Control+Enter")
    page.wait_for_timeout(800)
    editor.click()
    page.keyboard.press("Control+A")
    page.keyboard.type(cypher)
    page.keyboard.press("Escape")                       # đóng gợi ý tự hoàn thành
    page.click("[data-testid=run-button]")
    page.wait_for_selector("[data-testid=frame]", timeout=60_000)
    page.wait_for_timeout(9_000)                        # chờ bố cục đồ thị ổn định
    close_popups(page)
    for _ in range(ZOOM_IN.get(name, 0)):
        page.get_by_role("button", name="Zoom in").first.click()
        page.wait_for_timeout(600)
    page.locator("[data-testid=frame]").first.screenshot(path=str(SHOTS / f"{name}.png"))
    print("đã chụp", name)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME)
        page = browser.new_page(viewport={"width": 1500, "height": 1050}, device_scale_factor=2)
        page.goto("http://127.0.0.1:7474/browser/", wait_until="networkidle")
        page.wait_for_timeout(3000)
        page.fill("input[name=password]", LOCAL["password"])
        page.click("[data-testid=connection-form-submit]")
        page.wait_for_timeout(5000)
        close_popups(page)
        for name, cypher in SHOTS_TO_TAKE:
            take(page, name, cypher)
        browser.close()
    from neo4j_db.connect import open_driver, run
    with open_driver("local") as driver:                # xóa nút minh họa do ảnh 08 tạo ra
        run(driver, "MATCH (n:Demo) DETACH DELETE n")


if __name__ == "__main__":
    main()
