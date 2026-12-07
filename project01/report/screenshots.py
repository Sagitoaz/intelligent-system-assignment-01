"""Chụp ảnh giao diện "Phòng khám AI" đang chạy thật để đưa vào báo cáo Project 01 (figures/project01/ui_*.png).

Script khởi động project01/server.py, mở Chromium ẩn của Playwright, bấm như người dùng (chọn bệnh nhân mẫu, hội chẩn,
hỏi bác sĩ, xem độ tin cậy, tra bản đồ tri thức) rồi chụp màn hình. Ảnh luôn khớp với mô hình và dữ liệu hiện tại.

Chạy:  python -m project01.report.screenshots
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

from common.paths import FIGURES, ROOT

OUT = FIGURES / "project01"
PORT = 8293
CHROME = os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright\chromium-1255\chrome-win64\chrome.exe")


def wait_server(url: str, seconds: int = 180) -> None:
    for _ in range(seconds * 2):
        try:
            urllib.request.urlopen(url + "/api/meta", timeout=2).read()
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Máy chủ không khởi động được")


def shoot(page, name: str, selector: str | None = None) -> None:
    path = OUT / f"{name}.png"
    if selector:
        page.locator(selector).first.screenshot(path=str(path))
    else:
        page.screenshot(path=str(path))
    print("đã chụp", path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, str(ROOT / "project01" / "server.py"), "--port", str(PORT)], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{PORT}"
    try:
        wait_server(url)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME if os.path.exists(CHROME) else None,
                                        args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1600, "height": 960}, device_scale_factor=1)
            page.goto(url)
            page.wait_for_selector("#personas .persona[data-id='hoa']", timeout=60000)
            page.wait_for_timeout(2500)
            page.click("#personas .persona[data-id='hoa']")
            page.wait_for_timeout(800)
            shoot(page, "ui_01_form")
            # Hội chẩn: chờ tới lượt tranh luận của bác sĩ phản biện rồi chụp phòng khám 3D
            page.click("#btnConsult")
            page.wait_for_timeout(1500)
            page.click("#btnFast")
            page.wait_for_function("() => [...document.querySelectorAll('#chatLog *')].some(e => /phản biện|vòng 2/i.test(e.textContent))",
                                   timeout=180000)
            page.wait_for_timeout(5000)
            shoot(page, "ui_02_debate")
            page.click("#btnSkip")
            page.wait_for_selector("#consultResult:not([hidden])", timeout=60000)
            page.wait_for_timeout(2500)
            page.locator("#consultResult").scroll_into_view_if_needed()
            shoot(page, "ui_03_result")
            # Hỏi bác sĩ (chế độ trích đoạn, có trích dẫn); chờ mô hình vector nạp xong để truy hồi lai đầy đủ
            for _ in range(1200):
                status = json.loads(urllib.request.urlopen(url + "/api/ask/status", timeout=5).read())
                if status.get("vector_ready") or not status.get("vector_loading"):
                    break
                time.sleep(0.5)
            page.click("button.tab[data-mode='ask']")
            page.wait_for_selector("#akInput", timeout=30000)
            if page.locator("#akQwen").count() and page.locator("#akQwen").is_checked():
                page.uncheck("#akQwen")
            page.fill("#akInput", "Xét nghiệm A1C dùng để làm gì?")
            page.click("#akSend")
            page.wait_for_function("() => document.querySelectorAll('#akLog a[href^=\"http\"]').length > 0", timeout=120000)
            page.wait_for_timeout(2500)
            shoot(page, "ui_04_ask")
            # Độ tin cậy
            page.click("button.tab[data-mode='trust']")
            page.wait_for_timeout(4000)
            shoot(page, "ui_05_trust")
            # Bản đồ tri thức: tra câu hỏi, các nút liên quan phát sáng
            page.click("button.tab[data-mode='kg']")
            page.wait_for_selector("#kgQ", timeout=30000)
            page.fill("#kgQ", "Which test diagnoses prediabetes?")
            page.press("#kgQ", "Enter")
            page.wait_for_timeout(6000)
            shoot(page, "ui_06_kg")
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
