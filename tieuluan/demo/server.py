"""Máy chủ localhost cho demo của tiểu luận: một trang web, sáu tab, mỗi tab một chương (2–7).

Chạy:  python -m tieuluan.demo.server --open          (mở http://localhost:8300)

BẢN ĐỒ FILE
    server.py   lớp web mỏng (thư viện chuẩn http.server): nhận JSON, gọi hàm trong chN.py, trả JSON
    ch2.py      dự báo nguy cơ tiểu đường và giá nhà      dùng tieuluan/ch2_ml/api.py
    ch3.py      nhận dạng ảnh và Grad-CAM                 dùng tieuluan/ch3_cnn/{models,interpret}.py
    ch4.py      dự báo chuỗi, bài toán nhớ ký hiệu đầu    dùng tieuluan/ch4_rnn/{numpy_lstm,memory}.py
    ch5.py      bốn cách truy hồi, sự kiện từ KG          dùng tieuluan/ch5_kg_rag/{retrieval,kb_link}.py
    ch6.py      phân loại bài báo trên đồ thị trích dẫn   dùng tieuluan/ch6_gnn/{data,models}.py
    ch7.py      MDP, ba kiến trúc MAS, mô hình tin cậy    dùng tieuluan/ch7_agents/*.py
    static/     giao diện (index.html, app.js, charts.js, style.css)

Mỗi chN.py có bảng ROUTES {đường dẫn: hàm nhận dict, trả dict}. Mô hình được nạp dần ở nền ngay khi máy chủ chạy.
Không tab nào bắt buộc phải có Neo4j; tab Chương 5 tự dùng Neo4j nếu nó đang chạy.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import mimetypes
import os
import socket
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

os.environ.setdefault("USE_TF", "0")          # transformers không cần TensorFlow: bỏ qua thì tab Chương 5 mở nhanh hơn nhiều
STATIC = Path(__file__).resolve().parent / "static"
CHAPTERS = ("ch2", "ch3", "ch4", "ch5", "ch6", "ch7")
MAX_BODY = 12 * 2 ** 20                       # ảnh tải lên tối đa khoảng 9 MB (base64 dài hơn ảnh gốc 1/3)
LOCKS = {c: threading.Lock() for c in CHAPTERS}   # mỗi chương xử lý lần lượt: mô hình không bị hai yêu cầu dùng cùng lúc
IMPORT_LOCK = threading.Lock()                # nạp torch/sklearn từ nhiều luồng cùng lúc có thể treo


def clean(obj):
    """Đổi NaN/vô cực thành null vì JSON chuẩn không có hai giá trị này."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def call(path: str, body: dict) -> dict:
    """/api/ch3/predict → tieuluan.demo.ch3.ROUTES["predict"](body)."""
    parts = path.strip("/").split("/")
    if len(parts) != 3 or parts[0] != "api" or parts[1] not in CHAPTERS:
        raise LookupError(path)
    with IMPORT_LOCK:
        module = importlib.import_module(f"tieuluan.demo.{parts[1]}")
    if parts[2] not in module.ROUTES:
        raise LookupError(path)
    with LOCKS[parts[1]]:
        return clean(module.ROUTES[parts[2]](body))


def warm_up() -> None:
    """Nạp sẵn mô hình của từng chương ở luồng nền, để lúc trình bày mở tab nào cũng nhanh. Lỗi thì bỏ qua: tab đó sẽ tự báo."""
    first = {"ch2/places": {}, "ch3/samples": {"dataset": "retina"}, "ch4/forecast": {"name": "cgm"}, "ch6/articles": {}, "ch5/search": {"question": "diabetes"}}
    for path, body in first.items():
        try:
            call(f"/api/{path}", body)
        except Exception as exc:
            print(f"Chưa nạp sẵn được {path}: {exc}", flush=True)
    print("Đã nạp xong mô hình của mọi chương.", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, data: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        full = (STATIC / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if not full.is_relative_to(STATIC) or not full.is_file():      # chặn đọc ra ngoài static/
            return self._json(404, {"error": "Không tìm thấy"})
        ctype = mimetypes.guess_type(full.name)[0] or "application/octet-stream"
        if full.suffix == ".js":                                       # registry của Windows đôi khi gán .js thành text/plain
            ctype = "text/javascript"
        self._send(200, full.read_bytes(), ctype + "; charset=utf-8")

    def do_POST(self):
        """400 = dữ liệu vào sai, 404 = không có API, 503 = thiếu tệp mô hình/dữ liệu, 500 = lỗi khác (in ra console)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self.close_connection = True
                return self._json(413, {"error": "Tệp quá lớn (tối đa khoảng 9 MB)."})
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("thân yêu cầu phải là một đối tượng JSON")
            self._json(200, call(urlparse(self.path).path, body))
        except LookupError as exc:
            if isinstance(exc, (KeyError, IndexError)):
                return self._json(400, {"error": f"Dữ liệu không hợp lệ: {exc}"})
            self._json(404, {"error": "Không có API này"})
        except (ValueError, TypeError) as exc:
            self._json(400, {"error": f"Dữ liệu không hợp lệ: {exc}"})
        except FileNotFoundError as exc:
            self._json(503, {"error": f"Thiếu tệp {exc.filename}. Xem RUN.md, mục 5, để tạo lại mô hình và dữ liệu."})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 64                            # mặc định 5: trình duyệt tải nhiều tệp cùng lúc thì Windows từ chối bớt


class V6Server(Server):
    address_family = socket.AF_INET6


def main() -> None:
    for stream in (sys.stdout, sys.stderr):            # console Windows mặc định không in được tiếng Việt
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--open", action="store_true", help="tự mở trình duyệt")
    args = parser.parse_args()
    server = Server(("127.0.0.1", args.port), Handler)
    try:                                               # "localhost" thường trỏ tới ::1 trước
        threading.Thread(target=V6Server(("::1", args.port), Handler).serve_forever, daemon=True).start()
    except OSError:
        pass
    url = f"http://localhost:{args.port}"
    print(f"Demo tiểu luận sẵn sàng tại {url}  (Ctrl+C để dừng)", flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
