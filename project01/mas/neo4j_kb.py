"""Kết nối Neo4j (Aura hoặc local) để RAG của Project 01 truy vấn đồ thị tri thức KB_diabet bằng Cypher.

NÓI ĐƠN GIẢN (đọc phần này trước):
  - Neo4j là "cuốn sổ tay quan hệ": mỗi khái niệm y khoa (vd "Tiền tiểu đường") là một nút, mối liên hệ ("được chẩn đoán bằng") là một mũi tên.
  - Cypher là ngôn ngữ để hỏi Neo4j, giống SQL nhưng cho đồ thị. Ví dụ: MATCH (a)-[:DIAGNOSED_BY]->(b) RETURN a, b = "tìm cặp a, b nối bằng mũi tên DIAGNOSED_BY".
  - File này chỉ làm 1 việc: mở kết nối tới Neo4j rồi chạy 3 câu hỏi Cypher (nạp đồ thị, hỏi láng giềng, hỏi bằng chứng). RAG (mas/kb.py) gọi nó
    để biết "câu hỏi này liên quan khái niệm nào, và đoạn tài liệu nào chứng minh khái niệm đó".
  - Nếu Neo4j hỏng/không có mạng thì file này báo lỗi, KnowledgeBase tự chuyển sang đọc kg.json -> demo không bao giờ chết.

=====================  BẢN ĐỒ FILE (thầy hỏi "RAG nối với KB qua code ở đâu?" thì mở file này)  =====================
Chức năng: lớp mỏng bọc driver `neo4j`. mas/kb.py (KnowledgeBase) gọi các hàm ở đây để:
    - load_graph()  : nạp toàn bộ nút KBNode + cạnh khi khởi động (nguồn thật của đồ thị là Neo4j, kg.json chỉ là bản dự phòng);
    - neighbors()   : mỗi câu hỏi, lấy láng giềng 1 bước của các nút khớp câu hỏi bằng Cypher;
    - evidence()    : mỗi câu hỏi, lấy các đoạn tài liệu (KBPassage) mà nút đó MENTIONS (có kèm nguồn URL/PDF) bằng Cypher;
    - ping()        : kiểm tra kết nối (tối đa ~6 giây) để quyết định dùng Neo4j hay rơi về file.
Nơi kết nối (không bao giờ in mật khẩu), thử lần lượt:
    1. biến môi trường NEO4J_URI / NEO4J_USERNAME|NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE nếu có đặt;
    2. Neo4j chạy trong Docker trên máy (bolt://localhost:7687, cấu hình ở neo4j_db/connect.py) - KG chung của tiểu luận;
    3. file Neo4j-*.txt ở thư mục gốc (Aura tải về, đã chặn trong .gitignore) và backend/.env.
Chế độ chọn bằng biến KB_BACKEND: "auto" (mặc định: thử Neo4j, lỗi thì dùng file), "neo4j" (bắt buộc Neo4j), "file" (chỉ dùng kg.json, không mạng).
Hai lược đồ đồ thị được hỗ trợ (ping() tự nhận ra):
  schema "kb" - KB_diabet riêng của project (do train/build_kg.py sinh vào db_diabet_cypher/, từng đẩy lên Aura):
    (:KBNode {id, label, vi, type, desc, aliases, aliases_en}) -[:IS_A|RAISES_RISK|...]-> (:KBNode)
    (:KBNode)-[:MENTIONS {rank}]->(:KBPassage {id, text, title, section, url, org, source_type})
    (:KBSource {url, title, org, source_type})-[:HAS_PASSAGE]->(:KBPassage)
  schema "core" - KG tiểu đường chung trên Docker (neo4j_db/, nguồn core_kb dựng từ chính kg.json của project):
    (:Concept:Disease|Symptom|RiskFactor|Test|Complication|Recommendation {id:'disease:type2', name, name_vi, description, aliases})
    -[:INCREASES_RISK_OF|HAS_SYMPTOM|DIAGNOSED_BY|...]-> (:Concept);  (:Concept)-[:SUPPORTED_BY]->(:Passage {doc_id, text, url})
    Lớp này dịch tên quan hệ và mã nút về dạng của kg.json ('disease:type2' -> 'type2', HAS_SYMPTOM -> symptom_of) để
    phần còn lại của hệ (kb.py, orchestrator.py) không phải biết đang đọc lược đồ nào.
=====================================================================================================================
"""
from __future__ import annotations

import glob
import os
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONNECT_TIMEOUT = float(os.environ.get("NEO4J_TIMEOUT", "6"))  # giây; quá hạn thì rơi về file để demo không bị treo

# Cạnh giữa các khái niệm của KG chung, dịch về tên quan hệ và chiều mũi tên của kg.json (xem neo4j_db/sources/core_kb.py).
CORE_EDGES = """
MATCH (a:Concept)-[r]->(b:Concept) WHERE NOT a:Measurement AND NOT b:Measurement
WITH split(a.id, ':')[1] AS a, split(b.id, ':')[1] AS b, type(r) AS t
WITH CASE WHEN t IN ['HAS_SYMPTOM', 'HAS_COMPLICATION'] THEN b ELSE a END AS source,
     CASE WHEN t IN ['HAS_SYMPTOM', 'HAS_COMPLICATION'] THEN a ELSE b END AS target,
     CASE t WHEN 'HAS_SYMPTOM' THEN 'symptom_of' WHEN 'HAS_COMPLICATION' THEN 'complication_of'
            WHEN 'INCREASES_RISK_OF' THEN 'raises_risk' WHEN 'MANAGED_BY' THEN 'treated_by'
            WHEN 'MONITORED_BY' THEN 'monitors' WHEN 'TRACKS' THEN 'monitors' WHEN 'REDUCES' THEN 'helps'
            ELSE toLower(t) END AS rel
RETURN source, target, rel ORDER BY source, target, rel"""


def _read_env_file(path: str) -> dict[str, str]:
    """Đọc file dạng KEY=VALUE (bỏ dòng trống và dòng #). Trả {} nếu file không tồn tại."""
    out: dict[str, str] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_config() -> dict[str, str] | None:
    """Gom cấu hình kết nối; trả None nếu thiếu URI hoặc mật khẩu (khi đó KB dùng file).
    Nói đơn giản: địa chỉ + tài khoản + mật khẩu Neo4j không nằm trong code (để không lộ lên git) mà đọc từ file Neo4j-*.txt tải từ Aura.
    Nguồn đọc theo thứ tự, nguồn sau ĐÈ nguồn trước: backend/.env < file Neo4j-*.txt (mới nhất) < biến môi trường."""
    cfg: dict[str, str] = {}
    aura = sorted(glob.glob(os.path.join(ROOT, "Neo4j-*.txt")), key=os.path.getmtime)  # file Aura tải về: file MỚI NHẤT được ưu tiên (instance cũ có thể đã bị xóa)
    for p in [os.path.join(ROOT, "backend", ".env"), *aura, os.path.join(ROOT, "neo4j.txt")]:
        cfg.update(_read_env_file(p))
    if aura:  # tên đăng nhập trong file Aura đi cùng URI/mật khẩu của nó, không để NEO4J_USER cũ trong backend/.env đè lên
        user_in_file = _read_env_file(aura[-1]).get("NEO4J_USERNAME")
        if user_in_file:
            cfg["NEO4J_USER"] = user_in_file
    cfg.update({k: v for k, v in os.environ.items() if k.startswith("NEO4J_")})
    if not cfg.get("NEO4J_URI") or not cfg.get("NEO4J_PASSWORD"):
        return None
    return dict(name="env" if os.environ.get("NEO4J_URI") else "aura", uri=cfg["NEO4J_URI"], user=cfg.get("NEO4J_USER") or cfg.get("NEO4J_USERNAME") or "neo4j",
                password=cfg["NEO4J_PASSWORD"], database=cfg.get("NEO4J_DATABASE") or "neo4j")


def make_driver(cfg: dict[str, str], **kwargs):
    """Tạo driver Neo4j. Với URI mã hóa (neo4j+s / bolt+s) dùng bộ chứng chỉ gốc của gói certifi thay vì kho chứng chỉ Windows, vì Aura hiện ký bằng
    SSL.com mà nhiều máy Windows chưa có root này ("self-signed certificate in certificate chain"). VẪN xác thực chứng chỉ đầy đủ (không dùng +ssc)."""
    from neo4j import GraphDatabase

    uri = cfg["uri"]                      # vd "neo4j+s://xxxx.databases.neo4j.io": "+s" nghĩa là kết nối được mã hóa (TLS)
    scheme, rest = uri.split("://", 1)
    if scheme.endswith("+s"):             # nói đơn giản: giống "ổ khóa https"; ta chỉ đổi nơi lấy danh sách "nhà cấp chứng chỉ tin cậy", KHÔNG tắt kiểm tra
        try:
            import certifi
            from neo4j import TrustCustomCAs

            uri = f"{scheme[:-2]}://{rest}"
            kwargs.update(encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where()))
        except ImportError:  # không có certifi: dùng kho chứng chỉ hệ thống như mặc định
            pass
    return GraphDatabase.driver(uri, auth=(cfg["user"], cfg["password"]), **kwargs)


class Neo4jKB:
    """Một kết nối Neo4j dùng chung; mọi truy vấn đi qua _run() để đếm số lần gọi và lưu câu Cypher cuối (phục vụ demo).
    Nói đơn giản: giống một "quầy hỏi đáp" tới Neo4j. Có 3 câu hỏi chuẩn: load_graph (lấy cả đồ thị), neighbors (ai là láng giềng), evidence (bằng chứng ở đâu)."""

    def __init__(self, cfg: dict[str, str]):
        self.cfg = cfg  # neo4j được nạp lười trong make_driver: máy không cài neo4j vẫn chạy được bằng file
        self.driver = make_driver(cfg, connection_timeout=CONNECT_TIMEOUT, max_connection_lifetime=300,
                                  notifications_min_severity="OFF")   # không in cảnh báo kiểu "nhãn KBNode chưa có" khi dò lược đồ
        self.queries = 0            # số câu Cypher đã chạy từ lúc khởi động
        self.last_cypher = ""       # câu Cypher chạy gần nhất (hiện trong demo)
        self.last_ms = 0.0
        self.schema = "kb"          # "kb" (KBNode) hoặc "core" (KG chung trên Docker); ping() xác định
        self.full_id: dict[str, str] = {}
        self._lock = threading.Lock()

    @property
    def host(self) -> str:
        """Tên máy chủ Neo4j (không gồm mật khẩu) để hiện trong giao diện/ghi chú."""
        return self.cfg["uri"].split("://", 1)[-1]

    def _run(self, cypher: str, **params) -> list[dict]:
        """Chạy một câu Cypher chỉ đọc, trả danh sách dict. Lỗi mạng/xác thực sẽ ném ngoại lệ để KB rơi về file."""
        t0 = time.perf_counter()
        with self.driver.session(database=self.cfg["database"]) as s:
            rows = [r.data() for r in s.run(cypher, **params)]
        with self._lock:
            self.queries += 1
            self.last_cypher, self.last_ms = " ".join(cypher.split()), round((time.perf_counter() - t0) * 1000, 1)
        return rows

    def ping(self) -> None:
        """Kiểm tra kết nối VÀ nhận ra lược đồ: có nút KBNode -> "kb"; có lõi khái niệm tiểu đường (:Concept) -> "core".
        Ném RuntimeError nếu Neo4j không có đồ thị nào trong hai loại để KB dùng file thay thế."""
        if self._run("MATCH (n:KBNode) RETURN count(n) AS c")[0]["c"] > 0:
            self.schema = "kb"
        elif self._run("MATCH (n:Concept {id:'disease:diabetes'}) RETURN count(n) AS c")[0]["c"] > 0:
            self.schema = "core"
        else:
            raise RuntimeError("Neo4j chưa có đồ thị tiểu đường (KBNode hoặc Concept)")

    def load_graph(self) -> tuple[list[dict], list[dict]]:
        """Nạp toàn bộ đồ thị: nút (kèm aliases, aliases_en và id các đoạn bằng chứng theo thứ hạng) và cạnh (source, target, rel viết thường)."""
        if self.schema == "core":
            return self._load_core()
        nodes = self._run(
            "MATCH (n:KBNode) OPTIONAL MATCH (n)-[m:MENTIONS]->(p:KBPassage) "
            "WITH n, p, m ORDER BY m.rank "
            "RETURN n.id AS id, n.label AS label, n.vi AS vi, n.type AS type, n.desc AS desc, "
            "coalesce(n.aliases, []) AS aliases, coalesce(n.aliases_en, []) AS aliases_en, collect(p.id) AS passages ORDER BY id")
        edges = self._run("MATCH (a:KBNode)-[r]->(b:KBNode) RETURN a.id AS source, b.id AS target, toLower(type(r)) AS rel ORDER BY source, target, rel")
        return nodes, edges

    def _load_core(self) -> tuple[list[dict], list[dict]]:
        """Đọc lõi khái niệm của KG chung (lược đồ "core") và dịch về dạng kg.json.
        Nói đơn giản: KG chung gọi nút là 'disease:type2' và cạnh là HAS_SYMPTOM (bệnh -> triệu chứng); project gọi là 'type2' và
        symptom_of (triệu chứng -> bệnh). Câu Cypher dưới đây làm việc "phiên dịch" đó ngay trong Neo4j bằng CASE."""
        nodes = self._run(
            "MATCH (n:Concept) WHERE NOT n:Measurement AND n.id CONTAINS ':' "
            "OPTIONAL MATCH (n)-[:SUPPORTED_BY]->(p:Passage) WITH n, p ORDER BY p.doc_id "
            "RETURN n.id AS full_id, split(n.id, ':')[1] AS id, n.name AS label, coalesce(n.name_vi, n.name) AS vi, "
            "CASE WHEN n:Disease THEN 'condition' WHEN n:Symptom THEN 'symptom' WHEN n:Complication THEN 'complication' "
            "     WHEN n:RiskFactor THEN 'risk_factor' WHEN n:Test THEN 'test' ELSE coalesce(n.kind, 'lifestyle') END AS type, "
            "coalesce(n.description, '') AS desc, coalesce(n.aliases, []) AS aliases, collect(p.doc_id) AS passages ORDER BY id")
        edges = self._run(CORE_EDGES)
        self.full_id = {n["id"]: n.pop("full_id") for n in nodes}
        for n in nodes:
            # core_kb.py ghép aliases = biệt danh tiếng Việt (không dấu) + đúng MỘT chuỗi từ khóa tiếng Anh ở cuối; tách lại như kg.json
            if len(n["aliases"]) >= 2:
                n["aliases"], n["aliases_en"] = n["aliases"][:-1], n["aliases"][-1:]
            else:
                n["aliases_en"] = [n["label"]]
        return nodes, edges

    def _ids(self, ids: list[str]) -> list[str]:
        """Mã nút theo lược đồ đang dùng (lược đồ "core" cần tiền tố 'disease:', 'risk:'...)."""
        return [self.full_id.get(i, i) for i in ids] if self.schema == "core" else ids

    def neighbors(self, ids: list[str]) -> list[str]:
        """Láng giềng 1 bước (cả hai chiều) của các nút `ids`, không trùng, theo thứ tự id.
        Ví dụ: ids=["prediabetes"] -> ["a1c", "fpg", "type2", ...] (các khái niệm nối trực tiếp với "Tiền tiểu đường").
        Cypher: (n)--(m) = "n và m nối nhau bằng BẤT KỲ mũi tên nào, chiều nào"; $ids là tham số truyền vào (an toàn, không ghép chuỗi)."""
        if self.schema == "core":
            rows = self._run("MATCH (n:Concept)--(m:Concept) WHERE n.id IN $ids AND NOT m:Measurement "
                             "RETURN DISTINCT split(m.id, ':')[1] AS id ORDER BY id", ids=self._ids(ids))
        else:
            rows = self._run("MATCH (n:KBNode)--(m:KBNode) WHERE n.id IN $ids RETURN DISTINCT m.id AS id ORDER BY id", ids=ids)
        return [r["id"] for r in rows]

    def evidence(self, ids: list[str]) -> dict[str, list[str]]:
        """Với mỗi nút trong `ids`: danh sách id đoạn tài liệu làm bằng chứng cho nút (MENTIONS / SUPPORTED_BY).
        Ví dụ: ids=["a1c"] -> {"a1c": ["a1c-test:0", "a1c-test:19", "a1c-test:20"]}.
        Đây chính là "dây nối KB -> RAG": khái niệm trong đồ thị trỏ tới đoạn văn thật (web hoặc PDF) làm bằng chứng. RAG dùng nó để cộng điểm cho đoạn đó."""
        if self.schema == "core":
            rows = self._run("MATCH (n:Concept)-[:SUPPORTED_BY]->(p:Passage) WHERE n.id IN $ids "
                             "RETURN split(n.id, ':')[1] AS nid, p.doc_id AS pid ORDER BY nid, pid", ids=self._ids(ids))
        else:
            rows = self._run("MATCH (n:KBNode)-[m:MENTIONS]->(p:KBPassage) WHERE n.id IN $ids "
                             "RETURN n.id AS nid, p.id AS pid ORDER BY nid, m.rank", ids=ids)
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(r["nid"], []).append(r["pid"])
        return out

    def close(self) -> None:
        """Đóng kết nối (gọi khi tắt máy chủ hoặc sau khi chạy demo)."""
        self.driver.close()


def local_config() -> dict[str, str]:
    """Cấu hình Neo4j trong Docker trên máy (KG chung của tiểu luận); mật khẩu cục bộ đọc ở neo4j_db/connect.py hoặc biến môi trường."""
    try:
        from neo4j_db.connect import LOCAL
        cfg = dict(LOCAL)
    except Exception:  # thiếu gói neo4j_db: dùng mặc định của docker-compose
        cfg = dict(uri="bolt://localhost:7687", user="neo4j", password=os.environ.get("NEO4J_LOCAL_PASSWORD", ""), database="neo4j")
    cfg["uri"] = os.environ.get("NEO4J_LOCAL_URI", cfg["uri"])
    return dict(cfg, name="local")


def candidates() -> list[dict[str, str]]:
    """Danh sách nơi thử kết nối theo thứ tự ưu tiên: biến môi trường (nếu có) -> Docker trên máy -> Aura (file Neo4j-*.txt)."""
    cfg = load_config()
    if cfg is not None and cfg["name"] == "env":
        return [cfg]
    out = [local_config()]
    if cfg is not None:
        out.append(cfg)
    return [c for c in out if c.get("password")]


def connect(mode: str | None = None) -> Neo4jKB | None:
    """Tạo kết nối theo KB_BACKEND. file -> None. auto -> Neo4jKB đầu tiên kết nối được và có dữ liệu, không có thì None.
    neo4j -> bắt buộc, mọi nơi đều lỗi thì ném ngoại lệ cuối cùng.
    Nói đơn giản: trả về None nghĩa là "đừng dùng Neo4j, đọc file". Chế độ auto là cầu chì an toàn: có Neo4j thì dùng, không thì dùng file."""
    mode = (mode or os.environ.get("KB_BACKEND", "auto")).lower()
    if mode == "file":
        return None
    error: Exception = RuntimeError("KB_BACKEND=neo4j nhưng không có cấu hình Neo4j (biến môi trường, Docker hoặc file Neo4j-*.txt)")
    for cfg in candidates():
        kb = None
        try:
            kb = Neo4jKB(cfg)
            kb.ping()
            return kb
        except Exception as exc:   # nơi này không dùng được: đóng driver, thử nơi tiếp theo
            error = exc
            if kb is not None:
                kb.driver.close()
    if mode == "neo4j":
        raise error
    return None
