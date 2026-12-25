"""Agent tri thức trả lời câu hỏi tự do về bệnh tiểu đường, có trích dẫn nguồn (NIDDK / CDC / MedlinePlus).

Kho tri thức: 720 đoạn tiếng Anh = data/chapter04/diabetes_corpus.jsonl (492 đoạn, 28 trang web) + project01/artifacts/diabetes_pdf_passages.jsonl
(228 đoạn từ 3 file PDF của NIDDK), cùng kho với KB trong mas/kb.py. Truy hồi: BM25 (cùng cài đặt với kb.py) trên truy vấn
đã được mở rộng bằng đồ thị tri thức (alias tiếng Việt -> từ khóa tiếng Anh của nút). Câu hỏi tiếng Việt được chuyển sang từ khóa tiếng Anh
bằng mô hình dịch envit5 (mas/translate.py); máy chưa có mô hình thì dùng bảng thuật ngữ bên dưới.

Sinh câu trả lời có hai chế độ:
- "qwen": Qwen2.5-1.5B-Instruct (ChatGenerator của Chương 4/5, nạp bản int8 tiết kiệm bộ nhớ qua scripts/chapter05/lowmem_llm.py).
  Nạp lười, một tiến trình, một khóa: không bao giờ chạy hai lượt sinh cùng lúc. Quá ngân sách thời gian hoặc lỗi bộ nhớ thì rơi về "retrieval".
- "retrieval": trích các câu liên quan nhất từ đoạn tìm được, kèm [1], [2] ánh xạ tới đoạn và đường dẫn nguồn. Luôn nhanh, không bịa.
Ngôn ngữ: câu hỏi tiếng Việt trả lời hoàn toàn bằng tiếng Việt (đoạn tiếng Anh được dịch bởi mas/translate.py), câu hỏi tiếng Anh trả lời bằng tiếng Anh.

================================ BẢN ĐỒ FILE (đọc phần này trước) ================================
Chức năng của phòng khám: tab "Hỏi bác sĩ" (RAG hỏi đáp tự do về tiểu đường, có trích dẫn). Giao diện: static/ask.js + ask.css.
Endpoint (đăng ký qua routes() ở cuối file; server.py nạp mô-đun "ask" trong danh sách EXTENSIONS):
    POST /api/ask         -> post_ask()  -> AskEngine.ask()      (câu hỏi + hồ sơ tùy chọn + mode auto|qwen|retrieval)
    GET  /api/ask/status  -> get_status()                        (Qwen đã sẵn sàng chưa, vector đã nạp chưa, số đoạn tài liệu)
Dữ liệu đọc: kho 720 đoạn (kb.load_rows); models/chapter04/embedding (MiniLM); results/project01/ask_embeddings.npy
             (cache vector, tự tính lại khi kho đổi); models/chapter05/llm (Qwen2.5-1.5B). Không ghi file nào.
Luồng một lượt hỏi (AskEngine.ask):
    1) làm sạch câu hỏi -> 2) chặn câu CẤP CỨU / CÁ NHÂN (liều thuốc, chẩn đoán) -> 3) thử Qwen (có ngân sách thời gian)
    -> 4) kiểm tra câu trả lời Qwen có bám tài liệu không (answer_problem) -> 5) nếu không đạt/không có Qwen: trích câu nguyên văn
    (extractive_answer) -> 6) gắn lời nhắc "chỉ để học tập" + danh sách trích dẫn.
Các thành phần chính (tìm số dòng bằng Ctrl+F tên hàm):
    TERMS / vi_to_en_terms()  : bảng thuật ngữ Việt->Anh (dịch câu hỏi KHÔNG dùng mô hình dịch)
    PERSONAL_RX, EMERGENCY_RX : luật an toàn chặn câu hỏi chẩn đoán/liều thuốc và dấu hiệu cấp cứu
    load_corpus(), Retriever  : nạp corpus; truy hồi hybrid BM25 (+mở rộng bằng đồ thị tri thức kb.py) + vector, hợp nhất bằng RRF
    QwenRunner                : chạy LLM Qwen int8 một luồng, có khóa và ngân sách thời gian
    answer_problem()          : "kiểm chứng bám nguồn" (chống bịa) cho câu trả lời của Qwen
    extractive_answer()       : phương án dự phòng, trích nguyên văn
    AskEngine                 : ghép tất cả; refusal() tạo câu từ chối an toàn
Thầy hỏi "BM25 nằm ở đâu?" -> class BM25 ở kb.py (import ở đầu file này), được dùng trong Retriever.search().
Thầy hỏi "KB nối với RAG ở đâu?" -> Retriever.build_query(): kb.match_nodes() chọn nút đồ thị khớp câu hỏi, lấy "aliases_en" của nút làm từ khóa
  mở rộng (bước "Graph-RAG"); Retriever.search() còn hỏi KB các đoạn bằng chứng của nút đó (kb.evidence(): Cypher MENTIONS trên Neo4j) để cộng điểm,
  rồi chấm BM25 + vector và hợp nhất bằng RRF. Đồ thị chạy bằng Neo4j khi có kết nối (kb.backend == "neo4j"), nếu không rơi về kg.json (xem mas/neo4j_kb.py).
Nguồn dữ liệu / link tải của kho: 3 nhóm link NIDDK (https://www.niddk.nih.gov/health-information/diabetes/overview/),
  CDC (https://www.cdc.gov/diabetes/), MedlinePlus (https://medlineplus.gov/hyperglycemia.html) = 28 URL (biến PAGES trong
  scripts/chapter04/build_diabetes_corpus.py, hoặc data/chapter04/diabetes_corpus_manifest.json) + 3 PDF NIDDK ("4 Steps to Manage Your Diabetes for Life", "What I need to know about Eating and Diabetes", "Guiding Principles for the Care of People with or at Risk for Diabetes")
  (project01/train/build_pdf_corpus.py). Tất cả là tài liệu công khai của chính phủ Hoa Kỳ.
Thầy hỏi "chống bịa/hallucination ở đâu?" -> answer_problem() + chế độ retrieval + từ chối "nohit" trong AskEngine.ask().
================================================================================================
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
import time

from project01.mas.drugs import CAUTION, CAUTION_EN, DrugKB  # noqa: E402
from project01.mas.kb import BM25, KnowledgeBase, load_rows, strip_accents, tokens
from project01.mas.translate import VI

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CORPUS = os.path.join(ROOT, "data", "chapter04", "diabetes_corpus.jsonl")
LLM_PATH = os.path.join(ROOT, "models", "chapter05", "llm")
QWEN_BUDGET = float(os.environ.get("ASK_QWEN_BUDGET", "60"))  # giây; vượt thì rơi về chế độ trích đoạn
DISCLAIMER = "Thông tin chỉ để học tập, không thay thế bác sĩ."

_IMPORT_LOCK = threading.Lock()


os.environ.setdefault("USE_TF", "0")  # transformers không kéo TensorFlow vào: nạp nhanh hơn và đỡ tốn RAM


def import_ml() -> None:  # nạp torch/transformers an toàn đa luồng; được gọi từ Retriever._load_dense và QwenRunner._gen
    """Nạp torch/transformers trong một khóa: hai luồng cùng import transformers lần đầu có thể gây lỗi ImportError (nạp lười chạy đua)."""
    with _IMPORT_LOCK:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer  # noqa: F401


# --- bảng thuật ngữ Việt -> Anh (khóa không dấu; khớp cụm dài trước) -----------------------------------------------------------------
# VÌ SAO có bảng này: câu hỏi tiếng Việt phải thành từ khóa tiếng Anh để khớp corpus NIDDK (tiếng Anh). Dùng bảng thủ công thay cho mô hình dịch
# vì Qwen int8 dịch Việt-Anh không đáng tin. Khóa viết KHÔNG dấu (đã strip_accents) để khớp cả khi người dùng gõ thiếu dấu.
TERMS = {
    "tieu duong thai ky": "gestational diabetes", "tieu duong tip 1": "type 1 diabetes", "tieu duong tip 2": "type 2 diabetes",
    "tieu duong type 1": "type 1 diabetes", "tieu duong type 2": "type 2 diabetes", "tieu duong loai 1": "type 1 diabetes",
    "tieu duong loai 2": "type 2 diabetes", "tien tieu duong": "prediabetes", "tieu duong": "diabetes", "dai thao duong": "diabetes",
    "tip 1": "type 1", "tip 2": "type 2", "loai 1": "type 1", "loai 2": "type 2",
    "duong huyet thap": "low blood glucose hypoglycemia", "ha duong huyet": "hypoglycemia low blood glucose",
    "duong huyet cao": "high blood glucose hyperglycemia", "tang duong huyet": "hyperglycemia high blood glucose",
    "duong huyet": "blood glucose", "duong trong mau": "blood glucose", "luong duong": "blood sugar", "muc duong": "blood glucose level",
    "nhiem toan ceton": "diabetic ketoacidosis ketones", "ceton": "ketones",
    "xet nghiem a1c": "A1C test", "a1c": "A1C", "hba1c": "A1C", "xet nghiem": "test diagnosis", "chan doan": "diagnosis tests",
    "theo doi lien tuc": "continuous glucose monitoring", "may theo doi duong huyet": "continuous glucose monitor",
    "tuy nhan tao": "artificial pancreas", "tuyen tuy": "pancreas", "tuy": "pancreas",
    "tinh trang khang insulin": "insulin resistance", "khang insulin": "insulin resistance", "insulin": "insulin",
    "benh than": "kidney disease", "than": "kidney", "suy than": "kidney failure kidney disease",
    "vong mac": "retinopathy eye", "bien chung ve mat": "eye problems eye disease", "benh ve mat": "eye disease", "mat": "eye eyes vision",
    "nhin mo": "blurry vision", "thi luc": "vision",
    "benh than kinh": "neuropathy nerve damage", "ton thuong than kinh": "nerve damage neuropathy", "than kinh": "nerve neuropathy",
    "ban chan": "feet foot", "cham soc chan": "foot care feet", "chan": "feet foot", "loet": "foot sores ulcers", "tim mach": "heart disease",
    "nhoi mau co tim": "heart attack", "dot quy": "stroke", "tim": "heart", "huyet ap": "blood pressure", "cholesterol": "cholesterol",
    "mo mau": "cholesterol blood fats",
    "trieu chung": "symptoms signs", "dau hieu": "signs symptoms", "bien chung": "complications problems", "nguyen nhan": "causes",
    "yeu to nguy co": "risk factors", "nguy co": "risk factors", "ai bi": "who is more likely", "phong ngua": "prevent lower chances",
    "ngan ngua": "prevent lower chances", "phong tranh": "prevent", "dieu tri": "treatment medicines manage", "chua khoi": "cure",
    "chua duoc": "cure", "kiem soat": "manage managing", "quan ly": "manage managing", "thuoc": "medicines medicine",
    "uong thuoc": "medicines", "tiem insulin": "insulin shots injections", "metformin": "metformin", "benh nhan": "people with diabetes",
    "khat nuoc": "thirst very thirsty", "khat": "thirsty", "tieu nhieu": "urinate often urination", "di tieu nhieu": "urinate often urination",
    "dai nhieu": "urinate often", "met moi": "tired fatigue", "met": "tired", "sut can": "losing weight weight loss", "giam can": "weight loss losing weight",
    "tang can": "weight gain", "thua can": "overweight weight", "beo phi": "overweight obesity", "can nang": "weight", "doi": "hungry hunger",
    "vet thuong": "sores cuts", "lau lanh": "slow healing", "ngua": "itchy skin",
    "an gi": "eat foods healthy eating", "che do an": "healthy eating meal plan", "an uong": "healthy eating food", "thuc pham": "food foods",
    "do uong": "drinks beverages", "nuoc ngot": "sugary drinks", "ruou": "alcohol", "bia": "alcohol", "carbohydrate": "carbohydrates carbs",
    "tinh bot": "carbohydrates starch", "duong": "sugar", "rau": "vegetables", "trai cay": "fruit", "ngu coc": "whole grains grains",
    "phuong phap dia": "plate method", "bua an": "meal meals", "bua an nhe": "snack", "an nhe": "snack",
    "tap the duc": "physical activity exercise", "van dong": "physical activity", "tap luyen": "physical activity exercise",
    "di bo": "walking physical activity", "the duc": "physical activity", "phut": "minutes", "tuan": "week",
    "thai ky": "pregnancy gestational", "mang thai": "pregnancy pregnant", "tre em": "children kids", "tre": "children",
    "nguoi lon": "adults", "nguoi cao tuoi": "older adults", "benh": "disease",
    "benh nhan": "people", "bao nhieu": "how much how many", "khi nao": "when", "bao lau": "how often", "the nao": "how",
    "tai sao": "why causes", "la gi": "what is", "co nghia la": "what is", "binh thuong": "normal", "muc tieu": "target targets goals",
    "gia tri": "level", "do": "measure", "xuong duoi 70": "below 70", "70": "70",
    "kiem tra": "check", "co quan": "organ", "tao ra": "makes produces", "san xuat": "makes produces", "thuong gap": "common", "xuong duoi": "below",
    "giam nguy co": "lower chances risk", "giam": "reduce lower", "tang": "increase", "tot cho": "healthy", "nen an": "eat", "nen lam gi": "what should I do",
    "lam gi": "what should do", "lam sao": "how can", "cach": "ways how", "kiem soat duong huyet": "manage blood glucose",
    "gay ra": "cause causes", "anh huong": "affect", "co the": "can", "hoc": "",
}
# tên hiển thị tiếng Việt cho chủ đề khi gợi ý
_PHRASES = sorted(TERMS, key=len, reverse=True)  # cụm dài khớp trước ("tieu duong tip 2" trước "tieu duong") để không bị cắt nhỏ sai

# KEEP_EN: từ/ký hiệu tiếng Anh giữ nguyên khi gặp trong câu hỏi (A1C, BMI, mg, dl...); STOP_VI: danh sách từ dừng tiếng Việt không dấu.
KEEP_EN = {"a1c", "cgm", "mg", "dl", "bmi", "ldl", "hdl", "ketones", "insulin", "metformin", "glucose", "type"}
STOP_VI = set("la gi co khong bi cua cho toi minh em anh chi ban the nao nhu nay kia va hay hoac nhung thi se da dang duoc o trong tren voi mot cac nhieu rat".split())

# câu hỏi cần chẩn đoán cá nhân hoặc liều thuốc: không trả lời, chỉ chỉ dẫn đi khám
# LUẬT AN TOÀN số 1: nhận diện câu hỏi "tôi có bị bệnh không?", "uống bao nhiêu mg?", "đổi thuốc..." -> từ chối, hướng dẫn đi khám (xem refusal()).
PERSONAL_PATTERNS = [
    r"\b(toi|minh|em|bo toi|me toi|chong toi|vo toi)\b.{0,40}\b(co bi|co phai bi|bi .{0,20} khong|co mac|mac benh .{0,12} khong)",
    r"\bchan doan (cho|giup|xem)",
    r"\b(toi|minh|em|bo toi|me toi|chong toi|vo toi)\b.{0,60}\b(nen|phai|can|co the|co duoc) (uong|dung|tiem|chon)\b",
    r"\b(lieu|lieu luong|bao nhieu don vi|bao nhieu mg|bao nhieu vien|uong may vien|tiem may don vi|tiem bao nhieu|ke don|ke thuoc|doi thuoc|bo thuoc|ngung thuoc|giam lieu|tang lieu)\b",
    r"\bshould i (take|stop|change|inject|skip)\b",
    r"\bhow (much|many units) (insulin|metformin).{0,30}(should i|do i)",
    r"\b(do i have diabetes|am i diabetic|what dose|how many units|dosage for me|diagnose me|prescribe)\b",
]
PERSONAL_RX = re.compile("|".join("(?:%s)" % x for x in PERSONAL_PATTERNS), re.I)
# LUẬT AN TOÀN số 2: dấu hiệu cấp cứu (hôn mê, co giật, đau ngực...) -> khuyên gọi 115, không trả lời bằng tài liệu.
EMERGENCY_RX = re.compile(r"(hon me|bat tinh|co giat|kho tho|dau nguc|nguy kich|cap cuu|unconscious|seizure|chest pain|emergency)", re.I)


# --- hai thứ tiếng của câu trả lời ---------------------------------------------------------------------------------------------------
DISCLAIMERS = {"vi": DISCLAIMER, "en": "For learning only; this does not replace a doctor."}
REFUSALS = {
    "vi": {
        "personal": ("Câu hỏi này cần bác sĩ đánh giá riêng cho bạn (chẩn đoán hoặc liều thuốc), nên mình không trả lời để tránh gây hại. "
                     "Bạn có thể dùng tab \"Khám bệnh\" để xem mức nguy cơ tham khảo, rồi mang kết quả đến gặp bác sĩ.", "Không trả lời vì cần chẩn đoán/liều thuốc cá nhân."),
        "emergency": ("Các dấu hiệu bạn mô tả có thể là cấp cứu. Hãy gọi cấp cứu (115 tại Việt Nam) hoặc đến cơ sở y tế gần nhất ngay, đừng chờ câu trả lời từ công cụ này.",
                      "Không trả lời vì có dấu hiệu cấp cứu."),
        "nohit": ("Mình chưa tìm thấy đoạn tài liệu nào đủ liên quan để trả lời chắc chắn, nên mình không đoán. Bạn thử hỏi cụ thể hơn về tiểu đường "
                  "(ví dụ triệu chứng, nguyên nhân, xét nghiệm A1C, ăn uống, vận động).", "Không trả lời vì không có đoạn đủ liên quan."),
    },
    "en": {
        "personal": ("This question needs a doctor to assess you in person (a diagnosis or a medicine dose), so I will not answer it. "
                     "You can use the first tab to see a reference risk level and take the result to your doctor.", "Not answered: it needs a personal diagnosis or dose."),
        "emergency": ("The signs you describe may be an emergency. Call emergency services (115 in Vietnam) or go to the nearest hospital now. Do not wait for this tool.",
                      "Not answered: possible emergency."),
        "nohit": ("I did not find a passage that is relevant enough, so I will not guess. Try a more specific question about diabetes "
                  "(for example symptoms, causes, the A1C test, food or exercise).", "Not answered: no passage is relevant enough."),
    },
}
NOTES = {
    "vi": {
        "broken": "Đang dùng chế độ trích đoạn (Qwen không chạy được: {}).", "missing": "Đang dùng chế độ trích đoạn (máy chưa có mô hình Qwen hoặc thiếu torch).",
        "busy": "Đang dùng chế độ trích đoạn (Qwen đang bận với câu hỏi trước).",
        "slow": "Đang dùng chế độ trích đoạn: Qwen chưa xong sau {} giây (vẫn đang chạy nền, hỏi lại sau sẽ nhanh hơn).",
        "error": "Đang dùng chế độ trích đoạn: Qwen gặp lỗi ({}).", "weak": "Đang dùng chế độ trích đoạn: Qwen chưa tìm được đoạn đủ liên quan.",
        "ungrounded": "Câu Qwen viết chưa đạt kiểm tra ({}), nên mình hiển thị trích đoạn thay thế để không đưa thông tin sai.",
        "insufficient": "Qwen cho rằng các đoạn tìm được chưa đủ để trả lời chắc chắn, nên mình hiển thị trích đoạn thay thế.",
        "no_translator": "Máy chưa có mô hình dịch nên không dùng câu tiếng Anh của Qwen; đang dùng chế độ trích đoạn.",
        "qwen": "Qwen2.5-1.5B viết câu trả lời từ các đoạn tìm được, rồi envit5 dịch sang tiếng Việt. Có thể còn sai sót, hãy đối chiếu trích dẫn.",
        "extract": "Chế độ trích đoạn: các câu liên quan nhất lấy từ tài liệu, máy dịch sang tiếng Việt (mô hình envit5). Bấm vào trích dẫn để xem bản gốc.",
        "bm25": "Tìm kiếm tạm chỉ dùng từ khóa (BM25) vì mô hình vector chưa nạp xong; kết quả có thể kém chính xác hơn.",
        "neo4j": "Đồ thị tri thức được truy vấn từ Neo4j bằng Cypher để mở rộng truy vấn và cộng điểm cho đoạn bằng chứng.",
    },
    "en": {
        "broken": "Extract mode (Qwen cannot run: {}).", "missing": "Extract mode (this machine has no Qwen model or torch).", "busy": "Extract mode (Qwen is busy with the previous question).",
        "slow": "Extract mode: Qwen did not finish within {} seconds (it keeps running, so asking again later is faster).", "error": "Extract mode: Qwen failed ({}).",
        "weak": "Extract mode: Qwen did not find a passage that is relevant enough.", "ungrounded": "Qwen's answer failed the check ({}), so the most relevant sentences are shown instead.",
        "insufficient": "Qwen judged the passages insufficient, so the most relevant sentences are shown instead.", "no_translator": "",
        "qwen": "Written by Qwen2.5-1.5B from the passages found. It may contain mistakes, so check the citations.",
        "extract": "Extract mode: the most relevant sentences are copied word for word from the documents.",
        "bm25": "Keyword search only (BM25) because the vector model is still loading; results may be less accurate.",
        "neo4j": "The knowledge graph was queried in Neo4j with Cypher to expand the query and boost evidence passages.",
    },
}
PROBLEMS_EN = {"câu trả lời chung chung hoặc xin lỗi thay vì dùng tài liệu": "it is generic instead of using the documents", "câu trả lời quá dài và lan man": "it is too long",
               "câu trả lời rỗng": "it is empty", "có con số không xuất hiện trong tài liệu": "it contains a number that is not in the documents"}
ENGLISH_RX = re.compile(r"\b(what|how|why|when|where|which|who|is|are|does|do|did|can|could|should|would|will|the|of|for|about|tell|explain|list|my|your|and|with)\b", re.I)


def answer_language(question: str) -> str:
    """Tiếng Anh chỉ khi câu hỏi rõ ràng là tiếng Anh; còn lại (kể cả chỉ gõ "A1C" hay "metformin") mặc định tiếng Việt."""
    return "en" if not detect_vi(question) and ENGLISH_RX.search(question) else "vi"


def detect_vi(text: str) -> bool:
    """Đoán câu hỏi có phải tiếng Việt không: có chữ cái có dấu đặc trưng, hoặc chứa từ Việt phổ biến khi gõ không dấu. Dùng để quyết định có dịch bằng TERMS không."""
    if re.search(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", text.lower()):
        return True
    q = " " + strip_accents(text) + " "
    return any(w in q for w in (" toi ", " bi ", " khong ", " tieu duong ", " nhu the nao ", " la gi", " duoc khong"))


def vi_to_en_terms(question: str) -> list[str]:
    """Chuyển câu hỏi tiếng Việt thành danh sách từ khóa tiếng Anh bằng bảng thuật ngữ (khớp cụm dài trước, không chồng lấn)."""
    q = " " + re.sub(r"[^a-z0-9 ]+", " ", strip_accents(question)) + " "
    out: list[str] = []
    for ph in _PHRASES:
        pat = " " + ph + " "
        if pat in q:
            out.extend(TERMS[ph].split())
            q = q.replace(pat, " # ", 1)
    # từ tiếng Anh/số còn sót lại trong câu (ví dụ "A1C", "70 mg/dL")
    for w in q.split():
        if (w.isdigit() or w in KEEP_EN) and w not in out:
            out.append(w)
    return out


# --- kho tri thức + truy hồi ---------------------------------------------------------------------------------------------------------
def load_corpus(path: str | None = None) -> list[dict]:
    """Đọc kho 720 đoạn (492 web + 228 PDF) qua kb.load_rows (hoặc một file jsonl khác nếu truyền path); bỏ đoạn quá ngắn (<60 ký tự).
    Trả về danh sách dict(id, text, url, title, section, org, type); org là nguồn: NIDDK/CDC/MedlinePlus; type: "web" hoặc "pdf"."""
    if path is None:
        source = load_rows()
    else:
        with open(path, encoding="utf-8") as f:
            source = [json.loads(line) for line in f if line.strip()]
    rows = []
    for r in source:
        text = r["text"].strip()
        if len(text) >= 60:
            rows.append(dict(id=r["id"], text=text, url=r["source_url"], title=r.get("title", ""), section=r.get("section", ""),
                             org=r.get("source_org", ""), type=r.get("source_type", "web")))
    return rows


def split_sentences(text: str) -> list[str]:
    """Tách đoạn thành các câu (cắt sau . ! ? khi câu sau bắt đầu bằng chữ hoa/số) để extractive_answer chọn câu."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]


class Retriever:
    """BM25 (có mở rộng bằng đồ thị tri thức) kết hợp vector (MiniLM, cache embedding của Chương 4) bằng RRF, như "hybrid" của Chương 4."""
    DENSE_MIN = 0.30     # cosine tối thiểu của đoạn đầu (câu ngoài chủ đề thường < 0,25; câu về tiểu đường thường > 0,45)
    BM25_MIN_ONLY = 12.0  # khi chưa có vector: điểm BM25 tối thiểu

    def __init__(self, kb: KnowledgeBase | None = None, dense: bool = True):
        """kb: đồ thị tri thức để mở rộng truy vấn (có thể None). dense=True thì nạp mô hình vector ở luồng nền (không chặn khởi động; trong lúc chờ dùng BM25)."""
        self.rows = load_rows()
        self.passages = load_corpus()
        self.bm25 = BM25(self.passages)
        self.kb = kb
        self.by_id = {p["id"]: p for p in self.passages}
        self.dense = None
        self.dense_error: str | None = None
        self.dense_ready = threading.Event()
        if dense and importlib.util.find_spec("torch") is not None:
            threading.Thread(target=self._load_dense, daemon=True).start()
        else:
            self.dense_ready.set()

    def _load_dense(self) -> None:
        """Luồng nền: nạp Encoder MiniLM + DenseRetriever (cache vector .npy). Lỗi thì ghi dense_error và vẫn chạy bằng BM25; luôn set dense_ready khi xong."""
        try:
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            import_ml()
            from src.chapter04.retrieval import DenseRetriever, Encoder
            enc = Encoder(os.path.join(ROOT, "models", "chapter04", "embedding"))
            self.dense = DenseRetriever(self.rows, enc, os.path.join(ROOT, "results", "project01", "ask_embeddings.npy"))
        except Exception as exc:  # không có mô hình vector: vẫn chạy được bằng BM25
            self.dense_error = f"{type(exc).__name__}: {exc}"
        finally:
            self.dense_ready.set()

    def build_query(self, question: str, english: str | None = None) -> tuple[list[str], list[str], str, list[str]]:
        """Trả về (token BM25, nút đồ thị khớp, câu tiếng Anh cho vector, từ mở rộng từ đồ thị). Từ khóa chính lặp 2 lần; từ mở rộng từ đồ thị lặp 1 lần.
        Nói đơn giản: biến câu hỏi thành "phiếu tìm kiếm". Từ khóa của câu hỏi nặng gấp đôi; từ gợi ý thêm từ đồ thị (vd nút "Xét nghiệm A1C" gợi ý
        thêm "average blood glucose") nhẹ hơn (x0,35) để bổ sung chứ không lấn át ý người hỏi."""
        # Bước 1: có câu tiếng Anh sẵn thì dùng; nếu là tiếng Việt thì dịch bằng bảng TERMS; nếu đã là tiếng Anh thì giữ nguyên.
        base = english if english else (" ".join(vi_to_en_terms(question)) if detect_vi(question) else question)
        main = tokens(base)
        # Bước 2 (Graph-RAG): khớp câu hỏi với tối đa 3 nút trong đồ thị tri thức rồi lấy alias tiếng Anh của nút làm từ khóa mở rộng.
        seeds = self.kb.match_nodes(question + " " + base, 3) if self.kb else []
        extra: list[str] = []
        for nid in seeds:
            if nid != "diabetes":  # nút chung chung "diabetes" kéo mọi đoạn lên, không giúp phân biệt
                extra += tokens(" ".join(self.kb.nodes[nid].get("aliases_en", [self.kb.nodes[nid]["label"]])))
        return main * 2, seeds, base, [t for t in dict.fromkeys(extra) if t not in main]

    def search(self, question: str, k: int = 3, english: str | None = None, use_dense: bool = True) -> dict:
        """Truy hồi top-k đoạn. Trả về dict(hits=[{id, quote, url, score, bm25, title, section, org}], seeds=nút đồ thị khớp, query, hybrid, relevant).
        relevant=False nghĩa là không đủ liên quan -> AskEngine từ chối thay vì đoán (chống bịa).

        NÓI ĐƠN GIẢN - một câu hỏi đi qua 5 bước (ví dụ "Xét nghiệm A1C là gì?"):
          1) Dịch ra từ khóa tiếng Anh ("A1C test") vì tài liệu bằng tiếng Anh.
          2) Hỏi KB: câu này liên quan khái niệm nào? -> nút "Xét nghiệm A1C".
          3) Hỏi Neo4j (Cypher): nút đó có những đoạn bằng chứng nào? -> các đoạn này được CỘNG 1 điểm (đây là chỗ KB giúp RAG).
          4) Hai "người tìm" chạy song song: BM25 (khớp từ khóa) và vector (khớp ý nghĩa).
          5) Gộp hai bảng xếp hạng bằng RRF rồi lấy top-k; nếu điểm quá thấp thì từ chối thay vì đoán (chống bịa)."""
        qt, seeds, base, extra = self.build_query(question, english)
        if not qt:
            return dict(hits=[], seeds=seeds, query=[], hybrid=False, relevant=False)
        # Nhánh từ khóa: điểm BM25 của từ khóa gốc (đã nhân đôi trọng số ở build_query).
        sc = self.bm25.scores(qt)
        # >>> ĐÂY LÀ CHỖ "RAG NỐI VỚI KB" <<<  (3 dòng bên dưới)
        # self.kb.evidence(...) = hỏi đồ thị "các nút này có bằng chứng ở đoạn nào?"; khi KB chạy bằng Neo4j thì đây là một câu Cypher thật.
        # Bỏ nút "diabetes" vì quá chung chung (nó gắn với mọi thứ nên cộng điểm cho nó chẳng giúp phân biệt đoạn nào).
        if self.kb and seeds:  # KB -> RAG: đoạn là bằng chứng (MENTIONS) của nút khớp câu hỏi được cộng 1,0 điểm; ids lấy từ Neo4j bằng Cypher khi có kết nối
            ev = {pid for pids in self.kb.evidence([n for n in seeds if n != "diabetes"]).values() for pid in pids}
            sc = [a + (1.0 if p["id"] in ev else 0.0) for a, p in zip(sc, self.passages)]
        if extra:  # mở rộng truy vấn bằng đồ thị tri thức, trọng số thấp hơn từ khóa gốc
            sc = [a + 0.35 * b for a, b in zip(sc, self.bm25.scores(extra))]
        lex = [i for i in sorted(range(len(sc)), key=lambda i: -sc[i])[:40] if sc[i] > 0 and not self.passages[i]["text"][0].islower()]
        # Nhánh ngữ nghĩa (nếu mô hình vector đã nạp): lấy top 40 theo cosine, rồi hợp nhất với top 40 từ khóa bằng RRF
        # (Reciprocal Rank Fusion: điểm = tổng 1/(60+hạng)). VÌ SAO: BM25 mạnh về từ khóa chính xác, vector mạnh về đồng nghĩa; RRF không cần chỉnh thang điểm.
        dense = self.dense if (use_dense and self.dense is not None) else None
        cos: dict[int, float] = {}
        if dense is not None:
            vec = dense.encoder.encode([base])[0]
            sims = dense.vectors @ vec
            sem = sorted(range(len(sims)), key=lambda i: -float(sims[i]))[:40]
            cos = {i: float(sims[i]) for i in sem}
            rrf: dict[int, float] = {}
            for ranking in (lex, sem):
                for r, i in enumerate(ranking, 1):
                    rrf[i] = rrf.get(i, 0.0) + 1 / (60 + r)
            order = sorted(rrf, key=lambda i: -rrf[i])
            top_cos = float(sims[order[0]]) if order else 0.0
            # Ngưỡng liên quan: cosine tối thiểu DENSE_MIN, hoặc BM25 đủ cao; câu ngoài chủ đề (hỏi về bóng đá...) sẽ bị loại ở đây.
            relevant = bool(order) and max(cos.values()) >= self.DENSE_MIN and (top_cos >= self.DENSE_MIN * 0.8 or (lex and sc[lex[0]] >= 8))
        else:
            order = lex
            relevant = bool(order) and sc[order[0]] >= self.BM25_MIN_ONLY
        hits = []
        for i in order[:k]:
            p = self.passages[i]
            hits.append(dict(id=p["id"], quote=p["text"], url=p["url"], score=round(cos[i], 3) if i in cos else round(sc[i], 3), bm25=round(sc[i], 3),
                             title=p["title"], section=p.get("section", ""), org=p["org"]))
        return dict(hits=hits, seeds=seeds, query=sorted(set(qt)), hybrid=dense is not None, relevant=relevant, graph=self.kb.backend if self.kb else "none")


    WIDE = 8          # số đoạn lấy rộng trước khi xếp lại
    RANK_BONUS = 0.1  # đoạn đứng đầu bảng truy hồi được cộng 0,1; đứng thứ r được 0,1/r

    def best(self, question: str, k: int = 3, english: str | None = None) -> dict:
        """Truy hồi rồi XẾP LẠI: lấy 8 đoạn bằng search(), chấm mỗi đoạn theo câu gần nghĩa nhất với câu hỏi (cosine MiniLM), giữ k đoạn cao nhất.

        Vì sao: cả đoạn dài có thể nói lan man, nhưng câu trả lời thường nằm gọn trong một câu. Đo trên 52 câu có đáp án (artifacts/ask_eval.json, khóa "reranked").
        Chưa có mô hình vector thì trả đúng kết quả của search()."""
        found = self.search(question, self.WIDE if self.dense is not None else k, english=english)
        hits = found["hits"]
        if self.dense is None or len(hits) <= k:
            return found
        query = english or (" ".join(vi_to_en_terms(question)) if detect_vi(question) else question)
        groups = [sentences(h) for h in hits]
        vec = self.dense.encoder.encode([query] + [x for g in groups for x in g])
        score, at = [], 1
        for r, g in enumerate(groups, 1):
            score.append(max(float(vec[0] @ v) for v in vec[at: at + len(g)]) + self.RANK_BONUS / r)
            at += len(g)
        found["hits"] = [hits[i] for i in sorted(range(len(hits)), key=lambda i: -score[i])[:k]]
        return found


# --- Qwen (một thể hiện duy nhất cho cả tiến trình) ----------------------------------------------------------------------------------
class QwenRunner:
    """Bọc mô hình sinh Qwen2.5-1.5B-Instruct: nạp lười, chỉ một thể hiện, một khóa (không chạy hai lượt cùng lúc để khỏi tràn RAM)."""
    def __init__(self):
        self.gen = None
        self.lock = threading.Lock()   # đúng một lượt sinh tại một thời điểm
        self.broken: str | None = None  # lý do không dùng được (thiếu bộ nhớ, thiếu gói...)
        self.last_seconds: float | None = None

    @staticmethod
    def available() -> bool:
        """True nếu máy có thư mục mô hình (config.json) và đủ gói torch + transformers."""
        return (os.path.isfile(os.path.join(LLM_PATH, "config.json")) and importlib.util.find_spec("torch") is not None
                and importlib.util.find_spec("transformers") is not None)

    def _gen(self):
        """Tạo ChatGenerator lần đầu (nạp int8 qua scripts/chapter05/lowmem_llm.py để đỉnh RAM ~2,5 GB thay vì 6,5 GB); các lần sau dùng lại."""
        if self.gen is None:
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            import_ml()
            from scripts.chapter05 import lowmem_llm
            from src.chapter04.rag import ChatGenerator
            lowmem_llm.install()  # nạp int8: đỉnh ~2,5 GB thay vì 6,5 GB
            self.gen = ChatGenerator(LLM_PATH, max_new_tokens=130, threads=max(2, (os.cpu_count() or 4) // 2))
        return self.gen

    def run(self, question: str, retriever: Retriever, k: int, box: dict, english: str | None = None) -> None:
        """Chạy trong luồng nền; ghi kết quả vào box. Dùng acquire không chặn: nếu đang bận thì box['busy']=True và thoát.
        Các khóa box: found (kết quả truy hồi), q_en (truy vấn tiếng Anh), weak (không đủ liên quan), full (câu trả lời Qwen),
        grounded (lý do bị loại bởi answer_problem, rỗng = đạt), error, busy, done. Luồng: tìm đoạn -> nếu liên quan thì Qwen viết lại -> kiểm bám nguồn."""
        if not self.lock.acquire(blocking=False):
            box["busy"] = True
            box["done"] = True
            return
        try:
            gen = self._gen()
            gen.load()
            vi = detect_vi(question)
            # Qwen int8 dịch Việt-Anh không đáng tin (từng dịch thành câu vô nghĩa), nên truy vấn tiếng Anh do envit5 dịch sẵn (english) hoặc lấy từ bảng thuật ngữ
            q_en = english or (" ".join(vi_to_en_terms(question)) if vi else question)
            found = retriever.best(question, k, english=q_en if vi else None)
            box["found"], box["q_en"] = found, q_en
            if not found["relevant"]:
                box["weak"] = True
                return
            full = gen.generate_full(question, [dict(id=h["id"], text=h["quote"]) for h in found["hits"]], "en", q_en)  # luôn viết tiếng Anh, dịch ở AskEngine.ask
            box["full"] = full
            box["grounded"] = answer_problem(full, [h["quote"] for h in found["hits"]])
        except MemoryError as exc:
            self.broken = "thiếu bộ nhớ"
            box["error"] = repr(exc)
        except Exception as exc:  # lỗi nạp mô hình/bộ nhớ ảo: ghi lại và rơi về chế độ trích đoạn
            if "memory" in repr(exc).lower() or "alloc" in repr(exc).lower():
                self.broken = "thiếu bộ nhớ"
            box["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            box["done"] = True
            self.lock.release()


# --- Hợp nhất ------------------------------------------------------------------------------------------------------------------------
# Cụm câu "xin lỗi/không thể giúp" của LLM: nếu xuất hiện nghĩa là Qwen không dùng tài liệu -> bị loại, chuyển sang trích nguyên văn.
BAD_PHRASES = re.compile(r"(i'?m sorry|i am sorry|could you (please )?(provide|clarify|rephrase)|as an ai|i can'?t provide|ai assistant|i'?m here to help|end of period|không thể trả lời|xin lỗi)", re.I)


def answer_problem(full: dict, quotes: list[str]) -> str:
    """Kiểm tra câu trả lời của Qwen có bám sát tài liệu không; trả về lý do loại (chuỗi rỗng nếu đạt).
    Đây là cơ chế CHỐNG BỊA (hallucination guard): (1) không chứa câu xin lỗi/chung chung, (2) không quá dài, (3) ít nhất 70% từ khóa của câu trả lời
    phải có trong các đoạn tìm được, (4) mọi con số trong câu trả lời phải xuất hiện trong tài liệu (trừ 1, 2, 3 là số thứ tự trích dẫn)."""
    eng = (full.get("english_answer") or "").strip()
    vi = (full.get("answer") or "").strip()
    if full.get("insufficient") or not eng:
        return ""
    if BAD_PHRASES.search(eng) or BAD_PHRASES.search(vi):
        return "câu trả lời chung chung hoặc xin lỗi thay vì dùng tài liệu"
    if len(eng) > 1400 or len(vi) > 1800:
        return "câu trả lời quá dài và lan man"
    pool = set(tokens(" ".join(quotes)))
    words = [w for w in tokens(eng) if not w.isdigit()]
    if not words:
        return "câu trả lời rỗng"
    cover = sum(w in pool for w in words) / len(words)
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", eng)) - set(re.findall(r"\d+(?:[.,]\d+)?", " ".join(quotes)))
    if cover < 0.7:
        return f"chỉ {cover:.0%} từ khóa có trong các đoạn tìm được"
    if nums - {"1", "2", "3"}:
        return "có con số không xuất hiện trong tài liệu"
    return ""


def trim_sentence(text: str) -> str:
    """Câu trả lời bị cắt do hết số từ tối đa thì bỏ phần câu dở dang cuối cùng."""
    text = text.strip()
    if text and text[-1] not in ".!?…":
        cut = max(text.rfind(c) for c in ".!?")
        if cut > len(text) * 0.4:
            return text[: cut + 1]
    return text


def bmi_text(profile: dict) -> str:
    """Tính BMI từ height_cm, weight_kg của hồ sơ; thiếu/sai dữ liệu thì trả chuỗi rỗng."""
    try:
        h, w = float(profile.get("height_cm")), float(profile.get("weight_kg"))
        return f"BMI khoảng {w / (h / 100) ** 2:.1f}"
    except (TypeError, ValueError, ZeroDivisionError):
        return ""


def personal_intro(profile: dict | None, lang: str = "vi") -> str:
    """Câu mở đầu cá nhân hóa nhẹ (tuổi, BMI, huyết áp, hút thuốc) nếu người dùng gửi hồ sơ; luôn nhấn mạnh đây là thông tin chung, không phải lời khuyên riêng."""
    if not profile:
        return ""
    en = lang == "en"
    bits = []
    if profile.get("age_years"):
        bits.append(f"{int(profile['age_years'])} {'years old' if en else 'tuổi'}")
    b = bmi_text(profile)
    if b:
        bits.append(b.replace("BMI khoảng", "BMI about") if en else b)
    if profile.get("high_bp"):
        bits.append("high blood pressure" if en else "có huyết áp cao")
    if profile.get("smoker"):
        bits.append("smoker" if en else "có hút thuốc")
    if not bits:
        return ""
    if en:
        return f"For your profile ({', '.join(bits)}), this is general information from the documents, not personal advice."
    return f"Với hồ sơ của bạn ({', '.join(bits)}), đây là thông tin chung từ tài liệu, không phải lời khuyên riêng cho bạn."


def body_text(h: dict) -> str:
    """Bỏ phần "Tiêu đề trang — Tên mục" mà bộ chia đoạn gắn ở đầu mỗi đoạn, chỉ giữ nội dung."""
    t, title, section = h["quote"], h.get("title", ""), h.get("section", "")
    for pre in (f"{title} — {section}", title):
        if pre and t.startswith(pre):
            t = t[len(pre):].lstrip(" —:").strip()
            break
    t = re.sub(r"^\W*trang \d+:\s*", "", t)
    while " — " in t[:170]:  # các tiêu đề mục nằm nối nhau trước nội dung ("What are the symptoms? — Type 1 diabetes symptoms. ...")
        rest = t.split(" — ", 1)[1]
        if len(rest) < 60:
            break
        t = rest
    return t or h["quote"]


def sentences(h: dict) -> list[str]:
    """Các câu nội dung của một đoạn, bỏ tiêu đề và dòng quá ngắn."""
    body = body_text(h)
    return [x for x in split_sentences(body) if len(x) > 40 and "...." not in x and "____" not in x] or [body]      # bỏ cả dòng mục lục, biểu mẫu trống


def extractive_answer(query_en: str, hits: list[dict], retriever: Retriever, lang: str = "vi") -> tuple[str, list[dict]]:
    """Chọn câu trả lời đúng ý nhất trong các đoạn tìm được: tối đa 2 câu từ đoạn tốt nhất, 1 câu từ mỗi đoạn sau. Tiếng Việt thì dịch từng câu đã chọn.

    Điểm của câu = độ gần nghĩa (cosine MiniLM) với câu hỏi tiếng Anh; chưa có mô hình vector thì đếm từ khóa trùng. Bỏ câu kém xa câu tốt nhất và câu lặp ý.
    Trả về (câu trả lời, các đoạn xếp lại): đoạn có câu trả lời thẳng nhất lên trước, số [1], [2] theo thứ tự mới. Thứ hạng của bộ truy hồi không đổi."""
    rows = []                                                              # (đoạn, vị trí câu, câu)
    for d, h in enumerate(hits):
        rows += [(d, i, x) for i, x in enumerate(sentences(h))]
    listing = [0.06 * (": " in x and x.count(";") >= 2) for _, _, x in rows]     # câu liệt kê thường là câu trả lời đầy đủ nhất
    if retriever.dense is not None:
        vec = retriever.dense.encoder.encode([query_en] + [x for _, _, x in rows])
        score, near, keep, same = [float(vec[0] @ v) + b for v, b in zip(vec[1:], listing)], vec[1:] @ vec[1:].T, 0.2, 0.9
    else:
        q = set(tokens(query_en))
        words = [set(tokens(x)) for _, _, x in rows]
        score = [len(q & w) / max(len(q), 1) + b for w, b in zip(words, listing)]
        near, keep, same = [[len(a & b) / max(len(a | b), 1) for b in words] for a in words], 0.5, 0.8
    top = [max(s for s, r in zip(score, rows) if r[0] == d) for d in range(len(hits))]
    order = sorted(range(len(hits)), key=lambda d: -top[d])
    used: list[int] = []
    parts, cited = [], []
    for d in order:
        good = [i for i in sorted(range(len(rows)), key=lambda i: -score[i]) if rows[i][0] == d and score[i] >= max(score) - keep and all(near[i][k] < same for k in used)]
        take = sorted(good[: 1 if cited else 2])
        used += take
        if take:
            cited.append(d)
            text = " ".join(re.sub(r"^(?:\d{1,2}|-) (?=\w)(?!\d{1,2} [a-z])", "", VI.text(rows[i][2]) if lang == "vi" else rows[i][2]) for i in take)      # bỏ số chú thích, gạch đầu dòng
            parts.append((text if len(text) <= 520 else text[:520].rsplit(" ", 1)[0] + "…") + f" [{len(cited)}]")
    order = cited + [d for d in order if d not in cited]      # đoạn không trích câu nào thì để cuối danh sách nguồn
    return ("Theo tài liệu: " if lang == "vi" else "From the documents: ") + " ".join(parts), [hits[d] for d in order]


def spoken(text: str, limit: int = 300) -> str:
    """Lời đọc cho TTS: bỏ số trích dẫn, dừng ở cuối câu trong giới hạn độ dài một lần đọc."""
    text = re.sub(r"\s*\[\d+\]", "", text)
    if len(text) <= limit:
        return text
    cut = max(text.rfind(c, 0, limit) for c in ".!?")
    return text[: cut + 1] if cut > 80 else text[:limit].rsplit(" ", 1)[0]


def drug_kb() -> DrugKB | None:
    try:
        return DrugKB()
    except FileNotFoundError:
        return None


class AskEngine:
    """Bộ máy hỏi đáp: ghép Retriever (truy hồi) + QwenRunner (sinh) + luật an toàn. Một thể hiện duy nhất cho cả máy chủ (xem routes())."""
    def __init__(self, clinic=None):
        """clinic: đối tượng Clinic của orchestrator.py; lấy clinic.kb (đồ thị tri thức) để Graph-RAG mở rộng truy vấn."""
        kb = getattr(clinic, "kb", None)
        self.retriever = Retriever(kb)
        self.qwen = QwenRunner()
        self.drugs = drug_kb()  # lớp mở rộng thuốc và gen (mas/drugs.py); None nếu thiếu tệp dữ liệu

    def refusal(self, kind: str, started: float, lang: str = "vi") -> dict:
        """Tạo phản hồi từ chối an toàn. kind: "personal" (cần bác sĩ), "emergency" (gọi 115), "nohit" (không có đoạn đủ liên quan nên không đoán). Không có trích dẫn."""
        msg, why = REFUSALS[lang][kind]
        return dict(answer=msg + " " + DISCLAIMERS[lang], citations=[], mode="retrieval", refused=kind, lang=lang, seconds=round(time.perf_counter() - started, 2),
                    notes=[why], speak=msg)

    @staticmethod
    def citations(hits: list[dict]) -> list[dict]:
        """Trích dẫn cho giao diện: bản gốc tiếng Anh (quote, title) và bản dịch (quote_vi, title_vi)."""
        return [VI.quote(dict(id=h["id"], quote=h["quote"], url=h["url"], score=h["score"], title=h["title"], org=h["org"])) for h in hits]

    def graph_answer(self, facts: dict, question: str, started: float, lang: str = "vi") -> dict:
        """Câu trả lời từ đồ thị thuốc–gen, kèm các đoạn NIDDK/CDC liên quan (nếu có) để đọc thêm."""
        found = self.retriever.best(question, 2)
        hits = found["hits"] if found["relevant"] else []
        vi = lang == "vi"
        notes = [f"Trả lời bằng cách đi theo {facts['total']} quan hệ trong đồ thị tri thức ({facts['source']})." if vi else
                 f"Answered by following {facts['total']} relations in the knowledge graph ({facts['source']})."]
        if hits:
            notes.append("Các đoạn trích dẫn chỉ để đọc thêm, không phải nguồn của danh sách." if vi else "The quoted passages are for further reading; they are not the source of the list.")
        return dict(answer=facts["text"] + " " + (CAUTION if vi else CAUTION_EN), mode="graph", lang=lang, seconds=round(time.perf_counter() - started, 2), facts=facts,
                    citations=self.citations(hits), notes=notes, graph_nodes=facts["nodes"], graph_backend="file",
                    speak=f"Mình tìm thấy {facts['total']} quan hệ trong đồ thị tri thức, bạn xem danh sách nhé." if vi else f"I found {facts['total']} relations in the knowledge graph. Please see the list.")

    def ask(self, question: str, profile: dict | None = None, mode: str = "auto", lang: str = "auto") -> dict:
        """Trả lời một câu hỏi. mode: "auto" (thử Qwen rồi dự phòng), "qwen", "retrieval" (chỉ trích đoạn).
        lang: "vi", "en", hoặc "auto" = theo câu hỏi, không rõ thì tiếng Việt. Toàn bộ câu trả lời, ghi chú và lời đọc cùng một thứ tiếng.
        Trả về dict(answer, lang, citations[{id, quote, quote_vi, url, score, title, title_vi, org}], mode đã dùng, seconds, notes, speak cho TTS, graph_nodes)."""
        started = time.perf_counter()
        question = re.sub(r"\s+", " ", str(question or "")).strip()[:400]
        if len(question) < 3:
            raise ValueError("Hãy nhập câu hỏi (ít nhất vài chữ)")
        if mode not in ("auto", "qwen", "retrieval"):
            raise ValueError("mode phải là auto, qwen hoặc retrieval")
        if lang not in ("auto", "vi", "en"):
            raise ValueError("lang phải là auto, vi hoặc en")
        if lang == "auto":
            lang = answer_language(question)
        note = NOTES[lang]
        # Luật an toàn chạy TRƯỚC mọi truy hồi: cấp cứu và câu hỏi cá nhân bị chặn ngay.
        plain = strip_accents(question)
        if EMERGENCY_RX.search(plain):
            return self.refusal("emergency", started, lang)
        if PERSONAL_RX.search(plain) or PERSONAL_RX.search(question.lower()):
            return self.refusal("personal", started, lang)

        # Câu hỏi liệt kê về thuốc/gen ("thuốc nào chống chỉ định...?"): đi theo cạnh của đồ thị, không đoán từ đoạn văn.
        facts = self.drugs.answer(question, lang) if self.drugs else None
        if facts:
            return self.graph_answer(facts, question, started, lang)

        # Câu hỏi tiếng Việt: dịch hẳn sang tiếng Anh để tìm trong kho tiếng Anh; không có mô hình dịch thì dùng bảng thuật ngữ (Retriever tự lo).
        vi_question = detect_vi(question)
        english = VI.to_english(question) if vi_question else None
        query = english or (" ".join(vi_to_en_terms(question)) if vi_question else question)
        notes: list[str] = []
        k = 3
        answer = None
        used = "retrieval"
        found = None
        # Nhánh 1: thử Qwen trong luồng riêng, chờ tối đa QWEN_BUDGET giây (mặc định 60); mọi trường hợp lỗi/bận/quá giờ đều ghi note và rơi xuống nhánh 2.
        if mode != "retrieval":
            if self.qwen.broken:
                notes.append(note["broken"].format(self.qwen.broken))
            elif not QwenRunner.available():
                notes.append(note["missing"])
            else:
                box: dict = {}
                t = threading.Thread(target=self.qwen.run, args=(question, self.retriever, k, box, query), daemon=True)
                t.start()
                t.join(timeout=QWEN_BUDGET)
                if box.get("busy"):
                    notes.append(note["busy"])
                elif not box.get("done"):
                    notes.append(note["slow"].format(f"{QWEN_BUDGET:.0f}"))
                elif box.get("error"):
                    notes.append(note["error"].format(box["error"][:120]))
                elif box.get("weak"):
                    notes.append(note["weak"])
                elif box.get("full") and box.get("grounded"):
                    notes.append(note["ungrounded"].format(box["grounded"] if lang == "vi" else PROBLEMS_EN.get(box["grounded"], "it does not follow the documents")))
                elif box.get("full") and box["full"].get("insufficient"):
                    notes.append(note["insufficient"])
                elif box.get("full"):
                    # Qwen luôn viết bằng tiếng Anh (mô hình nhỏ viết tiếng Việt kém); tiếng Việt do mô hình dịch riêng đảm nhận.
                    english = trim_sentence(box["full"]["english_answer"])
                    if lang == "en" or VI.available:
                        found = box["found"]
                        answer = (VI.text(english) if lang == "vi" else english) + "".join(f" [{i}]" for i in range(1, len(found["hits"]) + 1))
                        used = "qwen"
                        notes.append(note["qwen"])
                    else:
                        notes.append(note["no_translator"])
        # Nhánh 2 (dự phòng, luôn nhanh và không bịa): trích các câu liên quan nhất. Không đủ liên quan -> từ chối "nohit".
        if used == "retrieval":
            found = self.retriever.best(question, k, english=english)
            hits = found["hits"]
            if not found["relevant"]:
                return self.refusal("nohit", started, lang)
            answer, found["hits"] = extractive_answer(query, hits, self.retriever, lang)
            if mode == "retrieval" or not notes:
                notes.append(note["extract"])
            if not found.get("hybrid"):
                notes.append(note["bm25"])
        hits = found["hits"]
        # found["graph"] cho biết đồ thị vừa được đọc từ đâu ("neo4j" hay "file"); chỉ khi là Neo4j mới thêm ghi chú để người dùng/thầy thấy.
        if found.get("graph") == "neo4j":  # cho người dùng biết đồ thị tri thức đang được truy vấn từ Neo4j (không phải từ tệp)
            notes.append(note["neo4j"])
        body = answer
        intro = personal_intro(profile, lang)
        if intro:
            answer = intro + " " + answer
        answer += " " + DISCLAIMERS[lang]
        return dict(answer=answer, lang=lang, citations=self.citations(hits), mode=used, seconds=round(time.perf_counter() - started, 2), notes=notes,
                    speak=spoken(body), graph_nodes=found.get("seeds", []), graph_backend=getattr(self.retriever.kb, "backend", "none"))


_ENGINE: AskEngine | None = None
_ENGINE_LOCK = threading.Lock()


def current_engine() -> AskEngine | None:
    """Bộ hỏi đáp đang chạy trong máy chủ (None nếu chưa dựng xong); tab Bản đồ tri thức dùng chung bộ truy hồi này."""
    return _ENGINE


def routes(clinic, speaker):
    """Hook cho server.py: trả về (bảng GET, bảng POST) = ({"/api/ask/status": get_status}, {"/api/ask": post_ask}). speaker (TTS) không dùng ở đây."""
    def engine() -> AskEngine:
        global _ENGINE
        with _ENGINE_LOCK:
            if _ENGINE is None:
                _ENGINE = AskEngine(clinic)
            return _ENGINE

    threading.Thread(target=engine, daemon=True).start()  # dựng sẵn chỉ mục (và nạp mô hình vector nền) ngay khi máy chủ khởi động

    def post_ask(body: dict) -> dict:
        """POST /api/ask, body {question, profile?, mode?, lang?} -> kết quả AskEngine.ask()."""
        profile = body.get("profile") if isinstance(body.get("profile"), dict) else None
        return engine().ask(body.get("question", ""), profile, str(body.get("mode", "auto")), str(body.get("lang", "auto")))

    def get_status() -> dict:
        """GET /api/ask/status: giao diện dùng để hiện trạng thái Qwen/vector (đang nạp hay sẵn sàng) và số đoạn trong kho."""
        e = engine()
        kb = e.retriever.kb
        return dict(kb_backend=getattr(kb, "backend", "none"), kb_note=getattr(kb, "backend_note", ""),
                    qwen_available=QwenRunner.available() and not e.qwen.broken, qwen_loaded=bool(e.qwen.gen and e.qwen.gen.ready),
                    passages=len(e.retriever.passages), budget_seconds=QWEN_BUDGET, vector_ready=e.retriever.dense is not None, vector_loading=not e.retriever.dense_ready.is_set())

    return {"/api/ask/status": get_status}, {"/api/ask": post_ask}
