"""Dịch tài liệu Anh -> Việt để câu trả lời chỉ dùng MỘT thứ tiếng (và dịch câu hỏi Việt -> Anh để tìm tài liệu).

Vì sao cần: 720 đoạn tài liệu của NIDDK, CDC, MedlinePlus đều bằng tiếng Anh, nên trước đây câu trả lời tiếng Việt bị chen nguyên văn tiếng Anh.

Mô hình: VietAI/envit5-translation (T5 của nhóm VietAI, 275 triệu tham số), nén int8 và chạy bằng CTranslate2 trên CPU, không cần mạng.
Hai tầng cho nhanh:
  1. Bộ nhớ dịch sẵn artifacts/translations_vi.json: toàn bộ kho tài liệu đã dịch trước (train/build_translations.py), tra là có ngay.
  2. Câu chưa có trong bộ nhớ (ví dụ câu Qwen vừa viết) thì gọi mô hình tại chỗ, khoảng nửa giây mỗi câu.

An toàn: máy dịch có thể đổi con số hoặc dịch nhầm bệnh (rất nguy hiểm với tài liệu y tế). numbers_ok() so mọi con số, terms_ok() so thuật ngữ
và câu phủ định của bản dịch với bản gốc; lấy phương án dịch đầu tiên đạt, nếu không phương án nào đạt thì GIỮ câu tiếng Anh thay vì đưa ra bản dịch sai.
Giao diện luôn cho mở bản gốc tiếng Anh để đối chiếu.

Được gọi từ: ask.py, orchestrator.py, critic.py, server.py (tra bản đồ), train/build_translations.py.
"""
from __future__ import annotations

import json
import os
import re
import threading

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(ROOT, "models", "project01", "envit5_ct2")
MEMORY = os.path.join(ROOT, "project01", "artifacts", "translations_vi.json")
NAME = "VietAI/envit5-translation"

# Chỗ cắt đoạn thành từng mảnh để dịch; phần cắt (dấu gạch, chấm tròn, số trang) được giữ nguyên khi ghép lại.
CUT = re.compile(r"(\s+—\s+|\s+- trang \d+:\s*|\s*[●•]\s*|(?<=[.!?])\s+(?=[A-Z0-9“\"(]))")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WORD_NUMBER = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|half|once|twice|first|second|third|quarter|dozen|a|an)\b", re.I)


def clean(text: str) -> str:
    """Bỏ số chú thích dính trong bản gốc ("bladder.14 Encourage", "if you 1: are overweight") để máy dịch không hiểu nhầm là số liệu."""
    text = re.sub(r"(?<=[a-z)])\.(\d{1,3}(?:[,–-]\d{1,3})*)(?=\s+[A-Z])", ".", text)
    text = re.sub(r"\b(you|use|past|include|have|may|as|are|by|when) \d(?=:|\.(?![\d]))", r"\1", text)
    text = text.replace("9-1-1", "911").replace("b lood", "blood").replace("c holesterol", "cholesterol").replace("s moking", "smoking")
    return re.sub(r"\s+", " ", text).strip()


def pieces(text: str) -> list[str]:
    """Danh sách [mảnh, chỗ cắt, mảnh, chỗ cắt, ...]; ghép lại đúng bằng clean(text). Câu liệt kê quá dài được cắt thêm ở dấu chấm phẩy."""
    out: list[str] = []
    for i, part in enumerate(CUT.split(clean(text))):
        if i % 2 or len(part) <= 320:
            out.append(part)
            continue
        chunk = ""
        items = part.split("; ")
        for k, item in enumerate(items):
            if chunk and len(chunk) + len(item) > 260:
                out += [chunk, "; "]
                chunk = item
            else:
                chunk = f"{chunk}; {item}" if k and chunk else item
        out.append(chunk)
    return out


def needs(piece: str) -> bool:
    """Mảnh có chữ để dịch không (bỏ qua mảnh chỉ có số, ký hiệu)."""
    return bool(re.search(r"[A-Za-z]{2}", piece))


# Thuật ngữ mà dịch sai là hỏng nghĩa: thấy mẫu tiếng Anh thì bản dịch phải có một trong các từ Việt tương ứng.
# (Thật đã gặp: máy dịch "Vitrectomy", mổ cắt dịch kính ở MẮT, thành "cắt bỏ tử cung".)
TERMS = [(re.compile(rf"\b(?:{en})\b", re.I), re.compile(vi, re.I)) for en, vi in [
    (r"not|never|cannot|can['’]t|don['’]t|doesn['’]t|isn['’]t|aren['’]t|won['’]t|shouldn['’]t|didn['’]t|without", r"không|đừng|chưa|chẳng|tránh|ngừng|thiếu|ngoài|phi|khó|chỉ"),
    (r"hypoglycemi[ac]|low blood (?:glucose|sugar)", r"hạ đường|hạ glucose|thấp|hạ lượng đường|giảm đường|tụt"),
    (r"hyperglycemi[ac]|high blood (?:glucose|sugar)", r"tăng đường|cao|tăng glucose"),
    (r"high blood pressure|hypertension", r"huyết áp|tăng áp"), (r"type 1", r"1"), (r"type 2", r"2"), (r"prediabetes", r"tiền|tiểu đường"),
    (r"gestational|pregnan(?:t|cy)", r"thai|bầu"), (r"GDM", r"thai|GDM"), (r"insulin", r"insulin"), (r"metformin", r"metformin"), (r"glucagon", r"glucagon"), (r"a1c", r"a1c"),
    (r"ketoacidosis|ketones?", r"ceton|xeton|ketone|keton"), (r"kidneys?|renal|nephropathy", r"thận"), (r"dialysis", r"lọc máu|thẩm|chạy thận|lọc"),
    (r"eyes?|ocular|ophthalm\w*", r"mắt|nhãn"), (r"retinopathy|retina|retinal", r"võng mạc"), (r"vitrectomy|vitreous", r"dịch kính|thủy tinh"),
    (r"cataracts?", r"đục|thủy tinh"), (r"glaucoma", r"glôcôm|glaucoma|cườm|thiên đầu|tăng nhãn áp"), (r"macular", r"điểm vàng|hoàng điểm"),
    (r"foot|feet", r"chân|feet|foot"), (r"nerves?|neuropathy|neuropathic", r"thần kinh"), (r"amputations?", r"cắt cụt|đoạn chi|cắt bỏ"),
    (r"heart attacks?", r"nhồi máu|đau tim|cơn tim|trụy tim|tim"), (r"stroke", r"đột quỵ|tai biến"), (r"pancreas|pancreatic", r"tụy|tuỵ"), (r"liver|hepatic", r"gan"),
    (r"thyroid", r"giáp"), (r"bladder", r"bàng quang|bóng đái|túi mật|tiết niệu"), (r"gallbladder|gallstones?", r"mật"), (r"cancers?", r"ung thư"),
    (r"immun\w+", r"miễn dịch|tiêm|vắc|chủng"), (r"vaccin\w+", r"vắc|vaccine|tiêm|chủng"), (r"fasting", r"đói|nhịn|kiêng|lúc đói"), (r"cholesterol", r"cholesterol|mỡ"),
    (r"bradycardia", r"chậm"), (r"tachycardia", r"nhanh"), (r"nausea", r"buồn nôn|nôn"), (r"vomit\\w*", r"nôn|ói"), (r"diarrhea", r"tiêu chảy"), (r"constipation", r"táo bón"),
    (r"ulcers?", r"loét"), (r"infertility", r"vô sinh|hiếm muộn"), (r"stomach pain|abdominal pain", r"đau"), (r"dehydrat\\w+", r"mất nước"), (r"coma", r"hôn mê"), (r"statins?", r"statin"),
    # chiều tăng/giảm: dịch ngược chiều là nguy hiểm nhất
    (r"increas(?:e|es|ed|ing)", r"tăng|cao|nhiều|thêm|lớn|hơn|càng|nâng|gia"), (r"decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing|tion)", r"giảm|hạ|thấp|ít|bớt|hạn chế|cắt|thu"),
    (r"smoking|smokers?|smoke", r"thuốc|hút|khói"), (r"alcohol|alcoholic", r"rượu|cồn|bia"), (r"obesity|obese", r"béo|thừa cân"), (r"pressure", r"áp"), (r"uter\w+|hysterectomy", r"tử cung"),
]]
# Bản dịch nói tới bộ phận mà bản gốc không hề nhắc: dấu hiệu dịch nhầm thuật ngữ.
INVENTED = [(re.compile(vi, re.I), re.compile(en, re.I)) for vi, en in [
    (r"tử cung", r"uter|womb|cervi|endometri|hyster|metri|metro"), (r"buồng trứng", r"ovar"), (r"tuyến tiền liệt", r"prostat"), (r"ung thư", r"cancer|carcin|tumou?r|malign|neoplas|oncolog|sarcoma|lymphoma|leuk|melanoma"),
    (r"tử vong", r"death|die|dying|fatal|mortal|kill|lethal"), (r"HIV|AIDS", r"hiv|aids|immunodef")]]


def terms_ok(en: str, vi: str) -> bool:
    return all(b.search(vi) for a, b in TERMS if a.search(en)) and all(b.search(en) for a, b in INVENTED if a.search(vi))


def _numbers(text: str) -> set[str]:
    return {re.sub(r"[.,]", "", n) for n in NUMBER.findall(text)}


def numbers_ok(en: str, vi: str) -> bool:
    """Mọi con số của bản gốc phải còn trong bản dịch; bản dịch không được thêm số lạ (trừ khi bản gốc viết số bằng chữ)."""
    a, b = _numbers(en), _numbers(vi)
    extra = b - a
    return a <= b and (not extra or (bool(WORD_NUMBER.search(en)) and all(len(x) <= 2 for x in extra)))


def plausible(en: str, vi: str) -> bool:
    """Loại bản dịch rỗng, lặp vô hạn hoặc cụt."""
    left = [w for w in re.findall(r"\b[a-z]{4,}\b", en)]
    if "<unk>" in vi or (len(left) >= 4 and sum(bool(re.search(rf"\b{w}\b", vi)) for w in left) > 0.45 * len(left)):      # còn nguyên cụm tiếng Anh
        return False
    return bool(vi) and 0.35 * len(en) <= len(vi) + 6 and len(vi) <= 2.6 * len(en) + 25


def fix_by(en: str, vi: str) -> str:
    """"reduced by 31 percent" là giảm ĐI 31%, máy dịch hay viết "giảm xuống 31%" (thành còn 31%): bỏ chữ "xuống"."""
    for n in re.findall(r"\bby (?:about |approximately |up to |nearly )?(\d+)", en):
        vi = re.sub(rf"\bxuống (?:còn )?(?=(?:khoảng )?{n}\b)", "", vi)
    return vi


def polish(vi: str) -> str:
    """Thống nhất thuật ngữ với phần còn lại của phòng khám: "típ 1", "tiểu đường", "sức khỏe"."""
    vi = re.sub(r"^\s*vi:\s*", "", vi)
    vi = re.sub(r"(?<=[a-zà-ỹ])(?:Name|Comment|Description|Keywords?)$", "", vi)      # rác từ dữ liệu huấn luyện của envit5
    vi = re.sub(r"\b(?:tuýp|loại|type|típ|tuyp|týp)\s+(1|2|I{1,2})\b", lambda m: "típ " + {"I": "1", "II": "2"}.get(m[1], m[1]), vi, flags=re.I)
    vi = re.sub(r"\bđái tháo đường\b", "tiểu đường", vi).replace("Đái tháo đường", "Tiểu đường").replace("ĐÁI THÁO ĐƯỜNG", "TIỂU ĐƯỜNG").replace("xeton", "ceton").replace("xê-tôn", "ceton").replace("xê tôn", "ceton").replace("tuỵ", "tụy")
    vi = vi.replace("khoẻ", "khỏe").replace("mg / dL", "mg/dL").replace("mg/dl", "mg/dL")
    vi = re.sub(r"\b([Uu])ống (?=(?:thêm |loại |liều )?insulin)", lambda m: "Dùng " if m[1] == "U" else "dùng ", vi)      # insulin phải tiêm, không uống
    vi = re.sub(r"\b(típ [12])[.,](?=\d)", r"\1. ", vi).replace("vầ ", "và ").replace("ĐTĐ", "tiểu đường").replace("giáo viên dạy tiểu đường", "người hướng dẫn về tiểu đường")
    vi = re.sub(r"([(“])\s+", r"\1", vi)
    # "blood glucose, also called blood sugar" dịch ra thành "đường huyết, còn gọi là đường huyết"
    vi = re.sub(r"((?:hạ |tăng |lượng )?đường huyết)((?: [^\s,.;()]+){0,2}) ?(?:, |\()(?:hay )?(?:còn )?(?:được )?gọi là \1(?:\)|,)?", r"\1\2", vi, flags=re.I)
    return re.sub(r"\s+", " ", vi).strip()


class Translator:
    """Bộ nhớ dịch sẵn + mô hình nạp lười. Dùng chung một thể hiện (VI ở cuối tệp)."""

    def __init__(self, memory: str = MEMORY, model: str = MODEL, threads: int = 4):
        self.model_path, self.threads = model, threads
        self.lock = threading.Lock()
        self.net = self.tok = None
        try:
            with open(memory, encoding="utf-8") as f:
                self.memory: dict[str, str] = json.load(f)["vi"]
        except FileNotFoundError:
            self.memory = {}

    @property
    def available(self) -> bool:
        """Có mô hình trên máy để dịch câu mới không (bộ nhớ dịch sẵn thì luôn dùng được)."""
        return os.path.isfile(os.path.join(self.model_path, "model.bin"))

    def _load(self) -> None:
        if self.net is None:
            import ctranslate2
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(os.path.join(self.model_path, "tokenizer.json"))
            self.net = ctranslate2.Translator(self.model_path, device="cpu", compute_type="int8", intra_threads=self.threads)

    def run(self, texts: list[str]) -> list[str | None]:
        """Dịch thẳng bằng mô hình. None = không phương án nào qua được các phép kiểm tra."""
        with self.lock:
            self._load()
            tokens = [self.tok.encode("en: " + t).tokens for t in texts]
            result = self.net.translate_batch(tokens, beam_size=4, num_hypotheses=4, max_batch_size=1024, batch_type="tokens", max_decoding_length=400, repetition_penalty=1.1)
            out: list[str | None] = []
            for en, r in zip(texts, result):
                tries = (fix_by(en, polish(self.tok.decode([self.tok.token_to_id(t) for t in h]))) for h in r.hypotheses)
                out.append(next((vi for vi in tries if numbers_ok(en, vi) and terms_ok(en, vi) and plausible(en, vi)), None))
            return out

    def to_english(self, question: str) -> str | None:
        """Dịch câu HỎI tiếng Việt sang tiếng Anh để tìm trong kho tài liệu (envit5 dịch được cả hai chiều). None nếu không dịch được hoặc sai con số."""
        if not self.available:
            return None
        with self.lock:
            self._load()
            best = self.net.translate_batch([self.tok.encode("vi: " + question).tokens], beam_size=4, max_decoding_length=120)[0].hypotheses[0]
            en = re.sub(r"^\s*en:\s*", "", self.tok.decode([self.tok.token_to_id(t) for t in best])).strip()
        return en if len(en) > 3 and _numbers(question) <= _numbers(en) else None

    def text(self, en: str) -> str:
        """Bản tiếng Việt của một đoạn. Mảnh nào không dịch được thì giữ tiếng Anh."""
        if not en:
            return ""
        parts = pieces(en)
        missing = [p for p in dict.fromkeys(parts[::2]) if needs(p) and p not in self.memory]
        if missing and self.available:
            for p, vi in zip(missing, self.run(missing)):
                self.memory[p] = vi or p
        return "".join(p if i % 2 or not needs(p) else self.memory.get(p, p) for i, p in enumerate(parts))

    def quote(self, passage: dict) -> dict:
        """Thêm bản dịch vào một trích dẫn {quote, title?...}; giữ nguyên trường quote gốc để đối chiếu."""
        out = dict(passage, quote_vi=self.text(passage["quote"]))
        if passage.get("title"):
            out["title_vi"] = self.text(passage["title"])
        return out


VI = Translator()
