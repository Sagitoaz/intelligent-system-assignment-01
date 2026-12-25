"""Mỗi câu trả lời chỉ dùng một thứ tiếng, và bản dịch y khoa không làm sai con số, thuật ngữ hay chiều tăng/giảm."""
import json
import re

import pytest

from project01.mas import ask, translate as T
from project01.mas.kb import KnowledgeBase, load_rows
from project01.train.build_translations import wanted

ENGLISH = re.compile(r"\b(the|and|your|with|are|which|people|should|from|have)\b")
VIETNAMESE = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)


@pytest.fixture(scope="module")
def engine():
    e = ask.AskEngine(type("C", (), {"kb": KnowledgeBase(backend="file")})())
    e.retriever.dense_ready.wait(timeout=300)
    return e


def test_whole_corpus_is_translated_and_passes_every_check():
    memory = json.load(open(T.MEMORY, encoding="utf-8"))
    manual = {k.rstrip(".") for k in json.load(open(T.MEMORY.replace("_vi.", "_manual."), encoding="utf-8"))}
    assert not memory["failed"]
    for en in wanted():
        vi = memory["vi"][en]
        if en.rstrip(".") not in manual:                 # bản dịch tay đã được đọc duyệt
            assert T.numbers_ok(en, vi) and T.terms_ok(en, vi) and T.plausible(en, vi), (en, vi)
        assert not re.search(r"\buống insulin", vi, re.I), vi      # insulin phải tiêm
    for r in load_rows():
        assert "".join(T.pieces(r["text"])) == T.clean(r["text"])


@pytest.mark.parametrize("en, bad", [
    ("Blood glucose below 70 mg/dL is low.", "Đường huyết dưới 700 mg/dL là thấp."),
    ("Do not take this medicine.", "Hãy dùng thuốc này."),
    ("Bradycardia", "Nhịp tim nhanh"),
    ("Vitrectomy is a surgery.", "Cắt tử cung là một phẫu thuật."),
    ("This may increase your risk.", "Điều này có thể làm giảm nguy cơ."),
])
def test_dangerous_translations_are_rejected(en, bad):
    assert not (T.numbers_ok(en, bad) and T.terms_ok(en, bad))


def test_cleaning_keeps_real_numbers():
    assert T.clean("A1C of 5.7 to 6.4 percent") == "A1C of 5.7 to 6.4 percent"
    assert T.clean("cancers of the bladder.14 Encourage people") == "cancers of the bladder. Encourage people"


@pytest.mark.parametrize("question, lang", [("Triệu chứng của tiểu đường là gì?", "vi"), ("trieu chung tieu duong", "vi"), ("A1C", "vi"), ("metformin", "vi"),
                                            ("What are the symptoms of diabetes?", "en"), ("Which genes does Metformin target?", "en")])
def test_language_follows_the_question_and_defaults_to_vietnamese(question, lang):
    assert ask.answer_language(question) == lang


VI_QUESTIONS = ["Triệu chứng của tiểu đường là gì?", "Người tiểu đường nên chọn đồ uống nào?", "Metformin có tác dụng phụ gì?", "Thuốc nào chống chỉ định với tiểu đường típ 2?",
                "Tôi nên uống bao nhiêu mg metformin?", "Giá vàng hôm nay?", "Tôi bị đau ngực"]
EN_QUESTIONS = ["What are the symptoms of diabetes?", "What are the side effects of metformin?", "Which drugs are contraindicated for type 2 diabetes?",
                "How many units of insulin should I take?", "Who won the football match?", "I have chest pain, what should I do?"]


@pytest.mark.parametrize("question", VI_QUESTIONS)
def test_vietnamese_answers_contain_no_english_sentences(engine, question):
    r = engine.ask(question, {"age_years": 55, "height_cm": 165, "weight_kg": 70, "high_bp": True}, "retrieval")
    shown = [r["answer"], r["speak"], *r["notes"], *(c[k] for c in r["citations"] for k in ("quote_vi", "title_vi")), *(v for x in (r.get("facts") or {}).get("rows", []) for v in (x["p"],))]
    assert r["lang"] == "vi" and all(len(ENGLISH.findall(t)) < 2 for t in shown), [t for t in shown if len(ENGLISH.findall(t)) >= 2]
    assert VIETNAMESE.search(r["answer"])


@pytest.mark.parametrize("question", EN_QUESTIONS)
def test_english_answers_contain_no_vietnamese(engine, question):
    r = engine.ask(question, {"age_years": 55, "height_cm": 165, "weight_kg": 70, "high_bp": True}, "retrieval")
    shown = [r["answer"], r["speak"], *r["notes"], *(v for x in (r.get("facts") or {}).get("rows", []) for v in x.values())]
    assert r["lang"] == "en" and not any(VIETNAMESE.search(t) for t in shown), [t for t in shown if VIETNAMESE.search(t)]


def test_language_can_be_forced(engine):
    assert engine.ask("Triệu chứng của tiểu đường là gì?", None, "retrieval", "en")["answer"].startswith("From the documents")
    assert engine.ask("What is the A1C test?", None, "retrieval", "vi")["answer"].startswith("Theo tài liệu")
    with pytest.raises(ValueError):
        engine.ask("What is the A1C test?", None, "retrieval", "fr")


def test_qwen_answer_is_translated(engine, monkeypatch):
    """Qwen viết tiếng Anh; câu hỏi tiếng Việt thì phần dịch phải do mô hình dịch làm."""
    hits = engine.retriever.search("What is the A1C test?", 3)

    def fake(question, retriever, k, box, english=None):
        box.update(found=hits, q_en="A1C test", full=dict(answer="x", english_answer="The A1C test shows your average blood sugar over 3 months.", insufficient=False), grounded="", done=True)

    monkeypatch.setattr(engine.qwen, "run", fake)
    monkeypatch.setattr(ask.QwenRunner, "available", staticmethod(lambda: True))
    monkeypatch.setitem(T.VI.memory, "The A1C test shows your average blood sugar over 3 months.", "Xét nghiệm A1C cho biết đường huyết trung bình trong 3 tháng.")
    monkeypatch.setattr(T.Translator, "available", property(lambda self: True))
    monkeypatch.setattr(T.VI, "to_english", lambda q: "What does the A1C test measure?")
    assert "đường huyết trung bình" in engine.ask("Xét nghiệm A1C đo gì?", None, "auto")["answer"]
    assert "average blood sugar" in engine.ask("What does the A1C test measure?", None, "auto")["answer"]
