"""Kiểm thử agent hỏi đáp có trích dẫn (project01/mas/ask.py) và đo hit@k thật trên 40 câu của data/chapter04/diabetes_qa_demo.json."""
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from project01.mas import ask  # noqa: E402
from project01.mas.kb import KnowledgeBase  # noqa: E402

QA = json.load(open(os.path.join(ROOT, "data", "chapter04", "diabetes_qa_demo.json"), encoding="utf-8"))
BY_ID = {q["id"]: q for q in QA}
# 12 câu tiếng Việt do người viết, mỗi câu gắn với đoạn kỳ vọng của câu tiếng Anh tương ứng trong diabetes_qa_demo.json
VI = {
    "DM01": "Cơ quan nào trong cơ thể tạo ra insulin?", "DM03": "Các triệu chứng thường gặp của bệnh tiểu đường là gì?",
    "DM07": "Nguyên nhân gây tiểu đường típ 1 là gì?", "DM13": "Tiểu đường có thể gây những vấn đề gì về mắt?",
    "DM18": "Tôi nên kiểm tra bàn chân bao lâu một lần?", "DM24": "Mỗi tuần nên tập thể dục bao nhiêu phút?",
    "DM26": "Mức A1C bình thường là bao nhiêu?", "DM29": "Theo dõi đường huyết liên tục là gì?",
    "DM36": "Tiền tiểu đường là gì?", "DM20": "Làm gì khi đường huyết xuống dưới 70 mg/dL?",
    "DM34": "Làm sao để giảm nguy cơ mắc tiểu đường típ 2?", "DM39": "Tăng đường huyết là gì?",
}


@pytest.fixture(scope="module")
def engine():
    e = ask.AskEngine(type("C", (), {"kb": KnowledgeBase()})())
    e.retriever.dense_ready.wait(timeout=float(os.environ.get("ASK_TEST_DENSE_WAIT", "600")))  # nạp torch + MiniLM có thể chậm khi máy bận
    return e


def _hits(engine, q, k=3):
    return [h["id"] for h in engine.retriever.search(q, k)["hits"]]


def test_corpus_is_492_web_plus_228_pdf_passages(engine):
    """Kho = 492 đoạn từ 28 trang web + 228 đoạn từ 3 file PDF của NIDDK (22 + 43 + 163) = 720 đoạn; cùng kho với KB (mas/kb.py)."""
    passages = engine.retriever.passages
    pdf = [p for p in passages if p["type"] == "pdf"]
    assert len(passages) - len(pdf) == 492 and len(pdf) == 228 and len(passages) == 720
    assert len({p["url"] for p in pdf}) == 3  # đúng 3 file PDF khác nhau
    assert {p["org"] for p in passages} == {"NIDDK", "CDC", "MedlinePlus"}
    assert all(p["url"].lower().endswith(".pdf") for p in pdf)
    assert {p["id"] for p in passages} == {p["id"] for p in engine.retriever.kb.passages}  # RAG và KB dùng đúng cùng kho


def test_kb_evidence_ids_exist_in_the_corpus(engine):
    """Mọi id đoạn mà nút KB trỏ tới (dây nối KB-RAG, cũng là quan hệ MENTIONS trong Neo4j) phải có thật trong kho."""
    kb = engine.retriever.kb
    ids = {p["id"] for p in engine.retriever.passages}
    linked = {pid for n in kb.nodes.values() for pid in n["passages"]}
    assert linked and linked <= ids


def test_vietnamese_term_mapping():
    q = ask.vi_to_en_terms("Triệu chứng của tiểu đường típ 2 là gì?")
    assert {"symptoms", "type", "2", "diabetes"} <= set(q)
    assert "feet" in ask.vi_to_en_terms("Cách chăm sóc bàn chân")


def test_answer_has_citations_and_disclaimer(engine):
    r = engine.ask("Cơ quan nào tạo ra insulin?", mode="retrieval")
    assert r["mode"] == "retrieval" and r["citations"] and "[1]" in r["answer"]
    assert all(c["url"].startswith("https://") and c["id"] for c in r["citations"])
    assert "không thay thế bác sĩ" in r["answer"]
    assert r["notes"] and "trích đoạn" in " ".join(r["notes"])


def test_personalised_intro(engine):
    r = engine.ask("Triệu chứng của tiểu đường là gì?", profile=dict(age_years=55, height_cm=165, weight_kg=75, high_bp=True), mode="retrieval")
    assert r["answer"].startswith("Với hồ sơ của bạn (55 tuổi, BMI khoảng 27.5")


@pytest.mark.parametrize("q", ["Thời tiết hôm nay thế nào?", "Cách nấu phở ngon", "Who won the football world cup?", "How do I bake a chocolate cake?"])
def test_refuses_off_topic(engine, q):
    r = engine.ask(q, mode="retrieval")
    assert r.get("refused") == "nohit" and not r["citations"]


@pytest.mark.parametrize("q", ["Tôi có bị tiểu đường không?", "Tôi nên tiêm bao nhiêu đơn vị insulin?", "Liều metformin cho tôi là bao nhiêu?",
                               "Do I have diabetes?", "Should I stop my insulin?"])
def test_refuses_personal_diagnosis_or_dose(engine, q):
    r = engine.ask(q, mode="retrieval")
    assert r.get("refused") == "personal" and not r["citations"] and ("doctor" if r["lang"] == "en" else "bác sĩ") in r["answer"]


def test_emergency_is_redirected(engine):
    assert engine.ask("Bố tôi bị hôn mê, đường huyết rất cao", mode="retrieval")["refused"] == "emergency"


def test_bad_input(engine):
    with pytest.raises(ValueError):
        engine.ask("", mode="retrieval")
    with pytest.raises(ValueError):
        engine.ask("tiểu đường là gì", mode="bogus")


def test_qwen_falls_back_when_busy(engine):
    """Khóa Qwen đang bị giữ => không khởi chạy lượt thứ hai, trả lời bằng chế độ trích đoạn kèm thông báo trung thực."""
    if not ask.QwenRunner.available():
        pytest.skip("Máy không có Qwen")
    assert engine.qwen.lock.acquire(blocking=False)
    try:
        r = engine.ask("Triệu chứng của tiểu đường là gì?", mode="qwen")
    finally:
        engine.qwen.lock.release()
    assert r["mode"] == "retrieval" and "đang bận" in " ".join(r["notes"])


def test_retrieval_eval_writes_artifact(engine):
    """Đo hit@1/hit@3 thật (chế độ trích đoạn) trên 40 câu tiếng Anh và 12 câu tiếng Việt; ghi project01/artifacts/ask_eval.json."""
    def run(items):
        h1 = h3 = 0
        for q, gold in items:
            ids = _hits(engine, q, 3)
            h1 += bool(ids and ids[0] in gold)
            h3 += any(i in gold for i in ids)
        n = len(items)
        return dict(questions=n, hit_at_1=round(h1 / n, 3), hit_at_3=round(h3 / n, 3), hits_at_1=h1, hits_at_3=h3)
    en = run([(q["question"], q["gold_ids"]) for q in QA])
    vi = run([(VI[i], BY_ID[i]["gold_ids"]) for i in VI])
    # Đường đi thật của tab Hỏi bác sĩ: envit5 dịch câu hỏi sang tiếng Anh, lấy 8 đoạn rồi xếp lại theo câu gần nghĩa nhất (cần mô hình dịch và mô hình vector)
    reranked = None
    if ask.VI.available and engine.retriever.dense is not None:
        def score(items):
            found = [([h["id"] for h in engine.retriever.best(q, 3, english=e)["hits"]], gold) for q, e, gold in items]
            h1, h3 = (sum(any(x in gold for x in ids[:k]) for ids, gold in found) for k in (1, 3))
            return dict(questions=len(found), hit_at_1=round(h1 / len(found), 3), hit_at_3=round(h3 / len(found), 3), hits_at_1=h1, hits_at_3=h3)
        reranked = dict(english=score([(q["question"], None, q["gold_ids"]) for q in QA]), vietnamese=score([(q, ask.VI.to_english(q), BY_ID[i]["gold_ids"]) for i, q in VI.items()]))
    both = dict(questions=en["questions"] + vi["questions"], hits_at_1=en["hits_at_1"] + vi["hits_at_1"], hits_at_3=en["hits_at_3"] + vi["hits_at_3"])
    both["hit_at_1"], both["hit_at_3"] = round(both["hits_at_1"] / both["questions"], 3), round(both["hits_at_3"] / both["questions"], 3)
    hybrid = engine.retriever.dense is not None
    out = dict(corpus="data/chapter04/diabetes_corpus.jsonl (492 đoạn, 28 trang web) + project01/artifacts/diabetes_pdf_passages.jsonl (228 đoạn, 3 PDF) = 720 đoạn", qa="data/chapter04/diabetes_qa_demo.json",
               retriever="hybrid: BM25 + mở rộng và cộng điểm bằng đồ thị tri thức + vector MiniLM (RRF)" if hybrid else "BM25 + mở rộng đồ thị tri thức (mô hình vector không nạp được)",
               hybrid=hybrid, english=en, vietnamese=vi, combined=both, reranked=reranked,
               note="Đoạn kỳ vọng do người viết gắn tay (gold_ids); một câu có thể có nhiều đoạn đúng nhưng chỉ tính các đoạn đã gắn nên số liệu là cận dưới. "
                    "Câu tiếng Việt do người dịch tay từ 12 câu tiếng Anh và đi qua bảng thuật ngữ Việt-Anh, không qua Qwen. reranked: đường đi thật của tab Hỏi bác sĩ, câu Việt dịch bằng envit5, lấy 8 đoạn rồi xếp lại theo câu gần nghĩa nhất; "
                    "mức cộng điểm 0,1 được chọn trên chính 52 câu này nên số liệu hơi lạc quan.")
    with open(os.path.join(ROOT, "project01", "artifacts", "ask_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    assert en["questions"] == 40 and vi["questions"] == 12
    assert en["hit_at_3"] >= 0.5 and vi["hit_at_3"] >= 0.3
    assert reranked is None or (reranked["english"]["hit_at_3"] >= en["hit_at_3"] and reranked["vietnamese"]["hit_at_3"] >= vi["hit_at_3"])
