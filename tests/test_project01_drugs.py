"""Lớp mở rộng thuốc và gen (project01/mas/drugs.py): trả lời đúng theo dữ liệu, không lấn sang câu hỏi của RAG, vẫn từ chối câu hỏi cá nhân."""
import csv
import json
import os

import pytest

from project01.mas import ask, drugs
from project01.mas.kb import KnowledgeBase

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def kb():
    return drugs.DrugKB()


def rows(relation, **match):
    with open(drugs.CSV, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["relation"] == relation and all(r[k] == v for k, v in match.items())]


@pytest.mark.parametrize("question, relation, match, side", [
    ("Thuốc nào chống chỉ định với tiểu đường típ 2?", "CONTRAINDICATED_FOR", {"tail_id": "disease:type2"}, ("s", "head_name")),
    ("Which drugs are used to treat type 1 diabetes?", "TREATS", {"tail_id": "disease:type1"}, ("s", "head_name")),
    ("Metformin tác động lên gen nào?", "TARGETS", {"head_name": "Metformin"}, ("o", "tail_name")),
    ("Gen nào liên quan tới tiền tiểu đường?", "ASSOCIATES", {"head_id": "disease:prediabetes"}, ("o", "tail_name")),
    ("Tác dụng phụ của Metformin là gì?", "CAUSES_SIDE_EFFECT", {"head_name": "Metformin"}, ("o", "tail_name")),
])
def test_answers_equal_the_data(kb, question, relation, match, side):
    want = {r[side[1]] for r in rows(relation, **match)}
    got, vi = kb.answer(question, "en"), kb.answer(question)      # bản tiếng Anh giữ nguyên tên trong dữ liệu; bản tiếng Việt dịch tên triệu chứng
    assert (got is None and not want) or {r[side[0]] for r in got["rows"]} == want
    if got:
        assert relation in got["cypher"] and got["cypher"] == vi["cypher"] and got["total"] == vi["total"]
        assert len({r[side[0]] for r in vi["rows"]}) == len(want)      # hai triệu chứng khác nhau không bị dịch trùng tên


def test_general_questions_still_go_to_rag(kb):
    """Không câu nào trong 40 câu đánh giá RAG bị lớp này giành mất, nên số liệu RAG trong báo cáo giữ nguyên."""
    qa = json.load(open(os.path.join(ROOT, "data", "chapter04", "diabetes_qa_demo.json"), encoding="utf-8"))
    taken = [q["question"] for q in qa if kb.answer(q["question"])]
    assert not taken
    for q in ("Tiểu đường là gì?", "Triệu chứng của tiểu đường là gì?", "Nguyên nhân gây tiểu đường típ 2 là gì?", "Xét nghiệm A1C đo gì?"):
        assert kb.answer(q) is None


def test_core_graph_is_untouched_and_merged_graph_is_consistent(kb):
    core = KnowledgeBase("file").graph()
    full = kb.merged(core)
    ids = {n["id"] for n in full["nodes"]}
    assert len(core["nodes"]) == 41 and len(ids) == len(full["nodes"]) > 300
    assert {n["id"] for n in core["nodes"]} <= ids
    assert all(e["source"] in ids and e["target"] in ids for e in full["edges"])
    assert all(len(n["pos"]) == 3 for n in full["nodes"])


@pytest.mark.parametrize("q", ["Tôi bị típ 2 thì nên uống thuốc gì?", "Mẹ tôi có nên dùng metformin không?", "Em có thể uống Glipizide không?"])
def test_personal_drug_advice_is_refused(q):
    engine = ask.AskEngine.__new__(ask.AskEngine)
    assert engine.ask(q, None, "retrieval")["refused"] == "personal"
