"""Số liệu và bảng điền vào các chương Markdown của tiểu luận.

Trong file .md, viết {{v:tên}} để chèn một con số và {{t:tên}} để chèn cả một bảng Markdown.
Mọi giá trị ở đây đều đọc từ file kết quả đã lưu (results/, data/graph/, neo4j_db/cypher_exam/results/),
nên khi chạy lại thí nghiệm, báo cáo tự cập nhật theo, không có số nào được gõ tay.
"""

from __future__ import annotations

import json

from common.paths import PROCESSED, RESULTS, ROOT
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct  # noqa: F401  (các chương khác import từ fmt)

EXAM = ROOT / "neo4j_db" / "cypher_exam" / "results"
CH5 = RESULTS / "tieuluan" / "ch5_kg_rag"


def exam_block(file: str, prefix: str) -> dict:
    blocks = json.loads((EXAM / f"{file}.json").read_text(encoding="utf-8"))
    return next(b for b in blocks if b["title"].startswith(prefix))


# --------------------------------------------------------------------------------------------- Chương 5
def chapter5() -> tuple[dict, dict]:
    from tieuluan.ch5_kg_rag.figures import graph_counts
    v, t = {}, {}
    c = graph_counts()
    lab = c["labels"]
    v["kg.nodes"], v["kg.edges"] = vn_int(c["nodes"]), vn_int(c["edges"])
    for label in ("Patient", "Article", "Compound", "Gene", "Pathway", "Concept", "Question", "Passage", "MeshTerm",
                  "Disease", "Exposure", "SideEffect", "Measurement"):
        v[f"kg.{label}"] = vn_int(lab.get(label, 0))

    import pandas as pd
    brfss = pd.read_csv(PROCESSED / "brfss2025.csv", usecols=["diabetes_status", "survey_weight"])
    nhanes = pd.read_csv(PROCESSED / "nhanes_2021_2023.csv", usecols=["diabetes_status", "undiagnosed_diabetes"])
    v["brfss.valid"] = vn_int(len(brfss))
    v["brfss.prevalence"] = vn_pct((brfss.diabetes_status == "yes").mul(brfss.survey_weight).sum() / brfss.survey_weight.sum())
    v["nhanes.rows"] = vn_int(len(nhanes))
    v["nhanes.diabetes"] = vn_int((nhanes.diabetes_status == "diabetes").sum())
    v["nhanes.undiagnosed"] = vn_int(nhanes.undiagnosed_diabetes.sum())

    # Kết quả truy vấn thi (Cypher chạy thật)
    q22c = exam_block("Q22_cypher_create_patient_disease", "Q22c")["rows"][0]
    v["q22c.rels"], v["q22c.drugs"], v["q22c.papers"] = (vn_int(q22c["so_quan_he_da_co"]), q22c["so_thuoc_dieu_tri"],
                                                        vn_int(q22c["so_bai_bao"]))
    q24g = exam_block("Q24_multi_hop_reasoning", "Q24g")["rows"][0]
    v["q24g.count"], v["q24g.a1c"] = vn_int(q24g["so_nguoi_chua_chan_doan"]), vn(q24g["hba1c_trung_binh"], 2)
    v["q24g.over45"] = vn(q24g["ti_le_tren_45_tuoi"], 1) + "%"
    v["q24g.ms"] = vn(exam_block("Q24_multi_hop_reasoning", "Q24g")["ms"], 0)
    q24d = exam_block("Q24_multi_hop_reasoning", "Q24d")["rows"]
    v["q24d.zero"], v["q24d.five"] = vn(q24d[0]["ti_le_tieu_duong_phan_tram"], 1) + "%", \
        vn(next(r for r in q24d if r["so_yeu_to"] == 5)["ti_le_tieu_duong_phan_tram"], 1) + "%"
    v["q24d.ms"] = vn(exam_block("Q24_multi_hop_reasoning", "Q24d")["ms"], 0)
    q24c = {r["vai_tro"]: r for r in exam_block("Q24_multi_hop_reasoning", "Q24c")["rows"]}
    v["q24c.treat"], v["q24c.contra"] = q24c["điều trị"]["so_thuoc"], q24c["chống chỉ định"]["so_thuoc"]
    v["q24c.treat_examples"] = ", ".join(q24c["điều trị"]["vi_du_thuoc"][:6])
    v["q24c.contra_examples"] = ", ".join(q24c["chống chỉ định"]["vi_du_thuoc"][:6])

    t["q20"] = md_table(["Chủ ngữ", "Vị ngữ (quan hệ)", "Tân ngữ"],
                        [[r["chu_ngu"], f"`{r['vi_ngu']}`", r["tan_ngu"]] for r in exam_block("Q19_Q20_knowledge_graph_triples", "Q20")["rows"]])
    t["q21a"] = md_table(["Chỉ số (nút Measurement)", "Giá trị (thuộc tính value trên cạnh)", "Đơn vị"],
                         [[r["chi_so"], vn(r["gia_tri_tren_canh"], 1), r["don_vi"]] for r in exam_block("Q21_property_graph", "Q21a")["rows"]])
    t["q21b"] = md_table(["Nhãn", "Số nút"], [[f"`{r['nhan']}`", vn_int(r["so_nut"])]
                                              for r in exam_block("Q21_property_graph", "Q21b")["rows"]][:14])
    t["q24a"] = md_table(["Yếu tố nguy cơ của bệnh nhân", "Làm tăng nguy cơ", "Lời khuyên KG gợi ý"],
                         [[r["yeu_to_nguy_co"], r["lam_tang_nguy_co"], ", ".join(r["loi_khuyen"])]
                          for r in exam_block("Q24_multi_hop_reasoning", "Q24a")["rows"]])

    # Thí nghiệm truy hồi
    if (CH5 / "retrieval.json").exists():
        r = json.loads((CH5 / "retrieval.json").read_text(encoding="utf-8"))
        v["ret.corpus"] = vn_int(r["corpus_size"])
        rows = []
        for set_name, methods in r["sets"].items():
            for m, res in methods.items():
                rows.append([set_name, m, vn(res["hit@1"]), vn(res["hit@5"]) + f" [{vn(res['ci95']['hit@5'][0], 2)}; "
                             f"{vn(res['ci95']['hit@5'][1], 2)}]", vn(res["mrr@10"]), vn(res["ndcg@10"]), vn(res["ms_per_query"], 0)])
                key = f"ret.{'mq' if set_name.startswith('MedQuAD') else 'nd'}.{m.split(' ')[0].lower().replace('-', '')}"
                v[key + ".hit5"], v[key + ".hit1"], v[key + ".mrr"] = vn(res["hit@5"]), vn(res["hit@1"]), vn(res["mrr@10"])
                v[key + ".ms"] = vn(res["ms_per_query"], 0)
        t["retrieval"] = md_table(["Bộ câu hỏi", "Cách truy hồi", "hit@1", "hit@5 [CI 95%]", "MRR@10", "nDCG@10", "ms/câu"], rows)
        v["ret.beta"] = vn(r["graph_beta"], 3)
        mq, nd = r["sets"]["MedQuAD (345 câu)"], r["sets"]["NIDDK-40"]
        best_mq = max(mq, key=lambda m: (mq[m]["hit@5"], mq[m]["mrr@10"]))
        h = lambda s, m: vn(s[m]["hit@5"])                                       # noqa: E731
        sig = r["graph_signal"]["MedQuAD (345 câu)"]
        graph_text = (
            "Điểm cộng theo KG: hệ số β tốt nhất trên tập phát triển bằng 0, tức cộng điểm cho đoạn nhắc tới khái niệm "
            "của câu hỏi **không** cải thiện thứ hạng; Graph-RAG vì thế trùng với cách lai. Phép đo bổ sung giải thích lý do: "
            f"trên MedQuAD chỉ {sig['questions_with_concept']}/{sig['questions']} câu hỏi chứa một khái niệm của KG, và ở các câu đó "
            f"{vn_pct(sig['candidate_share'])} trong 50 đoạn ứng viên đầu đã nhắc tới đúng khái niệm ấy (đoạn đúng có khái niệm ở "
            f"{vn_pct(sig['gold_has_concept'])} trường hợp). Khi gần như mọi ứng viên đều cùng chủ đề, tín hiệu từ KG không phân biệt "
            "được đoạn trả lời đúng với đoạn chỉ cùng chủ đề. Giá trị của KG trong chương "
            "nằm ở truy vấn có cấu trúc (mục 5.6), mở rộng ngữ cảnh và truy vết nguồn (mục 5.9), chứ không ở việc xếp hạng đoạn văn."
            if r["graph_beta"] == 0 else
            f"Điểm cộng theo KG với β = {vn(r['graph_beta'], 3)} nâng MRR trên tập phát triển; trên MedQuAD Graph-RAG đạt "
            f"hit@5 = {h(mq, 'Graph-RAG (lai + KG)')}.")
        v["ret.discussion"] = (
            f"Trên MedQuAD (tập kiểm tra), cách tốt nhất là **{best_mq}** với hit@5 = {h(mq, best_mq)}: câu hỏi MedQuAD "
            f"thường nhắc đúng tên bệnh có trong tiêu đề tài liệu, nên khớp từ khóa (BM25 {h(mq, 'BM25')}, Lucene "
            f"{h(mq, 'Neo4j full-text (Lucene)')}) mạnh hơn vector ({h(mq, 'Vector (MiniLM)')}). Trên NIDDK-40, ngược lại, vector "
            f"vượt từ khóa ({h(nd, 'Vector (MiniLM)')} so với {h(nd, 'BM25')}) vì câu hỏi tự soạn diễn đạt khác văn bản gốc; "
            f"cách lai gộp được ưu điểm của cả hai ({h(nd, 'Lai BM25 + vector (RRF)')} trên NIDDK-40, {h(mq, 'Lai BM25 + vector (RRF)')} "
            f"trên MedQuAD). Khoảng tin cậy của các cách tốt nhất chồng lấn nhau, nên chênh lệch vài phần trăm chưa đủ để kết "
            f"luận cách nào hơn hẳn. Về tốc độ, mọi cách đều dưới {vn(max(x['ms_per_query'] for x in mq.values()), 0)} ms mỗi câu. "
            + graph_text)
        v["ret.q27_summary"] = (
            f"MedQuAD: BM25 hit@5 = {h(mq, 'BM25')}, vector {h(mq, 'Vector (MiniLM)')}, lai {h(mq, 'Lai BM25 + vector (RRF)')}; "
            f"NIDDK-40: BM25 {h(nd, 'BM25')}, vector {h(nd, 'Vector (MiniLM)')}, lai {h(nd, 'Lai BM25 + vector (RRF)')}. "
            "Từ khóa thắng khi câu hỏi chứa đúng thuật ngữ, vector thắng khi diễn đạt khác, lai ổn định nhất. "
            + ("Cộng điểm theo KG không cải thiện xếp hạng đoạn (β tối ưu = 0); KG phát huy ở câu hỏi về quan hệ và truy vết."
               if r["graph_beta"] == 0 else ""))
    if (CH5 / "chunking.json").exists():
        rows = json.loads((CH5 / "chunking.json").read_text(encoding="utf-8"))
        methods = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        t["chunking"] = md_table(["Độ dài đoạn", "Số đoạn", "Số từ TB"] + [f"hit@5 – {m}" for m in methods],
                                 [[str(x["chunk_words"]), vn_int(x["n_chunks"]), vn(x["avg_words"], 0)] +
                                  [vn(x[m]["hit@5"]) for m in methods] for x in rows])
        dense = "Vector (MiniLM)"
        best = max(rows, key=lambda x: x[dense]["hit@5"])
        worst = min(rows, key=lambda x: x[dense]["hit@5"])
        shortest = isinstance(best["chunk_words"], int) and best["chunk_words"] == min(
            x["chunk_words"] for x in rows if isinstance(x["chunk_words"], int))
        hybrid = "Lai BM25 + vector (RRF)"
        best_h = max(rows, key=lambda x: x[hybrid]["hit@5"])
        v["chunk.discussion"] = (
            f"Với truy hồi vector, độ dài tốt nhất là **{best['chunk_words']} từ** (hit@5 = {vn(best[dense]['hit@5'])}), kém nhất là "
            f"{worst['chunk_words']} ({vn(worst[dense]['hit@5'])}). "
            + ("Đoạn càng ngắn, vector càng tập trung vào một ý nên dễ khớp câu hỏi; ngược lại MiniLM chỉ đọc 256 token đầu, "
               "đoạn dài bị cắt cụt và vector bị trung bình hóa. " if shortest else
               "Đoạn quá ngắn mất ngữ cảnh, đoạn quá dài bị cắt cụt (MiniLM chỉ đọc 256 token đầu). ")
            + f"BM25 gần như không đổi theo độ dài (khoảng {vn(min(x['BM25']['hit@5'] for x in rows))}–"
            f"{vn(max(x['BM25']['hit@5'] for x in rows))}), còn cách lai tốt nhất ở {best_h['chunk_words']} "
            f"({vn(best_h[hybrid]['hit@5'])}). Kho chính của chương đang giữ đoạn theo mục của trang nguồn và tóm tắt PubMed "
            "nguyên vẹn; kết quả này gợi ý cắt nhỏ hơn sẽ có lợi cho truy hồi vector, là một cải tiến cho phiên bản sau.")
    if (CH5 / "generation.json").exists():
        g = json.loads((CH5 / "generation.json").read_text(encoding="utf-8"))["summary"]
        for k, val in g.items():
            if isinstance(val, float):
                v[f"gen.{k}"] = vn(val, 1) if "seconds" in k else vn_pct(val) if k not in ("rouge_l_closed", "rouge_l_rag") else vn(val)
            else:
                v[f"gen.{k}"] = val
        better = g["rouge_l_rag"] > g["rouge_l_closed"]
        v["gen.discussion"] = (
            f"Có RAG, câu trả lời {'khớp câu trả lời chuẩn nhiều hơn' if better else 'không khớp câu trả lời chuẩn hơn'} "
            f"(ROUGE-L {vn(g['rouge_l_closed'])} → {vn(g['rouge_l_rag'])}) và bám tài liệu nhiều hơn rõ rệt "
            f"({vn_pct(g['grounding_closed'])} → {vn_pct(g['grounding_rag'])} số từ có trong tài liệu được đưa). "
            f"Đoạn đúng nằm trong 3 đoạn được đưa ở {vn_pct(g['gold_in_top3'])} số câu; ở các câu còn lại mô hình hoặc trả lời "
            f"từ đoạn gần đúng, hoặc nói không đủ thông tin ({vn_pct(g['said_not_enough_inside'])} số câu). "
            f"Hệ từ chối {vn_pct(g['refused_out_of_scope'])} câu ngoài phạm vi"
            + (f", toàn bộ nhờ chốt chặn độ tương đồng (không cần gọi mô hình). "
               if g.get("refused_by_guard_out_of_scope", 0) == 1 else ". ")
            + f"Điểm yếu còn lại: chỉ {vn_pct(g['citation_rate_rag'])} câu trả lời tự ghi trích dẫn [n] dù đã được dặn; mô hình "
            "1,5 tỉ tham số làm theo chỉ dẫn chưa ổn định, nên trong hệ thực tế trích dẫn nên được gắn tự động theo đoạn đã "
            f"truy hồi thay vì trông vào mô hình. Cái giá của RAG là thời gian: {vn(g['seconds_rag'], 1)} giây mỗi câu trên "
            f"CPU so với {vn(g['seconds_closed'], 1)} giây khi không có tài liệu, vì lời nhắc dài hơn nhiều.")
    q28 = exam_block("Q27_Q28_retrieval_graphrag", "Q28")
    v["q28.ms"] = vn(q28["ms"], 0)
    return v, t


def appendix() -> dict:
    """Nội dung Phụ lục B và C: lệnh tái lập và danh sách notebook (đọc thực tế từ thư mục notebooks)."""
    commands = "\n".join([
        "```",
        "docker compose -f neo4j_db/docker-compose.yml -p tieuluan-neo4j up -d   # bật Neo4j (Chương 5, 6)",
        "python -m neo4j_db.build_all                                            # dựng và nạp Knowledge Graph",
        "python -m tieuluan.ch2_ml.exp_house ; python -m tieuluan.ch2_ml.exp_diabetes   # Chương 2",
        "python -m tieuluan.ch3_cnn.experiments                                  # Chương 3",
        "python -m tieuluan.ch4_rnn.experiments ; python -m tieuluan.ch4_rnn.memory     # Chương 4",
        "python -m tieuluan.ch5_kg_rag.evaluate                                  # Chương 5",
        "python -m tieuluan.ch6_gnn.experiments                                  # Chương 6",
        "python -m tieuluan.ch7_agents.experiments                               # Chương 7",
        "python -m tieuluan.report.build                                         # điền số liệu, dựng tệp Word",
        "```"])
    notebooks = sorted((ROOT / "notebooks" / "tieuluan").glob("ch*.ipynb"))
    listing = "\n".join(f"- `notebooks/tieuluan/{p.name}`" for p in notebooks)
    return {"appendix.commands": commands, "appendix.notebooks": listing}


def kb_link() -> tuple[dict, dict]:
    """Mục 5.9.3: sự kiện từ cơ sở tri thức giúp gì cho RAG với câu hỏi về quan hệ (results/.../kb_link.json)."""
    d = json.loads((CH5 / "kb_link.json").read_text(encoding="utf-8"))
    rows = d["rows"]
    mean = lambda rs, k: sum(r[k] for r in rs if k in r) / max(1, sum(k in r for r in rs))   # noqa: E731
    drug = [r for r in rows if r["intent"] in ("treats", "contraindicated", "targets")]
    core = [r for r in rows if r not in drug]
    keys = ["context_passages_top3", "context_passages_top5", "answer_recall_passages", "answer_recall_both"]
    answered = [r for r in rows if "answer_recall_both" in r]
    header = ["Nhóm câu hỏi", "Số câu", "3 đoạn văn", "5 đoạn văn"] + (["Qwen đọc 3 đoạn văn", "Qwen đọc sự kiện + 3 đoạn văn"] if answered else [])
    t = {"kbl": md_table(header, [[name, len(rs)] + [vn_pct(mean(rs, k), 0) for k in keys if answered or not k.startswith("answer")]
                                  for name, rs in (("Khái niệm (triệu chứng, xét nghiệm...)", core), ("Thuốc và gen (PrimeKG)", drug), ("Tất cả", rows))])}
    a, b = mean(answered, keys[2]), mean(answered, keys[3])
    v = {"kbl.n": len(rows), "kbl.top3": vn_pct(mean(rows, keys[0]), 0), "kbl.ans_passages": vn_pct(a, 0), "kbl.ans_both": vn_pct(b, 0)}
    v["kbl.discussion"] = (
        f"Ba đoạn văn tốt nhất chỉ chứa {v['kbl.top3']} số thực thể mà KB biết; với nhóm thuốc và gen con số này là {vn_pct(mean(drug, keys[0]), 0)}, vì tri thức đó "
        f"nằm trong PrimeKG chứ không có trong các trang hướng dẫn cho người bệnh. "
        + (f"Trên {len(answered)} câu đã chạy sinh câu trả lời bằng Qwen2.5-1.5B (int8), khi mô hình chỉ đọc đoạn văn thì câu trả lời nhắc tới "
           f"{v['kbl.ans_passages']} số thực thể; khi đọc thêm sự kiện từ KB, tỉ lệ là {v['kbl.ans_both']}. " if answered else "")
        + ((f"Mức tăng {vn(100 * (b - a), 0)} điểm phần trăm này là đóng góp thật của KB cho RAG: câu hỏi liệt kê cần tra cấu trúc, không chỉ tìm văn bản. "
            if b - a > 0.05 else
            "Như vậy đưa sự kiện vào lời dặn **không giúp** mô hình nhỏ này, thậm chí làm kém đi. Đọc từng câu trả lời thấy hai lý do: mô hình hay bắt chước "
            "định dạng [F] rồi viết một đoạn chung chung thay vì liệt kê; với câu hỏi về thuốc, lời dặn có tới vài chục dòng sự kiện và mô hình bỏ qua cả sự kiện "
            "lẫn đoạn văn, viết theo trí nhớ của nó (ví dụ trả lời semaglutide là thuốc tiêm mỗi ngày, trong khi dạng tiêm của thuốc này dùng mỗi tuần). "
            "Với 20 câu hỏi, kết quả từng câu dao động mạnh, nên mức chênh chỉ có ý nghĩa tham khảo. " if b < a - 0.05 else "Mô hình nhỏ chưa tận dụng được sự kiện, dù chúng đã có sẵn trong ngữ cảnh. ")
           + "Kết luận thực tế: KB vẫn là nguồn duy nhất có đủ đáp án cho câu hỏi liệt kê, nhưng với mô hình nhỏ chạy trên CPU, nên **hiển thị thẳng kết quả Cypher** "
           "bên cạnh câu trả lời thay vì nhờ mô hình chép lại; một mô hình lớn hơn có thể cho kết quả khác. " if answered else
           "Vì vậy câu hỏi liệt kê cần tra cấu trúc trong KB, không chỉ tìm văn bản; hệ thống nên hiển thị thẳng kết quả Cypher cho loại câu hỏi này. ")
        + "Giới hạn: ý định được nhận bằng mẫu câu tiếng Anh, bộ câu hỏi nhỏ và do nhóm soạn.")
    trend = ("nâng tỉ lệ thực thể đúng trong câu trả lời từ {} lên {}" if b > a + 0.05 else
             "không giúp Qwen 1,5 tỉ tham số (tỉ lệ thực thể đúng {} khi chỉ đọc đoạn văn, {} khi đọc thêm sự kiện)").format(v["kbl.ans_passages"], v["kbl.ans_both"])
    v["kbl.cell"] = ("3 đoạn văn tốt nhất chỉ chứa " + v["kbl.top3"] + " thực thể mà KG biết; đưa sự kiện vào lời dặn " + trend
                     if answered else "3 đoạn văn tốt nhất chỉ chứa " + v["kbl.top3"] + " thực thể mà KG biết về quan hệ")
    v["kbl.abstract"] = (f"Với câu hỏi về quan hệ, ba đoạn văn tốt nhất chỉ chứa {v['kbl.top3']} số thực thể mà KG biết"
                         + (f"; đưa thêm sự kiện từ KG vào lời dặn {trend}, nên với loại câu hỏi này hệ thống nên hiển thị thẳng kết quả Cypher." if answered else
                            ", nên KG là nguồn duy nhất trả lời đủ loại câu hỏi này."))
    return v, t


def all_values() -> tuple[dict, dict]:
    """Gom số liệu của mọi chương.

    Chương 5 nằm ngay trong file này; mỗi chương khác có module riêng tieuluan/chN_*/values.py với hàm
    values() -> (số liệu, bảng). Tên khóa của mỗi chương bắt đầu bằng tiền tố riêng (ví dụ "ch2.") nên không trùng.
    """
    import importlib
    import pkgutil

    import tieuluan

    from tieuluan.report import datasets, deep

    v, t = chapter5()
    v.update(appendix())
    for part in (kb_link, datasets.values, deep.values):
        pv, pt = part()
        v.update(pv)
        t.update(pt)
    for info in sorted(pkgutil.iter_modules(tieuluan.__path__), key=lambda m: m.name):
        if not info.name.startswith("ch") or info.name == "ch5_kg_rag":
            continue
        try:
            module = importlib.import_module(f"tieuluan.{info.name}.values")
        except ModuleNotFoundError:
            continue
        cv, ct = module.values()
        v.update(cv)
        t.update(ct)
    return v, t
