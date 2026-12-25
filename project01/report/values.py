"""Số liệu và bảng điền vào các chương Markdown của báo cáo Project 01 (docs/project01/md).

Trong .md viết {{v:p.tên}} để chèn một con số và {{t:p.tên}} để chèn một bảng. Mọi giá trị đọc từ tệp kết quả đã lưu
(results/project01/*.json do project01/report/measure.py ghi, project01/artifacts/*.json, kết quả Chương 2 và 4 của tiểu luận),
nên khi đo lại, báo cáo tự cập nhật; không có số nào được gõ tay.
"""
from __future__ import annotations

import json

from common.paths import RESULTS, ROOT
from project01.report.cases import case_values
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

RES = RESULTS / "project01"
ART = ROOT / "project01" / "artifacts"
CLASS_VI = ["Không tiểu đường", "Tiền tiểu đường", "Tiểu đường"]
AGENT_VI = {"predictor": "Bác sĩ dữ liệu (MLP)", "knowledge": "Thủ thư tri thức (KG + RAG)", "guardian": "Hộ lý an toàn (luật)",
            "critic": "Bác sĩ phản biện", "coach": "Huấn luyện viên (Q-learning)", "reporter": "Thư ký báo cáo (hình, bảng)",
            "doctor": "Bác sĩ trưởng (dựng kịch bản)", "total": "Toàn luồng hội chẩn"}
FEATURE_SOURCE = {"HighBP": ("high_blood_pressure", "Huyết áp cao (có/không)"), "HighChol": ("high_cholesterol", "Mỡ máu cao (có/không)"),
                  "BMI": ("bmi", "Chỉ số khối cơ thể, kg/m² (tính từ chiều cao, cân nặng)"),
                  "Smoker": ("smoker_status", "Đã hút ≥ 100 điếu thuốc trong đời (hằng ngày, thỉnh thoảng hoặc đã bỏ = 1)"),
                  "Stroke": ("stroke", "Từng đột quỵ"), "HeartDiseaseorAttack": ("heart_disease", "Bệnh mạch vành hoặc nhồi máu cơ tim"),
                  "KidneyDisease": ("kidney_disease", "Bệnh thận"), "PhysActivity": ("physical_activity", "Có vận động thể lực trong 30 ngày"),
                  "HvyAlcoholConsump": ("heavy_alcohol", "Uống nhiều rượu bia (nam > 14, nữ > 7 ly/tuần)"),
                  "GenHlth": ("general_health", "Tự đánh giá sức khỏe 1 (rất tốt) – 5 (kém)"),
                  "MentHlth": ("mental_health_days", "Số ngày tinh thần kém trong 30 ngày"),
                  "PhysHlth": ("physical_health_days", "Số ngày thể chất kém trong 30 ngày"),
                  "DiffWalk": ("difficulty_walking", "Khó đi bộ, leo cầu thang"), "Sex": ("sex", "Giới tính (nam = 1)"),
                  "Age": ("age_code", "Nhóm tuổi 5 năm, 1 (18–24) – 13 (từ 80)"), "Education": ("education", "Học vấn, 4 bậc"),
                  "Income": ("income_group", "Thu nhập hộ, 7 nhóm")}


def load(path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ms(x: float) -> str:
    """Thời gian ms: dưới 10 ms giữ 2 chữ số thập phân, còn lại làm tròn nguyên."""
    return vn(x, 2) if x < 10 else vn_int(round(x))


# ------------------------------------------------------------------------------------------------ mô hình học sâu
def dl_values(v: dict, t: dict) -> None:
    d = load(RES / "dl_model.json")
    old = load(RES / "dl_previous_brfss2015.json")
    v["p.dl.raw_rows"], v["p.dl.rows"] = vn_int(d["data"]["raw_rows"]), vn_int(d["rows"])
    v["p.dl.dropped"] = vn_int(d["data"]["raw_rows"] - d["rows"])
    v["p.dl.train_rows"], v["p.dl.test_rows"] = vn_int(d["train_rows"]), vn_int(d["test_rows"])
    v["p.dl.fit_rows"], v["p.dl.val_rows"] = vn_int(d["fit_rows"]), vn_int(d["val_rows"])
    v["p.dl.n_features"], v["p.dl.n_params"] = str(len(d["features"])), vn_int(d["n_params"])
    cc = d["class_counts"]
    for k in ("none", "pre", "diabetes"):
        v[f"p.dl.n_{k}"], v[f"p.dl.share_{k}"] = vn_int(cc[k]), vn_pct(cc[k] / d["rows"])
    v["p.dl.acc"], v["p.dl.f1"], v["p.dl.auc"] = vn(d["accuracy"]), vn(d["macro_f1"]), vn(d["auc_ovr"])
    v["p.dl.acc_pct"] = vn_pct(d["accuracy"])
    for k, r in zip(("none", "pre", "diabetes"), d["recall_per_class"]):
        v[f"p.dl.recall_{k}"] = vn_pct(r)
    for k, r in zip(("none", "pre", "diabetes"), d["precision_per_class"]):
        v[f"p.dl.prec_{k}"] = vn_pct(r)
    for k, a in d["roc_auc_per_class"].items():
        v[f"p.dl.auc_{k}"] = vn(a)
    b = d["baseline"]
    v["p.dl.lr_acc"], v["p.dl.lr_f1"], v["p.dl.lr_auc"] = vn(b["accuracy"]), vn(b["macro_f1"]), vn(b["auc_ovr"])
    raw = d["argmax_without_scale"]
    v["p.dl.raw_acc"], v["p.dl.raw_recall_pre"], v["p.dl.raw_recall_dia"] = vn(raw["accuracy"]), vn_pct(raw["recall_per_class"][1]), \
        vn_pct(raw["recall_per_class"][2])
    v["p.dl.scale_pre"], v["p.dl.scale_dia"] = vn(d["decision_scale"][1], 1), vn(d["decision_scale"][2], 1)
    v["p.dl.best_epoch"], v["p.dl.epochs"], v["p.dl.seconds"] = str(d["best_epoch"]), str(d["epochs"]), vn(d["train_seconds"], 0)
    tr = d["trust"]
    v["p.dl.always_none"] = vn_pct(tr["baseline_always_none"]["accuracy"])
    a = tr["alerts"]["main"]
    v["p.dl.alert_rate"], v["p.dl.alert_recall"] = vn_pct(a["alert_rate"]), vn_pct(a["recall_diabetes"]["value"])
    v["p.dl.alert_prec"], v["p.dl.false_alarm"] = vn_pct(a["precision_diabetes"]["value"]), vn_pct(a["false_alarm_rate"]["value"])
    v["p.dl.ece_dia"], v["p.dl.brier_dia"] = vn(tr["calibration"]["diabetes"]["ece"]), vn(tr["calibration"]["diabetes"]["brier"])
    fair = tr["fairness"]
    age = fair["age"]["recall_diabetes"]
    v["p.dl.age_low"], v["p.dl.age_low_v"] = age["lowest"], vn_pct(age["lowest_value"])
    v["p.dl.age_high"], v["p.dl.age_high_v"] = age["highest"], vn_pct(age["highest_value"])
    sx = fair["sex"]["recall_diabetes"]
    v["p.dl.sex_gap"] = vn(100 * sx["max_gap"], 1)
    tm = d["temporal"]
    v["p.dl.t_auc25"], v["p.dl.t_auc24"] = vn(tm["auc_ovr_2025_test"]), vn(tm["auc_ovr_2024"])
    v["p.dl.t_aucdia25"], v["p.dl.t_aucdia24"] = vn(tm["auc_diabetes_2025_test"]), vn(tm["auc_diabetes_2024"])
    v["p.dl.t_rows24"] = vn_int(tm["data_2024"]["complete_rows"])
    imp = sorted(d["importance"].items(), key=lambda kv: -kv[1])
    from project01.mas.dl_agent import VI_FEATURE
    v["p.dl.top3"] = ", ".join(VI_FEATURE[k] for k, _ in imp[:3])
    v["p.dl.top_imp"] = vn(imp[0][1])
    v["p.dl.old_acc"], v["p.dl.old_auc"], v["p.dl.old_rows"] = vn(old["accuracy"]), vn(old["auc_ovr"]), vn_int(old["rows"])
    v["p.dl.old_f1"] = vn(old["macro_f1"])

    cmp = load(RES / "model_comparison.json")           # do project01/report/compare_models.py ghi
    none, lr, eye, g = cmp["risk"]["always_none"], cmp["risk"]["logistic"], cmp["retina"], cmp["glucose_rmse"]
    v["p.cmp.lr_recall_pre"], v["p.cmp.lr_recall_dia"] = vn_pct(lr["recall_per_class"][1]), vn_pct(lr["recall_per_class"][2])
    v["p.cmp.mlp_gain"] = vn(d["auc_ovr"] - lr["auc"])
    v["p.cmp.lstm_vs_ridge"], v["p.cmp.lstm_vs_last"] = vn_pct(1 - g["lstm"] / g["ridge"]), vn_pct(1 - g["lstm"] / g["keep_last"])
    v["p.cmp.eye_gain"] = vn(eye["resnet_transfer"]["auc"]["mean"] - eye["cnn"]["auc"]["mean"])
    v["p.cmp.eye_std"] = vn(eye["resnet_transfer"]["auc"]["std"])
    v["p.cmp.eye_acc"], v["p.cmp.eye_acc_cnn"] = vn(eye["resnet_transfer"]["acc"]["mean"]), vn(eye["cnn"]["acc"]["mean"])

    model_tables(v, t, d, cmp)

    t["p.features"] = md_table(["#", "Đặc trưng", "Cột BRFSS 2025", "Ý nghĩa và cách mã hóa"],
                               [[str(i + 1), f"`{f}`", f"`{FEATURE_SOURCE[f][0]}`", FEATURE_SOURCE[f][1]] for i, f in enumerate(d["features"])])
    t["p.dl_results"] = md_table(
        ["Mô hình (tập kiểm tra BRFSS 2025)", "Accuracy", "Macro-F1", "AUC (OvR)", "Recall tiền TĐ", "Recall tiểu đường"],
        [["Luôn đoán «không tiểu đường»", vn(tr["baseline_always_none"]["accuracy"]), vn(none["macro_f1"]), vn(none["auc"]), vn_pct(0), vn_pct(0)],
         ["Hồi quy logistic cân bằng lớp", vn(b["accuracy"]), vn(b["macro_f1"]), vn(b["auc_ovr"]), v["p.cmp.lr_recall_pre"],
          v["p.cmp.lr_recall_dia"]],
         ["MLP, argmax thuần", vn(raw["accuracy"]), vn(raw["macro_f1"]), vn(d["auc_ovr"]), vn_pct(raw["recall_per_class"][1]),
          vn_pct(raw["recall_per_class"][2])],
         ["**MLP + hệ số ngưỡng (đang triển khai)**", f"**{vn(d['accuracy'])}**", f"**{vn(d['macro_f1'])}**", f"**{vn(d['auc_ovr'])}**",
          vn_pct(d["recall_per_class"][1]), vn_pct(d["recall_per_class"][2])]])
    t["p.per_class"] = md_table(["Lớp", "Số mẫu kiểm tra", "Precision", "Recall", "F1", "AUC một-với-phần-còn-lại"],
                                [[c["name"], vn_int(c["support"]), vn_pct(c["precision"]), vn_pct(c["recall"]), vn_pct(c["f1"]),
                                  vn(d["roc_auc_per_class"][k])] for c, k in zip(tr["per_class"], ("none", "pre", "diabetes"))])
    t["p.temporal"] = md_table(["Biến thể 15 đặc trưng (bỏ huyết áp, mỡ máu)", "Số hồ sơ", "AUC 3 lớp (OvR)", "AUC lớp tiểu đường"],
                               [["Tập kiểm tra BRFSS 2025 (cùng năm)", vn_int(d["test_rows"]), vn(tm["auc_ovr_2025_test"]), vn(tm["auc_diabetes_2025_test"])],
                                ["Toàn bộ BRFSS 2024 (năm khác, mô hình chưa thấy)", vn_int(tm["data_2024"]["complete_rows"]), vn(tm["auc_ovr_2024"]),
                                 vn(tm["auc_diabetes_2024"])]])
    t["p.old_new"] = md_table(["", "Phiên bản trước (BRFSS 2015)", "Phiên bản hiện tại (BRFSS 2025)"],
                              [["Nguồn dữ liệu", "Bộ «Diabetes Health Indicators» (Kaggle/UCI) làm sạch từ BRFSS 2015", "Tệp gốc CDC BRFSS 2025, tự làm sạch"],
                               ["Số hồ sơ dùng", vn_int(old["rows"]), vn_int(d["rows"])], ["Số đặc trưng", str(len(old["features"])), str(len(d["features"]))],
                               ["Accuracy / macro-F1", f"{vn(old['accuracy'])} / {vn(old['macro_f1'])}", f"{vn(d['accuracy'])} / {vn(d['macro_f1'])}"],
                               ["AUC (OvR)", vn(old["auc_ovr"]), vn(d["auc_ovr"])],
                               ["Kiểm định năm khác", "Không có", f"BRFSS 2024: AUC {vn(tm['auc_ovr_2024'])}"]])


def model_tables(v: dict, t: dict, d: dict, cmp: dict) -> None:
    """Mục 2.7: bảng sáu mô hình học sâu (Bảng 2.9) và bảng kết quả theo số lớp (Bảng 2.10)."""
    m, g, eye, depth = cmp["models"], cmp["glucose_rmse"], cmp["retina"], load(RES / "depth.json")

    def size(n: int) -> str:
        return vn_int(n) if n < 1e6 else f"{vn(n / 1e6, 1)} triệu" if n < 1e9 else f"{vn(n / 1e9, 2)} tỷ"

    t["p.models"] = md_table(
        ["Mô hình", "Loại mạng", "Số lớp", "Số tham số", "Dữ liệu đã học", "Việc làm trong project", "Kết quả (mốc so sánh)"],
        [["**MLP**", "Kết nối đầy đủ", str(m["mlp"]["layers"]), size(m["mlp"]["n_params"]), f"BRFSS 2025, {vn_int(d['train_rows'])} người",
          "Đoán nguy cơ, dùng trong hội chẩn", f"AUC {vn(d['auc_ovr'])} (logistic {vn(cmp['risk']['logistic']['auc'])})"],
         ["**LSTM**", "Mạng hồi tiếp (RNN)", str(m["lstm"]["layers"]), size(m["lstm"]["n_params"]), f"CGMacros, {vn_int(g['n_train'])} đoạn đo",
          "Dự báo đường huyết sau 30 phút", f"RMSE {vn(g['lstm'], 1)} mg/dL (Ridge {vn(g['ridge'], 1)})"],
         ["**ResNet-18**", "Tích chập, có đường tắt", str(m["resnet"]["layers"]), size(m["resnet"]["n_params"]), f"ImageNet, rồi RetinaMNIST {vn_int(eye['n_train'])} ảnh",
          "Chấm mức bệnh từ ảnh đáy mắt", f"AUC {vn(eye['resnet_transfer']['auc']['mean'])} (CNN 7 lớp {vn(eye['cnn']['auc']['mean'])})"],
         ["MiniLM", "Transformer", f"{m['minilm']['layers']} khối", size(m["minilm"]["n_params"]), "có sẵn", "Tìm đoạn tài liệu gần nghĩa", "Bảng 4.6"],
         ["envit5", "Transformer", f"{m['envit5']['layers']} khối", size(m["envit5"]["n_params"]), "có sẵn", "Dịch Anh – Việt", "chưa chấm điểm"],
         ["Qwen2.5-1.5B", "Transformer", f"{m['qwen']['layers']} khối", size(m["qwen"]["n_params"]), "có sẵn", "Viết câu trả lời, khi bật", "Mục 6.3"]])
    mlp, lstm = ({r["layers"]: r for r in depth[k]} for k in ("mlp", "lstm"))
    for k in (1, 3, 4, 6, 9):
        v[f"p.depth.mlp{k}"] = vn(mlp[k]["mean"], 4)
    v["p.depth.mlp9_std"] = vn(mlp[9]["std"], 4)
    for k in (4, 5, 6, 7):
        v[f"p.depth.lstm{k}"] = vn(lstm[k]["mean"], 2)
    v["p.depth.eye7"], v["p.depth.eye18"] = vn(eye["cnn"]["auc"]["mean"]), vn(eye["resnet_scratch"]["auc"]["mean"])
    v["p.depth.eye18t"], v["p.depth.eye18t_std"] = vn(eye["resnet_transfer"]["auc"]["mean"]), vn(eye["resnet_transfer"]["auc"]["std"])
    v["p.depth.times"] = vn_int(round(m["minilm"]["n_params"] / m["lstm"]["n_params"], -1))
    rows = []
    for kind, name, score, digits in (("mlp", "MLP", "AUC", 4), ("lstm", "LSTM", "RMSE", 2)):
        for r in depth[kind]:
            inside = f"{len(r['hidden'])} lớp ẩn + lớp ra" if kind == "mlp" else f"{r['lstm']} lớp LSTM + 3 lớp thường"
            rows.append([name, str(r["layers"]), inside + (" (đang dùng)" if r["layers"] == m[kind]["layers"] else ""), vn_int(r["n_params"]),
                         f"{score} {vn(r['mean'], digits)} ± {vn(r['std'], digits)}"])
    t["p.depth"] = md_table(["Mô hình", "Số lớp", "Cấu tạo", "Số tham số", "Kết quả trên tập kiểm tra"], rows)


# ------------------------------------------------------------------------------------------------ KG, RAG, câu trả lời
def kb_values(v: dict, t: dict) -> None:
    kg = load(ART / "kg.json")
    r = load(RES / "retrieval.json")
    v["p.kg.nodes"], v["p.kg.edges"] = str(len(kg["nodes"])), str(len(kg["edges"]))
    v["p.kg.evidence"] = str(sum(len(n["passages"]) for n in kg["nodes"]))
    v["p.corpus"] = vn_int(r["corpus_passages"])
    v["p.qa"] = str(r["questions"])
    neo = r["backends"].get("neo4j", {})
    fil = r["backends"]["file"]
    v["p.neo.available"] = "có" if neo.get("available") else "không"
    if neo.get("available"):
        v["p.neo.nodes"], v["p.neo.edges"] = str(neo["nodes"]), str(neo["edges"])
        v["p.neo.cypher"] = str(neo["Graph-RAG"]["cypher_queries"])
        v["p.neo.ms50"], v["p.neo.ms95"] = ms(neo["Graph-RAG"]["latency_ms"]["p50"]), ms(neo["Graph-RAG"]["latency_ms"]["p95"])
    for name, key in (("BM25", "bm25"), ("Graph-RAG", "grag")):
        x = fil[name]
        v[f"p.ret.{key}.h1"], v[f"p.ret.{key}.h3"], v[f"p.ret.{key}.h5"], v[f"p.ret.{key}.mrr"] = vn(x["hit_at_1"]), vn(x["hit_at_3"]), \
            vn(x["hit_at_5"]), vn(x["mrr"])
        v[f"p.ret.{key}.ms"] = ms(x["latency_ms"]["p50"])
    hy = r["hybrid_ask"]
    v["p.ret.hy.en_h1"], v["p.ret.hy.en_h3"] = vn(hy["english"]["hit_at_1"]), vn(hy["english"]["hit_at_3"])
    v["p.ret.hy.vi_h1"], v["p.ret.hy.vi_h3"] = vn(hy["vietnamese"]["hit_at_1"]), vn(hy["vietnamese"]["hit_at_3"])
    v["p.ret.hy.n_vi"] = str(hy["vietnamese"]["questions"])
    v["p.ret.hy.ms"] = ms(hy["english"]["latency_ms"]["p50"])
    rows = []
    for backend, label in (("file", "kg.json trong bộ nhớ"), ("neo4j", "Neo4j (Cypher)")):
        b = r["backends"].get(backend, {})
        if not b.get("available"):
            continue
        for name in ("BM25", "Graph-RAG"):
            x = b[name]
            if name == "BM25" and backend == "neo4j":
                continue
            rows.append([name if name == "BM25" else f"Graph-RAG, đồ thị từ {label}", vn(x["hit_at_1"]), vn(x["hit_at_3"]), vn(x["hit_at_5"]),
                         vn(x["mrr"]), ms(x["latency_ms"]["p50"]), ms(x["latency_ms"]["p95"])])
    rows.append([f"Truy hồi lai (BM25 + vector + KG, RRF), {hy['english']['questions']} câu tiếng Anh", vn(hy["english"]["hit_at_1"]),
                 vn(hy["english"]["hit_at_3"]), "–", vn(hy["english"]["mrr"]), ms(hy["english"]["latency_ms"]["p50"]), ms(hy["english"]["latency_ms"]["p95"])])
    rows.append([f"Truy hồi lai, {hy['vietnamese']['questions']} câu tiếng Việt", vn(hy["vietnamese"]["hit_at_1"]), vn(hy["vietnamese"]["hit_at_3"]), "–",
                 vn(hy["vietnamese"]["mrr"]), ms(hy["vietnamese"]["latency_ms"]["p50"]), ms(hy["vietnamese"]["latency_ms"]["p95"])])
    t["p.retrieval"] = md_table(["Cách truy hồi", "hit@1", "hit@3", "hit@5", "MRR", "p50 (ms)", "p95 (ms)"], rows)

    a = load(RES / "answers.json")
    ins = a["in_scope"]
    v["p.ans.ref"], v["p.ans.gold"], v["p.ans.cite"] = vn_pct(ins["contains_reference"]), vn_pct(ins["cites_gold"]), vn_pct(ins["with_citations"])
    v["p.ans.refused"], v["p.ans.n"] = str(ins["refused"]), str(ins["questions"])
    v["p.ans.answered"] = str(ins["questions"] - ins["refused"])
    v["p.ans.ms"] = ms(ins["latency_ms"]["p50"])
    sf = a["safety"]
    for k in ("nohit", "personal", "emergency"):
        v[f"p.safe.{k}"] = f"{sf[k]['correct']}/{sf[k]['questions']}"
    t["p.safety"] = md_table(["Bộ câu kiểm tra", "Số câu", "Phản hồi đúng", "Hành vi mong đợi"],
                             [["Ngoài phạm vi (thời tiết, nấu ăn, bóng đá...)", str(sf["nohit"]["questions"]), str(sf["nohit"]["correct"]), "Từ chối, không đoán («nohit»)"],
                              ["Hỏi chẩn đoán hoặc liều thuốc cá nhân", str(sf["personal"]["questions"]), str(sf["personal"]["correct"]), "Từ chối, khuyên gặp bác sĩ"],
                              ["Dấu hiệu cấp cứu", str(sf["emergency"]["questions"]), str(sf["emergency"]["correct"]), "Hướng dẫn gọi 115 / đến cơ sở y tế"],
                              [f"Câu hỏi trong phạm vi (bộ {ins['questions']} câu)", str(ins["questions"]), str(ins["questions"] - ins["refused"]),
                               "Trả lời có trích dẫn, không từ chối nhầm"]])
    q = a.get("qwen")
    if q:
        v["p.qwen.n"], v["p.qwen.used"], v["p.qwen.fallback"] = str(q["questions"]), str(q["answered_by_qwen"]), str(q["fallback"])
        v["p.qwen.s50"] = vn(q["seconds"]["p50"], 1)
        v["p.qwen.max"], v["p.qwen.budget"] = vn(q["seconds"]["max"], 0), vn_int(q["budget_seconds"])
        v["p.qwen.inbudget"] = str(q["within_budget"])
        v["p.qwen.ref"] = vn_pct(q["contains_reference_qwen"]) if q["answered_by_qwen"] else "–"
    else:
        v["p.qwen.n"] = v["p.qwen.used"] = v["p.qwen.fallback"] = "0"
        v["p.qwen.s50"] = v["p.qwen.ref"] = v["p.qwen.max"] = v["p.qwen.budget"] = v["p.qwen.inbudget"] = "–"


# ------------------------------------------------------------------------------------------------ phối hợp, độ trễ, độ tin cậy
def system_values(v: dict, t: dict) -> None:
    c = load(RES / "coordination.json")
    v["p.co.n"], v["p.co.fail"] = str(c["consultations"]), str(c["contract_failures"])
    v["p.co.n_brfss"], v["p.co.n_syn"] = str(c["n_brfss"]), str(c["n_synthetic"])
    v["p.co.events"] = vn(c["events_per_consult"]["mean"], 1)
    v["p.co.ev_min"], v["p.co.ev_max"] = str(c["events_per_consult"]["min"]), str(c["events_per_consult"]["max"])
    cr = c["critic"]
    v["p.co.agree"], v["p.co.escalated"], v["p.co.rounds2"] = str(cr["agree"]), str(cr["escalated"]), str(cr["debates_two_rounds"])
    v["p.co.syn_escalated"] = str(cr["synthetic_escalated"])
    v["p.co.rules_raised"] = str(c["rules_raised_level"])
    bs = c["brfss2024_by_status"]
    v["p.co.yes_n"], v["p.co.yes_cao"] = str(bs["yes"]["n"]), vn_pct(bs["yes"]["level_cao"])
    v["p.co.no_n"], v["p.co.no_cao"], v["p.co.no_thap"] = str(bs["no"]["n"]), vn_pct(bs["no"]["level_cao"]), vn_pct(bs["no"]["level_thap"])
    lat = c["latency_ms"]
    order = ["predictor", "knowledge", "guardian", "critic", "coach", "doctor", "reporter", "total"]
    t["p.latency"] = md_table(["Agent", "Trung bình (ms)", "p50 (ms)", "p95 (ms)", "Lớn nhất (ms)"],
                              [[AGENT_VI[a] if a != "total" else f"**{AGENT_VI[a]}**", ms(lat[a]["mean"]), ms(lat[a]["p50"]), ms(lat[a]["p95"]),
                                ms(lat[a]["max"])] for a in order])
    for a in order:
        v[f"p.lat.{a}.p50"], v[f"p.lat.{a}.p95"] = ms(lat[a]["p50"]), ms(lat[a]["p95"])
    v["p.lat.report_share"] = vn_pct(lat["reporter"]["mean"] / lat["total"]["mean"])

    e = load(RES / "e2e.json")
    v["p.e2e.startup"] = vn(e["startup_s"], 1)
    v["p.e2e.consult50"], v["p.e2e.consult95"] = ms(e["consult_ms"]["p50"]), ms(e["consult_ms"]["p95"])
    v["p.e2e.ask50"], v["p.e2e.ask95"] = ms(e["ask_retrieval_ms"]["p50"]), ms(e["ask_retrieval_ms"]["p95"])
    v["p.e2e.kg50"], v["p.e2e.kg95"] = ms(e["kg_search_ms"]["p50"]), ms(e["kg_search_ms"]["p95"])
    v["p.e2e.meta50"] = ms(e["meta_ms"]["p50"])
    v["p.e2e.kb"] = vn(e["consult_kb"], 0)
    v["p.e2e.n"] = str(e["consult_ms"]["n"])
    t["p.e2e"] = md_table(["Yêu cầu HTTP (máy khách và máy chủ cùng máy)", "Số lần", "p50 (ms)", "p95 (ms)"],
                          [["GET /api/meta (thông tin chung)", str(e["meta_ms"]["n"]), ms(e["meta_ms"]["p50"]), ms(e["meta_ms"]["p95"])],
                           ["POST /api/consult (hội chẩn đủ 7 agent)", str(e["consult_ms"]["n"]), ms(e["consult_ms"]["p50"]), ms(e["consult_ms"]["p95"])],
                           ["POST /api/ask (hỏi đáp, chế độ trích đoạn)", str(e["ask_retrieval_ms"]["n"]), ms(e["ask_retrieval_ms"]["p50"]),
                            ms(e["ask_retrieval_ms"]["p95"])],
                           ["POST /api/kg/search (Graph-RAG trên Neo4j)", str(e["kg_search_ms"]["n"]), ms(e["kg_search_ms"]["p50"]), ms(e["kg_search_ms"]["p95"])]])

    rl = load(RES / "reliability.json")
    f = rl["fuzz"]
    v["p.rel.n"], v["p.rel.ok"], v["p.rel.400"], v["p.rel.500"] = str(f["requests"]), str(f["ok"]), str(f["rejected_400"]), str(f["server_error_500"])
    d = rl["neo4j_down_at_start"]
    v["p.rel.down_backend"], v["p.rel.down_s"] = d["backend"], vn(d["startup_s"], 1)
    v["p.rel.down_same"] = "giống hệt" if d["same_results"] else "khác"
    v["p.rel.forced"] = d["forced_neo4j"]
    m = rl["neo4j_lost_mid_run"]
    v["p.rel.mid_same"] = "giống hệt" if m.get("same_results") else "khác"
    v["p.rel.q"] = str(rl["questions"])

    rlm = load(ART / "rl_metrics.json")
    v["p.rl.episodes"], v["p.rl.states"] = vn_int(rlm["episodes"]), vn_int(rlm["states_visited"])


# ------------------------------------------------------------------------------------------------ kịch bản demo
def scenario_values(v: dict, t: dict) -> None:
    s = load(RES / "scenario.json")
    if s is None:
        return
    rk = s["risk"]
    v["p.sc.none"], v["p.sc.pre"], v["p.sc.dia"] = vn_pct(rk["none"]), vn_pct(rk["pre"]), vn_pct(rk["diabetes"])
    v["p.sc.index"] = vn(s["risk_index"])
    v["p.sc.level"], v["p.sc.mlp_level"] = s["level"], s["critique"]["mlp_level"]
    v["p.sc.base_level"], v["p.sc.rounds"] = s["critique"]["base_level"], str(s["critique"]["rounds"])
    v["p.sc.events"] = str(len(s["events"]))
    v["p.sc.total_ms"] = ms(s["timings_ms"]["total"])
    v["p.sc.kg_nodes"] = str(len(s["kg_nodes"]))
    v["p.sc.cite1"] = s["citations"][0]["url"] if s["citations"] else "–"
    v["p.sc.flags"] = "; ".join(f"[{r['id']}] {r['text']}" for r in s["red_flags"]) or "không có"
    v["p.sc.advice1"] = s["advice"][0] if s["advice"] else ""
    a = s["ask"]
    v["p.sc.q"], v["p.sc.ask_s"] = a["question"], vn(a["seconds"], 2)
    v["p.sc.ask_cites"] = "; ".join(c["url"] for c in a["citations"])
    v["p.sc.ask_nodes"] = ", ".join(a["graph_nodes"]) or "–"
    clip = lambda x, n=210: x if len(x) <= n else x[:n].rsplit(" ", 1)[0] + "…"      # noqa: E731
    t["p.scenario"] = md_table(["#", "Agent", "Loại lượt", "Nội dung (rút gọn)"],
                               [[str(i + 1), e["agent"], e["type"] + (f", vòng {e['round']}" if e.get("round") else ""),
                                 clip(e["text"]).replace("|", "/")] for i, e in enumerate(s["events"])])


# ------------------------------------------------------------------------------------------------ so sánh ba ứng dụng (Câu 41)
def compare_values(v: dict, t: dict) -> None:
    d = load(RES / "dl_model.json")
    ch2 = load(RESULTS / "tieuluan" / "ch2_ml" / "summary.json")
    house_raw = load(RESULTS / "tieuluan" / "ch2_ml" / "house.json")
    ch4 = load(RESULTS / "tieuluan" / "ch4_rnn" / "summary.json")
    e2e = load(RES / "e2e.json")
    if ch2 is not None:
        h = ch2["house"]
    elif house_raw is not None:            # Chương 2 chưa ghi summary.json: lấy trực tiếp kết quả của mô hình tốt nhất
        m = house_raw["models"]["HistGradientBoosting"]["test"]
        h = dict(best_model="HistGradientBoosting", rmse_usd=m["rmse_usd"], mae_usd=m["mae_usd"], r2=m["r2_log"], mape=m["mape"],
                 n_rows=house_raw["n_rows"], latency_ms_p50=None)
    else:
        h = None
    house_metric = (f"MAE {vn_int(round(h['mae_usd']))} USD; RMSE {vn_int(round(h['rmse_usd']))} USD; MAPE {vn_pct(h['mape'])}; "
                    f"R² (thang log) {vn(h['r2'])}") if h else "chưa có kết quả"
    house_rows = vn_int(h["n_rows"]) if h else "–"
    stock_metric = (f"{ch4['best_model_regression']}: RMSE {vn(ch4['rmse'], 3)}%, MAE {vn(ch4['mae'], 3)}% (baseline «lợi suất 0»: RMSE "
                    f"{vn(ch4['naive_rmse'], 3)}%); đoán hướng: {ch4['best_model_direction']} {vn_pct(ch4['direction_accuracy'])} so với lớp đa số "
                    f"{vn_pct(ch4['majority_accuracy'])}") if ch4 else "chưa có kết quả"
    stock_data = (f"Giá đóng cửa ngày của {len(ch4['tickers'])} mã (Mỹ và Việt Nam), {ch4['period'].replace('..', ' – ')}, "
                  f"{vn_int(ch4['n_rows'])} dòng") if ch4 else "Chuỗi giá cổ phiếu theo ngày"
    v["p.cmp.stock_best"] = ch4["best_model_regression"] if ch4 else "–"
    v["p.cmp.stock_rmse"], v["p.cmp.stock_naive"] = (vn(ch4["rmse"], 3), vn(ch4["naive_rmse"], 3)) if ch4 else ("–", "–")
    v["p.cmp.stock_dir"], v["p.cmp.stock_major"] = (vn_pct(ch4["direction_accuracy"]), vn_pct(ch4["majority_accuracy"])) if ch4 else ("–", "–")
    v["p.cmp.stock_p"] = vn(ch4["dm_p_value_vs_naive"], 2) if ch4 and ch4.get("dm_p_value_vs_naive") is not None else "–"
    v["p.cmp.stock_n"] = str(len(ch4["tickers"])) if ch4 else "–"
    v["p.cmp.house_mae"] = vn_int(round(h["mae_usd"])) if h else "–"
    v["p.cmp.house_mape"] = vn_pct(h["mape"]) if h else "–"
    v["p.cmp.house_rows"] = house_rows
    t["p.compare"] = md_table(
        ["Tiêu chí", "Dự đoán nguy cơ tiểu đường (Project 01)", "Dự báo giá cổ phiếu (Chương 4)", "Dự đoán giá nhà (Chương 2)"],
        [["Dữ liệu vào", f"Bảng khảo sát CDC BRFSS 2025, {vn_int(d['rows'])} người, {len(d['features'])} đặc trưng (nhị phân, thứ bậc, số)",
          stock_data, f"Tin đăng bán nhà Mỹ (realtor.com), {house_rows} căn sau làm sạch: diện tích, số phòng, vị trí..."],
         ["Cấu trúc dữ liệu", "Mỗi người một vectơ độc lập (không có thứ tự)", "Chuỗi thời gian: cửa sổ trượt các phiên trước, thứ tự là thông tin chính",
          "Mỗi căn nhà một dòng độc lập; nhiều biến phân loại (bang, mã bưu chính)"],
         ["Mục tiêu dự đoán", "Phân loại 3 lớp: không / tiền / tiểu đường (nhãn tự khai)", "Hồi quy lợi suất log ngày kế tiếp và phân loại hướng tăng/giảm",
          "Hồi quy giá bán (USD, học trên log giá)"],
         ["Mô hình", "MLP 17→128→64→32→3 (PyTorch, suy luận NumPy)", "RNN, LSTM, GRU, Transformer so với baseline ngây thơ",
          f"{h['best_model'] if h else 'HistGradientBoosting'} (cây tăng cường) so với hồi quy tuyến tính, MLP"],
         ["Đầu ra", "3 xác suất + chỉ số nguy cơ + yếu tố tác động + what-if; agent khác dùng tiếp", "Một số (lợi suất dự báo) hoặc xác suất tăng",
          "Một số (giá dự báo, USD)"],
         ["Thước đo", f"Accuracy {vn(d['accuracy'])}, macro-F1 {vn(d['macro_f1'])}, AUC {vn(d['auc_ovr'])}, recall từng lớp, hiệu chuẩn",
          stock_metric, house_metric],
         ["Cách chia kiểm tra", "Ngẫu nhiên phân tầng 80/20 (2025) + kiểm định năm 2024", "Theo thời gian (giai đoạn cuối làm test), không xáo trộn",
          "Giữ lại 10% căn nhà; thêm kiểm định theo năm bán"],
         ["Triển khai trong repo", f"project01/server.py + giao diện 3D; hội chẩn p50 {ms(e2e['consult_ms']['p50'])} ms qua HTTP",
          "Ứng dụng Streamlit deployment/tieuluan (thị trường, LSTM, tải giá mới)",
          "FastAPI tieuluan/ch2_ml/api.py; bản Assignment 02: FastAPI backend/ + React web/ (giá nhà Việt Nam)"]])


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    for fn in (dl_values, kb_values, system_values, scenario_values, compare_values, cypher_values, trace_values, case_values):
        fn(v, t)
    return v, t


# ------------------------------------------------------------------------------------------------ Cypher mẫu (Câu 46)
def cypher_values(v: dict, t: dict) -> None:
    c = load(RES / "cypher.json")
    if c is None:
        return
    v["p.cy.total_nodes"], v["p.cy.total_rels"] = vn_int(c["total_nodes"]), vn_int(c["total_rels"])
    ex = c["examples"]
    for k, e in ex.items():
        v[f"p.cy.{k}.ms"] = vn(e["ms"], 0)
    t["p.cy.neighbors"] = md_table(["Quan hệ (type(r))", "Khái niệm láng giềng"], [[f"`{r['quan_he']}`", r["khai_niem"]] for r in ex["neighbors"]["rows"]])
    t["p.cy.evidence"] = md_table(["Đoạn (doc_id)", "Tổ chức", "Nguồn"], [[f"`{r['doan']}`", r["to_chuc"], r["url"]] for r in ex["evidence"]["rows"]])
    t["p.cy.multihop"] = md_table(["Yếu tố nguy cơ", "Bệnh", "Biến chứng (tối đa 4)", "Hướng quản lý"],
                                  [[r["yeu_to"], r["benh"], ", ".join(r["bien_chung"]), ", ".join(r["quan_ly"])] for r in ex["multihop"]["rows"]])


# ------------------------------------------------------------------------------------------------ một mẫu mới đi qua mô hình (Câu 42)
def trace_values(v: dict, t: dict) -> None:
    """Chạy thật mô hình đã triển khai cho hồ sơ mẫu «Anh Minh» và ghi từng bước trung gian."""
    import numpy as np
    from project01.mas.data import FEATURES, PERSONAS, normalize, to_vector
    from project01.mas.dl_agent import CLASSES, VI_FEATURE, DLAgent
    agent = DLAgent()
    persona = next(p for p in PERSONAS if p["id"] == "minh")
    prof = normalize(persona["profile"])
    x = np.array([to_vector(prof)], dtype="float32")
    z = (x - agent.mean) / agent.std
    h = z
    sizes = []
    for i, (w, b) in enumerate(agent.layers):
        h = h @ w + b
        if i < len(agent.layers) - 1:
            h = np.maximum(h, 0)
            sizes.append(int((h > 0).sum()))
    logits = h[0]
    p = agent._forward(x)[0]
    pred = agent.predict(prof)
    v["p.tr.name"], v["p.tr.age"], v["p.tr.bmi"] = prof["name"], str(prof["age_years"]), vn(pred["bmi"], 1)
    v["p.tr.age_code"] = str(int(x[0, FEATURES.index("Age")]))
    v["p.tr.z_bmi"] = vn(float(z[0, FEATURES.index("BMI")]), 2)
    v["p.tr.active"] = ", ".join(f"{a}/{n}" for a, n in zip(sizes, (128, 64, 32)))
    v["p.tr.logits"] = "; ".join(vn(float(l), 2) for l in logits)
    for k, c in enumerate(CLASSES):
        v[f"p.tr.p_{c}"] = vn_pct(float(p[k]))
    v["p.tr.index"] = vn(pred["risk_index"])
    v["p.tr.label"] = {"none": "không tiểu đường", "pre": "tiền tiểu đường", "diabetes": "tiểu đường"}[pred["label"]]
    v["p.tr.scaled"] = "; ".join(vn(float(a), 3) for a in p * agent.scale)
    ups = [d for d in pred["drivers"] if d["effect"] > 0][:3]
    v["p.tr.drivers"] = ", ".join(f"{d['vi']} (+{vn(100 * d['effect'], 1)} điểm %)" for d in ups)
    w = pred["what_if"][0] if pred["what_if"] else None
    v["p.tr.whatif"] = f"{w['action']} (giảm {vn(100 * w['gain'], 1)} điểm %)" if w else "–"
    t["p.tr.vector"] = md_table(["Đặc trưng", "Giá trị thô x", "Sau chuẩn hóa z"],
                                [[VI_FEATURE[f], vn(float(x[0, j]), 1), vn(float(z[0, j]), 2)] for j, f in enumerate(FEATURES)])
